# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state for Qwen4Exp PLE inputs."""

from typing import Any

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from .ngram_embedding import (
    HostNgramPlan,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLEHostStagedEmbedding,
    stage_host_rows,
)


class Qwen4ExpModelState(MambaHybridModelState):
    """Add rollback-safe PLE n-gram context to the model inputs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        # Prefill tokens per request slot, for hashing n-gram ids on the host.
        self._prefill_tokens: dict[int, np.ndarray] = {}
        self._req_index_by_id: dict[str, int] = {}
        config = self.model_config.hf_text_config
        self.uses_ngram_embedding = bool(config.ple_layer_ids)
        if not self.uses_ngram_embedding:
            self.ngram_context_len = 0
            self.ngram_eos_token_id = 0
            return

        self.ngram_context_len = int(config.ngram_size) - 1
        if self.ngram_context_len <= 0:
            raise ValueError("N-gram embedding requires context length >= 1.")
        self.ngram_eos_token_id = int(config.eos_token_id)
        # PLE runs inside captured regions, so these buffers keep a fixed shape
        # and address as the active request count changes between replays.
        self.ngram_context = torch.full(
            (self.max_num_reqs, self.ngram_context_len),
            self.ngram_eos_token_id,
            dtype=torch.int32,
            device=self.device,
        )
        self.ngram_context_offsets = torch.arange(
            -self.ngram_context_len,
            0,
            dtype=torch.int64,
            device=self.device,
        )
        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.host_staged_modules = [
            (module, module.ngram_embedding)
            for module in model.modules()
            if isinstance(module, Qwen4ExpNGramEmbedding)
            and isinstance(module.ngram_embedding, Qwen4ExpPLEHostStagedEmbedding)
        ]

    def _prepare_ngram_context(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        context = self.ngram_context
        context.fill_(self.ngram_eos_token_id)
        if num_reqs == 0:
            return context

        request_indices = input_batch.idx_mapping[:num_reqs].long()
        context_end = req_states.num_computed_tokens.gpu[request_indices].long()
        token_indices = context_end.unsqueeze(1) + self.ngram_context_offsets
        valid_tokens = token_indices >= 0
        token_indices.clamp_min_(0)
        context_tokens = req_states.all_token_ids.gpu[
            request_indices.unsqueeze(1), token_indices
        ]
        context[:num_reqs].copy_(
            torch.where(
                valid_tokens,
                context_tokens,
                context_tokens.new_full((), self.ngram_eos_token_id),
            )
        )
        return context

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        if getattr(self, "host_staged_modules", None) and envs.VLLM_PLE_HOST_IDS:
            self._prefill_tokens[req_index] = np.asarray(
                new_req_data.prefill_token_ids, dtype=np.int64
            )
            self._req_index_by_id[new_req_data.req_id] = req_index

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        req_index = self._req_index_by_id.pop(req_id, None)
        if req_index is not None:
            self._prefill_tokens.pop(req_index, None)

    def _host_ngram_plan(self, input_batch: InputBatch) -> HostNgramPlan | None:
        """The step's prompt tokens, whose n-gram ids the host can hash.

        A request contributes when its scheduled tokens all lie inside the
        prefill it was added with and it has no draft tokens; everything else
        (sampled or drafted on the GPU) stays on the synced path.
        """
        num_reqs = input_batch.num_reqs
        if not self._prefill_tokens or num_reqs == 0:
            return None
        drafts = input_batch.num_draft_tokens_per_req
        starts = input_batch.query_start_loc_np
        k, eos = self.ngram_context_len, self.ngram_eos_token_id
        tokens, contexts, lengths, positions = [], [], [], []
        covers_all = True
        for i in range(num_reqs):
            n = int(input_batch.num_scheduled_tokens[i])
            if n == 0:
                continue
            prefill = self._prefill_tokens.get(int(input_batch.idx_mapping_np[i]))
            c = int(input_batch.num_computed_tokens_np[i])
            if (
                prefill is None
                or (drafts is not None and drafts[i])
                or c + n > len(prefill)
            ):
                covers_all = False
                continue
            tokens.append(prefill[c : c + n])
            context = prefill[max(0, c - k) : c]
            if len(context) < k:
                context = np.concatenate(
                    [np.full(k - len(context), eos, dtype=np.int64), context]
                )
            contexts.append(context)
            lengths.append(n)
            start = int(starts[i])
            positions.append(np.arange(start, start + n, dtype=np.int64))
        if not tokens:
            return None
        query_start_loc = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=query_start_loc[1:])
        return HostNgramPlan(
            input_ids=torch.from_numpy(np.concatenate(tokens)),
            query_start_loc=torch.from_numpy(query_start_loc),
            ngram_context=torch.from_numpy(np.stack(contexts)),
            positions=torch.from_numpy(np.concatenate(positions)),
            covers_all=covers_all,
        )

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if not self.uses_ngram_embedding:
            return model_inputs

        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        query_start_loc[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
        # Represent unused capacity as trailing zero-length requests.
        query_start_loc[num_reqs_padded + 1 :].copy_(input_batch.query_start_loc[-1])
        ngram_context = self._prepare_ngram_context(input_batch, req_states)
        if self.host_staged_modules:
            stage_host_rows(
                self.host_staged_modules,
                input_batch.input_ids,
                query_start_loc,
                ngram_context,
                self._host_ngram_plan(input_batch),
            )
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs

    def prepare_dummy_inputs(
        self,
        num_reqs: int,
        num_tokens: int,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if not self.uses_ngram_embedding:
            return model_inputs

        query_start_loc = self.ple_query_start_loc
        query_start_loc[0] = 0
        tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
        query_lens = torch.full(
            (num_reqs,),
            tokens_per_req,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        if num_extra_tokens > 0:
            query_lens[-num_extra_tokens:] += 1
        torch.cumsum(query_lens, dim=0, out=query_start_loc[1 : num_reqs + 1])
        query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        ngram_context = self.ngram_context
        ngram_context.fill_(self.ngram_eos_token_id)
        model_inputs.update(
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
        )
        return model_inputs


__all__ = ["Qwen4ExpModelState"]
