# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NixlFileTierManager: local-file secondary tier with a NIXL storage backend.

Moves blocks between the CPU primary tier and files on local storage through
a NIXL agent: the POSIX backend by default, or GDS_MT.

File layout:
    The `fs` tier's naming (FileMapper), so either tier reads the other's
    blocks: `<root_dir>/<model>_<hash>_r<rank>/<hhh>/<hh>_g<group>/<hash>.bin`.
    Each file holds one primary-tier chunk (`block_size_bytes` raw bytes).

Store path:
    Bytes are written to `<final>.<random>.nixltmp`, then renamed to the final
    name once NIXL reports the transfer DONE. Lookups stat the final name only,
    so a partially written block is never reported present.

Load path:
    The final file is read straight into the primary chunk. A failed load
    marks its keys missing for the requesting lookups, and a block file that
    is provably bad (missing or the wrong size) is dropped.

Descriptors:
    The primary region is registered once as one DRAM descriptor, and its
    chunks are prepped once as an indexable DRAM list. Each job opens its files
    (O_DIRECT when the filesystem supports it), registers them as FILE
    descriptors `(offset=0, len=block_size, devId=fd, metaInfo="")` (fd mode;
    an empty metaInfo can never be parsed as a NIXL path-mode spec), preps
    them as a loopback list and posts one transfer. Everything per-job is
    released, deregistered and closed when the transfer finishes.

Capacity (`max_bytes`, required):
    The tier indexes its block files (those found under its directory at
    startup, those it writes, and those it finds already present) in LRU
    order, refreshed by stores and loads. Before a store it evicts the least
    recently used indexed files until the new blocks fit. A key is never
    evicted while it is pinned: while any lookup state for it exists (a
    request is using it, or a probe is in flight) or a load of it is in
    flight. An evicted key therefore has no cached lookup verdict, and its
    next probe stats a missing file. If pinned keys leave too little room,
    the blocks that do not fit are not written and the job reports failure.
    Only files under this tier's own directory are ever deleted. Files another
    writer adds while the tier runs are counted once the tier sees them (a
    store finds them present, or a load reads them).
"""

import contextlib
import ctypes
import errno
import json
import mmap
import os
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs.io import probe_o_direct

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

NIXL_WRITE = "WRITE"
NIXL_READ = "READ"
NIXL_PROC = "PROC"
NIXL_DONE = "DONE"
NIXL_ERR = "ERR"

# Device ID of the DRAM descriptors: host memory is a single device.
_DRAM_DEV_ID = 0

SUPPORTED_BACKENDS = ("POSIX", "GDS_MT")

O_DIRECT = getattr(os, "O_DIRECT", 0)

# Suffix of in-progress store files. Never ends in ".bin", so neither lookups
# (exact final names) nor the startup scan mistake one for a block.
TMP_SUFFIX = ".nixltmp"
_BLOCK_SUFFIX = ".bin"
# Temp files older than this at startup belong to a writer that died.
_STALE_TMP_AGE_S = 600.0


class _NixlFileLookupManager(FsAsyncLookupManager):
    """File-existence lookups, plus whether a key has live lookup state."""

    def is_tracked(self, key: OffloadKey) -> bool:
        # A key has lookup state while a request references it or a probe of
        # it is in flight; such a key may hold (or be about to receive) a
        # cached verdict, so it must not be evicted.
        return key in self._lookup_state


@dataclass(slots=True)
class _Transfer:
    """One posted NIXL transfer and the per-job resources it holds."""

    job_id: JobId
    is_store: bool
    xfer_handle: Any
    file_prep: Any
    file_reg: Any
    fds: list[int]
    # Keys whose files this transfer reads or writes, in descriptor order.
    keys: list[OffloadKey]
    final_paths: list[str]
    # Store only: temp file per key, renamed to final_paths on success.
    tmp_paths: list[str] = field(default_factory=list)
    reserved_bytes: int = 0
    # Store only: keys already present (not rewritten) and keys refused for
    # capacity; they decide the job's verdict alongside the transfer's.
    present_keys: list[OffloadKey] = field(default_factory=list)
    num_refused: int = 0
    # True if transfer() already reported DONE when posted.
    done_at_post: bool = False


class NixlFileTierManager(SecondaryTierManager):
    """Secondary tier storing KV blocks as local files through NIXL.

    Config (`secondary_tiers` entry)::

        {"type": "nixl_file", "root_dir": "/mnt/nvme/kv", "max_bytes": N,
         "backend": "POSIX" | "GDS_MT", "io_threads": N}

    It also loads out of tree with
    `{"type": "NixlFileTierManager",
      "module_path": "vllm.v1.kv_offload.tiering.nixl_file.manager", ...}`.

    All methods run on the scheduler thread (under the tiering manager lock);
    the only other thread is the lookup manager's, which only stats files.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        max_bytes: int | None = None,
        backend: str = "POSIX",
        io_threads: int = 0,
        backend_params: dict[str, str] | None = None,
        use_o_direct: bool = True,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ):
        """Args:
        offloading_spec: Offloading configuration.
        primary_kv_view: Memoryview of the primary tier's CPU KV cache, one
            chunk per row.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files (shared naming with `fs`).
        max_bytes: Required. Cap on the bytes of this tier's block files.
        backend: NIXL storage backend, "POSIX" (default) or "GDS_MT".
        io_threads: GDS_MT worker threads (its `thread_count`); 0 keeps the
            backend default. POSIX has no thread setting: it queues I/O to
            the kernel (see its `kernel_queue_size` in `backend_params`).
        backend_params: Extra NIXL backend init parameters (strings).
        use_o_direct: Open block files with O_DIRECT when the filesystem
            and buffer alignment allow it.
        enable_kv_events: Emit stored/removed KV events for this tier's
            blocks. Effective only when KV cache events are enabled globally.
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read`, `write` or `readwrite` (default).

        """
        super().__init__(
            offloading_spec,
            primary_kv_view,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported NIXL backend {backend!r} for the '{tier_type}' "
                f"tier; supported: {SUPPORTED_BACKENDS}"
            )
        self.backend = backend
        if max_bytes is None:
            raise ValueError(
                f"max_bytes is required for the '{tier_type}' tier: it caps the "
                "bytes of block files the tier keeps on disk"
            )
        self.max_bytes = int(max_bytes)
        block_size = self._block_size_bytes
        if block_size <= 0:
            raise ValueError("primary tier block size must be positive")
        if self.max_bytes < block_size:
            raise ValueError(
                f"max_bytes={self.max_bytes} is smaller than one block "
                f"({block_size} bytes)"
            )

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )

        # Same naming (and run config) as the fs tier.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )
        # Directory holding this tier's block files (see get_file_name).
        self._block_dir = f"{self.file_mapper.base_path}_r{self.file_mapper.rank}"
        config_path = self.file_mapper.get_config_file_path()
        if self.access_mode.can_write:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            os.makedirs(self._block_dir, exist_ok=True)
            if not os.path.exists(config_path):
                with open(config_path, "w") as f:
                    json.dump(
                        self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                    )

        # Primary region: base address, chunk stride and chunk count.
        assert primary_kv_view.strides is not None
        self._num_chunks = len(primary_kv_view)
        self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(primary_kv_view))
        region_bytes = self._num_chunks * block_size
        if primary_kv_view.nbytes < region_bytes:
            raise ValueError(
                "primary_kv_view must be contiguous rows of block_size bytes"
            )

        # O_DIRECT needs page-aligned buffers and lengths, and a filesystem
        # that accepts it; otherwise use buffered I/O.
        self._use_o_direct = bool(use_o_direct and O_DIRECT)
        if self._use_o_direct and (
            self._base_addr % mmap.PAGESIZE or block_size % mmap.PAGESIZE
        ):
            logger.warning(
                "Primary tier buffer or block size is not page-aligned; the "
                "'%s' tier uses buffered I/O instead of O_DIRECT.",
                tier_type,
            )
            self._use_o_direct = False
        if (
            self._use_o_direct
            and self.access_mode.can_write
            and not probe_o_direct(self._block_dir)
        ):
            logger.warning(
                "O_DIRECT is not supported at '%s'; the '%s' tier falls back "
                "to buffered I/O.",
                root_dir,
                tier_type,
            )
            self._use_o_direct = False

        from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config

        if NixlWrapper is None or nixl_agent_config is None:
            raise ImportError(
                f"The '{tier_type}' tier needs the NIXL Python package (nixl)"
            )
        self._agent_name = f"vllm_{tier_type}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self._agent = NixlWrapper(
            self._agent_name,
            nixl_agent_config(backends=[], capture_telemetry=True),
        )
        params = {str(k): str(v) for k, v in (backend_params or {}).items()}
        if io_threads and backend == "GDS_MT":
            params.setdefault("thread_count", str(int(io_threads)))
        self._agent.create_backend(backend, params)

        self._dram_reg = None
        self._dram_prep = None
        self._dram_reg = self._agent.register_memory(
            [(self._base_addr, region_bytes, _DRAM_DEV_ID, "")], "DRAM"
        )
        chunk_descs = np.empty((self._num_chunks, 3), dtype=np.uint64)
        chunk_descs[:, 0] = self._base_addr + np.arange(
            self._num_chunks, dtype=np.uint64
        ) * np.uint64(block_size)
        chunk_descs[:, 1] = block_size
        chunk_descs[:, 2] = _DRAM_DEV_ID
        # Local side of every transfer; chunk c is descriptor c.
        self._dram_prep = self._agent.prep_xfer_dlist(
            "NIXL_INIT_AGENT", chunk_descs, "DRAM"
        )

        self._transfers: dict[JobId, _Transfer] = {}
        # Results awaiting the next get_finished_jobs() call.
        self._pending_results: list[JobResult] = []
        self._store_jobs: dict[JobId, TransferJob] = {}
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}

        # LRU index of this tier's block files: key -> bytes on disk.
        self._index: OrderedDict[OffloadKey, int] = OrderedDict()
        self.used_bytes = 0
        # Bytes of stores in flight, already counted against max_bytes.
        self._reserved_bytes = 0
        self._inflight_store_keys: set[OffloadKey] = set()
        self._inflight_load_keys: Counter[OffloadKey] = Counter()
        self.num_evicted = 0
        self.num_refused = 0

        self._lookup_manager = _NixlFileLookupManager(self.file_mapper, self.tier_type)

        self._scan_existing_files()
        if self.access_mode.can_write and self.used_bytes > self.max_bytes:
            self._make_room(0)
        logger.info(
            "NIXL file tier '%s' (%s, %s I/O) at %s: %d blocks, %.2f of %.2f GiB",
            tier_type,
            backend,
            "O_DIRECT" if self._use_o_direct else "buffered",
            self._block_dir,
            len(self._index),
            self.used_bytes / 2**30,
            self.max_bytes / 2**30,
        )

    # ------------------------------------------------------------------
    # Index and capacity
    # ------------------------------------------------------------------

    def _key_from_path(self, dirpath: str, name: str) -> OffloadKey | None:
        """Invert FileMapper.get_file_name, or None if `name` is not a block."""
        if not name.endswith(_BLOCK_SUFFIX):
            return None
        group_dir = os.path.basename(dirpath)
        _, sep, group = group_dir.partition("_g")
        if not sep:
            return None
        try:
            key = make_offload_key(
                bytes.fromhex(name[: -len(_BLOCK_SUFFIX)]), int(group)
            )
        except ValueError:
            return None
        if self.file_mapper.get_file_name(key) != os.path.join(dirpath, name):
            return None
        return key

    def _scan_existing_files(self) -> None:
        """Index block files already on disk, oldest first; drop stale temps."""
        if not os.path.isdir(self._block_dir):
            return
        now = time.time()
        found: list[tuple[float, OffloadKey, int]] = []
        for dirpath, _, names in os.walk(self._block_dir):
            for name in names:
                path = os.path.join(dirpath, name)
                if name.endswith(TMP_SUFFIX):
                    if self.access_mode.can_write:
                        with contextlib.suppress(OSError):
                            if now - os.stat(path).st_mtime > _STALE_TMP_AGE_S:
                                os.remove(path)
                    continue
                key = self._key_from_path(dirpath, name)
                if key is None:
                    continue
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                found.append((st.st_mtime, key, st.st_size))
        found.sort(key=lambda entry: entry[0])
        for _, key, size in found:
            self._index_add(key, size)

    def _index_add(self, key: OffloadKey, size: int) -> None:
        old = self._index.pop(key, None)
        if old is not None:
            self.used_bytes -= old
        self._index[key] = size
        self.used_bytes += size

    def _index_drop(self, key: OffloadKey) -> None:
        size = self._index.pop(key, None)
        if size is not None:
            self.used_bytes -= size

    def _is_pinned(self, key: OffloadKey) -> bool:
        return key in self._inflight_load_keys or self._lookup_manager.is_tracked(key)

    def _make_room(
        self, need: int, protect: Collection[OffloadKey] = ()
    ) -> bool:
        """Evict LRU unpinned blocks until `need` more bytes fit, never
        evicting a key in `protect`. Returns whether they fit.
        """
        limit = self.max_bytes - self._reserved_bytes - need
        excess = self.used_bytes - limit
        if excess <= 0:
            return True
        victims: list[OffloadKey] = []
        freed = 0
        for key, size in self._index.items():
            if freed >= excess:
                break
            if key in protect or self._is_pinned(key):
                continue
            victims.append(key)
            freed += size
        if victims:
            self._evict(victims)
        return self.used_bytes <= limit

    def _evict(self, keys: list[OffloadKey]) -> None:
        for key in keys:
            self._index_drop(key)
            try:
                os.remove(self.file_mapper.get_file_name(key))
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.warning(
                    "'%s' tier failed to evict %s: %s",
                    self.tier_type,
                    self.file_mapper.get_file_name(key),
                    exc,
                )
        self.num_evicted += len(keys)
        if self.events is not None and keys:
            self.events.append(
                OffloadingEvent(
                    keys=list(keys),
                    medium=self.medium,
                    removed=True,
                    locality=self.locality,
                )
            )

    # ------------------------------------------------------------------
    # File and NIXL helpers
    # ------------------------------------------------------------------

    def _open(self, path: str, flags: int) -> int:
        if self._use_o_direct:
            try:
                return os.open(path, flags | O_DIRECT, 0o644)
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                logger.warning(
                    "O_DIRECT open failed at %s; the '%s' tier falls back to "
                    "buffered I/O.",
                    path,
                    self.tier_type,
                )
                self._use_o_direct = False
        return os.open(path, flags, 0o644)

    def _post(
        self,
        op: str,
        chunk_ids: np.ndarray,
        fds: list[int],
    ) -> tuple[Any, Any, Any, bool]:
        """Register the files and post one transfer against the primary chunks.

        Returns (xfer_handle, file_prep, file_reg, done_at_post). Releases
        everything it created before raising.
        """
        block_size = self._block_size_bytes
        file_reg = file_prep = xfer = None
        try:
            # FILE descriptor in fd mode: (file offset, length, devId=fd,
            # metaInfo). NIXL >= 1.3 reads a "<flags>:<path>" metaInfo as a
            # path-mode spec and opens the file itself; leave it empty so the
            # fd (opened with our flags, O_DIRECT included) is what it uses.
            file_reg = self._agent.register_memory(
                [(0, block_size, fd, "") for fd in fds], "FILE"
            )
            # Loopback: the file side is prepped under this agent's own name.
            file_prep = self._agent.prep_xfer_dlist(
                self._agent_name, file_reg.trim(), "FILE"
            )
            xfer = self._agent.make_prepped_xfer(
                op,
                self._dram_prep,
                chunk_ids,
                file_prep,
                np.arange(len(fds), dtype=np.int32),
            )
            state = self._agent.transfer(xfer)
            if state == NIXL_ERR:
                raise RuntimeError(f"NIXL {op} transfer failed when posted")
            return xfer, file_prep, file_reg, state == NIXL_DONE
        except Exception:
            self._release_nixl(xfer, file_prep, file_reg)
            raise

    def _release_nixl(self, xfer: Any, file_prep: Any, file_reg: Any) -> bool:
        """Release per-job NIXL resources. False if the transfer handle could
        not be released (the transfer may still touch the buffers)."""
        if xfer is not None:
            try:
                self._agent.release_xfer_handle(xfer)
            except Exception as exc:
                logger.warning("release_xfer_handle failed: %s", exc)
                return False
        if file_prep is not None:
            try:
                self._agent.release_dlist_handle(file_prep)
            except Exception as exc:
                logger.warning("release_dlist_handle failed: %s", exc)
        if file_reg is not None:
            try:
                self._agent.deregister_memory(file_reg)
            except Exception as exc:
                logger.warning("deregister_memory (FILE) failed: %s", exc)
        return True

    @staticmethod
    def _close_fds(fds: list[int]) -> None:
        for fd in fds:
            with contextlib.suppress(OSError):
                os.close(fd)

    @staticmethod
    def _remove_files(paths: list[str]) -> None:
        for path in paths:
            with contextlib.suppress(OSError):
                os.remove(path)

    # ------------------------------------------------------------------
    # SecondaryTierManager API
    # ------------------------------------------------------------------

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        self._store_jobs[job_id] = job_metadata
        block_size = self._block_size_bytes

        # Already on disk: refreshed, reported present, never rewritten.
        present: list[OffloadKey] = []
        to_write: list[tuple[OffloadKey, int, str]] = []
        for key, chunk_id in zip(job_metadata.keys, job_metadata.chunk_ids):
            if key in self._index:
                self._index.move_to_end(key)
                present.append(key)
                continue
            if key in self._inflight_store_keys:
                # Another job is writing it and will mark it present.
                continue
            final = self.file_mapper.get_file_name(key)
            try:
                st = os.stat(final)
            except OSError:
                self._inflight_store_keys.add(key)
                to_write.append((key, int(chunk_id), final))
                continue
            # Written by another writer (e.g. the fs tier on the same root).
            self._index_add(key, st.st_size)
            present.append(key)
        # Claimed above so a key repeated in this job is written once.
        self._inflight_store_keys.difference_update(key for key, _, _ in to_write)

        num_refused = 0
        if not self._make_room(len(to_write) * block_size, protect=set(present)):
            room = self.max_bytes - self.used_bytes - self._reserved_bytes
            fit = max(0, room // block_size)
            num_refused = len(to_write) - fit
            to_write = to_write[:fit]
            self.num_refused += num_refused
            logger.debug(
                "'%s' tier is full of pinned blocks: not storing %d blocks",
                self.tier_type,
                num_refused,
            )

        if not to_write:
            self._finish_store(
                job_id,
                written=[],
                present=present,
                transfer_ok=True,
                num_refused=num_refused,
            )
            return

        keys = [key for key, _, _ in to_write]
        finals = [final for _, _, final in to_write]
        tmps: list[str] = []
        fds: list[int] = []
        try:
            for final in finals:
                os.makedirs(os.path.dirname(final), exist_ok=True)
                tmp = f"{final}.{uuid.uuid4().hex[:16]}{TMP_SUFFIX}"
                tmps.append(tmp)
                fds.append(self._open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            chunk_ids = np.array([cid for _, cid, _ in to_write], dtype=np.int32)
            xfer, file_prep, file_reg, done = self._post(NIXL_WRITE, chunk_ids, fds)
        except Exception as exc:
            logger.warning(
                "'%s' tier failed to submit store job %d: %s",
                self.tier_type,
                job_id,
                exc,
            )
            self._close_fds(fds)
            self._remove_files(tmps)
            self._finish_store(
                job_id,
                written=[],
                present=present,
                transfer_ok=False,
                num_refused=num_refused,
            )
            return

        reserved = len(keys) * block_size
        self._reserved_bytes += reserved
        self._inflight_store_keys.update(keys)
        self._transfers[job_id] = _Transfer(
            job_id=job_id,
            is_store=True,
            xfer_handle=xfer,
            file_prep=file_prep,
            file_reg=file_reg,
            fds=fds,
            keys=keys,
            final_paths=finals,
            tmp_paths=tmps,
            reserved_bytes=reserved,
            present_keys=present,
            num_refused=num_refused,
            done_at_post=done,
        )

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._load_job_keys[job_id] = keys
        finals = [self.file_mapper.get_file_name(key) for key in keys]
        fds: list[int] = []
        try:
            for final in finals:
                fds.append(self._open(final, os.O_RDONLY))
            chunk_ids = np.asarray(job_metadata.chunk_ids, dtype=np.int32)
            xfer, file_prep, file_reg, done = self._post(NIXL_READ, chunk_ids, fds)
        except Exception as exc:
            logger.debug(
                "'%s' tier failed to submit load job %d: %s",
                self.tier_type,
                job_id,
                exc,
            )
            self._close_fds(fds)
            self._finish_load(job_id, keys, success=False)
            return
        self._inflight_load_keys.update(keys)
        self._transfers[job_id] = _Transfer(
            job_id=job_id,
            is_store=False,
            xfer_handle=xfer,
            file_prep=file_prep,
            file_reg=file_reg,
            fds=fds,
            keys=keys,
            final_paths=finals,
            done_at_post=done,
        )

    def _finish_store(
        self,
        job_id: JobId,
        written: list[OffloadKey],
        present: list[OffloadKey],
        transfer_ok: bool,
        num_refused: int,
        transfer_time: float | None = None,
    ) -> None:
        job = self._store_jobs.pop(job_id, None)
        stored = written + present
        if stored:
            self._lookup_manager.mark_present(stored)
        if self.events is not None and written:
            self.events.append(
                OffloadingEvent(
                    keys=list(written),
                    medium=self.medium,
                    removed=False,
                    locality=self.locality,
                    req_context=job.req_context if job is not None else None,
                )
            )
        self._pending_results.append(
            JobResult(
                job_id=job_id,
                success=transfer_ok and num_refused == 0,
                transfer_time=transfer_time,
                transfer_bytes=len(written) * self._block_size_bytes,
            )
        )

    def _finish_load(
        self,
        job_id: JobId,
        keys: list[OffloadKey],
        success: bool,
        transfer_time: float | None = None,
    ) -> None:
        self._load_job_keys.pop(job_id, None)
        if success:
            for key in keys:
                if key in self._index:
                    self._index.move_to_end(key)
                else:
                    # Written by another writer; count it from now on.
                    self._index_add(key, self._block_size_bytes)
        else:
            # NIXL reports the job as a whole, so every key is a miss for the
            # requests that looked it up; they recompute.
            self._lookup_manager.mark_miss(keys)
            self._drop_bad_files(keys)
        self._pending_results.append(
            JobResult(
                job_id=job_id,
                success=success,
                transfer_time=transfer_time,
                transfer_bytes=(
                    len(keys) * self._block_size_bytes if success else None
                ),
            )
        )

    def _drop_bad_files(self, keys: list[OffloadKey]) -> None:
        """After a failed load, forget missing blocks and delete wrong-sized
        ones, so later requests do not keep hitting a block that cannot load."""
        for key in keys:
            path = self.file_mapper.get_file_name(key)
            try:
                size = os.stat(path).st_size
            except FileNotFoundError:
                self._index_drop(key)
                continue
            except OSError:
                continue
            if size != self._block_size_bytes and key not in self._inflight_load_keys:
                self._index_drop(key)
                if self.access_mode.can_write:
                    with contextlib.suppress(OSError):
                        os.remove(path)

    def _poll_active_transfers(self) -> None:
        """Finalize every transfer that is no longer in progress."""
        for job_id, tr in list(self._transfers.items()):
            success = True
            if not tr.done_at_post:
                try:
                    state = self._agent.check_xfer_state(tr.xfer_handle)
                except Exception as exc:
                    # NIXL 1.5 raises (e.g. nixlBackendError on a short read)
                    # instead of returning ERR.
                    logger.debug("transfer of job %d failed: %s", job_id, exc)
                    success = False
                else:
                    if state == NIXL_PROC:
                        continue
                    success = state == NIXL_DONE

            transfer_time = None
            if success:
                try:
                    telemetry = self._agent.get_xfer_telemetry(tr.xfer_handle)
                except Exception:
                    pass
                else:
                    transfer_time = telemetry.xferDuration / 1e6

            if not self._release_nixl(tr.xfer_handle, tr.file_prep, tr.file_reg):
                # The transfer may still touch the files and primary chunks;
                # keep it and retry.
                continue
            self._close_fds(tr.fds)
            del self._transfers[job_id]

            if tr.is_store:
                self._reserved_bytes -= tr.reserved_bytes
                self._inflight_store_keys.difference_update(tr.keys)
                written: list[OffloadKey] = []
                if success:
                    for key, tmp, final in zip(tr.keys, tr.tmp_paths, tr.final_paths):
                        try:
                            os.replace(tmp, final)
                        except OSError as exc:
                            logger.warning("failed to publish %s: %s", final, exc)
                            self._remove_files([tmp])
                            success = False
                            continue
                        self._index_add(key, self._block_size_bytes)
                        written.append(key)
                else:
                    self._remove_files(tr.tmp_paths)
                self._finish_store(
                    job_id,
                    written=written,
                    present=tr.present_keys,
                    transfer_ok=success,
                    num_refused=tr.num_refused,
                    transfer_time=transfer_time,
                )
            else:
                for key in tr.keys:
                    self._inflight_load_keys[key] -= 1
                    if self._inflight_load_keys[key] <= 0:
                        del self._inflight_load_keys[key]
                self._finish_load(job_id, tr.keys, success, transfer_time)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        self._poll_active_transfers()
        results = self._pending_results
        self._pending_results = []
        return results

    @override
    def has_pending_work(self) -> bool:
        # Keep the engine stepping so finished stores get published (renamed)
        # and their primary chunks released.
        return bool(self._transfers or self._pending_results)

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def drain_jobs(self) -> None:
        """Block until every submitted transfer has completed or failed."""
        start = time.monotonic()
        warned = False
        while self._transfers:
            self._poll_active_transfers()
            if not self._transfers:
                break
            if not warned and time.monotonic() - start > 5.0:
                logger.warning(
                    "NixlFileTierManager.drain_jobs: still draining after 5s "
                    "(%d transfers in flight).",
                    len(self._transfers),
                )
                warned = True
            time.sleep(0.001)

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        self._lookup_manager.shutdown()
        for tr in self._transfers.values():
            self._release_nixl(tr.xfer_handle, tr.file_prep, tr.file_reg)
            self._close_fds(tr.fds)
            if tr.is_store:
                self._remove_files(tr.tmp_paths)
        self._transfers.clear()
        if self._dram_prep is not None:
            try:
                self._agent.release_dlist_handle(self._dram_prep)
            except Exception as exc:
                logger.warning("failed to release DRAM prepped handle: %s", exc)
            self._dram_prep = None
        if self._dram_reg is not None:
            try:
                self._agent.deregister_memory(self._dram_reg)
            except Exception as exc:
                logger.warning("failed to deregister primary buffer: %s", exc)
            self._dram_reg = None
