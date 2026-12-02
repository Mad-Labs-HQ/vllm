# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for NixlFileTierManager.

These run the real NIXL POSIX backend against files under tmp_path, with a
page-aligned CPU tensor standing in for the primary tier. No GPU is used.
"""

import mmap
import os
import time
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("nixl")

from vllm.v1.kv_offload.base import (  # noqa: E402
    LookupResult,
    Medium,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory  # noqa: E402
from vllm.v1.kv_offload.tiering.fs.io import probe_o_direct  # noqa: E402
from vllm.v1.kv_offload.tiering.fs.manager import FileSystemTierManager  # noqa: E402
from vllm.v1.kv_offload.tiering.manager import (  # noqa: E402
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.nixl_file.manager import (  # noqa: E402
    TMP_SUFFIX,
    NixlFileTierManager,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource  # noqa: E402

from .test_fs_tier import (  # noqa: E402
    _CTX,
    _MOCK_OFFLOADING_SPEC,
    _make_offloading_spec,
    _page_aligned_zero_tensor,
    drain,
    key,
    lookup_and_wait,
    make_job,
)

# float32 elements per block: 4 pages (16 KiB with 4 KiB pages), O_DIRECT-safe.
_BLOCK_ELEMENTS = mmap.PAGESIZE
_BLOCK_BYTES = _BLOCK_ELEMENTS * 4
_NUM_BLOCKS = 8

HIT = LookupResult.HIT
MISS = LookupResult.MISS


def _tensor() -> torch.Tensor:
    return _page_aligned_zero_tensor(_NUM_BLOCKS, _BLOCK_ELEMENTS)


def _make_tier(root, tensor, max_bytes=64 * _BLOCK_BYTES, **kwargs):
    return NixlFileTierManager(
        offloading_spec=kwargs.pop("offloading_spec", _MOCK_OFFLOADING_SPEC),
        primary_kv_view=memoryview(tensor.numpy()),
        tier_type="nixl_file",
        root_dir=str(root),
        max_bytes=max_bytes,
        **kwargs,
    )


def _files(root, suffix: str) -> list[str]:
    return sorted(
        os.path.join(dirpath, name)
        for dirpath, _, names in os.walk(root)
        for name in names
        if name.endswith(suffix)
    )


def _path(tier: NixlFileTierManager, n: int) -> str:
    return tier.file_mapper.get_file_name(key(n))


def _store(tier, job_id: int, keys: list[int], chunks: list[int]) -> bool:
    tier.submit_store(make_job(job_id, [key(n) for n in keys], chunks))
    results = drain(tier)
    assert [r.job_id for r in results] == [job_id]
    return results[0].success


def _load(tier, job_id: int, keys: list[int], chunks: list[int]) -> bool:
    tier.submit_load(
        make_job(job_id, [key(n) for n in keys], chunks, is_promotion=True)
    )
    results = drain(tier)
    assert [r.job_id for r in results] == [job_id]
    return results[0].success


@pytest.fixture
def nixl_tier(tmp_path):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor)
    yield tier, tensor
    tier.shutdown()


# ---------------------------------------------------------------------------
# Round trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_store_load_roundtrip_bytes(tmp_path, use_o_direct):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor, use_o_direct=use_o_direct)
    try:
        # O_DIRECT is used exactly when asked for and the filesystem takes it.
        assert tier._use_o_direct == (use_o_direct and probe_o_direct(str(tmp_path)))
        tensor[:4] = torch.rand(4, _BLOCK_ELEMENTS)
        expected = tensor[:4].clone()

        tier.submit_store(make_job(1, [key(n) for n in range(1, 5)], [0, 1, 2, 3]))
        results = drain(tier)
        assert len(results) == 1 and results[0].success
        assert results[0].transfer_bytes == 4 * _BLOCK_BYTES

        # Each file holds exactly its chunk's bytes.
        for i in range(4):
            with open(_path(tier, i + 1), "rb") as f:
                assert f.read() == expected[i].numpy().tobytes()
        assert lookup_and_wait(tier, [key(n) for n in range(1, 5)]) == [HIT] * 4

        assert _load(tier, 2, [1, 2, 3, 4], [4, 5, 6, 7])
        assert torch.equal(tensor[4:8], expected)
        assert tier.used_bytes == 4 * _BLOCK_BYTES
        assert _files(tmp_path, TMP_SUFFIX) == []
    finally:
        tier.shutdown()


def test_lookup_empty_tier(nixl_tier):
    tier, _ = nixl_tier
    assert lookup_and_wait(tier, [key(1), key(2)]) == [MISS, MISS]


def test_key_repeated_in_one_job_is_written_once(nixl_tier):
    tier, tensor = nixl_tier
    tensor[0] = 1.0
    tensor[1] = 2.0
    tier.submit_store(make_job(1, [key(1), key(1)], [0, 1]))
    results = drain(tier)
    assert results[0].success
    assert results[0].transfer_bytes == _BLOCK_BYTES
    with open(_path(tier, 1), "rb") as f:
        assert f.read() == tensor[0].numpy().tobytes()
    assert tier.used_bytes == _BLOCK_BYTES


# ---------------------------------------------------------------------------
# fs tier interop
# ---------------------------------------------------------------------------


def test_fs_tier_and_nixl_file_tier_read_each_others_files(tmp_path):
    fs_tensor = _tensor()
    nixl_tensor = _tensor()
    fs = FileSystemTierManager(
        offloading_spec=_MOCK_OFFLOADING_SPEC,
        primary_kv_view=memoryview(fs_tensor.numpy()),
        tier_type="fs",
        root_dir=str(tmp_path),
        n_read_threads=1,
        n_write_threads=1,
    )
    nixl = _make_tier(tmp_path, nixl_tensor)
    try:
        for n in (1, 2, 3):
            assert _path(nixl, n) == fs.file_mapper.get_file_name(key(n))

        # fs writes, nixl_file reads.
        fs_tensor[0] = torch.rand(_BLOCK_ELEMENTS)
        fs.submit_store(make_job(1, [key(1)], [0]))
        assert all(r.success for r in drain(fs))
        assert lookup_and_wait(nixl, [key(1)]) == [HIT]
        assert _load(nixl, 2, [1], [3])
        assert torch.equal(nixl_tensor[3], fs_tensor[0])
        # The block it loaded now counts against its cap.
        assert nixl.used_bytes == _BLOCK_BYTES

        # nixl_file writes, fs reads.
        nixl_tensor[1] = torch.rand(_BLOCK_ELEMENTS)
        assert _store(nixl, 3, [2], [1])
        assert lookup_and_wait(fs, [key(2)]) == [HIT]
        fs.submit_load(make_job(4, [key(2)], [5], is_promotion=True))
        assert all(r.success for r in drain(fs))
        assert torch.equal(fs_tensor[5], nixl_tensor[1])

        # A block the fs tier already wrote is adopted, not rewritten.
        fs_tensor[2] = torch.rand(_BLOCK_ELEMENTS)
        fs.submit_store(make_job(5, [key(3)], [2]))
        assert all(r.success for r in drain(fs))
        mtime = os.stat(_path(nixl, 3)).st_mtime_ns
        nixl.submit_store(make_job(6, [key(3)], [6]))
        results = drain(nixl)
        assert results[0].success and results[0].transfer_bytes == 0
        assert os.stat(_path(nixl, 3)).st_mtime_ns == mtime
        assert nixl.used_bytes == 3 * _BLOCK_BYTES
    finally:
        fs.shutdown()
        nixl.shutdown()


# ---------------------------------------------------------------------------
# Capacity
# ---------------------------------------------------------------------------


def test_cap_evicts_least_recently_used(tmp_path):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor, max_bytes=3 * _BLOCK_BYTES)
    try:
        for n in (1, 2, 3):
            assert _store(tier, n, [n], [n - 1])
        assert tier.used_bytes == 3 * _BLOCK_BYTES

        # A load refreshes key 1, so key 2 is now the least recently used.
        assert _load(tier, 10, [1], [7])
        assert _store(tier, 4, [4], [3])

        assert not os.path.exists(_path(tier, 2))
        for n in (1, 3, 4):
            assert os.path.exists(_path(tier, n))
        assert tier.used_bytes == 3 * _BLOCK_BYTES
        assert tier.num_evicted == 1
        # An evicted block never reports present.
        assert lookup_and_wait(tier, [key(2), key(1)]) == [MISS, HIT]
    finally:
        tier.shutdown()


def test_cap_never_evicts_looked_up_keys_and_refuses_when_full(tmp_path):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor, max_bytes=2 * _BLOCK_BYTES)
    try:
        assert _store(tier, 1, [1], [0])
        assert _store(tier, 2, [2], [1])
        # A live request holds lookup state for both keys: both are pinned.
        assert lookup_and_wait(tier, [key(1), key(2)]) == [HIT, HIT]

        assert not _store(tier, 3, [3], [2])
        assert tier.num_refused == 1
        assert not os.path.exists(_path(tier, 3))
        assert os.path.exists(_path(tier, 1)) and os.path.exists(_path(tier, 2))
        assert _files(tmp_path, TMP_SUFFIX) == []
        # The request's cached verdicts still hold.
        assert tier.lookup(key(1), _CTX) == HIT

        # Once the request finishes, the oldest key can go.
        tier.on_request_finished(_CTX)
        assert _store(tier, 4, [3], [2])
        assert not os.path.exists(_path(tier, 1))
        assert lookup_and_wait(tier, [key(1), key(3)]) == [MISS, HIT]
        assert tier.used_bytes == 2 * _BLOCK_BYTES
    finally:
        tier.shutdown()


def test_cap_never_evicts_a_key_being_loaded(tmp_path):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor, max_bytes=2 * _BLOCK_BYTES)
    try:
        tensor[0] = torch.rand(_BLOCK_ELEMENTS)
        assert _store(tier, 1, [1], [0])
        assert _store(tier, 2, [2], [1])
        # Load of key 1 in flight (not yet polled), so key 1 is pinned.
        tier.submit_load(make_job(3, [key(1)], [5], is_promotion=True))
        tier.submit_store(make_job(4, [key(3)], [2]))
        results = {r.job_id: r.success for r in drain(tier)}
        assert results == {3: True, 4: True}
        assert os.path.exists(_path(tier, 1))
        assert not os.path.exists(_path(tier, 2))
        assert torch.equal(tensor[5], tensor[0])
    finally:
        tier.shutdown()


def test_startup_scan_counts_existing_files_and_enforces_cap(tmp_path):
    tensor = _tensor()
    tier = _make_tier(tmp_path, tensor, max_bytes=8 * _BLOCK_BYTES)
    for n in (1, 2, 3, 4):
        assert _store(tier, n, [n], [n - 1])
    paths = [_path(tier, n) for n in (1, 2, 3, 4)]
    tier.shutdown()
    # Make the on-disk age order explicit: key 1 oldest.
    for i, path in enumerate(paths):
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    # A crashed writer's leftover temp file is cleaned up at startup.
    stale_tmp = paths[0] + f".deadbeef{TMP_SUFFIX}"
    with open(stale_tmp, "wb") as f:
        f.write(b"\0" * _BLOCK_BYTES)
    os.utime(stale_tmp, (1_000_000, 1_000_000))

    tier = _make_tier(tmp_path, tensor, max_bytes=2 * _BLOCK_BYTES)
    try:
        assert tier.used_bytes == 2 * _BLOCK_BYTES
        assert [os.path.exists(p) for p in paths] == [False, False, True, True]
        assert _files(tmp_path, TMP_SUFFIX) == []
        assert lookup_and_wait(tier, [key(n) for n in (1, 2, 3, 4)]) == [
            MISS,
            MISS,
            HIT,
            HIT,
        ]
    finally:
        tier.shutdown()


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


def test_failed_load_of_short_file_marks_miss_and_drops_block(nixl_tier):
    tier, _ = nixl_tier
    assert _store(tier, 1, [1], [0])
    assert lookup_and_wait(tier, [key(1)]) == [HIT]
    with open(_path(tier, 1), "r+b") as f:
        f.truncate(_BLOCK_BYTES // 2)

    assert not _load(tier, 2, [1], [4])
    # The requesting lookup now sees a miss, and the bad block is gone.
    assert tier.lookup(key(1), _CTX) == MISS
    assert not os.path.exists(_path(tier, 1))
    assert tier.used_bytes == 0


def test_failed_load_of_missing_file_marks_miss(nixl_tier):
    tier, _ = nixl_tier
    assert _store(tier, 1, [1], [0])
    assert _store(tier, 2, [2], [1])
    assert lookup_and_wait(tier, [key(1), key(2)]) == [HIT, HIT]
    os.remove(_path(tier, 2))

    assert not _load(tier, 3, [1, 2], [4, 5])
    # NIXL reports the job as a whole: both keys are misses for this request.
    assert tier.lookup(key(1), _CTX) == MISS
    assert tier.lookup(key(2), _CTX) == MISS
    # Key 1's file is intact and stays; key 2 is forgotten.
    assert os.path.exists(_path(tier, 1))
    assert tier.used_bytes == _BLOCK_BYTES


# ---------------------------------------------------------------------------
# Temp files
# ---------------------------------------------------------------------------


def test_tmp_file_never_visible_to_lookup(nixl_tier, tmp_path):
    tier, tensor = nixl_tier
    tensor[0] = torch.rand(_BLOCK_ELEMENTS)
    tier.submit_store(make_job(1, [key(1)], [0]))
    # Posted but not yet polled: the bytes are in the temp file only.
    assert len(_files(tmp_path, TMP_SUFFIX)) == 1
    assert not os.path.exists(_path(tier, 1))
    assert lookup_and_wait(tier, [key(1)]) == [MISS]

    results = drain(tier)
    assert results[0].success
    assert _files(tmp_path, TMP_SUFFIX) == []
    # Publishing flips the request's cached miss.
    assert tier.lookup(key(1), _CTX) == HIT


def test_failed_store_leaves_no_tmp_or_block(nixl_tier, tmp_path, monkeypatch):
    tier, _ = nixl_tier
    monkeypatch.setattr(tier._agent, "transfer", lambda handle, notif_msg=b"": "ERR")
    assert not _store(tier, 1, [1], [0])
    assert _files(tmp_path, TMP_SUFFIX) == []
    assert not os.path.exists(_path(tier, 1))
    assert lookup_and_wait(tier, [key(1)]) == [MISS]
    assert tier.used_bytes == 0


# ---------------------------------------------------------------------------
# Through the TieringOffloadingManager
# ---------------------------------------------------------------------------


def _primary(num_chunks: int) -> tuple[torch.Tensor, CPUPrimaryTierOffloadingManager]:
    rows = _page_aligned_zero_tensor(num_chunks, _BLOCK_ELEMENTS).view(torch.uint8)
    region = MagicMock()
    region.create_kv_memoryview.return_value = memoryview(rows.numpy())
    return rows, CPUPrimaryTierOffloadingManager(
        num_chunks=num_chunks, mmap_region=region
    )


def test_cascade_then_promotion_through_tiering_manager(tmp_path):
    """Blocks cascaded by one engine are promoted by a fresh one (a restart)."""
    keys = [key(n) for n in (1, 2, 3)]
    step_end = ScheduleEndContext(new_req_ids=[], preempted_req_ids=())

    rows, primary = _primary(4)
    tier = _make_tier(tmp_path, rows.view(torch.float32))
    manager = TieringOffloadingManager(primary_tier=primary, secondary_tiers=[tier])
    writer = ReqContext(req_id="writer")
    expected: dict = {}
    try:
        manager.on_new_request(writer)
        out = manager.prepare_store(keys, writer, trigger=StoreTrigger.ON_COMPUTE)
        assert out is not None and list(out.keys_to_store) == keys
        for k, chunk in zip(out.keys_to_store, out.store_spec.chunk_ids):
            rows[chunk] = torch.randint(0, 256, (_BLOCK_BYTES,), dtype=torch.uint8)
            expected[k] = rows[chunk].clone()
        manager.complete_store(keys, writer, trigger=StoreTrigger.ON_COMPUTE)
        tier.drain_jobs()
        manager._process_finished_jobs()
        assert all(os.path.exists(tier.file_mapper.get_file_name(k)) for k in keys)
    finally:
        tier.shutdown()

    rows, primary = _primary(4)
    tier = _make_tier(tmp_path, rows.view(torch.float32))
    manager = TieringOffloadingManager(primary_tier=primary, secondary_tiers=[tier])
    reader = ReqContext(req_id="reader")
    try:
        manager.on_new_request(reader)
        deadline = time.monotonic() + 10.0
        while True:
            results = [manager.lookup(k, reader) for k in keys]
            if results == [HIT] * 3:
                break
            assert time.monotonic() < deadline, results
            manager.on_schedule_end(step_end)
            time.sleep(0.005)
        spec = manager.prepare_load(keys, reader)
        for k, chunk in zip(keys, spec.chunk_ids):
            assert torch.equal(rows[chunk], expected[k])
        manager.complete_load(keys, reader)
    finally:
        tier.shutdown()


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def test_events_report_stores_and_evictions(tmp_path):
    tensor = _tensor()
    tier = _make_tier(
        tmp_path,
        tensor,
        max_bytes=_BLOCK_BYTES,
        offloading_spec=_make_offloading_spec(enable_kv_cache_events=True),
        enable_kv_events=True,
    )
    try:
        assert _store(tier, 1, [1], [0])
        assert _store(tier, 2, [2], [1])
        events = list(tier.take_events())
        assert [(e.keys, e.removed) for e in events] == [
            ([key(1)], False),
            ([key(1)], True),
            ([key(2)], False),
        ]
        assert all(e.medium is Medium.STORAGE for e in events)
    finally:
        tier.shutdown()


# ---------------------------------------------------------------------------
# Construction and factory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tier_config",
    [
        {"type": "nixl_file"},
        {
            "type": "NixlFileTierManager",
            "module_path": "vllm.v1.kv_offload.tiering.nixl_file.manager",
        },
    ],
)
def test_factory_creates_tier(tmp_path, tier_config):
    tensor = _tensor()
    tier = SecondaryTierFactory.create_secondary_tier(
        {
            **tier_config,
            "root_dir": str(tmp_path),
            "max_bytes": 4 * _BLOCK_BYTES,
            "backend": "POSIX",
            "io_threads": 2,
            "locality": "LOCAL",
        },
        memoryview(tensor.numpy()),
        _MOCK_OFFLOADING_SPEC,
    )
    try:
        assert isinstance(tier, NixlFileTierManager)
        assert tier.tier_type == tier_config["type"]
        assert tier.medium is Medium.STORAGE
        assert tier.cache_hit_source is CacheHitSource.DISK
        assert tier.block_size_bytes == _BLOCK_BYTES
        tensor[0] = torch.rand(_BLOCK_ELEMENTS)
        assert _store(tier, 1, [1], [0])
        assert _load(tier, 2, [1], [1])
        assert torch.equal(tensor[1], tensor[0])
    finally:
        tier.shutdown()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"max_bytes": None}, "max_bytes is required"),
        ({"max_bytes": _BLOCK_BYTES - 1}, "smaller than one block"),
        ({"backend": "UCX"}, "Unsupported NIXL backend"),
    ],
)
def test_invalid_config_raises(tmp_path, kwargs, match):
    tensor = _tensor()
    with pytest.raises(ValueError, match=match):
        _make_tier(tmp_path, tensor, **kwargs)
