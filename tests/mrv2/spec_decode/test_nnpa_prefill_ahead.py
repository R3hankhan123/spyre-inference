# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The NNPA draft reads prompt chunks while Spyre runs the target, without a model load."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from spyre_inference.v1.worker.spyre import model_runner
from spyre_inference.v1.worker.spyre import nnpa_draft_speculator as nds


def _batch(lens: list[int], prefilling: list[bool], drafts: list[int] | None) -> InputBatch:
    """Request i's rows hold ids 100 * i + position; each request starts at position 10."""
    num_reqs, num_tokens = len(lens), sum(lens)
    batch = InputBatch.make_dummy(
        num_reqs, num_tokens, InputBuffers(num_reqs, num_tokens, torch.device("cpu"))
    )
    qsl = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    positions = torch.cat([torch.arange(10, 10 + n) for n in lens])
    batch.num_scheduled_tokens = np.array(lens, dtype=np.int32)
    batch.query_start_loc_np = qsl
    batch.query_start_loc = torch.from_numpy(qsl)
    batch.positions = positions
    batch.input_ids = torch.cat(
        [torch.arange(100 * i + 10, 100 * i + 10 + n) for i, n in enumerate(lens)]
    ).int()
    batch.seq_lens = torch.tensor([10 + n for n in lens], dtype=torch.int32)
    batch.is_prefilling_np = np.array(prefilling)
    batch.num_draft_tokens_per_req = None if drafts is None else np.array(drafts, dtype=np.int32)
    return batch


@pytest.fixture
def spec(monkeypatch):
    """A speculator whose draft forward and upstream propose only record their rows."""
    spec: Any = object.__new__(nds.SpyreNnpaDraftSpeculator)
    spec._ahead = None
    spec._draft_threads = torch.get_num_threads()
    spec.input_buffers = InputBuffers(4, 64, torch.device("cpu"))
    spec.expanded_slot_mappings = torch.zeros(1, 64, dtype=torch.int32)
    spec.draft_tokens = torch.zeros(4, 3, dtype=torch.int64)
    spec.kv_cache_config = None
    spec.block_tables = SimpleNamespace(
        compute_slot_mappings=lambda idx, qsl, pos, n, out: out[:, :n]
    )
    spec.forwards, spec.metadata, spec.proposed = [], [], []
    spec.tp_rank = 0
    monkeypatch.setattr(spec, "_tp", lambda: (None, spec.tp_rank, 1, 0))
    monkeypatch.setattr(spec, "_build_attn_metadata", lambda **kw: spec.metadata.append(kw))
    monkeypatch.setattr(
        spec, "_run_model", lambda ids, pos, *a: spec.forwards.append((ids.tolist(), pos.tolist()))
    )
    monkeypatch.setattr(nds, "build_slot_mappings_by_layer", lambda *a: {})
    monkeypatch.setattr(nds.envs, "SPYRE_DRAFT_PREFILL_AHEAD", True, raising=False)
    monkeypatch.setattr(
        nds._HostDraft, "_draft", lambda self, batch, *a, **kw: self.proposed.append(batch)
    )
    return spec


def test_only_prompt_chunks_run_ahead_and_propose_gets_the_rest(spec) -> None:
    # A decode verifying two drafts, a prompt chunk, and a one-token prompt tail.
    batch = _batch([3, 5, 1], [False, True, True], [2, 0, 0])

    spec.prefill_ahead(batch)

    assert spec.forwards == [([110, 111, 112, 113, 114], [10, 11, 12, 13, 14])]
    # Every request keeps its batch index, so the block tables still line up.
    assert spec.metadata[0]["query_start_loc_np"].tolist() == [0, 0, 5, 5]
    assert spec.input_buffers.query_start_loc[:4].tolist() == [0, 0, 5, 5]
    assert spec.input_buffers.seq_lens[:3].tolist() == [13, 15, 11]

    spec._draft(batch, num_speculative_tokens=3)

    rest = spec.proposed[0]
    assert rest.input_ids.tolist() == [10, 11, 12, 114, 210]
    assert rest.positions.tolist() == [10, 11, 12, 14, 10]
    assert rest.query_start_loc.tolist() == [0, 3, 4, 5]
    assert rest.num_scheduled_tokens.tolist() == [3, 1, 1]
    assert rest.num_tokens == rest.num_tokens_after_padding == 5
    assert rest.seq_lens.tolist() == batch.seq_lens.tolist()
    # The runner keeps using the full batch.
    assert batch.num_tokens == 9 and batch.query_start_loc_np.tolist() == [0, 3, 8, 9]


def test_a_chunk_that_wants_no_drafts_skips_propose(spec) -> None:
    batch = _batch([6], [True], None)
    spec.prefill_ahead(batch)
    out = spec._draft(batch, num_speculative_tokens=0)
    assert out.tolist() == [[-1, -1, -1]] and not spec.proposed


def test_no_drafts_wanted_still_runs_a_request_that_did_not_go_ahead(spec) -> None:
    batch = _batch([6, 1], [True, True], None)
    spec.prefill_ahead(batch)
    spec._draft(batch, num_speculative_tokens=0)
    assert spec.proposed[0].input_ids.tolist() == [15, 110]


@pytest.mark.parametrize("why", ["decode", "off", "other_rank"])
def test_nothing_runs_ahead(spec, monkeypatch, why: str) -> None:
    batch = _batch([4], [why != "decode"], [3] if why == "decode" else None)
    if why == "off":
        monkeypatch.setattr(nds.envs, "SPYRE_DRAFT_PREFILL_AHEAD", False, raising=False)
    spec.tp_rank = 1 if why == "other_rank" else 0
    spec.prefill_ahead(batch)
    spec._draft(batch, num_speculative_tokens=3)
    assert not spec.forwards
    assert spec.proposed == [batch]


def test_another_batch_does_not_inherit_the_rows_that_ran_ahead(spec) -> None:
    spec.prefill_ahead(_batch([4], [True], None))
    other = _batch([4], [True], None)
    spec._draft(other, num_speculative_tokens=3)
    assert spec.proposed[0] is other and spec._ahead is None


def test_the_runner_prefills_ahead_before_it_samples(monkeypatch) -> None:
    calls = []
    runner: Any = object.__new__(model_runner.SpyreModelRunnerV2)
    runner.speculator = SimpleNamespace(prefill_ahead=lambda batch: calls.append(batch))
    runner.execute_model_state = SimpleNamespace(input_batch="batch")
    monkeypatch.setattr(
        GPUModelRunner, "sample_tokens", lambda self, grammar: calls.append("sample")
    )
    runner.sample_tokens(None)
    assert calls == ["batch", "sample"]

    # A failed forward leaves no state, and other speculators have no hook.
    calls.clear()
    runner.execute_model_state = None
    runner.sample_tokens(None)
    runner.speculator = None
    runner.sample_tokens(None)
    assert calls == ["sample", "sample"]
