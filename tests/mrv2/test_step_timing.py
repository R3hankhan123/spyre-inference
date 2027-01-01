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

"""The per-phase decode step timing, on a fake runner and clock."""

from types import SimpleNamespace
from typing import Any

import torch

from spyre_inference.v1.worker.spyre import step_timing


class _Runner:
    """Each call advances the clock by its own number of milliseconds."""

    def __init__(self, clock) -> None:
        self.clock = clock
        self.model_state = SimpleNamespace(compute_sample_logits=lambda h: clock.advance(4))
        self.speculator: Any = _Speculator(clock)
        self.execute_model_state: Any = None
        self.has_prefill = False

    def execute_model(self) -> None:
        self.clock.advance(2)
        self.execute_model_state = SimpleNamespace(
            input_batch=SimpleNamespace(has_prefill=self.has_prefill, num_reqs=2)
        )

    def sample(self):
        self.model_state.compute_sample_logits(None)
        self.clock.advance(5)
        return None, torch.tensor([3, 1]), None

    def sample_tokens(self, grammar_output):
        self.execute_model_state = None
        self.sample()
        self.clock.advance(6)
        self.speculator.propose()
        self.clock.advance(9)
        return "output"


class _Speculator:
    def __init__(self, clock) -> None:
        self.clock = clock

    def propose(self) -> None:
        self._prefill()
        self.clock.advance(8)

    def _prefill(self) -> None:
        self.clock.advance(7)


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, ms: float) -> None:
        self.now += ms / 1000


def test_each_phase_gets_its_own_time_and_prompt_steps_are_dropped(monkeypatch) -> None:
    clock, reports = _Clock(), []
    monkeypatch.setattr(step_timing, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(
        torch, "spyre", SimpleNamespace(synchronize=lambda: clock.advance(3)), raising=False
    )
    monkeypatch.setattr(step_timing.logger, "info", lambda fmt, *args: reports.append(fmt % args))
    runner: Any = _Runner(clock)
    step_timing.install(runner, every=2)

    for has_prefill in (False, True, False):
        runner.has_prefill = has_prefill
        clock.advance(100 if has_prefill else 1)
        runner.execute_model()
        assert runner.sample_tokens(None) == "output"

    assert len(reports) == 1
    assert (
        "over 2 steps, ms per step: total=45.00 engine=1.00 launch=2.00 target=3.00 logits=4.00 "
        "sample=5.00 update=6.00 draft_read=7.00 draft_decode=8.00 finish=9.00" in reports[0]
    )
    # Two requests made four tokens a step between them.
    assert "2.00 tokens and 22.50 ms per token, per request; 2.00 requests per step" in reports[0]
