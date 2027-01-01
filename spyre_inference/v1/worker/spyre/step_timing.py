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

"""Where a decode step's time goes, phase by phase (``SPYRE_STEP_TIMING``).

Wraps the runner's own methods after warmup, so a run without the switch has no timing
code on its path. Waits for the card before sampling, which sampling does anyway.
"""

import time
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2

logger = init_logger(__name__)

# In step order. Together they cover the whole step, so they add up to the time between
# two steps' outputs.
PHASES = (
    "engine",  # scheduler, detokenizer, server: between the runner's two calls
    "launch",  # execute_model: inputs, and enqueueing the target's forward
    "target",  # what is left of the target's forward after that
    "logits",  # lm_head, and the copy of its logits to the host
    "sample",  # accepting the drafts and sampling on the host
    "update",  # request state, between sampling and the draft
    "draft_read",  # the draft's first forward, over the tokens it has not read
    "draft_decode",  # its other forwards, one token each
    "finish",  # handing the drafts over
)


class StepTiming:
    """Averages of the last ``every`` decode steps. Steps with a prompt are dropped."""

    def __init__(self, every: int) -> None:
        self._every = every
        self._last = time.perf_counter()
        self._step: dict[str, float] = defaultdict(float)
        self._tokens = 0
        self._reset()

    def _reset(self) -> None:
        self._total: dict[str, float] = defaultdict(float)
        self._steps = self._requests = self._generated = 0

    def mark(self, phase: str) -> None:
        """Charge the time since the previous mark to ``phase``."""
        now = time.perf_counter()
        self._step[phase] += now - self._last
        self._last = now

    def sampled(self, num_sampled: torch.Tensor) -> None:
        self._tokens = int(num_sampled.sum())

    def end_step(self, decode_requests: int) -> str | None:
        """Close the step; ``decode_requests`` is 0 to drop it. The report, when due."""
        step, self._step = self._step, defaultdict(float)
        if decode_requests == 0:
            return None
        for phase, seconds in step.items():
            self._total[phase] += seconds
        self._steps += 1
        self._requests += decode_requests
        self._generated += self._tokens
        if self._steps < self._every:
            return None
        report = self._report()
        self._reset()
        return report

    def _report(self) -> str:
        per_step = {phase: self._total[phase] * 1000 / self._steps for phase in PHASES}
        total = sum(per_step.values())
        parts = " ".join(f"{phase}={ms:.2f}" for phase, ms in per_step.items())
        return (
            f"Decode step timing over {self._steps} steps, ms per step: total={total:.2f} {parts} "
            f"| {self._generated / self._requests:.2f} tokens and "
            f"{total * self._requests / self._generated:.2f} ms per token, per request; "
            f"{self._requests / self._steps:.2f} requests per step"
        )


def install(runner: "SpyreModelRunnerV2", every: int) -> StepTiming:
    """Time ``runner``'s decode steps and log a report every ``every`` of them."""
    timing = StepTiming(every)
    target: Any = runner

    def wrap(owner: Any, name: str, before: str | None, after: str) -> None:
        inner = getattr(owner, name)

        def timed(*args: Any, **kwargs: Any) -> Any:
            if before is not None:
                timing.mark(before)
            out = inner(*args, **kwargs)
            timing.mark(after)
            return out

        setattr(owner, name, timed)

    wrap(target, "execute_model", "engine", "launch")
    wrap(target.model_state, "compute_sample_logits", None, "logits")
    if target.speculator is not None:
        # Upstream's propose runs _prefill once, then the one-token forwards.
        wrap(target.speculator, "propose", "update", "draft_decode")
        if hasattr(target.speculator, "_prefill"):
            wrap(target.speculator, "_prefill", None, "draft_read")

    sample = target.sample

    def timed_sample(*args: Any, **kwargs: Any) -> Any:
        torch.spyre.synchronize()
        timing.mark("target")
        out = sample(*args, **kwargs)
        timing.sampled(out[1])
        timing.mark("sample")
        return out

    target.sample = timed_sample
    sample_tokens = target.sample_tokens

    def timed_sample_tokens(*args: Any, **kwargs: Any) -> Any:
        # Upstream clears the state while it samples.
        state = target.execute_model_state
        batch = state.input_batch if state is not None else None
        out = sample_tokens(*args, **kwargs)
        timing.mark("finish")
        report = timing.end_step(0 if batch is None or batch.has_prefill else batch.num_reqs)
        if report is not None:
            logger.info("%s", report)
        return out

    target.sample_tokens = timed_sample_tokens
    return timing
