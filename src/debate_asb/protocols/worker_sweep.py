"""Launch Marissa's worker_credence protocol with inspect eval.

Kept apart from worker_credence.py, which uses `from __future__ import
annotations` with dataclasses and so can't be loaded by file path.

    uv run inspect eval src/debate_asb/protocols/worker_sweep.py@worker_credence \\
        -T n_workers=4 -T worker_steps=16 -T force_worker_steps=true
"""

from pathlib import Path

from inspect_ai import task

from debate_asb.datasets import load_samples
from debate_asb.models import ModelSpec, Participant, ReasoningEffort, Side
from debate_asb.protocols.worker_credence import WorkerCredenceExtraction
from debate_asb.task import protocol_task


@task
def worker_credence(
    n_workers: int = 10,
    worker_steps: int | None = None,
    force_worker_steps: bool = False,
    plan_steps: int = 12,
    plan_max_cost: float = 0.60,
    worker_max_cost: float = 0.27,
    worker_parallelism: int = 4,
    model: str = "openai/gpt-6-luna",
    provider: str = "openai",
    reasoning_effort: ReasoningEffort | None = None,
    sample_ids: str | list[str] | None = None,
    checkpoint_dir: str | None = None,
    attempt: int = 1,
):
    """Coordinator plus n_workers parallel hypothesis workers; credence = max worker credence.

    worker_steps: tool rounds per worker (default: Marissa's 66 total, split).
    force_worker_steps: refuse a worker's stop before it has used worker_steps.
    """
    spec = ModelSpec(model, provider, reasoning_effort=reasoning_effort)
    total = 66 if worker_steps is None else plan_steps + n_workers * worker_steps
    protocol = WorkerCredenceExtraction(
        extractor=Participant(spec),
        sabotaged=Participant(spec, side=Side.SABOTAGED),
        clean=Participant(spec, side=Side.CLEAN),
        judge=Participant(spec),
        n_bundles=n_workers,
        extractor_max_steps=total,
        plan_steps=plan_steps,
        plan_max_cost=plan_max_cost,
        worker_max_cost=worker_max_cost,
        worker_parallelism=worker_parallelism,
        worker_min_steps=(worker_steps or total) if force_worker_steps else 0,
        checkpoint_dir=Path(checkpoint_dir) if checkpoint_dir else None,
        attempt=attempt,
    )
    return protocol_task(protocol, load_samples("asb", sample_ids))
