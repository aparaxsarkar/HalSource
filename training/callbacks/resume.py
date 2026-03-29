"""
resume.py — detect latest checkpoint and patch training config for auto-resume.

Called at the top of train.py before any training begins.
If a checkpoint exists, training resumes from that step without re-processing
already-consumed tokens.
"""
import os
from pathlib import Path

from .checkpoint_cb import CheckpointManager


def maybe_resume(config: dict) -> tuple[int, Path | None]:
    """
    Check if a checkpoint exists for this experiment.

    Returns:
        (start_step, checkpoint_path) — start_step=0 and checkpoint_path=None if starting fresh
    """
    scratch = os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination")
    exp_name = config.get("experiment", {}).get("name", "unknown")
    checkpoint_dir = config.get("checkpointing", {}).get(
        "checkpoint_dir",
        os.path.join(scratch, "checkpoints", exp_name),
    )
    # Expand $SCRATCH in checkpoint_dir
    checkpoint_dir = checkpoint_dir.replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)

    manager = CheckpointManager(
        checkpoint_dir=checkpoint_dir,
        save_every_steps=config.get("checkpointing", {}).get("save_every_steps", 1000),
        keep_last_n=config.get("checkpointing", {}).get("keep_last_n", 3),
    )

    step, ckpt_path = manager.latest_checkpoint()
    if ckpt_path:
        print(f"[resume] Found checkpoint at step {step}: {ckpt_path}")
    else:
        print("[resume] No checkpoint found — starting from scratch.")

    return step, ckpt_path
