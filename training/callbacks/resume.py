"""
resume.py — detect latest checkpoint and resolve the run directory.

For new runs: returns (0, None, None) — caller must build a descriptive run dir.
For resumed runs: reads ptr_{exp_name}.json from base_dir to find the original run dir,
then locates the latest complete checkpoint within it.

Pointer file format:
    { "run_dir": "/abs/path/to/open_lm_114M_dclm_pool_20260403_063201" }
"""
import json
import os
from pathlib import Path

from .checkpoint_cb import CheckpointManager


def resolve_run_dir(
    base_dir: str,
    exp_name: str,
) -> Path | None:
    """Return the run dir from the pointer file, or None if no pointer exists."""
    ptr_path = Path(base_dir) / f"ptr_{exp_name}.json"
    if not ptr_path.exists():
        return None
    data = json.loads(ptr_path.read_text())
    run_dir = Path(data["run_dir"])
    if not run_dir.exists():
        return None
    return run_dir


def write_run_pointer(base_dir: str, exp_name: str, run_dir: str) -> None:
    """Write (or overwrite) the pointer file linking exp_name → run_dir."""
    Path(base_dir).mkdir(parents=True, exist_ok=True)
    ptr_path = Path(base_dir) / f"ptr_{exp_name}.json"
    ptr_path.write_text(json.dumps({"run_dir": str(run_dir)}, indent=2))


def maybe_resume(
    config: dict,
    base_ckpt_dir: str,
) -> tuple[int, Path | None, Path | None]:
    """
    Check for an existing run pointer and latest complete checkpoint.

    Returns:
        (start_step, ckpt_path, run_dir)
        - start_step=0, ckpt_path=None, run_dir=None  → fresh run, caller builds run_dir
        - start_step>0, ckpt_path=Path(...), run_dir=Path(...)  → resume from checkpoint
    """
    exp_name = config.get("experiment", {}).get("name", "unknown")

    run_dir = resolve_run_dir(base_ckpt_dir, exp_name)
    if run_dir is None:
        print("[resume] No checkpoint found — starting from scratch.")
        return 0, None, None

    manager = CheckpointManager(
        checkpoint_dir=str(run_dir),
        save_every_steps=config.get("checkpointing", {}).get("save_every_steps", 1000),
        keep_last_n=config.get("checkpointing", {}).get("keep_last_n", 3),
    )
    step, ckpt_path = manager.latest_checkpoint()
    if ckpt_path:
        print(f"[resume] Found checkpoint at step {step}: {ckpt_path}")
        return step, ckpt_path, run_dir
    else:
        print("[resume] Pointer exists but no valid checkpoint — starting from scratch.")
        return 0, None, None
