"""
checkpoint_cb.py — checkpoint manager with resume pointer.

Saves every save_every_steps steps, keeps last keep_last_n checkpoints.
Writes a resume.json pointer so training can auto-resume after preemption.
"""
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch


class CheckpointManager:
    def __init__(
        self,
        checkpoint_dir: str,
        save_every_steps: int = 1000,
        keep_last_n: int = 3,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_every_steps = save_every_steps
        self.keep_last_n = keep_last_n
        self._saved: list[Path] = []

    def should_save(self, step: int) -> bool:
        return step > 0 and step % self.save_every_steps == 0

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        extra: dict | None = None,
    ) -> Path:
        ckpt_path = self.checkpoint_dir / f"step_{step:08d}"
        ckpt_path.mkdir(exist_ok=True)

        # Model state
        torch.save(model.state_dict(), ckpt_path / "model.pt")
        # Optimizer + scheduler
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "step": step,
                **(extra or {}),
            },
            ckpt_path / "optimizer.pt",
        )

        # Write resume pointer
        self._write_resume_pointer(step, ckpt_path)

        self._saved.append(ckpt_path)
        self._prune_old_checkpoints()

        return ckpt_path

    def _write_resume_pointer(self, step: int, ckpt_path: Path) -> None:
        pointer = {
            "latest_step": step,
            "latest_checkpoint": str(ckpt_path),
        }
        with open(self.checkpoint_dir / "resume.json", "w") as f:
            json.dump(pointer, f, indent=2)

    def _prune_old_checkpoints(self) -> None:
        while len(self._saved) > self.keep_last_n:
            old = self._saved.pop(0)
            if old.exists():
                shutil.rmtree(old)

    def latest_checkpoint(self) -> tuple[int, Path | None]:
        """Returns (step, checkpoint_path) of the latest saved checkpoint, or (0, None)."""
        pointer_path = self.checkpoint_dir / "resume.json"
        if not pointer_path.exists():
            return 0, None
        with open(pointer_path) as f:
            pointer = json.load(f)
        ckpt_path = Path(pointer["latest_checkpoint"])
        if not ckpt_path.exists():
            return 0, None
        return pointer["latest_step"], ckpt_path

    def load(
        self,
        step: int,
        ckpt_path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
    ) -> int:
        """Load checkpoint and return the resumed step number."""
        model.load_state_dict(torch.load(ckpt_path / "model.pt", map_location="cpu"))
        opt_state = torch.load(ckpt_path / "optimizer.pt", map_location="cpu")
        optimizer.load_state_dict(opt_state["optimizer"])
        if scheduler and opt_state.get("scheduler"):
            scheduler.load_state_dict(opt_state["scheduler"])
        return opt_state["step"]
