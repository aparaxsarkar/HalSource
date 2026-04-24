"""
checkpoint_cb.py — checkpoint manager with atomic writes, resume pointer,
and best-checkpoint tracking.

Saves every save_every_steps steps, keeps last keep_last_n checkpoints.
Additionally, always preserves the checkpoint with the lowest smoothed training
loss seen so far — even if it would otherwise be pruned by keep_last_n.

Writes a COMPLETE sentinel file after each save so partial writes are detectable.
Writes resume.json (latest checkpoint) and best.json (best-loss checkpoint).
"""
import copy
import json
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

        # Populate _saved from existing complete checkpoints so pruning works on resume
        self._saved: list[Path] = sorted(
            p for p in self.checkpoint_dir.glob("step_*")
            if p.is_dir() and (p / "COMPLETE").exists()
        )

        # Load best-checkpoint state from previous run if it exists
        self._best_step: int | None = None
        self._best_loss: float = float("inf")
        best_json = self.checkpoint_dir / "best.json"
        if best_json.exists():
            try:
                with open(best_json) as f:
                    d = json.load(f)
                best_path = Path(d["best_checkpoint"])
                if best_path.exists() and (best_path / "COMPLETE").exists():
                    self._best_step = d["best_step"]
                    self._best_loss = d["best_loss"]
            except Exception:
                pass  # corrupt best.json — start fresh

    def should_save(self, step: int) -> bool:
        return step > 0 and step % self.save_every_steps == 0

    def save(
        self,
        step: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        extra: dict | None = None,
        val_loss: float | None = None,
    ) -> Path:
        final_path = self.checkpoint_dir / f"step_{step:08d}"
        tmp_path = self.checkpoint_dir / f"step_{step:08d}.tmp"

        # Write to a temporary directory first (atomic write pattern)
        if tmp_path.exists():
            shutil.rmtree(tmp_path)
        tmp_path.mkdir(parents=True)

        torch.save(model.state_dict(), tmp_path / "model.pt")

        # Deep-copy before CPU-offloading so we never mutate the live optimizer state.
        # (state_dict() returns references to actual tensors, not copies.)
        opt_state = copy.deepcopy(optimizer.state_dict())
        for group_state in opt_state.get("state", {}).values():
            for k, v in group_state.items():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    group_state[k] = v.cpu()

        torch.save(
            {
                "optimizer": opt_state,
                "scheduler": scheduler.state_dict() if scheduler else None,
                "step": step,
                **(extra or {}),
            },
            tmp_path / "optimizer.pt",
        )

        # Write COMPLETE sentinel — only present if all files written successfully
        (tmp_path / "COMPLETE").write_text(f"step={step}\n")

        # Atomically rename tmp → final
        if final_path.exists():
            shutil.rmtree(final_path)
        tmp_path.rename(final_path)

        # Update resume pointer only after rename succeeds
        self._write_resume_pointer(step, final_path)

        # Update best-checkpoint tracking
        if val_loss is not None and val_loss < self._best_loss:
            self._best_loss = val_loss
            self._best_step = step
            self._write_best_pointer(step, final_path, val_loss)
            print(f"[checkpoint] New best at step {step}: loss={val_loss:.4f}", flush=True)

        self._saved.append(final_path)
        self._prune_old_checkpoints()

        return final_path

    def _write_resume_pointer(self, step: int, ckpt_path: Path) -> None:
        pointer = {"latest_step": step, "latest_checkpoint": str(ckpt_path)}
        tmp = self.checkpoint_dir / "resume.json.tmp"
        with open(tmp, "w") as f:
            json.dump(pointer, f, indent=2)
        tmp.rename(self.checkpoint_dir / "resume.json")

    def _write_best_pointer(self, step: int, ckpt_path: Path, loss: float) -> None:
        pointer = {"best_step": step, "best_checkpoint": str(ckpt_path), "best_loss": loss}
        tmp = self.checkpoint_dir / "best.json.tmp"
        with open(tmp, "w") as f:
            json.dump(pointer, f, indent=2)
        tmp.rename(self.checkpoint_dir / "best.json")

    def _prune_old_checkpoints(self) -> None:
        best_path = (
            self.checkpoint_dir / f"step_{self._best_step:08d}"
            if self._best_step is not None else None
        )
        while len(self._saved) > self.keep_last_n:
            old = self._saved.pop(0)
            # Never delete the best checkpoint even if it falls outside keep_last_n
            if old == best_path:
                continue
            if old.exists():
                shutil.rmtree(old)

    def latest_checkpoint(self) -> tuple[int, Path | None]:
        """Returns (step, path) of the latest complete checkpoint."""
        pointer_path = self.checkpoint_dir / "resume.json"
        if not pointer_path.exists():
            return 0, None
        with open(pointer_path) as f:
            pointer = json.load(f)
        ckpt_path = Path(pointer["latest_checkpoint"])
        if not ckpt_path.exists() or not (ckpt_path / "COMPLETE").exists():
            return 0, None
        return pointer["latest_step"], ckpt_path

    def best_checkpoint(self) -> tuple[int, Path | None]:
        """Returns (step, path) of the best-loss complete checkpoint."""
        best_json = self.checkpoint_dir / "best.json"
        if not best_json.exists():
            return 0, None
        with open(best_json) as f:
            d = json.load(f)
        ckpt_path = Path(d["best_checkpoint"])
        if not ckpt_path.exists() or not (ckpt_path / "COMPLETE").exists():
            return 0, None
        return d["best_step"], ckpt_path

    def load(
        self,
        step: int,
        ckpt_path: Path,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
    ) -> int:
        """Load checkpoint and return the resumed step number."""
        if not (ckpt_path / "COMPLETE").exists():
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is missing COMPLETE sentinel — "
                "it may be corrupt. Delete it and rerun to resume from an earlier checkpoint."
            )
        model.load_state_dict(torch.load(ckpt_path / "model.pt", map_location="cpu"))
        opt_state = torch.load(ckpt_path / "optimizer.pt", map_location="cpu")
        optimizer.load_state_dict(opt_state["optimizer"])
        if scheduler and opt_state.get("scheduler"):
            scheduler.load_state_dict(opt_state["scheduler"])
        return opt_state["step"]
