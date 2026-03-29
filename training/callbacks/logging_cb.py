"""
logging_cb.py — JSONL training logger with run metadata injection.

Every row written to the JSONL log contains the RunMetadata fields:
git_commit, config_hash, data_manifest_hash, seed, node, cuda_version, timestamp_utc.
"""
import hashlib
import json
import os
import platform
import socket
import subprocess
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


@dataclass
class RunMetadata:
    git_commit: str
    config_hash: str
    data_manifest_hash: str
    seed: int
    node: str
    cuda_version: str
    experiment_name: str

    @classmethod
    def capture(cls, config: dict, manifest_path: Optional[str] = None) -> "RunMetadata":
        return cls(
            git_commit=_git_commit(),
            config_hash=_dict_hash(config),
            data_manifest_hash=_file_hash(manifest_path) if manifest_path else "N/A",
            seed=config.get("experiment", {}).get("seed", -1),
            node=socket.gethostname(),
            cuda_version=_cuda_version(),
            experiment_name=config.get("experiment", {}).get("name", "unknown"),
        )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def _dict_hash(d: dict) -> str:
    serialized = json.dumps(d, sort_keys=True).encode()
    return hashlib.sha256(serialized).hexdigest()[:16]


def _file_hash(path: str) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except Exception:
        return "N/A"


def _cuda_version() -> str:
    try:
        import torch
        return torch.version.cuda or "unknown"
    except Exception:
        return "unknown"


class JSONLLogger:
    """Append-only JSONL logger that injects RunMetadata into every row."""

    def __init__(self, log_path: str, metadata: RunMetadata, wandb_config: dict | None = None):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta = asdict(metadata)
        self._file = open(self.log_path, "a", buffering=1)  # line-buffered

        # Optional WandB
        self._wandb = None
        if wandb_config and wandb_config.get("wandb_enabled", False):
            try:
                import wandb
                self._wandb = wandb.init(
                    project=wandb_config.get("wandb_project", "noise-hallucination"),
                    name=metadata.experiment_name,
                    config=wandb_config,
                    resume="allow",
                )
            except Exception as e:
                print(f"WandB init failed: {e} — continuing without WandB")

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        row = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "step": step,
            **self._meta,
            **metrics,
        }
        self._file.write(json.dumps(row) + "\n")
        if self._wandb:
            try:
                self._wandb.log(metrics, step=step)
            except Exception:
                pass

    def close(self) -> None:
        self._file.close()
        if self._wandb:
            try:
                self._wandb.finish()
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
