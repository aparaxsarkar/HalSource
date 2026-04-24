"""
train.py — main training entry point.

Wraps open_lm training with:
- config-driven setup
- auto-resume from latest checkpoint
- SIGTERM-safe checkpointing (for SLURM preemption)
- RunMetadata injection into every log row
- DDP via torchrun (launch with: torchrun --nproc_per_node=N training/train.py --config ...)

Usage:
    torchrun --nproc_per_node=8 training/train.py \
        --config configs/training/train_default.yaml \
        --data-config configs/data/dclm_pool_10b.yaml \
        --scratch-root /scratch/as5760/noise-hallucination \
        --experiment-name pool_10b_s42 \
        --seed 42
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import platform
import signal
import sys
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoConfig, get_cosine_schedule_with_warmup

from training.callbacks.checkpoint_cb import CheckpointManager
from training.callbacks.logging_cb import JSONLLogger, RunMetadata
from training.callbacks.resume import maybe_resume, write_run_pointer
from training.data_loader.dclm_dataset import ShardedTokenDataset
from training.data_loader.collator import CausalLMCollator


# ── Signal handling for SLURM SIGTERM (preemption) ────────────────────────────
_SIGTERM_RECEIVED = False


def _handle_sigterm(signum, frame):
    global _SIGTERM_RECEIVED
    print("[SIGTERM] Preemption signal received — will checkpoint and exit cleanly.")
    _SIGTERM_RECEIVED = True


signal.signal(signal.SIGTERM, _handle_sigterm)


# ── Crash reporting ────────────────────────────────────────────────────────────

def write_crash_report(log_dir: str, exp_name: str, step: int, metrics: dict, exc: BaseException) -> None:
    """Write a structured JSON crash report to log_dir."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_path = Path(log_dir) / f"{exp_name}_crash_{ts}.json"
    gpu_mem = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpu_mem[f"gpu{i}"] = {
                "name": props.name,
                "total_mb": props.total_memory // (1024 * 1024),
                "allocated_mb": torch.cuda.memory_allocated(i) // (1024 * 1024),
                "reserved_mb": torch.cuda.memory_reserved(i) // (1024 * 1024),
            }
    report = {
        "experiment": exp_name,
        "step": step,
        "last_metrics": metrics,
        "exception_type": type(exc).__name__,
        "exception_message": str(exc),
        "traceback": traceback.format_exc(),
        "node": platform.node(),
        "local_rank": int(os.environ.get("LOCAL_RANK", 0)),
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "gpu_memory": gpu_mem,
        "utc_time": ts,
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[CRASH] Report written to {report_path}", flush=True)


def write_heartbeat(log_dir: str, exp_name: str, step: int, metrics: dict) -> None:
    """Overwrite a single heartbeat file so monitoring can detect hangs."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    hb_path = Path(log_dir) / f"{exp_name}_heartbeat.json"
    ts = datetime.datetime.utcnow().isoformat()
    with open(hb_path, "w") as f:
        json.dump({"step": step, "utc_time": ts, **metrics}, f)


# ── Config loading ─────────────────────────────────────────────────────────────

def load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_configs(base: dict, overrides: dict) -> dict:
    """Shallow merge: overrides take precedence over base."""
    merged = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = merge_configs(merged[k], v)
        else:
            merged[k] = v
    return merged


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train a causal LM on DCLM shards")
    parser.add_argument("--config", required=True, help="Training config YAML")
    parser.add_argument("--data-config", required=True, help="Data config YAML")
    parser.add_argument("--scratch-root", default=os.environ.get("SCRATCH", "/scratch/as5760/noise-hallucination"))
    parser.add_argument("--experiment-name", default=None, help="Override experiment name")
    parser.add_argument("--seed", type=int, default=None, help="Override seed")
    args = parser.parse_args()

    train_cfg = load_yaml(args.config)
    data_cfg = load_yaml(args.data_config)

    # Apply CLI overrides
    if args.experiment_name:
        train_cfg.setdefault("experiment", {})["name"] = args.experiment_name
    if args.seed is not None:
        train_cfg.setdefault("experiment", {})["seed"] = args.seed

    scratch = args.scratch_root
    exp_name = train_cfg["experiment"]["name"]
    seed = train_cfg["experiment"]["seed"]

    # ── Distributed setup ──────────────────────────────────────────────────────
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank == 0

    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # ── Reproducibility ────────────────────────────────────────────────────────
    torch.manual_seed(seed + local_rank)

    # ── Resume detection ───────────────────────────────────────────────────────
    ckpt_cfg = train_cfg["checkpointing"]
    base_ckpt_dir = ckpt_cfg["checkpoint_dir"].replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
    start_step, ckpt_path, run_dir = maybe_resume(train_cfg, base_ckpt_dir)

    # ── Warm-start: load model weights from a prior run, fresh optimizer/LR ───
    # Set training.warm_start_checkpoint in config (supports "best:<dir>" prefix).
    # Skips the same number of data tokens the prior run consumed, so the 5B run
    # trains on data the model hasn't seen. Optimizer and LR schedule restart fresh.
    _warm_ckpt: Path | None = None
    _warm_skip_step: int = 0
    if start_step == 0 and ckpt_path is None:
        warm_start = train_cfg.get("training", {}).get("warm_start_checkpoint", "")
        if warm_start:
            warm_start = warm_start.replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
            if warm_start.startswith("best:"):
                best_dir = Path(warm_start[5:])
                best_data = json.loads((best_dir / "best.json").read_text())
                warm_start = best_data["best_checkpoint"]
            _warm_ckpt = Path(warm_start)
            if (_warm_ckpt / "COMPLETE").exists():
                complete_text = (_warm_ckpt / "COMPLETE").read_text().strip()
                _warm_skip_step = int(complete_text.split("=")[1])
                print(f"[warm_start] Loading model weights from {_warm_ckpt} (prior step {_warm_skip_step})", flush=True)
            else:
                print(f"[WARN] warm_start_checkpoint {_warm_ckpt} missing COMPLETE — ignoring", flush=True)
                _warm_ckpt = None

    # ── Dataset ────────────────────────────────────────────────────────────────
    condition = data_cfg["data"]["condition"]
    tokenized_dir = data_cfg["data"]["tokenized_dir"].replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
    max_tokens = train_cfg["training"]["max_tokens"]
    seq_len = train_cfg["training"]["seq_len"]

    # Skip sequences already consumed — either from a normal resume or a warm-start.
    # Each optimizer step consumed: batch_size_per_gpu * grad_accum sequences per GPU.
    _skip_base = _warm_skip_step if _warm_ckpt else start_step
    skip_sequences = (
        _skip_base
        * train_cfg["training"]["batch_size_per_gpu"]
        * train_cfg["training"]["gradient_accumulation_steps"]
    )
    dataset = ShardedTokenDataset(
        tokenized_dir=tokenized_dir,
        seq_len=seq_len,
        max_tokens=max_tokens,
        skip_sequences=skip_sequences,
    )
    collator = CausalLMCollator(pad_token_id=1)
    dataloader = DataLoader(
        dataset,
        batch_size=train_cfg["training"]["batch_size_per_gpu"],
        collate_fn=collator,
        num_workers=4,
        pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg_path = train_cfg["model"]["config_path"]
    model_cfg = load_yaml(model_cfg_path)["model"]

    hf_config = AutoConfig.for_model(
        "llama",
        hidden_size=model_cfg["d_model"],
        num_hidden_layers=model_cfg["n_layers"],
        num_attention_heads=model_cfg["n_heads"],
        num_key_value_heads=model_cfg.get("n_kv_heads", model_cfg["n_heads"]),
        intermediate_size=model_cfg["ffn_hidden_dim"],
        max_position_embeddings=model_cfg["max_seq_len"],
        vocab_size=model_cfg["vocab_size"],
        rms_norm_eps=model_cfg.get("norm_eps", 1e-5),
    )
    model = AutoModelForCausalLM.from_config(hf_config)
    if train_cfg["training"].get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
    model = model.to(device=device, dtype=torch.bfloat16)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    # ── Optimizer ─────────────────────────────────────────────────────────────
    t_cfg = train_cfg["training"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["learning_rate"],
        betas=(t_cfg["beta1"], t_cfg["beta2"]),
        eps=t_cfg["eps"],
        weight_decay=t_cfg["weight_decay"],
    )

    # Compute steps from token budget
    global_batch_tokens = (
        t_cfg["batch_size_per_gpu"]
        * t_cfg["gradient_accumulation_steps"]
        * world_size
        * seq_len
    )
    n_optimizer_steps = math.ceil(max_tokens / global_batch_tokens)
    warmup_steps = math.ceil(t_cfg["warmup_tokens"] / global_batch_tokens)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=n_optimizer_steps,
    )

    # ── Checkpoint manager — descriptive run dir ───────────────────────────────
    if run_dir is None:
        # New run: build a descriptive directory name
        model_name = model_cfg.get("name", Path(model_cfg_path).stem.replace("model_", "open_lm_"))
        param_count_M = round(sum(p.numel() for p in model.parameters()) / 1_000_000)
        start_ts = datetime.datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        run_dir_name = f"{model_name}_{param_count_M}M_{condition}_{start_ts}"
        run_dir = Path(base_ckpt_dir) / run_dir_name
        if is_main:
            write_run_pointer(base_ckpt_dir, exp_name, str(run_dir))
            print(f"[checkpoint] New run dir: {run_dir}")
        # Broadcast run_dir path from rank 0 so all ranks agree
        if world_size > 1:
            run_dir_str = str(run_dir)
            obj_list = [run_dir_str]
            dist.broadcast_object_list(obj_list, src=0)
            run_dir = Path(obj_list[0])

    manager = CheckpointManager(
        checkpoint_dir=str(run_dir),
        save_every_steps=ckpt_cfg["save_every_steps"],
        keep_last_n=ckpt_cfg["keep_last_n"],
    )

    # Load from checkpoint if resuming, or load model weights only for warm-start
    if ckpt_path:
        raw_model = model.module if isinstance(model, DDP) else model
        start_step = manager.load(start_step, ckpt_path, raw_model, optimizer, scheduler)
    elif _warm_ckpt is not None:
        raw_model = model.module if isinstance(model, DDP) else model
        raw_model.load_state_dict(torch.load(_warm_ckpt / "model.pt", map_location="cpu"))
        print(f"[warm_start] Model weights loaded. Optimizer and LR schedule start fresh for {max_tokens:,} new tokens.", flush=True)

    # ── Logger (main process only) ─────────────────────────────────────────────
    logger = None
    if is_main:
        shard_manifest = data_cfg["data"].get("shard_manifest", "")
        metadata = RunMetadata.capture(train_cfg, manifest_path=shard_manifest)
        log_cfg = train_cfg["logging"]
        log_path = log_cfg["local_log_path"].replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
        log_path = log_path.replace("${experiment.name}", exp_name)
        logger = JSONLLogger(log_path=log_path, metadata=metadata, wandb_config=log_cfg)

    # ── Training loop ──────────────────────────────────────────────────────────
    # optimizer_step: counts optimizer updates (matches checkpoint step numbers)
    # micro_step:     counts micro-batches within current accumulation window
    log_cfg = train_cfg["logging"]
    grad_accum = t_cfg["gradient_accumulation_steps"]
    optimizer_step = start_step   # Bug fix: was `step = start_step` mixing units
    micro_step = 0
    accum_loss = 0.0
    last_metrics: dict = {}
    # Rolling window of recent step losses — averaged and passed to checkpoint manager
    # so the best checkpoint is selected by smoothed loss, not just recency.
    _recent_losses: list[float] = []
    log_dir = str(Path(
        log_cfg["local_log_path"]
        .replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
        .replace("${experiment.name}", exp_name)
    ).parent)
    optimizer.zero_grad()

    try:
        for batch in dataloader:
            if optimizer_step >= n_optimizer_steps:   # Bug fix: compare optimizer steps to optimizer steps
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)   # Bug fix: pass mask to model

            # Bug fix: skip NCCL all-reduce on non-final accumulation steps
            is_last_micro = (micro_step % grad_accum == grad_accum - 1)
            sync_ctx = contextlib.nullcontext() if (is_last_micro or not isinstance(model, DDP)) else model.no_sync()

            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    outputs = model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)
                    loss = outputs.loss / grad_accum
                loss.backward()

            accum_loss += loss.item()
            micro_step += 1

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                optimizer_step += 1

                # accum_loss = sum(outputs.loss_i / grad_accum) = mean over micro-batches
                step_loss = accum_loss   # already the mean; do NOT multiply by grad_accum
                last_metrics = {
                    "loss": step_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "tokens_seen": optimizer_step * global_batch_tokens,
                }
                accum_loss = 0.0
                _recent_losses.append(step_loss)
                if len(_recent_losses) > manager.save_every_steps:
                    _recent_losses.pop(0)

                # ── NaN/Inf loss guard ────────────────────────────────────────
                if not torch.isfinite(torch.tensor(step_loss)):
                    msg = f"[step {optimizer_step}] Non-finite loss={step_loss:.4f} — saving emergency checkpoint and aborting."
                    print(msg, flush=True)
                    if is_main:
                        raw_model = model.module if isinstance(model, DDP) else model
                        manager.save(optimizer_step, raw_model, optimizer, scheduler)
                        write_crash_report(log_dir, exp_name, optimizer_step, last_metrics,
                                           RuntimeError(msg))
                        if logger:
                            logger.close()
                    if world_size > 1:
                        dist.destroy_process_group()
                    sys.exit(1)

                if is_main and optimizer_step % log_cfg["log_every_steps"] == 0:
                    logger.log(optimizer_step, last_metrics)

                # ── Heartbeat (every log interval, main only) ─────────────────
                if is_main and optimizer_step % log_cfg["log_every_steps"] == 0:
                    write_heartbeat(log_dir, exp_name, optimizer_step, last_metrics)

                # ── Checkpoint (barrier before AND after — non-main ranks must
                #    not race ahead into the next NCCL all-reduce while rank 0
                #    is writing the checkpoint) ─────────────────────────────────
                if manager.should_save(optimizer_step):
                    if world_size > 1:
                        dist.barrier()   # all ranks arrive together
                    if is_main:
                        raw_model = model.module if isinstance(model, DDP) else model
                        smoothed = sum(_recent_losses) / len(_recent_losses) if _recent_losses else None
                        manager.save(optimizer_step, raw_model, optimizer, scheduler, val_loss=smoothed)
                        print(f"[step {optimizer_step}] Checkpoint saved.", flush=True)
                    if world_size > 1:
                        dist.barrier()   # non-main ranks wait for save to finish

                # ── SIGTERM handler ───────────────────────────────────────────
                if _SIGTERM_RECEIVED:
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        print("[SIGTERM] Saving emergency checkpoint and exiting.", flush=True)
                        raw_model = model.module if isinstance(model, DDP) else model
                        manager.save(optimizer_step, raw_model, optimizer, scheduler)
                        if logger:
                            logger.close()
                    if world_size > 1:
                        dist.destroy_process_group()
                    sys.exit(0)

    except Exception as exc:
        print(f"[ERROR] Training crashed at step {optimizer_step}: {exc}", flush=True)
        if is_main:
            try:
                raw_model = model.module if isinstance(model, DDP) else model
                manager.save(optimizer_step, raw_model, optimizer, scheduler)
                print(f"[ERROR] Emergency checkpoint saved at step {optimizer_step}.", flush=True)
            except Exception as ckpt_exc:
                print(f"[ERROR] Emergency checkpoint also failed: {ckpt_exc}", flush=True)
            write_crash_report(log_dir, exp_name, optimizer_step, last_metrics, exc)
            if logger:
                try:
                    logger.close()
                except Exception:
                    pass
        if world_size > 1:
            dist.destroy_process_group()
        raise

    # ── Final checkpoint ───────────────────────────────────────────────────────
    if world_size > 1:
        dist.barrier()
    if is_main:
        raw_model = model.module if isinstance(model, DDP) else model
        smoothed = sum(_recent_losses) / len(_recent_losses) if _recent_losses else None
        manager.save(optimizer_step, raw_model, optimizer, scheduler, val_loss=smoothed)
        logger.close()
        print(f"Training complete. Final step: {optimizer_step}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
