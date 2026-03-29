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
import math
import os
import signal
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoConfig, get_cosine_schedule_with_warmup

from training.callbacks.checkpoint_cb import CheckpointManager
from training.callbacks.logging_cb import JSONLLogger, RunMetadata
from training.callbacks.resume import maybe_resume
from training.data_loader.dclm_dataset import ShardedTokenDataset
from training.data_loader.collator import CausalLMCollator


# ── Signal handling for SLURM SIGTERM (preemption) ────────────────────────────
_SIGTERM_RECEIVED = False


def _handle_sigterm(signum, frame):
    global _SIGTERM_RECEIVED
    print("[SIGTERM] Preemption signal received — will checkpoint and exit cleanly.")
    _SIGTERM_RECEIVED = True


signal.signal(signal.SIGTERM, _handle_sigterm)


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
    start_step, ckpt_path = maybe_resume(train_cfg)

    # ── Dataset ────────────────────────────────────────────────────────────────
    condition = data_cfg["data"]["condition"]
    tokenized_dir = data_cfg["data"]["tokenized_dir"].replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
    max_tokens = train_cfg["training"]["max_tokens"]
    seq_len = train_cfg["training"]["seq_len"]

    dataset = ShardedTokenDataset(
        tokenized_dir=tokenized_dir,
        seq_len=seq_len,
        max_tokens=max_tokens,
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
    total_steps = math.ceil(max_tokens / global_batch_tokens)
    warmup_steps = math.ceil(t_cfg["warmup_tokens"] / global_batch_tokens)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Checkpoint manager ─────────────────────────────────────────────────────
    ckpt_cfg = train_cfg["checkpointing"]
    ckpt_dir = ckpt_cfg["checkpoint_dir"].replace("${SCRATCH}", scratch).replace("$SCRATCH", scratch)
    ckpt_dir = ckpt_dir.replace("${experiment.name}", exp_name)
    manager = CheckpointManager(
        checkpoint_dir=ckpt_dir,
        save_every_steps=ckpt_cfg["save_every_steps"],
        keep_last_n=ckpt_cfg["keep_last_n"],
    )

    # Load from checkpoint if resuming
    if ckpt_path:
        raw_model = model.module if isinstance(model, DDP) else model
        start_step = manager.load(start_step, ckpt_path, raw_model, optimizer, scheduler)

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
    log_cfg = train_cfg["logging"]
    grad_accum = t_cfg["gradient_accumulation_steps"]
    step = start_step
    accum_loss = 0.0
    optimizer.zero_grad()

    for batch in dataloader:
        if step >= total_steps:
            break

        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss / grad_accum

        loss.backward()
        accum_loss += loss.item()

        if (step + 1) % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg["grad_clip"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            actual_step = (step + 1) // grad_accum

            if is_main and actual_step % log_cfg["log_every_steps"] == 0:
                logger.log(actual_step, {
                    "loss": accum_loss * grad_accum,
                    "lr": scheduler.get_last_lr()[0],
                    "tokens_seen": actual_step * global_batch_tokens,
                })
            accum_loss = 0.0

            # ── Checkpoint ────────────────────────────────────────────────────
            if is_main and manager.should_save(actual_step):
                raw_model = model.module if isinstance(model, DDP) else model
                manager.save(actual_step, raw_model, optimizer, scheduler)
                if is_main:
                    print(f"[step {actual_step}] Checkpoint saved.")

            # ── SIGTERM handler ───────────────────────────────────────────────
            if _SIGTERM_RECEIVED:
                if is_main:
                    print("[SIGTERM] Saving emergency checkpoint and exiting.")
                    raw_model = model.module if isinstance(model, DDP) else model
                    manager.save(actual_step, raw_model, optimizer, scheduler)
                    if logger:
                        logger.close()
                if world_size > 1:
                    dist.destroy_process_group()
                sys.exit(0)

        step += 1

    # ── Final checkpoint ───────────────────────────────────────────────────────
    if is_main:
        final_step = step // grad_accum
        raw_model = model.module if isinstance(model, DDP) else model
        manager.save(final_step, raw_model, optimizer, scheduler)
        logger.close()
        print(f"Training complete. Final step: {final_step}")

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
