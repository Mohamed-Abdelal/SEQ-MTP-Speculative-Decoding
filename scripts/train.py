"""Unified CLI training entrypoint for Base NTP, Standard MTP, and Seq-MTP."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.wikitext103 import build_dataloaders
from src.models.base_ntp import BaseNTPModel
from src.models.improved_mtp import SeqMTPModel
from src.models.standard_mtp import StandardMTPModel
from src.training.trainer import Trainer
from src.utils.reproducibility import load_yaml, save_json, set_seed


def build_model_from_config(cfg: Dict[str, Any]):
    """Instantiate the configured model family cleanly."""
    model_cfg = cfg["model"]
    model_type = model_cfg["type"]
    pretrained_name = model_cfg["pretrained_name"]
    local_model_dir = model_cfg.get("local_model_dir")

    if model_type == "base_ntp":
        return BaseNTPModel(pretrained_name=pretrained_name, local_model_dir=local_model_dir)
    if model_type == "standard_mtp":
        return StandardMTPModel(
            pretrained_name=pretrained_name,
            num_heads=int(model_cfg.get("num_heads", 4)),
            loss_weights=model_cfg.get("loss_weights", [1.0, 0.5, 0.25, 0.125]),
            normalize_weights=bool(model_cfg.get("normalize_weights", True)),
            checkpoint_head_loss=bool(model_cfg.get("checkpoint_head_loss", True)),
            local_model_dir=local_model_dir,
        )
    if model_type in ("seq_mtp", "improved_mtp"):
        return SeqMTPModel(
            pretrained_name=pretrained_name,
            num_heads=int(model_cfg.get("num_heads", 4)),
            loss_weights=model_cfg.get("loss_weights", [1.0, 0.5, 0.25, 0.125]),
            normalize_weights=bool(model_cfg.get("normalize_weights", True)),
            checkpoint_head_loss=bool(model_cfg.get("checkpoint_head_loss", True)),
            mode=str(model_cfg.get("mode", "full")),
            local_model_dir=local_model_dir,
        )
    raise ValueError(f"Unknown model type: {model_type!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a causal LM under locked experimental controls.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed override.")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional max_steps override.")
    parser.add_argument("--eval_every", type=int, default=None, help="Optional eval_every_steps override.")
    parser.add_argument("--log_every", type=int, default=None, help="Optional log_every_steps override.")
    parser.add_argument("--backbone_lr", type=float, default=None, help="Optional backbone_lr override.")
    parser.add_argument("--output_dir", type=str, default=None, help="Optional output_dir override.")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Optional checkpoint_dir override.")
    parser.add_argument("--no_save", action="store_true", help="Disable checkpoint saving (useful for smoke tests).")
    parser.add_argument("--eval_max_batches", type=int, default=None, help="Cap eval batches (smoke tests only).")
    parser.add_argument("--summary_copy", type=str, default=None, help="Optional extra path to copy metrics.json.")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    if args.max_steps is not None:
        cfg["training"]["max_steps"] = args.max_steps
    if args.eval_every is not None:
        cfg["training"]["eval_every_steps"] = args.eval_every
    if args.log_every is not None:
        cfg["training"]["log_every_steps"] = args.log_every
    if args.backbone_lr is not None:
        cfg["training"]["backbone_lr"] = args.backbone_lr
    if args.output_dir is not None:
        cfg["experiment"]["output_dir"] = args.output_dir
    if args.checkpoint_dir is not None:
        cfg["experiment"]["checkpoint_dir"] = args.checkpoint_dir
    if args.no_save:
        cfg["training"]["save_checkpoints"] = False
    if args.eval_max_batches is not None:
        cfg["training"]["eval_max_batches"] = args.eval_max_batches

    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)

    train_loader, val_loader, test_loader, manifest = build_dataloaders(cfg, seed=seed)
    model = build_model_from_config(cfg)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        data_manifest=manifest,
    )
    summary = trainer.train()

    if args.summary_copy:
        save_json(summary, args.summary_copy)


if __name__ == "__main__":
    main()
