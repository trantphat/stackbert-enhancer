#!/usr/bin/env python3
"""Train identifier and classifier models."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, Subset, random_split

from stackbert_enhancer.config import load_config
from stackbert_enhancer.data.tokenization import get_tokenizer, load_tokenized_dataset
from stackbert_enhancer.evaluation.metrics import compute_binary_metrics
from stackbert_enhancer.evaluation.provenance import (
    build_manifest,
    git_commit,
    lock_sha256,
    write_manifest,
)
from stackbert_enhancer.training import (
    build_dataloaders,
    cleanup_distributed,
    evaluate,
    gather_tensor,
    initialize_distributed,
    rank_zero_print,
    set_seed,
    train_one_epoch,
    wrap_distributed,
)
from stackbert_enhancer.training.checkpoints import (
    load_kmer_checkpoint,
    pooling_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _validate_config(parser: argparse.ArgumentParser, config: dict) -> None:
    """Validate TOML values against the parser's choices and types."""
    actions = {action.dest: action for action in parser._actions}
    for key, value in config.items():
        action = actions[key]
        if action.choices is not None and value not in action.choices:
            parser.error(
                f"config key {key!r}: invalid value {value!r}, "
                f"expected one of {sorted(action.choices)}"
            )
        if action.type is int:
            if isinstance(value, bool) or not isinstance(value, int):
                parser.error(
                    f"config key {key!r}: expected int, got {type(value).__name__}"
                )
        elif action.type is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                parser.error(
                    f"config key {key!r}: expected float, got {type(value).__name__}"
                )
        elif action.type is str and not isinstance(value, str):
            parser.error(
                f"config key {key!r}: expected str, got {type(value).__name__}"
            )
        elif (
            action.type is None
            and action.choices is None
            and action.nargs == 0
            and not isinstance(value, bool)
        ):
            parser.error(
                f"config key {key!r}: expected bool, got {type(value).__name__}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", choices=["identifier", "classifier"], default=None)
    parser.add_argument("--kmer", type=int, choices=[3, 4, 5, 6], default=None)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument(
        "--model-revision",
        type=str,
        default=None,
        help="Optional Hugging Face revision for a model ID.",
    )
    parser.add_argument("--train-data", type=str, default=None)
    parser.add_argument("--validation-data", type=str, default=None)
    parser.add_argument("--test-data", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--l2-lambda", type=float, default=0.0)
    parser.add_argument("--l2-mode", choices=["squared", "norm"], default="norm")
    parser.add_argument("--scheduler-gamma", type=float, default=0.98)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--validation-seed", type=int, default=42)
    parser.add_argument(
        "--full-train",
        action=argparse.BooleanOptionalAction,
        help="Train on the full training file without a validation split.",
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=1,
        help="Micro-batches accumulated per optimizer step.",
    )
    parser.add_argument(
        "--save-train-predictions",
        action="store_true",
        help="Also write train_probabilities.npz for stacking or audits.",
    )
    parser.add_argument(
        "--save-validation-predictions",
        action="store_true",
        help=(
            "Also write validation_probabilities.npz from the saved best "
            "checkpoint. Required for out-of-fold stacking."
        ),
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--pooling",
        choices=["mean", "cnn", "attention"],
        default="mean",
        help="Classifier pooling over DNA tokens.",
    )
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--limit-batches", type=int, default=0)
    parser.add_argument("--no-save", action="store_true")
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        config = load_config(preliminary.config)
        known = {action.dest for action in parser._actions}
        unknown = sorted(set(config) - known)
        if unknown:
            parser.error(f"unknown config keys: {unknown}")
        _validate_config(parser, config)
        parser.set_defaults(**config)
    args = parser.parse_args()
    if args.task is None or args.kmer is None:
        parser.error("--task and --kmer are required unless supplied by --config")
    if args.limit_batches < 0:
        parser.error("--limit-batches must be non-negative")
    return args


def resolve_paths(args: argparse.Namespace) -> None:
    if args.model_path is None:
        if args.task == "identifier":
            args.model_path = f"zhihan1996/DNA_bert_{args.kmer}"
        else:
            args.model_path = str(
                REPO_ROOT / "outputs" / "identifier" / f"{args.kmer}-mer"
            )

    model_path = str(args.model_path)
    if (
        model_path.startswith(("/", "./", "../", "outputs/", "dnabert/"))
        and not Path(model_path).exists()
    ):
        raise FileNotFoundError(
            f"Model path does not exist: {model_path}. "
            "Pass a local checkpoint directory or a Hugging Face model ID."
        )

    if args.train_data is None or args.test_data is None:
        if args.task == "identifier":
            data_dir = REPO_ROOT / "data" / "enhancer_identification"
            prefix = f"{args.kmer}-mer_identification"
        else:
            data_dir = REPO_ROOT / "data" / "enhancer_classification"
            prefix = f"{args.kmer}-mer_classification"
        args.train_data = args.train_data or str(data_dir / f"{prefix}_train.txt")
        args.test_data = args.test_data or str(data_dir / f"{prefix}_test.txt")

    if args.output_dir is None:
        task_dir = "identifier" if args.task == "identifier" else "classifier"
        args.output_dir = str(REPO_ROOT / "outputs" / task_dir)

    if args.run_name is None:
        args.run_name = f"{args.kmer}-mer"


def metrics_to_dict(metrics) -> dict:
    return {key: float(value) if isinstance(value, float) else value for key, value in metrics.as_dict().items()}


def distributed_context(args: argparse.Namespace):
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")

    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        device = initialize_distributed(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            backend=backend,
        )

    return rank, world_size, local_rank, device


def configure_torch_threads(device: torch.device) -> None:
    """Cap Torch threads so a CPU run does not oversubscribe the host."""
    default = "32" if device.type == "cpu" else "4"
    threads = max(1, int(os.environ.get("STACKBERT_NUM_THREADS", default)))
    torch.set_num_threads(threads)
    if device.type == "cpu":
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass


def prepare_datasets(args: argparse.Namespace):
    train_dataset = load_tokenized_dataset(
        args.train_data,
        args.model_path,
        args.max_length,
        training=True,
        revision=getattr(args, "model_revision", None),
    )
    test_dataset = load_tokenized_dataset(
        args.test_data,
        args.model_path,
        args.max_length,
        training=False,
        revision=getattr(args, "model_revision", None),
    )
    if args.validation_data:
        if getattr(args, "full_train", False):
            raise ValueError("--full-train cannot be combined with --validation-data")
        validation_dataset = load_tokenized_dataset(
            args.validation_data,
            args.model_path,
            args.max_length,
            training=False,
            revision=getattr(args, "model_revision", None),
        )
        return train_dataset, validation_dataset, test_dataset

    if getattr(args, "full_train", False) or args.validation_fraction == 0.0:
        return train_dataset, None, test_dataset

    if not 0.0 < args.validation_fraction < 0.5:
        raise ValueError(
            f"validation fraction must be 0 or in (0, 0.5), got {args.validation_fraction}"
        )
    validation_size = max(1, int(round(len(train_dataset) * args.validation_fraction)))
    training_size = len(train_dataset) - validation_size
    if training_size < 1:
        raise ValueError("training split is empty after validation split")
    generator = torch.Generator().manual_seed(args.validation_seed)
    train_dataset, validation_dataset = random_split(
        train_dataset,
        [training_size, validation_size],
        generator=generator,
    )
    return train_dataset, validation_dataset, test_dataset


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs must be at least 1")
    resolve_paths(args)
    rank, world_size, local_rank, device = distributed_context(args)
    configure_torch_threads(device)

    if args.gradient_accumulation < 1:
        raise ValueError(
            f"gradient accumulation must be at least 1, got {args.gradient_accumulation}"
        )
    if args.global_batch_size % (world_size * args.gradient_accumulation) != 0:
        raise ValueError(
            f"global batch size {args.global_batch_size} is not divisible by "
            f"world size {world_size} times gradient accumulation "
            f"{args.gradient_accumulation}"
        )
    per_rank_batch = args.global_batch_size // world_size
    micro_batch_size = per_rank_batch // args.gradient_accumulation
    if micro_batch_size < 1:
        raise ValueError("micro-batch size must be at least 1")
    set_seed(args.seed)

    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    precision_dtype = None
    scaler = None
    if args.precision == "fp16":
        if device.type != "cuda":
            raise ValueError("fp16 training requires a CUDA device")
        precision_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=True)
    elif args.precision == "bf16":
        precision_dtype = torch.bfloat16

    rank_zero_print(
        f"task={args.task} kmer={args.kmer} pooling={args.pooling} "
        f"world_size={world_size} "
        f"device={device} global_batch={args.global_batch_size} "
        f"micro_batch={micro_batch_size} "
        f"gradient_accumulation={args.gradient_accumulation}"
    )
    rank_zero_print(f"model={args.model_path}")
    rank_zero_print(f"train={args.train_data}")
    rank_zero_print(f"test={args.test_data}")

    train_dataset, validation_dataset, test_dataset = prepare_datasets(args)
    if args.save_validation_predictions and validation_dataset is None:
        raise ValueError("--save-validation-predictions requires a validation split")
    rank_zero_print(
        "validation="
        + (
            args.validation_data
            if args.validation_data
            else "full train (no split)"
            if validation_dataset is None
            else f"random {args.validation_fraction:.3f} split"
        )
    )
    train_loader, validation_loader = build_dataloaders(
        train_dataset,
        validation_dataset,
        micro_batch_size,
        world_size,
        rank,
        num_workers=args.num_workers,
    )

    model_class, head_parameters = pooling_spec(args.pooling)
    model = load_kmer_checkpoint(
        args.model_path,
        device,
        allowed_missing=head_parameters,
        allowed_unexpected={
            "bert.pooler.dense.weight",
            "bert.pooler.dense.bias",
        },
        model_class=model_class,
        revision=getattr(args, "model_revision", None),
    )
    if world_size > 1:
        model = wrap_distributed(model, local_rank, device=device)

    tokenizer = get_tokenizer(args.model_path, revision=getattr(args, "model_revision", None))
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = ExponentialLR(optimizer, gamma=args.scheduler_gamma)

    best_validation_accuracy = None
    best_epoch = args.epochs if validation_loader is None else 0
    best_state = None
    history = []
    limit_batches = args.limit_batches or None

    for epoch in range(args.epochs):
        start_time = time.time()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        train_loss, train_labels, train_probabilities = train_one_epoch(
            train_loader,
            model,
            optimizer,
            device,
            l2_lambda=args.l2_lambda,
            max_grad_norm=args.max_grad_norm,
            max_batches=limit_batches,
            autocast_dtype=precision_dtype,
            scaler=scaler,
            l2_mode=args.l2_mode,
            gradient_accumulation=args.gradient_accumulation,
        )
        train_labels = gather_tensor(train_labels)
        train_probabilities = gather_tensor(train_probabilities)
        train_metrics = compute_binary_metrics(
            train_probabilities.cpu().numpy(),
            train_labels.cpu().numpy(),
        )

        validation_loss = None
        validation_metrics = None
        if validation_loader is not None:
            validation_loss, validation_labels, validation_probabilities = evaluate(
                validation_loader,
                model,
                device,
                max_batches=limit_batches,
                autocast_dtype=precision_dtype,
            )
            validation_labels = gather_tensor(validation_labels)
            validation_probabilities = gather_tensor(validation_probabilities)
            validation_metrics = compute_binary_metrics(
                validation_probabilities.cpu().numpy(),
                validation_labels.cpu().numpy(),
            )

        scheduler.step()
        elapsed = time.time() - start_time
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "train": metrics_to_dict(train_metrics),
                "validation": (
                    metrics_to_dict(validation_metrics)
                    if validation_metrics is not None
                    else None
                ),
                "seconds": elapsed,
            }
        )

        if rank == 0 and ((epoch + 1) % 10 == 0 or epoch == args.epochs - 1):
            if validation_metrics is None:
                print(
                    f"epoch={epoch + 1} train_acc={train_metrics.accuracy:.4f} "
                    f"train_auc={train_metrics.auc:.4f} seconds={elapsed:.1f}",
                    flush=True,
                )
            else:
                print(
                    f"epoch={epoch + 1} train_acc={train_metrics.accuracy:.4f} "
                    f"valid_acc={validation_metrics.accuracy:.4f} "
                    f"valid_auc={validation_metrics.auc:.4f} seconds={elapsed:.1f}",
                    flush=True,
                )

        if (
            rank == 0
            and validation_metrics is not None
            and (
                best_validation_accuracy is None
                or validation_metrics.accuracy > best_validation_accuracy
            )
        ):
            best_validation_accuracy = validation_metrics.accuracy
            best_epoch = epoch + 1
            raw_model = model.module if hasattr(model, "module") else model
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in raw_model.state_dict().items()
            }

    if world_size > 1:
        dist.barrier()

    if rank == 0 and not args.no_save:
        raw_model = model.module if hasattr(model, "module") else model
        if best_state is not None:
            raw_model.load_state_dict(best_state)

        test_loader = DataLoader(
            test_dataset,
            batch_size=args.global_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        _, test_labels, test_probabilities = evaluate(
            test_loader,
            raw_model,
            device,
            max_batches=limit_batches,
            autocast_dtype=precision_dtype,
        )
        test_labels_np = test_labels.cpu().numpy()
        test_probabilities_np = test_probabilities.cpu().numpy()
        test_metrics = compute_binary_metrics(test_probabilities_np, test_labels_np)
        save_validation_predictions = bool(
            args.save_validation_predictions and validation_dataset is not None
        )
        save_train_predictions = bool(
            args.save_train_predictions or validation_dataset is None
        )
        validation_fraction = (
            None
            if args.validation_data or validation_dataset is None
            else args.validation_fraction
        )

        output_root = Path(args.output_dir).resolve()
        save_dir = (output_root / args.run_name).resolve()
        if not save_dir.is_relative_to(output_root):
            raise ValueError(
                f"--run-name must stay inside --output-dir: {args.run_name!r}"
            )
        save_dir.mkdir(parents=True, exist_ok=True)
        # Keep per-sample predictions for later analysis.
        np.savez(
            save_dir / "test_probabilities.npz",
            test_labels=test_labels_np,
            test_probabilities=test_probabilities_np,
        )
        if save_validation_predictions:
            # Use a sequential loader so every validation row gets one prediction.
            validation_prediction_loader = DataLoader(
                validation_dataset,
                batch_size=args.global_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            _, validation_prediction_labels, validation_prediction_probabilities = evaluate(
                validation_prediction_loader,
                raw_model,
                device,
                max_batches=limit_batches,
                autocast_dtype=precision_dtype,
            )
            np.savez(
                save_dir / "validation_probabilities.npz",
                validation_labels=validation_prediction_labels.cpu().numpy(),
                validation_probabilities=validation_prediction_probabilities.cpu().numpy(),
            )
        if save_train_predictions:
            # Save sequential training predictions for stacking.
            train_prediction_loader = DataLoader(
                train_dataset,
                batch_size=args.global_batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=torch.cuda.is_available(),
            )
            _, train_prediction_labels, train_prediction_probabilities = evaluate(
                train_prediction_loader,
                raw_model,
                device,
                max_batches=limit_batches,
                autocast_dtype=precision_dtype,
            )
            np.savez(
                save_dir / "train_probabilities.npz",
                train_labels=train_prediction_labels.cpu().numpy(),
                train_probabilities=train_prediction_probabilities.cpu().numpy(),
            )
        raw_model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

        metadata = {
            "task": args.task,
            "kmer": args.kmer,
            "architecture": args.pooling,
            "model_path": args.model_path,
            "train_data": args.train_data,
            "validation_data": args.validation_data,
            "test_data": args.test_data,
            "epochs": args.epochs,
            "global_batch_size": args.global_batch_size,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation": args.gradient_accumulation,
            "full_train": validation_dataset is None,
            "save_train_predictions": save_train_predictions,
            "save_validation_predictions": save_validation_predictions,
            "train_indices": (
                list(train_dataset.indices) if isinstance(train_dataset, Subset) else None
            ),
            "validation_indices": (
                list(validation_dataset.indices)
                if isinstance(validation_dataset, Subset)
                else None
            ),
            "world_size": world_size,
            "learning_rate": args.learning_rate,
            "l2_lambda": args.l2_lambda,
            "l2_mode": args.l2_mode,
            "scheduler_gamma": args.scheduler_gamma,
            "validation_fraction": validation_fraction,
            "limit_batches": args.limit_batches,
            "predictions_truncated": bool(args.limit_batches),
            "model_revision": args.model_revision,
            "precision": args.precision,
            "tf32": args.tf32,
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_validation_accuracy,
            "test_threshold": 0.5,
            "test": metrics_to_dict(test_metrics),
            "git_commit": git_commit(),
            "lock_sha256": lock_sha256(),
            "history": history,
        }
        (save_dir / "metrics.json").write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest = build_manifest(
            run_id=args.run_name,
            command=" ".join(sys.argv),
            argv=sys.argv,
            inputs={
                "train_data": args.train_data,
                "validation_data": args.validation_data,
                "test_data": args.test_data,
                "model_path": args.model_path,
            },
            seeds={
                "seed": args.seed,
                "validation_seed": args.validation_seed,
                "world_size": world_size,
            },
            config={
                "task": args.task,
                "kmer": args.kmer,
                "architecture": args.pooling,
                "epochs": args.epochs,
                "global_batch_size": args.global_batch_size,
                "micro_batch_size": micro_batch_size,
                "gradient_accumulation": args.gradient_accumulation,
                "full_train": validation_dataset is None,
                "save_train_predictions": save_train_predictions,
                "save_validation_predictions": save_validation_predictions,
                "max_length": args.max_length,
                "learning_rate": args.learning_rate,
                "l2_lambda": args.l2_lambda,
                "l2_mode": args.l2_mode,
                "scheduler_gamma": args.scheduler_gamma,
                "max_grad_norm": args.max_grad_norm,
                "validation_fraction": validation_fraction,
                "limit_batches": args.limit_batches,
                "predictions_truncated": bool(args.limit_batches),
                "model_revision": args.model_revision,
                "test_threshold": 0.5,
                "precision": args.precision,
                "tf32": args.tf32,
            },
            selected_epoch=best_epoch,
            metrics={
                **metrics_to_dict(test_metrics),
                "best_validation_accuracy": best_validation_accuracy,
            },
            checkpoints={"run_dir": save_dir},
        )
        write_manifest(save_dir / "manifest.json", manifest)
        print(f"saved={save_dir}", flush=True)

    if world_size > 1:
        dist.barrier()
    cleanup_distributed()


if __name__ == "__main__":
    main()
