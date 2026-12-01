import argparse
import os
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from trua.adapters.entity_path.collator import EntityPathCollator
from trua.datasets.clutrr.entity_path import CLUTRREntityPathDataset
from trua.adapters.entity_path.model import EntityPathTRUA
from trua.training.robustness import evaluate_robustness
from trua.training.directionality import evaluate_paired_query_direction
from trua.training.model_selection import (
    clone_model_state,
    repository_revision,
    restore_model_state,
    stratified_train_validation_split,
    write_metrics,
)
from trua.encoders import build_tokenizer
from trua.datasets.clutrr.defaults import DEFAULT_CLUTRR_DATASET, DEFAULT_CLUTRR_ROOT
from trua.datasets.clutrr.protocol import entity_split_record
from trua.utils.seed import set_seed
from trua.analysis.runtime import Progress
from trua.experiments.annotation_subsets import annotate_training, mask_auxiliary, save_entity_epoch


BASE_TRAIN_DEFAULTS = {
    "model_type": "deberta-v3",
    "model_name_or_path": None,
    "epochs": 10,
    "lr": 2e-5,
    "batch_size": 16,
    "eval_batch_size": 32,
    "num_workers": 0,
    "root": DEFAULT_CLUTRR_ROOT,
    "dataset": DEFAULT_CLUTRR_DATASET,
    "gpus": "0",
    "seed": 42,
    "lambda_transition": 1.0,
    "lambda_edge": 1.0,
    "lambda_consistency": 0.0,
    "sparse_top_k": 0,
    "force_reference_edges": False,
    "prediction_head": "cls_pair",
    "consistency_mode": "kl",
    "use_relation_conditioning": True,
    "edge_supervision_target": "separate",
    "pair_feature_mode": "product",
    "use_path_algebra": False,
    "path_algebra_steps": 0,
    "residual_gate_init": -1.5,
    "lambda_gate": 0.0,
    "lambda_alg": 0.0,
    "lambda_eq": 0.0,
    "relation_score_mode": "mlp",
    "relation_rank": 64,
    "use_goal_guidance": True,
    "goal_representation": "object",
    "unit_encoding_mode": "joint",
    "use_aggregation_branch": True,
    "use_step_branch": True,
    "validation_fraction": 0.1,
    "validation_seed": 2027,
    "external_validation_root": None,
    "external_validation_dataset": None,
    "validation_selection_metric": "overall",
    "checkpoint_selection": "validation",
    "metrics_out": None,
    "reverse_query_eval": False,
    "train_data_percentage": 100,
    "test_data_percentage": 100,
}


def _move_batch_to_device(batch: dict, device: torch.device, skip_keys: set[str] | None = None) -> dict:
    skip_keys = skip_keys or set()
    moved = {}
    for key, value in batch.items():
        if key in skip_keys:
            moved[key] = value
        elif isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def _make_train_pbar(iterable, desc: str):
    # Avoid corrupted multi-line bars in non-TTY logs and on terminal resize.
    is_tty = sys.stderr.isatty()
    return tqdm(
        iterable,
        desc=desc,
        disable=not is_tty,
        dynamic_ncols=False,
        ncols=100,
        leave=False,
    )


def _deduplicate_dataset(dataset):
    seen = set()
    unique = []
    for item in dataset.data:
        key = (item["story"], tuple(item["query"]), item["target_id"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    removed = len(dataset.data) - len(unique)
    dataset.data = unique
    return removed


def _validation_score(metrics, selection_metric):
    if selection_metric == "overall":
        return float(metrics["overall"])
    per_hop = metrics.get("per_hop", {})
    selected = [
        item for hop, item in per_hop.items() if 4 <= int(hop) <= 10
    ]
    correct = sum(item["correct"] for item in selected)
    total = sum(item["total"] for item in selected)
    if not total:
        raise ValueError("Validation data contain no official 4--10 hop examples")
    return correct / total


def _extract_config_path(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=None)
    args, _ = parser.parse_known_args(argv)
    return args.config


def _load_yaml_config(config_path: str | None) -> dict:
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping/dict: {config_path}")
    return data


def build_arg_parser(defaults=None):
    defaults = defaults or BASE_TRAIN_DEFAULTS
    parser = argparse.ArgumentParser(
        prog="python -m trua.cli.train_entity_path",
        description="Train TRUA model on CLUTRR only.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config path. CLI args override YAML values.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=defaults["model_type"],
        choices=[
            "bert",
            "roberta",
            "deberta-v3",
            "modernbert",
        ],
        help="Model backbone type",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=defaults["model_name_or_path"],
        help="Optional local/remote model path overriding the built-in model id.",
    )
    parser.add_argument("--epochs", type=int, default=defaults["epochs"], help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=defaults["lr"], help="Learning rate")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=defaults["batch_size"],
        help="Train batch size",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=defaults["eval_batch_size"],
        help="Evaluation batch size",
    )
    parser.add_argument("--num_workers", type=int, default=defaults["num_workers"], help="DataLoader num_workers")
    parser.add_argument("--root", type=str, default=defaults["root"], help="Data root directory")
    parser.add_argument("--dataset", type=str, default=defaults["dataset"], help="Dataset folder name")
    parser.add_argument(
        "--train_data_percentage",
        type=int,
        default=defaults["train_data_percentage"],
        help="Percentage of the training CSV used; keep at 100 for reported experiments.",
    )
    parser.add_argument(
        "--test_data_percentage",
        type=int,
        default=defaults["test_data_percentage"],
        help="Percentage of each test CSV used; keep at 100 for reported experiments.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=defaults["gpus"],
        help="One visible GPU id. Matrix runners assign one seed per GPU.",
    )
    parser.add_argument("--seed", type=int, default=defaults["seed"], help="Random seed")
    parser.add_argument(
        "--lambda_transition",
        type=float,
        default=defaults["lambda_transition"],
        help="Weight for transition supervision loss",
    )
    parser.add_argument(
        "--lambda_edge",
        type=float,
        default=defaults["lambda_edge"],
        help="Weight for edge-relation supervision loss",
    )
    parser.add_argument(
        "--lambda_consistency",
        type=float,
        default=defaults["lambda_consistency"],
        help="Weight for consistency regularization loss",
    )
    parser.add_argument(
        "--validation_fraction",
        type=float,
        default=defaults["validation_fraction"],
        help="Fraction of the training set reserved for checkpoint selection.",
    )
    parser.add_argument(
        "--validation_seed",
        type=int,
        default=defaults["validation_seed"],
        help="Fixed seed for the train/validation partition; independent of the model seed.",
    )
    parser.add_argument(
        "--external_validation_root",
        default=defaults["external_validation_root"],
        help="Optional root containing an independent CLUTRR validation dataset.",
    )
    parser.add_argument(
        "--external_validation_dataset",
        default=defaults["external_validation_dataset"],
        help="Dataset folder whose test split is used only for checkpoint selection.",
    )
    parser.add_argument(
        "--validation_selection_metric",
        choices=("overall", "unseen_4_10"),
        default=defaults["validation_selection_metric"],
        help="Metric used to select a checkpoint on validation data.",
    )
    parser.add_argument(
        "--checkpoint_selection",
        choices=["validation", "final"],
        default=defaults["checkpoint_selection"],
        help=(
            "Select the checkpoint by held-out validation accuracy or use the "
            "pre-specified final epoch. Final-epoch selection permits a zero "
            "validation fraction so all training examples are used."
        ),
    )
    parser.add_argument(
        "--metrics_out",
        type=str,
        default=defaults["metrics_out"],
        help="Optional JSON path for validation history and the selected test result.",
    )
    parser.add_argument(
        "--reverse_query_eval",
        action=argparse.BooleanOptionalAction,
        default=defaults["reverse_query_eval"],
        help="Also evaluate the selected checkpoint on audited reversed queries.",
    )
    parser.add_argument(
        "--sparse_top_k",
        type=int,
        default=defaults["sparse_top_k"],
        help="Top-k sparse candidate outgoing edges per entity; <=0 keeps all entities.",
    )
    parser.add_argument(
        "--force_reference_edges",
        action=argparse.BooleanOptionalAction,
        default=defaults["force_reference_edges"],
        help=(
            "During training, force reference-path transitions into a pruned "
            "candidate set."
        ),
    )
    parser.add_argument(
        "--prediction_head",
        type=str,
        default=defaults["prediction_head"],
        choices=["cls_pair", "cls_only", "pair_only", "gated"],
        help="Final prediction head used for diagnostics.",
    )
    parser.add_argument(
        "--consistency_mode",
        type=str,
        default=defaults["consistency_mode"],
        choices=["kl", "sym_kl", "js", "mse"],
        help="Consistency loss variant for renamed examples.",
    )
    parser.add_argument(
        "--use_relation_conditioning",
        action=argparse.BooleanOptionalAction,
        default=defaults["use_relation_conditioning"],
        help="Enable relation-conditioned FiLM and relation attention biases.",
    )
    parser.add_argument(
        "--use_goal_guidance",
        action=argparse.BooleanOptionalAction,
        default=defaults["use_goal_guidance"],
        help="Inject the adapter-provided query goal into the step-selection query.",
    )
    parser.add_argument(
        "--goal_representation",
        choices=("object", "endpoint_pair", "encoded_query"),
        default=defaults["goal_representation"],
        help="Entity adapter representation supplied as the query goal.",
    )
    parser.add_argument(
        "--unit_encoding_mode",
        choices=("joint", "separate"),
        default=defaults["unit_encoding_mode"],
        help=(
            "Encode story and query jointly, or derive entity units from a "
            "story-only sequence and the goal from a separately encoded query."
        ),
    )
    parser.add_argument(
        "--use_aggregation_branch",
        action=argparse.BooleanOptionalAction,
        default=defaults["use_aggregation_branch"],
        help="Enable relation-conditioned inter-unit aggregation.",
    )
    parser.add_argument(
        "--use_step_branch",
        action=argparse.BooleanOptionalAction,
        default=defaults["use_step_branch"],
        help="Enable query-guided step-selection messages.",
    )
    parser.add_argument(
        "--edge_supervision_target",
        type=str,
        default=defaults["edge_supervision_target"],
        choices=["separate", "latent"],
        help="Use separate edge classifier or supervise sparse latent relation logits directly.",
    )
    parser.add_argument(
        "--pair_feature_mode",
        type=str,
        default=defaults["pair_feature_mode"],
        choices=["product", "product_diff"],
        help="Feature set for directional subject-object and edge classifiers.",
    )
    parser.add_argument(
        "--use_path_algebra",
        action=argparse.BooleanOptionalAction,
        default=defaults["use_path_algebra"],
        help="Use sparse latent relation transition algebra logits as the main answer path.",
    )
    parser.add_argument(
        "--path_algebra_steps",
        type=int,
        default=defaults["path_algebra_steps"],
        help="Number of sparse relation DP steps; <=0 uses max_entities - 1.",
    )
    parser.add_argument(
        "--residual_gate_init",
        type=float,
        default=defaults["residual_gate_init"],
        help="Initial logit for alpha in z_path + alpha * z_text.",
    )
    parser.add_argument(
        "--lambda_gate",
        type=float,
        default=defaults["lambda_gate"],
        help="Small prior penalty on the residual text gate alpha.",
    )
    parser.add_argument(
        "--lambda_alg",
        type=float,
        default=defaults["lambda_alg"],
        help="Weight for identity/associativity/inverse algebra regularization.",
    )
    parser.add_argument(
        "--lambda_eq",
        type=float,
        default=defaults["lambda_eq"],
        help="Weight for renamed entity/relation/path equivariance regularization.",
    )
    parser.add_argument(
        "--relation_score_mode",
        type=str,
        default=defaults["relation_score_mode"],
        choices=["mlp", "bilinear"],
        help="Relation scorer: MLP or low-rank factorized bilinear.",
    )
    parser.add_argument(
        "--relation_rank",
        type=int,
        default=defaults["relation_rank"],
        help="Rank for low-rank bilinear relation scoring.",
    )
    return parser


def parse_training_args():
    config_path = _extract_config_path()
    defaults = dict(BASE_TRAIN_DEFAULTS)

    yaml_config = _load_yaml_config(config_path)
    unknown_keys = sorted(set(yaml_config.keys()) - set(defaults.keys()))
    if unknown_keys:
        raise ValueError(f"Unknown config keys in {config_path}: {', '.join(unknown_keys)}")
    defaults.update(yaml_config)

    parser = build_arg_parser(defaults=defaults)
    return parser.parse_args()


def run_training():
    args = parse_training_args()
    code_revision = repository_revision()

    if not 0.0 <= args.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    has_external_validation = bool(
        args.external_validation_root or args.external_validation_dataset
    )
    if bool(args.external_validation_root) != bool(args.external_validation_dataset):
        raise ValueError(
            "external validation requires both root and dataset arguments"
        )
    if has_external_validation and args.validation_fraction != 0.0:
        raise ValueError(
            "external validation cannot be combined with a training-set holdout"
        )
    if (
        args.checkpoint_selection == "validation"
        and args.validation_fraction == 0.0
        and not has_external_validation
    ):
        raise ValueError("validation checkpoint selection requires validation data")
    if has_external_validation and args.checkpoint_selection != "validation":
        raise ValueError("external validation requires validation checkpoint selection")

    if args.gpus is not None:
        if "," in str(args.gpus):
            raise ValueError(
                "Entity-path training supports one GPU per process. "
                "Use the matrix runner to schedule seeds across GPUs."
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(args.seed)
    print(f"Device: {device}")
    print(f"Selected Model: {args.model_type}")
    print(f"GPU Visible (CUDA_VISIBLE_DEVICES): {os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    print(
        "Diagnostics: "
        f"prediction_head={args.prediction_head}, "
        f"relation_conditioning={args.use_relation_conditioning}, "
        f"goal_guidance={args.use_goal_guidance}, aggregation_branch={args.use_aggregation_branch}, "
        f"goal_representation={args.goal_representation}, "
        f"unit_encoding={args.unit_encoding_mode}, "
        f"step_branch={args.use_step_branch}, "
        f"edge_target={args.edge_supervision_target}, pair_features={args.pair_feature_mode}, "
        f"consistency={args.consistency_mode}, sparse_top_k={args.sparse_top_k}, "
        "force_reference_edges="
        f"{args.force_reference_edges}, path_algebra={args.use_path_algebra}, "
        f"lambda_gate={args.lambda_gate}, lambda_alg={args.lambda_alg}, lambda_eq={args.lambda_eq}, "
        f"relation_score={args.relation_score_mode}/r{args.relation_rank}"
    )

    tokenizer = build_tokenizer(args.model_type, model_name_or_path=args.model_name_or_path)

    root = args.root
    dset = args.dataset

    print("Loading Data (Augmentation Enabled)...")
    full_train_ds = CLUTRREntityPathDataset(
        root,
        dset,
        "train",
        args.train_data_percentage,
        tokenizer=tokenizer,
        augment=True,
    )
    full_train_ds.data = [d for d in full_train_ds.data if d is not None]
    annotate_training(full_train_ds, args)
    validation_source = None
    if has_external_validation:
        train_ds = full_train_ds
        validation_ds = CLUTRREntityPathDataset(
            args.external_validation_root,
            args.external_validation_dataset,
            "test",
            100,
            tokenizer=tokenizer,
            augment=True,
            augment_seed=args.validation_seed,
        )
        validation_ds.data = [
            item for item in validation_ds.data if item is not None
        ]
        duplicates_removed = _deduplicate_dataset(validation_ds)
        validation_source = {
            "type": "independent_generated_test_split",
            "root": args.external_validation_root,
            "dataset": args.external_validation_dataset,
            "duplicates_removed": duplicates_removed,
        }
        print(
            f"External validation: {len(validation_ds)} examples from "
            f"{args.external_validation_dataset}; removed {duplicates_removed} duplicates"
        )
    elif args.validation_fraction > 0.0:
        train_strata = [(item["hops"], item["target_id"]) for item in full_train_ds.data]
        train_ds, validation_ds = stratified_train_validation_split(
            full_train_ds,
            train_strata,
            validation_fraction=args.validation_fraction,
            seed=args.validation_seed,
        )
        print(
            f"Train/validation split: {len(train_ds)}/{len(validation_ds)} "
            f"(fraction={args.validation_fraction}, seed={args.validation_seed})"
        )
        validation_source = {
            "type": "stratified_training_holdout",
            "fraction": args.validation_fraction,
            "seed": args.validation_seed,
        }
    else:
        train_ds = full_train_ds
        validation_ds = None
        print(f"Training on all {len(train_ds)} examples; no validation split")

    test_ds = CLUTRREntityPathDataset(
        root,
        dset,
        "test",
        args.test_data_percentage,
        tokenizer=tokenizer,
        augment=True,
        augment_seed=999,
    )
    test_ds.data = [d for d in test_ds.data if d is not None]
    split_records = {
        "train": entity_split_record(train_ds),
        "validation": (
            entity_split_record(validation_ds)
            if validation_ds is not None
            else None
        ),
        "test": entity_split_record(test_ds),
    }
    reverse_query_ds = None
    if args.reverse_query_eval:
        reverse_query_ds = CLUTRREntityPathDataset(
            root,
            dset,
            "test",
            args.test_data_percentage,
            tokenizer=tokenizer,
            augment=True,
            augment_seed=999,
            reverse_query=True,
        )
        reverse_query_ds.data = [d for d in reverse_query_ds.data if d is not None]
        if len(reverse_query_ds) != len(test_ds):
            raise ValueError(
                "Reversed-query evaluation must preserve the complete test set: "
                f"{len(reverse_query_ds)} != {len(test_ds)}"
            )

    collator = EntityPathCollator(
        tokenizer,
        device,
        model_type=args.model_type,
        unit_encoding_mode=args.unit_encoding_mode,
    )
    data_order_seed = args.seed + 271828
    data_order_generator = torch.Generator()
    data_order_generator.manual_seed(data_order_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        generator=data_order_generator,
    )
    validation_loader = None
    if validation_ds is not None:
        validation_loader = DataLoader(
            validation_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
        )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
    )
    reverse_query_loader = None
    if reverse_query_ds is not None:
        reverse_query_loader = DataLoader(
            reverse_query_ds,
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
        )

    model = EntityPathTRUA(
        device,
        tokenizer,
        model_type=args.model_type,
        model_name_or_path=args.model_name_or_path,
        prediction_head=args.prediction_head,
        consistency_mode=args.consistency_mode,
        use_relation_conditioning=args.use_relation_conditioning,
        use_goal_guidance=args.use_goal_guidance,
        goal_representation=args.goal_representation,
        unit_encoding_mode=args.unit_encoding_mode,
        use_aggregation_branch=args.use_aggregation_branch,
        use_step_branch=args.use_step_branch,
        edge_supervision_target=args.edge_supervision_target,
        pair_feature_mode=args.pair_feature_mode,
        sparse_top_k=args.sparse_top_k,
        force_reference_edges=args.force_reference_edges,
        use_path_algebra=args.use_path_algebra,
        path_algebra_steps=args.path_algebra_steps,
        residual_gate_init=args.residual_gate_init,
        relation_score_mode=args.relation_score_mode,
        relation_rank=args.relation_rank,
    )
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    training_start = time.perf_counter()
    print("Starting Training...")
    best_validation = None
    best_epoch = -1
    best_state = None
    validation_history = []
    optimization_seed = args.seed + 314159
    torch.manual_seed(optimization_seed)
    torch.cuda.manual_seed_all(optimization_seed)

    progress = Progress(args, "entity_trua", len(train_loader), split_records)
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        accum_aux = 0.0
        accum_edge = 0.0
        accum_cons = 0.0
        accum_alg = 0.0
        accum_eq = 0.0

        pbar = _make_train_pbar(train_loader, desc=f"Ep {epoch + 1}")
        for batch in pbar:
            if batch is None:
                continue

            batch_for_model = _move_batch_to_device(batch, device=device, skip_keys={"raw_batch"})
            if "raw_batch" in batch_for_model:
                batch_for_model.pop("raw_batch")

            batch_for_model = mask_auxiliary(batch_for_model, batch)
            optimizer.zero_grad()
            out = model(
                batch_for_model,
                lambda_transition=args.lambda_transition,
                lambda_edge=args.lambda_edge,
                lambda_cons=args.lambda_consistency,
                lambda_gate=args.lambda_gate,
                lambda_alg=args.lambda_alg,
                lambda_eq=args.lambda_eq,
            )

            loss = out["loss"]
            loss.backward()
            optimizer.step()
            progress.step(epoch, loss.item())

            total_loss += loss.item()
            accum_aux += out["losses"]["transition"]
            accum_edge += out["losses"]["edge"]
            accum_cons += out["losses"]["cons"]
            accum_alg += out["losses"].get("alg", 0.0)
            accum_eq += out["losses"].get("eq", 0.0)
            pbar.set_postfix(
                {
                    "L_main": f"{out['losses']['main']:.3f}",
                    "L_aux": f"{out['losses']['transition']:.3f}",
                    "L_edge": f"{out['losses']['edge']:.3f}",
                    "L_cons": f"{out['losses']['cons']:.3f}",
                    "L_alg": f"{out['losses'].get('alg', 0.0):.3f}",
                    "L_eq": f"{out['losses'].get('eq', 0.0):.3f}",
                    "alpha": f"{out['losses'].get('residual_alpha', 0.0):.3f}",
                }
            )

        avg_loss = total_loss / len(train_loader)
        print(
            f"Epoch {epoch + 1} Done. Loss: {avg_loss:.4f} "
            f"(Aux: {accum_aux / len(train_loader):.4f}, "
            f"Edge: {accum_edge / len(train_loader):.4f}, "
            f"Cons: {accum_cons / len(train_loader):.4f}, "
            f"Alg: {accum_alg / len(train_loader):.4f}, "
            f"Eq: {accum_eq / len(train_loader):.4f})"
        )

        if validation_loader is not None:
            validation_metrics = evaluate_robustness(model, validation_loader, device)
            selection_score = _validation_score(
                validation_metrics, args.validation_selection_metric
            )
            validation_history.append(
                {
                    "epoch": epoch + 1,
                    "selection_score": selection_score,
                    **validation_metrics,
                }
            )
            print(
                f"  Validation Overall:  {validation_metrics['overall']:.4f}; "
                f"selection={selection_score:.4f} ({args.validation_selection_metric})"
            )
            if (
                args.checkpoint_selection == "validation"
                and (best_validation is None or selection_score > best_validation)
            ):
                best_validation = selection_score
                best_epoch = epoch + 1
                best_state = clone_model_state(model)

        save_entity_epoch(model, optimizer, args, epoch + 1, split_records, validation_history, data_order_generator)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_start
    peak_memory_gib = (
        torch.cuda.max_memory_allocated(device) / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    if args.checkpoint_selection == "validation":
        if best_state is None:
            raise RuntimeError("No validation checkpoint was selected")
        restore_model_state(model, best_state)
        selection_message = (
            f"Selected Validation Epoch: {best_epoch} "
            f"({args.validation_selection_metric}={best_validation:.4f})"
        )
        test_message = "--> Test Evaluation (checkpoint selected on validation only)"
    else:
        best_epoch = args.epochs
        if validation_history:
            best_validation = _validation_score(
                validation_history[-1], args.validation_selection_metric
            )
        selection_message = f"Selected pre-specified final epoch: {best_epoch}"
        test_message = "--> Test Evaluation (one evaluation after the fixed schedule)"
    progress.selected(model, best_epoch, split_records)
    selected_validation_overall = next(
        (
            record["overall"]
            for record in validation_history
            if record["epoch"] == best_epoch
        ),
        None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_start = time.perf_counter()
    test_metrics = evaluate_robustness(model, test_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    test_seconds = time.perf_counter() - test_start
    reverse_query_metrics = None
    reverse_query_seconds = 0.0
    if reverse_query_loader is not None:
        reverse_start = time.perf_counter()
        reverse_metrics = evaluate_robustness(model, reverse_query_loader, device)
        paired_metrics = evaluate_paired_query_direction(
            model,
            test_loader,
            reverse_query_loader,
            device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        reverse_query_seconds = time.perf_counter() - reverse_start
        reverse_query_metrics = {
            "semantics": "same story; swapped query endpoints; inverse kinship label",
            "reverse_test": reverse_metrics,
            "paired": paired_metrics,
        }
    resource_usage = {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "peak_allocated_memory_gib": peak_memory_gib,
        "training_seconds": training_seconds,
        "test_seconds": test_seconds,
        "reverse_query_test_seconds": reverse_query_seconds,
        "training_examples_per_second": (
            len(train_ds) * args.epochs / max(training_seconds, 1e-9)
        ),
    }
    print(selection_message)
    print(test_message)
    print(f"  Overall Acc (Base):   {test_metrics['overall']:.4f}")
    print(f"  Renamed Acc (Mod):    {test_metrics['renamed']:.4f}")
    print(f"  Consistency:          {test_metrics['consistency']:.4f}")
    print(f"  Consistent & Correct: {test_metrics['consistent_and_correct']:.4f}")
    print(f"  Short Hop (2-3):      {test_metrics['short_hop']:.4f}")
    print(f"  Held Out (4-10):      {test_metrics['held_out_4_10']:.4f}")
    print(f"  Long Hop (>=6):       {test_metrics['long_hop']:.4f}")
    per_hop = test_metrics.get("per_hop", {})
    if per_hop:
        parts = []
        for hop in sorted(per_hop):
            item = per_hop[hop]
            parts.append(f"{hop}={item['accuracy']:.4f} ({item['correct']}/{item['total']})")
        print(f"  Per-Hop Acc:          {', '.join(parts)}")
    if reverse_query_metrics is not None:
        print(
            "  Reversed Query Acc:   "
            f"{reverse_query_metrics['reverse_test']['overall']:.4f}; "
            "both correct="
            f"{reverse_query_metrics['paired']['both_correct_rate']:.4f}; "
            "changed-label response="
            f"{reverse_query_metrics['paired']['prediction_change_rate_changed_labels']:.4f}"
        )
    write_metrics(
        args.metrics_out,
        {
            "code_revision": code_revision,
            "dataset": dset,
            "core_type": "trua",
            "model_type": args.model_type,
            "model_name_or_path": args.model_name_or_path,
            "seed": args.seed,
            "epochs": args.epochs,
            "train_size": len(train_ds),
            "validation_size": len(validation_ds) if validation_ds is not None else 0,
            "test_size": len(test_ds),
            "validation_fraction": args.validation_fraction,
            "validation_seed": args.validation_seed,
            "validation_source": validation_source,
            "validation_selection_metric": args.validation_selection_metric,
            "checkpoint_selection": args.checkpoint_selection,
            "selected_epoch": best_epoch,
            "selected_validation_score": best_validation,
            "selected_validation_overall": selected_validation_overall,
            "validation_history": validation_history,
            "split_records": split_records,
            "test": test_metrics,
            "reverse_query_evaluation": reverse_query_metrics,
            "resource_usage": resource_usage,
            "configuration": {
                "lambda_transition": args.lambda_transition,
                "lambda_edge": args.lambda_edge,
                "lambda_consistency": args.lambda_consistency,
                "use_goal_guidance": args.use_goal_guidance,
                "goal_representation": args.goal_representation,
                "unit_encoding_mode": args.unit_encoding_mode,
                "use_aggregation_branch": args.use_aggregation_branch,
                "use_step_branch": args.use_step_branch,
                "use_relation_conditioning": args.use_relation_conditioning,
                "sparse_top_k": args.sparse_top_k,
                "force_reference_edges": args.force_reference_edges,
                "data_order_seed": data_order_seed,
                "optimization_seed": optimization_seed,
                "reverse_query_eval": args.reverse_query_eval,
            },
        },
    )


if __name__ == "__main__":
    run_training()
