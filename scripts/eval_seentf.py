#!/usr/bin/env python3

"""
============================================================
TFBindFormer Evaluation
============================================================

Supports:

1. Micro AUROC and AUPRC
2. Macro AUROC and AUPRC
3. Per-task AUROC and AUPRC
4. Per-task metric distributions
5. Exact model parameter counts
6. Layer-by-layer parameter breakdown
7. Optional cell-type embeddings
8. W&B logging

All output directories are created in this script.

Required modification in src/model.py:

    test_step() must return:

    {
        "prob": probs.detach(),
        "target": labels.detach(),
        "task_idx": tf_idx.detach(),
    }

IMPORTANT:

task_idx must correspond to the individual ChIP-seq task
(column index in the label matrix), not merely the TF identity.

============================================================
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

import torch
import pytorch_lightning as pl

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    TQDMProgressBar,
    Callback,
)


# ============================================================
# APPEND PROJECT ROOT
# ============================================================

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from src.utils import TFBindDataModule
from src.model import LitDNABindingModel


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="TFBindFormer Micro/Macro Evaluation"
    )

    # --------------------------------------------------------
    # Test dataset
    # --------------------------------------------------------

    parser.add_argument(
        "--test_dna_npy",
        type=str,
        required=True
    )

    parser.add_argument(
        "--test_labels_npy",
        type=str,
        required=True
    )

    parser.add_argument(
        "--test_metadata_tsv",
        type=str,
        required=True
    )

    # --------------------------------------------------------
    # Evaluation settings
    # --------------------------------------------------------

    parser.add_argument(
        "--batch_size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--precision",
        type=str,
        default="16-mixed"
    )

    # --------------------------------------------------------
    # Checkpoint
    # --------------------------------------------------------

    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True
    )

    # --------------------------------------------------------
    # W&B
    # --------------------------------------------------------

    parser.add_argument(
        "--wandb_project",
        type=str,
        default=None
    )

    parser.add_argument(
        "--run_name",
        type=str,
        default="tfbind-global-test"
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./eval_out"
    )

    # --------------------------------------------------------
    # Protein embeddings
    # --------------------------------------------------------

    parser.add_argument(
        "--fixed_tf_embs_pt",
        type=str,
        required=True
    )

    parser.add_argument(
        "--fixed_tf_masks_pt",
        type=str,
        required=True
    )

    parser.add_argument(
        "--test_pairs_file",
        type=str,
        required=True
    )

    parser.add_argument(
        "--protein_in_dim",
        type=int,
        default=1024
    )

    # --------------------------------------------------------
    # Cell-type options
    # --------------------------------------------------------

    parser.add_argument(
        "--use_cell_type",
        action="store_true",
        help="Use cell-type embeddings."
    )

    parser.add_argument(
        "--cell_type_dim",
        type=int,
        default=16
    )

    parser.add_argument(
        "--cell_type_ids_npy",
        type=str,
        default=None
    )

    return parser.parse_args()


# ============================================================
# LOAD CELL-TYPE IDS
# ============================================================

def load_cell_type_ids(args, meta, test_labels):

    if not args.use_cell_type:

        print("[INFO] Not using cell-type embeddings.")

        return None, 0

    if args.cell_type_ids_npy is not None:

        print(
            "[INFO] Loading cell_type_ids from:",
            args.cell_type_ids_npy
        )

        cell_type_ids = np.load(
            args.cell_type_ids_npy
        ).astype(np.int64)

    else:

        print("[INFO] Loading cell_type_ids from metadata.")

        if "cell_type_id" in meta.columns:

            cell_type_ids = meta[
                "cell_type_id"
            ].values.astype(np.int64)

        elif "condition_id" in meta.columns:

            cell_type_ids = meta[
                "condition_id"
            ].values.astype(np.int64)

        else:

            raise ValueError(
                "--use_cell_type was set, but metadata "
                "does not contain cell_type_id or condition_id."
            )

    if test_labels.shape[1] != len(cell_type_ids):

        raise ValueError(
            "Number of cell-type IDs does not match "
            "number of label columns."
        )

    if np.any(cell_type_ids < 0):

        raise ValueError(
            "Cell-type IDs must be nonnegative."
        )

    num_cell_types = int(cell_type_ids.max()) + 1

    print("[INFO] Using cell-type embeddings.")
    print("[INFO] cell_type_ids shape:", cell_type_ids.shape)
    print("[INFO] fallback num_cell_types:", num_cell_types)

    return cell_type_ids, num_cell_types


# ============================================================
# GET NUMBER OF CELL TYPES FROM CHECKPOINT
# ============================================================

def get_num_cell_types_from_checkpoint(
    ckpt_path,
    fallback_num_cell_types
):

    try:

        ckpt = torch.load(
            ckpt_path,
            map_location="cpu",
            weights_only=False
        )

        hparams = ckpt.get(
            "hyper_parameters",
            {}
        )

        if (
            "num_cell_types" in hparams
            and hparams["num_cell_types"] is not None
        ):

            num_cell_types = int(
                hparams["num_cell_types"]
            )

            print(
                "[INFO] num_cell_types loaded from checkpoint:",
                num_cell_types
            )

            return num_cell_types

    except Exception as e:

        print(
            "[WARN] Could not read num_cell_types "
            "from checkpoint:",
            e
        )

    print(
        "[INFO] Using fallback num_cell_types:",
        fallback_num_cell_types
    )

    return fallback_num_cell_types


# ============================================================
# EXACT PARAMETER COUNTS
# ============================================================

def save_parameter_breakdown(
    model,
    output_dir
):

    rows = []

    total_params = 0
    trainable_params = 0
    non_trainable_params = 0

    print("\n" + "=" * 90)
    print("EXACT PARAMETER BREAKDOWN")
    print("=" * 90)

    for name, param in model.named_parameters():

        count = int(param.numel())

        total_params += count

        if param.requires_grad:

            trainable_params += count
            status = "Trainable"

        else:

            non_trainable_params += count
            status = "Frozen"

        rows.append({

            "parameter_name": name,

            "shape": str(tuple(param.shape)),

            "parameter_count": count,

            "trainable": bool(param.requires_grad),

        })

        print(
            f"{name:<65} "
            f"{count:>15,} "
            f"{status}"
        )

    print("\n" + "=" * 90)
    print("EXACT MODEL PARAMETER COUNTS")
    print("=" * 90)

    print(
        f"Total parameters         : {total_params:,}"
    )

    print(
        f"Trainable parameters     : {trainable_params:,}"
    )

    print(
        f"Non-trainable parameters : {non_trainable_params:,}"
    )

    print("=" * 90 + "\n")

    # --------------------------------------------------------
    # Save detailed breakdown
    # --------------------------------------------------------

    df = pd.DataFrame(rows)

    breakdown_file = os.path.join(
        output_dir,
        "parameter_breakdown.csv"
    )

    df.to_csv(
        breakdown_file,
        index=False
    )

    # --------------------------------------------------------
    # Save parameter summary
    # --------------------------------------------------------

    summary = {

        "total_parameters": total_params,

        "trainable_parameters": trainable_params,

        "non_trainable_parameters": non_trainable_params,

    }

    summary_file = os.path.join(
        output_dir,
        "parameter_summary.json"
    )

    with open(summary_file, "w") as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print(
        "[INFO] Parameter breakdown saved:",
        breakdown_file
    )

    print(
        "[INFO] Parameter summary saved:",
        summary_file
    )

    return summary


# ============================================================
# MICRO / MACRO EVALUATION CALLBACK
# ============================================================

class PerTaskMetricsCallback(Callback):

    def __init__(
        self,
        task_names,
        output_dir
    ):

        super().__init__()

        self.task_names = list(task_names)

        self.output_dir = output_dir

        self.buffers = {}

    # --------------------------------------------------------
    # Initialize evaluation
    # --------------------------------------------------------

    def on_test_start(
        self,
        trainer,
        pl_module
    ):

        self.buffers = {}

    # --------------------------------------------------------
    # Collect predictions for each task
    # --------------------------------------------------------

    def on_test_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
        dataloader_idx=0,
    ):

        required_keys = [
            "prob",
            "target",
            "task_idx"
        ]

        if not isinstance(outputs, dict):

            raise RuntimeError(
                "test_step() must return a dictionary "
                "containing prob, target, and task_idx."
            )

        for key in required_keys:

            if key not in outputs:

                raise RuntimeError(
                    f"Missing '{key}' in test_step output."
                )

        # ----------------------------------------------------
        # Convert tensors to NumPy
        # ----------------------------------------------------

        probs = (
            outputs["prob"]
            .detach()
            .reshape(-1)
            .float()
            .cpu()
            .numpy()
        )

        targets = (
            outputs["target"]
            .detach()
            .reshape(-1)
            .cpu()
            .numpy()
        )

        task_ids = (
            outputs["task_idx"]
            .detach()
            .reshape(-1)
            .cpu()
            .numpy()
        )

        # ----------------------------------------------------
        # Validate array dimensions
        # ----------------------------------------------------

        if not (
            len(probs)
            == len(targets)
            == len(task_ids)
        ):

            raise ValueError(
                "Predictions, targets, and task IDs "
                "must have identical lengths."
            )

        if not np.all(np.isfinite(probs)):

            raise ValueError(
                "Non-finite probabilities detected."
            )

        if not np.all(np.isin(targets, [0, 1])):

            raise ValueError(
                "Targets must contain binary labels."
            )

        # ----------------------------------------------------
        # Group predictions by task
        # ----------------------------------------------------

        for task_id in np.unique(task_ids):

            task_id = int(task_id)

            if (
                task_id < 0
                or task_id >= len(self.task_names)
            ):

                raise ValueError(
                    f"Invalid task ID: {task_id}. "
                    "Check task-column indexing."
                )

            selected = task_ids == task_id

            if task_id not in self.buffers:

                self.buffers[task_id] = {

                    "targets": [],

                    "probs": [],

                }

            self.buffers[
                task_id
            ]["targets"].append(
                targets[selected].astype(
                    np.int8,
                    copy=True
                )
            )

            self.buffers[
                task_id
            ]["probs"].append(
                probs[selected].astype(
                    np.float32,
                    copy=True
                )
            )

    # --------------------------------------------------------
    # Calculate micro and macro results
    # --------------------------------------------------------

    def on_test_epoch_end(
        self,
        trainer,
        pl_module
    ):

        print("\n" + "=" * 70)
        print("CALCULATING MICRO / MACRO METRICS")
        print("=" * 70)

        results = []

        all_targets = []

        all_probs = []

        num_tasks = len(self.task_names)

        # ----------------------------------------------------
        # Calculate metrics for every task
        # ----------------------------------------------------

        for task_id in range(num_tasks):

            task_name = self.task_names[task_id]

            if task_id not in self.buffers:

                results.append({

                    "task_id": task_id,
                    "task_name": task_name,

                    "n_samples": 0,
                    "n_positive": 0,
                    "n_negative": 0,

                    "positive_ratio": np.nan,

                    "AUROC": np.nan,
                    "AUPRC": np.nan,

                })

                continue

            y_true = np.concatenate(
                self.buffers[
                    task_id
                ]["targets"]
            )

            y_prob = np.concatenate(
                self.buffers[
                    task_id
                ]["probs"]
            )

            n_samples = len(y_true)

            n_positive = int(
                np.sum(y_true == 1)
            )

            n_negative = int(
                np.sum(y_true == 0)
            )

            positive_ratio = (
                n_positive / n_samples
                if n_samples > 0
                else np.nan
            )

            # Keep pooled predictions for micro metrics
            all_targets.append(y_true)

            all_probs.append(y_prob)

            # ------------------------------------------------
            # A task must contain both classes
            # ------------------------------------------------

            if (
                n_positive > 0
                and n_negative > 0
            ):

                task_auroc = roc_auc_score(
                    y_true,
                    y_prob
                )

                task_auprc = average_precision_score(
                    y_true,
                    y_prob
                )

            else:

                task_auroc = np.nan

                task_auprc = np.nan

            results.append({

                "task_id": task_id,

                "task_name": task_name,

                "n_samples": n_samples,

                "n_positive": n_positive,

                "n_negative": n_negative,

                "positive_ratio": positive_ratio,

                "AUROC": task_auroc,

                "AUPRC": task_auprc,

            })

        # ----------------------------------------------------
        # Convert results to DataFrame
        # ----------------------------------------------------

        df = pd.DataFrame(results)

        # ----------------------------------------------------
        # Save individual task results
        # ----------------------------------------------------

        per_task_file = os.path.join(
            self.output_dir,
            "per_task_metrics.csv"
        )

        df.to_csv(
            per_task_file,
            index=False,
            float_format="%.10f"
        )

        # ----------------------------------------------------
        # Select valid tasks for macro evaluation
        # ----------------------------------------------------

        valid_df = df.dropna(
            subset=[
                "AUROC",
                "AUPRC"
            ]
        )

        n_valid = len(valid_df)

        n_excluded = num_tasks - n_valid

        if n_valid == 0:

            raise RuntimeError(
                "No valid tasks found for macro evaluation."
            )

        # ----------------------------------------------------
        # MACRO AUROC / AUPRC
        # ----------------------------------------------------

        macro_auroc = float(
            valid_df["AUROC"].mean()
        )

        macro_auprc = float(
            valid_df["AUPRC"].mean()
        )

        # ----------------------------------------------------
        # Standard deviations
        # ----------------------------------------------------

        macro_auroc_std = float(
            valid_df["AUROC"].std(ddof=1)
        )

        macro_auprc_std = float(
            valid_df["AUPRC"].std(ddof=1)
        )

        # ----------------------------------------------------
        # Medians
        # ----------------------------------------------------

        macro_auroc_median = float(
            valid_df["AUROC"].median()
        )

        macro_auprc_median = float(
            valid_df["AUPRC"].median()
        )

        # ----------------------------------------------------
        # Quartiles
        # ----------------------------------------------------

        auroc_q25 = float(
            valid_df["AUROC"].quantile(0.25)
        )

        auroc_q75 = float(
            valid_df["AUROC"].quantile(0.75)
        )

        auprc_q25 = float(
            valid_df["AUPRC"].quantile(0.25)
        )

        auprc_q75 = float(
            valid_df["AUPRC"].quantile(0.75)
        )

        # ----------------------------------------------------
        # MICRO AUROC / AUPRC
        # ----------------------------------------------------

        pooled_targets = np.concatenate(
            all_targets
        )

        pooled_probs = np.concatenate(
            all_probs
        )

        micro_auroc = float(
            roc_auc_score(
                pooled_targets,
                pooled_probs
            )
        )

        micro_auprc = float(
            average_precision_score(
                pooled_targets,
                pooled_probs
            )
        )

        # ----------------------------------------------------
        # Print final results
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("TFBindFormer TEST RESULTS")
        print("=" * 70)

        print(
            f"Total tasks           : {num_tasks}"
        )

        print(
            f"Valid macro tasks     : {n_valid}"
        )

        print(
            f"Excluded tasks        : {n_excluded}"
        )

        print("-" * 70)

        print(
            f"Micro AUROC           : {micro_auroc:.6f}"
        )

        print(
            f"Micro AUPRC           : {micro_auprc:.6f}"
        )

        print("-" * 70)

        print(
            f"Macro AUROC           : {macro_auroc:.6f}"
        )

        print(
            f"Macro AUPRC           : {macro_auprc:.6f}"
        )

        print("-" * 70)

        print(
            f"Macro AUROC SD        : {macro_auroc_std:.6f}"
        )

        print(
            f"Macro AUPRC SD        : {macro_auprc_std:.6f}"
        )

        print(
            f"Macro AUROC Median    : {macro_auroc_median:.6f}"
        )

        print(
            f"Macro AUPRC Median    : {macro_auprc_median:.6f}"
        )

        print("-" * 70)

        print(
            f"AUROC Q25             : {auroc_q25:.6f}"
        )

        print(
            f"AUROC Q75             : {auroc_q75:.6f}"
        )

        print(
            f"AUPRC Q25             : {auprc_q25:.6f}"
        )

        print(
            f"AUPRC Q75             : {auprc_q75:.6f}"
        )

        print("=" * 70 + "\n")

        # ----------------------------------------------------
        # Save summary as JSON
        # ----------------------------------------------------

        summary = {

            "total_tasks": int(num_tasks),

            "valid_macro_tasks": int(n_valid),

            "excluded_tasks": int(n_excluded),

            "micro_auroc": micro_auroc,

            "micro_auprc": micro_auprc,

            "macro_auroc": macro_auroc,

            "macro_auprc": macro_auprc,

            "macro_auroc_std": macro_auroc_std,

            "macro_auprc_std": macro_auprc_std,

            "macro_auroc_median": macro_auroc_median,

            "macro_auprc_median": macro_auprc_median,

            "auroc_q25": auroc_q25,

            "auroc_q75": auroc_q75,

            "auprc_q25": auprc_q25,

            "auprc_q75": auprc_q75,

        }

        summary_file = os.path.join(
            self.output_dir,
            "eval_metrics_summary.json"
        )

        with open(summary_file, "w") as f:

            json.dump(
                summary,
                f,
                indent=4
            )

        # ----------------------------------------------------
        # Save text summary
        # ----------------------------------------------------

        summary_txt = os.path.join(
            self.output_dir,
            "eval_metrics_summary.txt"
        )

        with open(summary_txt, "w") as f:

            for key, value in summary.items():

                f.write(
                    f"{key}: {value}\n"
                )

        # ----------------------------------------------------
        # Optional W&B logging
        # ----------------------------------------------------

        if (
            trainer.logger is not None
            and hasattr(
                trainer.logger,
                "experiment"
            )
        ):

            try:

                trainer.logger.log_metrics({

                    "test/micro_auroc": micro_auroc,

                    "test/micro_auprc": micro_auprc,

                    "test/macro_auroc": macro_auroc,

                    "test/macro_auprc": macro_auprc,

                    "test/macro_auroc_std": macro_auroc_std,

                    "test/macro_auprc_std": macro_auprc_std,

                })

            except Exception as e:

                print(
                    "[WARN] W&B metric logging failed:",
                    e
                )

        # ----------------------------------------------------
        # Print output locations
        # ----------------------------------------------------

        print("[INFO] Saved per-task metrics:")
        print(per_task_file)

        print("\n[INFO] Saved metric summary:")
        print(summary_file)

        print("\n[INFO] Saved text summary:")
        print(summary_txt)

        # ----------------------------------------------------
        # Release CPU memory
        # ----------------------------------------------------

        self.buffers.clear()


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    pl.seed_everything(
        42,
        workers=True
    )

    torch.set_float32_matmul_precision(
        "medium"
    )

    # ========================================================
    # CREATE ALL OUTPUT DIRECTORIES HERE
    # ========================================================

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    metrics_data_dir = os.path.join(
        args.output_dir,
        "metrics_data"
    )

    results_dir = os.path.join(
        args.output_dir,
        "eval_results"
    )

    os.makedirs(
        metrics_data_dir,
        exist_ok=True
    )

    os.makedirs(
        results_dir,
        exist_ok=True
    )

    print("\n========================================")
    print("OUTPUT DIRECTORIES")
    print("========================================")

    print("Output directory:", args.output_dir)

    print("Metrics data:", metrics_data_dir)

    print("Evaluation results:", results_dir)

    # ========================================================
    # LOAD TEST DATASET
    # ========================================================

    print("\n[INFO] Loading test dataset...")

    test_dna = np.load(
        args.test_dna_npy,
        mmap_mode="r"
    )

    test_labels = np.load(
        args.test_labels_npy,
        mmap_mode="r"
    )

    print(
        "[INFO] test_dna:",
        test_dna.shape
    )

    print(
        "[INFO] test_labels:",
        test_labels.shape
    )

    # ========================================================
    # LOAD METADATA
    # ========================================================

    print("\n[INFO] Loading metadata...")

    meta = pd.read_csv(
        args.test_metadata_tsv,
        sep="\t"
    )

    meta.columns = [
        c.strip()
        for c in meta.columns
    ]

    tf_col = "TF/DNase/HistoneMark"

    if tf_col not in meta.columns:

        raise ValueError(
            f"Metadata must contain column: {tf_col}"
        )

    tf_names = meta[tf_col].tolist()

    num_tasks = test_labels.shape[1]

    if num_tasks != len(tf_names):

        raise ValueError(
            f"test_labels contains {num_tasks} tasks, "
            f"but metadata contains {len(tf_names)} rows."
        )

    print(
        "[INFO] Number of prediction tasks:",
        num_tasks
    )

    print(
        "[INFO] Number of unique TF names:",
        len(set(tf_names))
    )

    # ========================================================
    # LOAD FIXED TF EMBEDDINGS
    # ========================================================

    print("\n[INFO] Loading fixed TF embeddings...")

    fixed_tf_embs = torch.load(
        args.fixed_tf_embs_pt,
        map_location="cpu",
        weights_only=False
    )

    fixed_tf_masks = torch.load(
        args.fixed_tf_masks_pt,
        map_location="cpu",
        weights_only=False
    )

    print(
        "[INFO] fixed_tf_embs:",
        fixed_tf_embs.shape,
        fixed_tf_embs.dtype
    )

    print(
        "[INFO] fixed_tf_masks:",
        fixed_tf_masks.shape,
        fixed_tf_masks.dtype
    )

    if fixed_tf_embs.shape[0] != num_tasks:

        raise ValueError(
            "Number of fixed TF embeddings "
            "does not match number of tasks."
        )

    if fixed_tf_masks.shape[0] != num_tasks:

        raise ValueError(
            "Number of TF masks "
            "does not match number of tasks."
        )

    # ========================================================
    # LOAD CELL-TYPE IDS
    # ========================================================

    cell_type_ids, fallback_num_cell_types = (
        load_cell_type_ids(
            args=args,
            meta=meta,
            test_labels=test_labels
        )
    )

    if args.use_cell_type:

        num_cell_types = (
            get_num_cell_types_from_checkpoint(
                args.ckpt_path,
                fallback_num_cell_types
            )
        )

        if int(cell_type_ids.max()) >= num_cell_types:

            raise ValueError(
                "Test cell_type_id exceeds the "
                "checkpoint embedding table size."
            )

    else:

        num_cell_types = 0

    # ========================================================
    # PREPARE DATAMODULE
    # ========================================================

    print("\n[INFO] Preparing DataModule...")

    dm = TFBindDataModule(

        test_dna=test_dna,

        test_labels=test_labels,

        cell_type_ids=cell_type_ids,

        test_pairs_file=args.test_pairs_file,

        batch_size=args.batch_size,

        num_workers=args.num_workers,

    )

    dm.setup(
        stage="test"
    )

    # ========================================================
    # LOAD MODEL CHECKPOINT
    # ========================================================

    print("\n[INFO] Loading model checkpoint...")

    print(args.ckpt_path)

    model = LitDNABindingModel.load_from_checkpoint(

        args.ckpt_path,

        protein_in_dim=args.protein_in_dim,

        use_cell_type=args.use_cell_type,

        num_cell_types=num_cell_types,

        cell_type_dim=args.cell_type_dim,

        fixed_tf_embs=fixed_tf_embs,

        fixed_tf_masks=fixed_tf_masks,

    )

    model.eval()

    # ========================================================
    # PASS OUTPUT DIRECTORIES TO MODEL
    # ========================================================

    model.eval_metrics_data_dir = metrics_data_dir

    model.eval_results_dir = results_dir

    # ========================================================
    # PRINT AND SAVE EXACT MODEL PARAMETERS
    # ========================================================

    parameter_summary = save_parameter_breakdown(
        model,
        args.output_dir
    )

    # ========================================================
    # WANDB LOGGER
    # ========================================================

    wandb_logger = None

    if args.wandb_project:

        wandb_logger = WandbLogger(

            project=args.wandb_project,

            name=args.run_name,

            save_dir=args.output_dir,

            log_model=False,

        )

    # ========================================================
    # MACRO EVALUATION CALLBACK
    # ========================================================

    macro_callback = PerTaskMetricsCallback(

        task_names=tf_names,

        output_dir=args.output_dir,

    )

    # ========================================================
    # TRAINER
    # ========================================================

    trainer = pl.Trainer(

        accelerator=(
            "gpu"
            if torch.cuda.is_available()
            else "cpu"
        ),

        devices=1,

        precision=args.precision,

        logger=wandb_logger,

        enable_progress_bar=True,

        callbacks=[

            TQDMProgressBar(
                refresh_rate=500
            ),

            macro_callback,

        ],

        default_root_dir=args.output_dir,

        enable_checkpointing=False,

    )

    # ========================================================
    # RUN TEST EVALUATION
    # ========================================================

    print("\n========================================")
    print("RUNNING TFBINDFORMER TEST EVALUATION")
    print("========================================")

    trainer.test(

        model=model,

        datamodule=dm,

        ckpt_path=None

    )

    # ========================================================
    # FINISHED
    # ========================================================

    print("\n========================================")
    print("TEST EVALUATION COMPLETE")
    print("========================================")

    print(
        "Results saved to:",
        args.output_dir
    )

    print("\nGenerated files:")

    print("  eval_metrics_summary.json")
    print("  eval_metrics_summary.txt")
    print("  per_task_metrics.csv")
    print("  parameter_summary.json")
    print("  parameter_breakdown.csv")

    print("\nExact parameter counts:")

    print(
        "  Total:",
        f"{parameter_summary['total_parameters']:,}"
    )

    print(
        "  Trainable:",
        f"{parameter_summary['trainable_parameters']:,}"
    )

    print(
        "  Non-trainable:",
        f"{parameter_summary['non_trainable_parameters']:,}"
    )

    print("========================================\n")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()







'''
# mkdir -p /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42/macro_results

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup python eval_seentf.py \
  --ckpt_path /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42/ckpts/epoch=16-val/pr_auc=0.5694-val/loss=0.1102.ckpt \
  --test_dna_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/seenTFout_forwardOnly/test_data.npy \
  --test_labels_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/seenTFout_forwardOnly/test_labels.npy \
  --test_metadata_tsv /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/cell_type_only/seen_metadata_tfbs_with_celltype.tsv \
  --fixed_tf_embs_pt /bml/ping/tfbind_review/tfbind_forwardAndReverse/tf_embeddings/fixed_length_200/seentf/fixed_tf_embs.pt \
  --fixed_tf_masks_pt /bml/ping/tfbind_review/tfbind_forwardAndReverse/tf_embeddings/fixed_length_200/seentf/fixed_tf_masks.pt \
  --test_pairs_file "/bml/ping/tfbind_review/tfbind_forwardAndReverse/cached_pairs/seed42/seentf/test_pairs_neg1.0_seed42.npy" \
  --use_cell_type \
  --cell_type_dim 16 \
  --cell_type_ids_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/cell_type_only/seen_cell_type_ids.npy \
  --protein_in_dim 1024 \
  --batch_size 1024 \
  --num_workers 6 \
  --precision 16-mixed \
  --wandb_project tfbind_eval \
  --run_name eval_seed42_seenTF \
  --output_dir /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42/macro_results \
  > /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42/macro_results/eval_seed42_macro.log 2>&1 &

'''


