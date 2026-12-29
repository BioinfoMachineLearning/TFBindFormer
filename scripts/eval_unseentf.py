#!/usr/bin/env python3
"""
Test TF-DNA Binding Predictor

Supports evaluation with optional cell-type embeddings.
Use --use_cell_type only for checkpoints trained with cell-type embeddings.
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl

from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import TQDMProgressBar

# append project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import TFBindDataModule
from src.model import LitDNABindingModel


############################################
# ARGUMENT PARSER
############################################
def parse_args():
    parser = argparse.ArgumentParser(description="Test GLOBAL TF-DNA Binding Predictor")

    parser.add_argument("--test_dna_npy", type=str, required=True)
    parser.add_argument("--test_labels_npy", type=str, required=True)
    parser.add_argument("--test_metadata_tsv", type=str, required=True)

    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--precision", type=str, default="16-mixed")

    parser.add_argument("--ckpt_path", type=str, required=True)

    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--run_name", type=str, default="tfbind-global-test")
    parser.add_argument("--output_dir", type=str, default="./eval_out")
    
    parser.add_argument("--fixed_tf_embs_pt", type=str, required=True)
    parser.add_argument("--fixed_tf_masks_pt", type=str, required=True)
    parser.add_argument("--test_pairs_file", type=str, required=True)
    parser.add_argument("--protein_in_dim", type=int, default=1024)

    # --------------------------------------------------------
    # Cell-type embedding options
    # --------------------------------------------------------
    parser.add_argument(
        "--use_cell_type",
        action="store_true",
        help="Use cell-type embeddings. Only enable this for checkpoints trained with cell-type embeddings.",
    )
    parser.add_argument(
        "--cell_type_dim",
        type=int,
        default=16,
        help="Cell-type embedding dimension used during training.",
    )
    parser.add_argument(
        "--cell_type_ids_npy",
        type=str,
        default=None,
        help="Optional .npy file containing task-level cell_type_id values aligned with label columns.",
    )

    return parser.parse_args()


def load_cell_type_ids(args, meta, test_labels):
    """
    Load task-level cell type IDs.

    The returned array must have shape:
        (num_tasks,)

    and must align with the label matrix columns:
        test_labels.shape[1]
    """
    if not args.use_cell_type:
        print("[INFO] Not using cell-type embeddings.")
        return None, 0

    if args.cell_type_ids_npy is not None:
        print(f"[INFO] Loading cell_type_ids from: {args.cell_type_ids_npy}")
        cell_type_ids = np.load(args.cell_type_ids_npy).astype(np.int64)
    else:
        print("[INFO] Loading cell_type_ids from metadata.")
        if "cell_type_id" in meta.columns:
            cell_type_ids = meta["cell_type_id"].values.astype(np.int64)
        elif "condition_id" in meta.columns:
            # This is okay if you set condition_id = cell_type_id
            cell_type_ids = meta["condition_id"].values.astype(np.int64)
        else:
            raise ValueError(
                "--use_cell_type was set, but metadata has no 'cell_type_id' "
                "or 'condition_id' column, and --cell_type_ids_npy was not provided."
            )

    assert test_labels.shape[1] == len(cell_type_ids), (
        f"test_labels has {test_labels.shape[1]} columns, "
        f"but cell_type_ids has {len(cell_type_ids)} values."
    )

    # This is only a fallback. If the checkpoint saved num_cell_types in hparams,
    # we will use that value instead when loading the model.
    num_cell_types = int(cell_type_ids.max()) + 1

    print("[INFO] Using cell-type embeddings.")
    print("[INFO] cell_type_ids shape:", cell_type_ids.shape)
    print("[INFO] fallback num_cell_types:", num_cell_types)

    return cell_type_ids, num_cell_types


def get_num_cell_types_from_checkpoint(ckpt_path, fallback_num_cell_types):
    """
    Prefer the num_cell_types value saved in the training checkpoint.
    """
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        hparams = ckpt.get("hyper_parameters", {})

        if "num_cell_types" in hparams and hparams["num_cell_types"] is not None:
            num_cell_types = int(hparams["num_cell_types"])
            print("[INFO] num_cell_types loaded from checkpoint:", num_cell_types)
            return num_cell_types

    except Exception as e:
        print("[WARN] Could not read num_cell_types from checkpoint:", e)

    print("[INFO] Using fallback num_cell_types:", fallback_num_cell_types)
    return fallback_num_cell_types


############################################
# MAIN
############################################
def main():
    args = parse_args()
    pl.seed_everything(42, workers=True)
    torch.set_float32_matmul_precision("medium")

    os.makedirs(args.output_dir, exist_ok=True)

    print("[INFO] Loading test dataset...")
    test_dna = np.load(args.test_dna_npy, mmap_mode="r")
    test_labels = np.load(args.test_labels_npy, mmap_mode="r")

    print("[INFO] test_dna:", test_dna.shape)
    print("[INFO] test_labels:", test_labels.shape)

    print("[INFO] Loading metadata...")
    meta = pd.read_csv(args.test_metadata_tsv, sep="\t")
    meta.columns = [c.strip() for c in meta.columns]

    tf_col = "TF/DNase/HistoneMark"
    if tf_col not in meta.columns:
        raise ValueError(f"Metadata must contain column: {tf_col}")

    tf_names = meta[tf_col].tolist()

    assert test_labels.shape[1] == len(tf_names), (
        f"test_labels has {test_labels.shape[1]} columns, "
        f"but metadata has {len(tf_names)} rows."
    )

    print("[INFO] Loading fixed TF embeddings...")
    fixed_tf_embs = torch.load(args.fixed_tf_embs_pt, map_location="cpu")
    fixed_tf_masks = torch.load(args.fixed_tf_masks_pt, map_location="cpu")

    print("[INFO] fixed_tf_embs:", fixed_tf_embs.shape, fixed_tf_embs.dtype)
    print("[INFO] fixed_tf_masks:", fixed_tf_masks.shape, fixed_tf_masks.dtype)

    assert fixed_tf_embs.shape[0] == test_labels.shape[1], (
        fixed_tf_embs.shape,
        test_labels.shape,
    )

    assert fixed_tf_masks.shape[0] == test_labels.shape[1], (
        fixed_tf_masks.shape,
        test_labels.shape,
    )

    # --------------------------------------------------------
    # Load task-level cell type IDs
    # --------------------------------------------------------
    cell_type_ids, fallback_num_cell_types = load_cell_type_ids(
        args=args,
        meta=meta,
        test_labels=test_labels,
    )

    if args.use_cell_type:
        num_cell_types = get_num_cell_types_from_checkpoint(
            args.ckpt_path,
            fallback_num_cell_types=fallback_num_cell_types,
        )
    else:
        num_cell_types = 0

    print("[INFO] Preparing DataModule...")
    dm = TFBindDataModule(
        test_dna=test_dna,
        test_labels=test_labels,
        cell_type_ids=cell_type_ids,
        test_pairs_file=args.test_pairs_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    dm.setup(stage="test")

    # ----------------------------
    # Load model checkpoint
    # ----------------------------
    print(f"[INFO] Loading model from: {args.ckpt_path}")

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

    # ----------------------------
    # W&B Logger
    # ----------------------------
    wandb_logger = None
    if args.wandb_project:
        wandb_logger = WandbLogger(
            project=args.wandb_project,
            name=args.run_name,
            save_dir=args.output_dir,
            log_model=False,
        )

    # ----------------------------
    # Trainer
    # ----------------------------
    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision=args.precision,
        logger=wandb_logger,
        enable_progress_bar=True,
        callbacks=[TQDMProgressBar(refresh_rate=500)],
        default_root_dir=args.output_dir,
        enable_checkpointing=False,
    )

    # ----------------------------
    # RUN TEST
    # ----------------------------
    print("\n==============================")
    print(" Running TEST evaluation...")
    print("==============================\n")

    trainer.test(model=model, datamodule=dm, ckpt_path=None)

    print("\n==============================")
    print(" Test Complete!")
    print("==============================\n")


if __name__ == "__main__":
    main()



#eval UnseenTf
'''


mkdir -p /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42_neg0.03_dnaMax/unseenTF_eval

CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup python eval_unseentf.py \
  --ckpt_path /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42_neg0.03_dnaMax/epoch=16-val/pr_auc=0.5694-val/loss=0.1102.ckpt\
  --test_dna_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/unseenTFout_forwardOnly/test_data.npy \
  --test_labels_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/unseenTFout_forwardOnly/test_labels.npy \
  --test_metadata_tsv /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/cell_type_only/unseen_metadata_tfbs_with_celltype.tsv \
  --fixed_tf_embs_pt /bml/ping/tfbind_review/tfbind_forwardAndReverse/tf_embeddings/fixed_length_200/unseentf/fixed_tf_embs.pt \
  --fixed_tf_masks_pt /bml/ping/tfbind_review/tfbind_forwardAndReverse/tf_embeddings/fixed_length_200/unseentf/fixed_tf_masks.pt \
  --test_pairs_file /bml/ping/tfbind_review/tfbind_forwardAndReverse/cached_pairs/seed42_neg0.03/unseentf/test_pairs_neg1.0_seed42.npy \
  --use_cell_type \
  --cell_type_dim 16 \
  --cell_type_ids_npy /bml/ping/tfbind_review/tfbind_forwardAndReverse/build_data/cell_type_only/unseen_cell_type_ids.npy \
  --protein_in_dim 1024 \
  --batch_size 1024 \
  --num_workers 6 \
  --precision 16-mixed \
  --wandb_project tfbind_eval_MaxPool \
  --run_name eval_seed42_neg0.03_unseenTF \
  --output_dir /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42_neg0.03_dnaMax/unseenTF_eval \
  > /bml/ping/tfbind_review/tfbind_forwardAndReverse/dnaMax/results/seed42_neg0.03_dnaMax/unseenTF_eval/eval_seed42_neg0.03.log 2>&1 &
    

'''