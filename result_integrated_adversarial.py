import os
import sys
import csv
import time
import pickle
import shutil
import argparse
import subprocess
from itertools import product

import numpy as np
from scipy.stats import sem, t
from typing import Optional, List


# Defaults (can be overridden via CLI)
epochs = 50
lrs = [0.001, 0.0001]
disc_lr_ratios = [1.0, 0.5, 0.25]
emb_sizes = [32]
batch_sizes = [128]
dropouts = [0.1]

# Encoder/decoder params (interpreted by your ArgumentParser inside the trainers)
# For TCN, they match WAE_hyperparams.py. For LSTM, n_layers is reused and tcn_hidden can serve as hidden size.
encdec_layers = [(3, 3), (4, 3), (5, 3)]  # (n_layers, tcn_kernel)
encdec_hidden_units = [64]

# Discriminator params
disc_layers = [2]
disc_hidden = [32]

# Adversarial specific
waereg_default = 10


# Project paths
DATA_DIR = os.path.join("Data", "preprocessed_mimii")
TEMP_DIR = "temp_data"
RESULTS_DIR = "results"
GRID_DIR = "results_grid"


def ensure_dirs():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(GRID_DIR, exist_ok=True)


def _paths_for(mt: str, mid: str):
    return (
        os.path.join(DATA_DIR, f"{mt}_{mid}_train_cycles.pkl"),
        os.path.join(DATA_DIR, f"{mt}_{mid}_test_cycles.pkl"),
        os.path.join(DATA_DIR, f"{mt}_{mid}_test_labels.pkl"),
    )


def load_all_cycles(machine_type: str, machine_id: str):
    train_path, test_path, test_labels_path = _paths_for(machine_type, machine_id)

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Missing train cycles: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Missing test cycles: {test_path}")
    if not os.path.exists(test_labels_path):
        raise FileNotFoundError(f"Missing test labels: {test_labels_path}")

    with open(train_path, "rb") as f:
        all_train_cycles = pickle.load(f)
    with open(test_path, "rb") as f:
        all_test_cycles = pickle.load(f)
    with open(test_labels_path, "rb") as f:
        all_test_labels = pickle.load(f)

    return all_train_cycles, all_test_cycles, all_test_labels


def save_temp_fold(mt: str, mid: str, train_cycles, test_cycles, test_labels):
    train_tmp = os.path.join(TEMP_DIR, f"tmp_{mt}_{mid}_train.pkl")
    test_tmp = os.path.join(TEMP_DIR, f"tmp_{mt}_{mid}_test.pkl")
    test_labels_tmp = os.path.join(TEMP_DIR, f"tmp_{mt}_{mid}_test_labels.pkl")
    with open(train_tmp, "wb") as f:
        pickle.dump(train_cycles, f)
    with open(test_tmp, "wb") as f:
        pickle.dump(test_cycles, f)
    with open(test_labels_tmp, "wb") as f:
        pickle.dump(test_labels, f)
    return train_tmp, test_tmp, test_labels_tmp


def swap_preprocessed_for_fold(mt: str, mid: str, train_tmp: str, test_tmp: str, test_labels_tmp: str):
    std_train, std_test, std_labels = _paths_for(mt, mid)
    backups = []
    for std_path in (std_train, std_test, std_labels):
        if os.path.exists(std_path):
            bk = std_path + ".bak"
            if os.path.exists(bk):
                os.remove(bk)
            os.replace(std_path, bk)
            backups.append((std_path, bk))
    shutil.copy2(train_tmp, std_train)
    shutil.copy2(test_tmp, std_test)
    shutil.copy2(test_labels_tmp, std_labels)
    return backups


def restore_preprocessed(backups):
    for std_path, bk in backups:
        try:
            if os.path.exists(std_path):
                os.remove(std_path)
            if os.path.exists(bk):
                os.replace(bk, std_path)
        except Exception:
            pass


def cleanup_temp(paths):
    for p in paths:
        try:
            if p and os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


def disc_params_string(n_layers: int, hidden_units: int):
    return f"-disc_hidden {hidden_units} -disc_layers {n_layers}"


def enc_dec_params(n_layers: int, kernel_size: int, hidden_units: int):
    return f"-n_layers {n_layers} -tcn_kernel {kernel_size} -tcn_hidden {hidden_units}"


def build_train_cmd(
    feats: str,
    machine_type: str,
    machine_id: str,
    fold: int,
    embedding_size: int,
    batch_size: int,
    dropout: float,
    lr: float,
    disc_lr: float,
    encdec_str: str,
    disc_str: str,
    model: str,
    waereg: int,
    extra_flags: Optional[List[str]] = None,
):
    # Choose backbone from model
    backbone = "TCN" if ("TCN" in model or model == "ConvDiscriminator_TCN") else "LSTM"

    base = [
        sys.executable,
        os.path.join("WAE", "train_cycles_adversarial_new.py"),
        "-model",
        model,
        "-encoder",
        "TCN",
        "-decoder",
        "TCN",
        "-use_discriminator",
        "-embedding",
        str(embedding_size),
        "-epochs",
        str(epochs),
        "-lr",
        str(lr),
        "-disc_lr",
        str(disc_lr),
        "-batch_size",
        str(batch_size),
        "-feats",
        feats,
        "-machine_type",
        machine_type,
        "-machine_id",
        machine_id,
        "-fold",
        str(fold),
        "-WAEreg",
        str(waereg),
        "-force-training",
        "-dropout",
        str(dropout),
    ]
    if encdec_str:
        base.extend(encdec_str.split())
    if disc_str:
        base.extend(disc_str.split())
    if extra_flags:
        base.extend(extra_flags)

    # Join for printing/logging; subprocess can take the list directly for safety
    return base


def run_training_and_eval(cmd_list: List[str], results_pkl: str, test_labels_tmp_path: str):
    print("[TRAIN]", " ".join(cmd_list))
    start = time.time()
    try:
        # Use text streams to surface trainer logs in the terminal
        subprocess.run(cmd_list, check=False)
    except Exception as e:
        print(f"[ERR] Trainer failed: {e}")
    dur = time.time() - start
    # After training, run evaluation like result_integrated
    eval_cmd = [
        sys.executable,
        "anomaly_detectionAdversarial.py",
        "--results_file",
        results_pkl,
        "--test_labels_path",
        test_labels_tmp_path,
    ]
    print("[EVAL ]", " ".join(eval_cmd))
    try:
        subprocess.run(eval_cmd, check=False)
    except Exception as e:
        print(f"[ERR] Eval failed: {e}")

    metrics = None
    metrics_pkl = results_pkl.replace(".pkl", "_metrics.pkl")
    if os.path.exists(metrics_pkl):
        try:
            with open(metrics_pkl, "rb") as f:
                metrics = pickle.load(f)
        except Exception as e:
            print(f"[WARN] Could not read metrics {metrics_pkl}: {e}")
    return metrics, dur


def write_csv(rows, csv_path):
    if not rows:
        return
    fieldnames = [
        "machine_type",
        "machine_id",
        "fold",
        "feats",
        "model",
        "embedding",
        "batch_size",
        "dropout",
        "lr",
        "disc_ratio",
        "disc_lr",
        "encdec_layers",
        "tcn_kernel",
        "encdec_hidden",
        "disc_layers",
        "disc_hidden",
        "waereg",
        "roc_auc",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "train_seconds",
    ]
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def grid_search_kfold(
    feats: str,
    machine_type: str,
    machine_id: str,
    n_folds: int,
    discriminator_model: str,
    waereg: int,
    max_runs: int | None = None,
):
    ensure_dirs()

    all_train_cycles, all_test_cycles, all_test_labels = load_all_cycles(
        machine_type, machine_id
    )

    n_train = len(all_train_cycles)
    fold_size = 0 if n_folds < 2 else max(1, n_train // n_folds)
    indices = np.arange(n_train)

    # Per-fold and summary CSVs (align naming to user's request)
    csv_per_fold = os.path.join(
        RESULTS_DIR, f"grid_adversarial_{machine_type}_{machine_id}.csv"
    )
    csv_summary = os.path.join(
        RESULTS_DIR, f"grid_summary_adversarial_{machine_type}_{machine_id}.csv"
    )

    total_runs = 0
    # Iterate over hyperparameter combinations; summarize after each combo

    for (
        zdim,
        bsz,
        dr,
        lr,
        ratio,
        (n_layers, tcn_kernel),
        enc_hidden,
        d_layers,
        d_hidden,
    ) in product(
        emb_sizes,
        batch_sizes,
        dropouts,
        lrs,
        disc_lr_ratios,
        encdec_layers,
        encdec_hidden_units,
        disc_layers,
        disc_hidden,
    ):
        dl = lr * ratio
        enc_str = enc_dec_params(n_layers, tcn_kernel, enc_hidden)
        disc_str = disc_params_string(d_layers, d_hidden)
        rows = []
        for fold in range(n_folds):
            if n_folds < 2:
                test_idx = np.array([], dtype=int)
                train_idx = indices
            else:
                test_idx = (
                    indices[fold * fold_size : (fold + 1) * fold_size]
                    if fold < n_folds - 1
                    else indices[fold * fold_size :]
                )
                train_idx = np.setdiff1d(indices, test_idx)

            train_cycles = [all_train_cycles[i] for i in train_idx]
            # evaluation pool = holdout from train + provided test set
            fold_holdout = [all_train_cycles[i] for i in test_idx]
            test_cycles = fold_holdout + list(all_test_cycles)
            test_labels = [0] * len(fold_holdout) + list(all_test_labels)

            train_tmp, test_tmp, test_labels_tmp = save_temp_fold(
                machine_type, machine_id, train_cycles, test_cycles, test_labels
            )

            # Trainer output (then anomaly_detection will create *_metrics.pkl)
            results_pkl = os.path.join(
            RESULTS_DIR, f"{machine_type}_{machine_id}_Fold{fold}.pkl"
                )

            backups = None
            try:
                backups = swap_preprocessed_for_fold(
                    machine_type, machine_id, train_tmp, test_tmp, test_labels_tmp
                )

                cmd = build_train_cmd(
                    feats=feats,
                    machine_type=machine_type,
                    machine_id=machine_id,
                    fold=fold,
                    embedding_size=zdim,
                    batch_size=bsz,
                    dropout=dr,
                    lr=lr,
                    disc_lr=dl,
                    encdec_str=enc_str,
                    disc_str=disc_str,
                    model=discriminator_model,
                    waereg=waereg,
                )

                print(
                    f"[HP] mt={machine_type} id={machine_id} fold={fold} model={discriminator_model}\n"
                    f"     emb={zdim} bsz={bsz} dr={dr} lr={lr} disc_lr={dl} ratio={ratio}\n"
                    f"     enc(n={n_layers}, k={tcn_kernel}, h={enc_hidden}) disc(n={d_layers}, h={d_hidden}) WAEreg={waereg}"
                )

                metrics, dur = run_training_and_eval(cmd, results_pkl, test_labels_tmp)

                row = {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "fold": fold,
                    "feats": feats,
                    "model": discriminator_model,
                    "embedding": zdim,
                    "batch_size": bsz,
                    "dropout": dr,
                    "lr": lr,
                    "disc_lr": dl,
                    "disc_ratio": ratio,
                    "encdec_layers": n_layers,
                    "tcn_kernel": tcn_kernel,
                    "encdec_hidden": enc_hidden,
                    "disc_layers": d_layers,
                    "disc_hidden": d_hidden,
                    "waereg": waereg,
                    "train_seconds": round(dur, 2),
                    "roc_auc": None,
                    "f1": None,
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                }
                if metrics and isinstance(metrics, dict):
                    for k in ("roc_auc", "f1", "accuracy", "precision", "recall"):
                        if k in metrics:
                            try:
                                row[k] = round(float(metrics[k]), 3)
                            except Exception:
                                row[k] = metrics[k]

                # Print per-fold metrics like result_integrated
                if row["roc_auc"] is not None:
                    print(
                        f"[FOLD {fold}] ROC-AUC={row['roc_auc']:.3f} F1={row['f1']:.3f} "
                        f"ACC={row['accuracy']:.3f} PREC={row['precision']:.3f} REC={row['recall']:.3f}"
                    )
                else:
                    print(f"[FOLD {fold}] Metrics not available; check trainer outputs.")

                # Append this fold to per-fold CSV immediately
                write_csv([row], csv_per_fold)
                rows.append(row)
                total_runs += 1
                if max_runs is not None and total_runs >= max_runs:
                    break
            finally:
                if backups is not None:
                    restore_preprocessed(backups)
                cleanup_temp([train_tmp, test_tmp, test_labels_tmp])
        # Write summary row for this hyperparam combo
        if rows:
            roc_aucs = [r["roc_auc"] for r in rows if r.get("roc_auc") is not None]
            n_ok = len(roc_aucs)
            if n_ok > 0:
                mu = float(np.mean(roc_aucs))
                sd = float(np.std(roc_aucs, ddof=1)) if n_ok > 1 else 0.0
                if n_ok > 1:
                    ci_low, ci_high = t.interval(0.95, n_ok - 1, loc=mu, scale=sem(roc_aucs))
                else:
                    ci_low = ci_high = mu
                # helper
                def _agg(key):
                    vals = [r[key] for r in rows if r.get(key) is not None]
                    if not vals:
                        return None, None
                    m = float(np.mean(vals))
                    s = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    return m, s
                f1_m, f1_s = _agg("f1")
                acc_m, acc_s = _agg("accuracy")
                prec_m, prec_s = _agg("precision")
                rec_m, rec_s = _agg("recall")
                # round to 3 decimals
                r3 = lambda x: None if x is None else round(float(x), 3)
                summary = {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "feats": feats,
                    "model": discriminator_model,
                    "embedding": rows[0]["embedding"],
                    "batch_size": rows[0]["batch_size"],
                    "dropout": rows[0]["dropout"],
                    "lr": rows[0]["lr"],
                    "disc_ratio": rows[0]["disc_ratio"],
                    "disc_lr": rows[0]["disc_lr"],
                    "encdec_layers": rows[0]["encdec_layers"],
                    "tcn_kernel": rows[0]["tcn_kernel"],
                    "encdec_hidden": rows[0]["encdec_hidden"],
                    "disc_layers": rows[0]["disc_layers"],
                    "disc_hidden": rows[0]["disc_hidden"],
                    "waereg": rows[0]["waereg"],
                    "n_folds": n_ok,
                    "roc_auc_mean": r3(mu),
                    "roc_auc_std": r3(sd),
                    "roc_auc_ci_low": r3(ci_low),
                    "roc_auc_ci_high": r3(ci_high),
                    "f1_mean": r3(f1_m),
                    "f1_std": r3(f1_s),
                    "accuracy_mean": r3(acc_m),
                    "accuracy_std": r3(acc_s),
                    "precision_mean": r3(prec_m),
                    "precision_std": r3(prec_s),
                    "recall_mean": r3(rec_m),
                    "recall_std": r3(rec_s),
                }
                # persist summary after each combo
                summary_fields = [
                    "machine_type","machine_id","feats","model","embedding","batch_size","dropout","lr","disc_ratio","disc_lr",
                    "encdec_layers","tcn_kernel","encdec_hidden","disc_layers","disc_hidden","waereg","n_folds",
                    "roc_auc_mean","roc_auc_std","roc_auc_ci_low","roc_auc_ci_high",
                    "f1_mean","f1_std","accuracy_mean","accuracy_std","precision_mean","precision_std","recall_mean","recall_std"
                ]
                exists = os.path.exists(csv_summary)
                with open(csv_summary, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=summary_fields)
                    if not exists:
                        w.writeheader()
                    w.writerow(summary)
                print(
                    f"[SUM] {discriminator_model} emb={rows[0]['embedding']} bsz={rows[0]['batch_size']} lr={rows[0]['lr']} -> "
                    f"ROC-AUC {summary['roc_auc_mean']:.3f} ± {summary['roc_auc_std']:.3f}"
                )


def parse_args():
    p = argparse.ArgumentParser(
        description="Grid search + K-fold cross-validation for adversarial trainers"
    )
    p.add_argument("--feats", default="all", help="Feature set: analog | digital | all")
    p.add_argument("--machine_type", default="slider")
    p.add_argument("--machine_id", default="id_00")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument(
        "--model",
        choices=["LSTMDiscriminator", "ConvDiscriminator_TCN"],
        default="LSTMDiscriminator",
        help="Choose discriminator + encoder/decoder backbone",
    )
    p.add_argument("--waereg", type=int, default=waereg_default)
    p.add_argument("--max_runs", type=int, default=None)

    # Optional overrides for grids
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--emb", type=int, nargs="*", default=emb_sizes)
    p.add_argument("--bsz", type=int, nargs="*", default=batch_sizes)
    p.add_argument("--lr", type=float, nargs="*", default=lrs)
    p.add_argument("--disc_ratio", type=float, nargs="*", default=disc_lr_ratios)
    p.add_argument("--dropout", type=float, nargs="*", default=dropouts)
    p.add_argument("--enc_layers", type=int, nargs="*", default=[e[0] for e in encdec_layers])
    p.add_argument("--tcn_kernel", type=int, nargs="*", default=[e[1] for e in encdec_layers])
    p.add_argument("--enc_hidden", type=int, nargs="*", default=encdec_hidden_units)
    p.add_argument("--disc_layers", type=int, nargs="*", default=disc_layers)
    p.add_argument("--disc_hidden", type=int, nargs="*", default=disc_hidden)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # override globals used in build_train_cmd
    epochs = args.epochs
    emb_sizes = args.emb
    batch_sizes = args.bsz
    lrs = args.lr
    disc_lr_ratios = args.disc_ratio
    dropouts = args.dropout
    # pair enc_layers with kernels; if lengths mismatch, use the cartesian product later via product()
    encdec_layers = list(zip(args.enc_layers, args.tcn_kernel))
    encdec_hidden_units = args.enc_hidden
    disc_layers = args.disc_layers
    disc_hidden = args.disc_hidden

    grid_search_kfold(
        feats=args.feats,
        machine_type=args.machine_type,
        machine_id=args.machine_id,
        n_folds=args.folds,
        discriminator_model=args.model,
        waereg=args.waereg,
        max_runs=args.max_runs,
    )
