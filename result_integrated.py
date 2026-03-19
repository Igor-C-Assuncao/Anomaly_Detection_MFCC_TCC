import os
import csv
import pickle
import argparse
import numpy as np
import subprocess
from itertools import product
from scipy.stats import sem, t


epochs = 50
lrs = [0.001, 0.0001]
disc_lr_ratios = [1, 0.5]
emb_size = [32]
batch_sizes =  [16,32,64,128]
dropouts = [0.1]

# Encoder/decoder (TCN/LSTM) params usados como no WAE_hyperparams.py
encdec_layers = [(4, 3)]  # (n_layers, tcn_kernel)
encdec_hidden_units = [64]

# Discriminador (não usado pelo train_cycles.py, mas mantido para registro)
# disc_layers = [2, 3]
# disc_hidden = [32, 64]                                                                                                                                                                  | 209/693 [00:01<00:03, 135.87cycles/s] 
disc_layers = [2]
disc_hidden = [32]

# Modelo default (usa WAE/train_cycles.py)
# Opções típicas: "lstm_ae" ou "tcn_ae"
model = "lstm_ae"

# Paths fixos do projeto
DATA_DIR = os.path.join("Data", "preprocessed_mimii")
TEMP_DIR = "temp_data"
RESULTS_DIR = "results"


def ensure_dirs():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_all_cycles(machine_type: str, machine_id: str):
    train_path = os.path.join(DATA_DIR, f"{machine_type}_{machine_id}_train_cycles.pkl")
    test_path = os.path.join(DATA_DIR, f"{machine_type}_{machine_id}_test_cycles.pkl")
    test_labels_path = os.path.join(DATA_DIR, f"{machine_type}_{machine_id}_test_labels.pkl")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Treino não encontrado: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Teste não encontrado: {test_path}")
    if not os.path.exists(test_labels_path):
        raise FileNotFoundError(f"Labels de teste não encontrados: {test_labels_path}")

    with open(train_path, "rb") as f:
        all_train_cycles = pickle.load(f)
    with open(test_path, "rb") as f:
        all_test_cycles = pickle.load(f)
    with open(test_labels_path, "rb") as f:
        all_test_labels = pickle.load(f)

    return all_train_cycles, all_test_cycles, all_test_labels


def save_fold_temp(machine_type: str, machine_id: str, train_cycles, test_cycles, test_labels):
    train_tmp_path = os.path.join(TEMP_DIR, f"tmp_{machine_type}_{machine_id}_train.pkl")
    test_tmp_path = os.path.join(TEMP_DIR, f"tmp_{machine_type}_{machine_id}_test.pkl")
    test_labels_tmp_path = os.path.join(TEMP_DIR, f"tmp_{machine_type}_{machine_id}_test_labels.pkl")

    with open(train_tmp_path, "wb") as f:
        pickle.dump(train_cycles, f)
    with open(test_tmp_path, "wb") as f:
        pickle.dump(test_cycles, f)
    with open(test_labels_tmp_path, "wb") as f:
        pickle.dump(test_labels, f)

    return train_tmp_path, test_tmp_path, test_labels_tmp_path


def cleanup_temp(paths):
    for p in paths:
        try:
            if os.path.exists(p):
                os.remove(p)
        except Exception:
            pass


def disc_params_string(n_layers, hidden_units):
    return f"-disc_hidden {hidden_units} -disc_layers {n_layers}"


def enc_dec_params(n_layers, kernel_size, hidden_units):
    # Mantém os mesmos nomes usados no WAE_hyperparams.py
    return f"-n_layers {n_layers} -tcn_kernel {kernel_size} -tcn_hidden {hidden_units}"


def run_training_and_eval(train_cmd: str, results_pkl: str, test_labels_tmp_path: str):
    # Treino
    print(f"[TRAIN] {train_cmd}")
    subprocess.run(train_cmd, shell=True, check=False)

    # Avaliação
    eval_cmd = f"python anomaly_detection.py --results_file {results_pkl} --test_labels_path {test_labels_tmp_path}"
    print(f"[EVAL ] {eval_cmd}")
    subprocess.run(eval_cmd, shell=True, check=False)

    metrics_pkl = results_pkl.replace(".pkl", "_metrics.pkl")
    if not os.path.exists(metrics_pkl):
        return None

    with open(metrics_pkl, "rb") as f:
        metrics = pickle.load(f)
    return metrics


def build_train_cmd(
    feats,
    machine_type,
    machine_id,
    epochs,
    fold,
    embedding_size,
    batch_size,
    dropout,
    lr,
    disc_lr,
    encdec_str,
    disc_str,
):
    # Inclui -fold para que o arquivo de resultados seja consistente por fold
    # train_cycles.py já está preparado para carregar de temp_data (K-fold) e salvar em results/{mt}_{id}_Fold{fold}.pkl
    base = [
        "python",
        "WAE/train_cycles.py",
        "-model",
        model,
        "-encoder",
        "TCN",
        "-decoder",
        "TCN",
        "-embedding",
        str(embedding_size),
        "-epochs",
        str(epochs),
        "-lr",
        str(lr),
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
        "-force-training",
        "-dropout",
        str(dropout),
    ]

    # Passa os params de enc/dec no mesmo formato do script original
    if encdec_str:
        base.extend(encdec_str.split())

    # Adiciona disc_lr e arquitetura do disc (mesmo que não seja consumido pelo train_cycles.py)
    if disc_str:
        base.extend(["-disc_lr", str(disc_lr)])
        base.extend(disc_str.split())

    return " ".join(base)


def write_csv(rows, csv_path):
    if not rows:
        return
    # Cabeçalho estável
    fieldnames = [
        "machine_type",
        "machine_id",
        "epochs",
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
        "roc_auc",
        "f1",
        "accuracy",
        "precision",
        "recall",
    ]
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def write_summary_csv_row(combo_info: dict, csv_path: str):
    """Append one summary line for a hyperparameter combination across folds."""
    fieldnames = [
        "machine_type",
        "machine_id",
        "epochs",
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
        "n_folds",
        # aggregated metrics
        "roc_auc_mean",
        "roc_auc_std",
        "roc_auc_ci_low",
        "roc_auc_ci_high",
        "f1_mean",
        "f1_std",
        "accuracy_mean",
        "accuracy_std",
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
    ]
    write_header = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()
        w.writerow(combo_info)


def grid_search_kfold(
    feats: str,
    machine_type: str,
    machine_id: str,
    n_folds: int,
    max_runs: int = None,
):
    ensure_dirs()

    all_train, all_test, all_test_labels = load_all_cycles(machine_type, machine_id)

    n_train = len(all_train)
    fold_size = n_train // n_folds
    indices = np.arange(n_train)

    csv_out = os.path.join(RESULTS_DIR, f"grid_{machine_type}_{machine_id}.csv")
    csv_summary_out = os.path.join(RESULTS_DIR, f"grid_summary_{machine_type}_{machine_id}.csv")
    total_runs = 0

    # Produto cartesiano da grade
    combos = list(
        product(
            lrs,
            disc_lr_ratios,
            emb_size,
            encdec_layers,
            encdec_hidden_units,
            disc_layers,
            disc_hidden,
            batch_sizes,
            dropouts,
        )
    )

    # Inverte a ordem: itera combos primeiro, depois todos os folds daquele combo
    for (lr, ratio, zdim, (n_layers, tcn_kernel), enc_hidden, d_layers, d_hidden, bsz, dr) in combos:
        rows = []
        for fold in range(n_folds):
            test_idx = (
                indices[fold * fold_size : (fold + 1) * fold_size]
                if fold < n_folds - 1
                else indices[fold * fold_size :]
            )
            train_idx = np.setdiff1d(indices, test_idx)

            train_cycles = [all_train[i] for i in train_idx]
            test_cycles = [all_train[i] for i in test_idx] + list(all_test)
            test_labels = [0] * len(test_idx) + list(all_test_labels)

            train_tmp, test_tmp, test_labels_tmp = save_fold_temp(
                machine_type, machine_id, train_cycles, test_cycles, test_labels
            )
            try:
                if max_runs is not None and total_runs >= max_runs:
                    break

                dl = ratio * lr
                enc_str = enc_dec_params(n_layers, tcn_kernel, enc_hidden)
                disc_str = disc_params_string(d_layers, d_hidden)
                cmd = build_train_cmd(
                    feats,
                    machine_type,
                    machine_id,
                    epochs,
                    fold,
                    zdim,
                    bsz,
                    dr,
                    lr,
                    dl,
                    enc_str,
                    disc_str,
                )

                results_file = os.path.join(
                    RESULTS_DIR, f"{machine_type}_{machine_id}_Fold{fold}.pkl"
                )

                # Log de hiperparâmetros do treinamento
                print(
                    "[HP] "
                    f"mt={machine_type} id={machine_id} \n fold={fold} feats={feats} model={model} \n "
                    f"embedding={zdim} batch_size={bsz} dropout={dr} \n "
                    f"lr={lr} disc_ratio={ratio} disc_lr={dl} \n"
                    f"enc_layers={n_layers} tcn_kernel={tcn_kernel} enc_hidden={enc_hidden} \n "
                    f"disc_layers={d_layers} disc_hidden={d_hidden}"
                )
                print(f"[OUT ] results_file={results_file}")

                metrics = run_training_and_eval(cmd, results_file, test_labels_tmp)
                total_runs += 1

                row = {
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "fold": fold,
                    "feats": feats,
                    "model": model,
                    "embedding": zdim,
                    "batch_size": bsz,
                    "dropout": dr,
                    "lr": lr,
                    "disc_ratio": ratio,
                    "disc_lr": dl,
                    "encdec_layers": n_layers,
                    "tcn_kernel": tcn_kernel,
                    "encdec_hidden": enc_hidden,
                    "disc_layers": d_layers,
                    "disc_hidden": d_hidden,
                    "roc_auc": None,
                    "f1": None,
                    "accuracy": None,
                    "precision": None,
                    "recall": None,
                }

                if metrics is not None:
                    row.update(
                        {
                            "roc_auc": metrics.get("roc_auc"),
                            "f1": metrics.get("f1"),
                            "accuracy": metrics.get("accuracy"),
                            "precision": metrics.get("precision"),
                            "recall": metrics.get("recall"),
                        }
                    )

                # Arredonda métricas por execução para até 3 casas decimais
                for k in ("roc_auc", "f1", "accuracy", "precision", "recall"):
                    if row.get(k) is not None:
                        try:
                            row[k] = round(float(row[k]), 3)
                        except Exception:
                            pass

                rows.append(row)
            finally:
                cleanup_temp([train_tmp, test_tmp, test_labels_tmp])

        # escreve por combinação (linhas individuais por fold)
        write_csv(rows, csv_out)

        # escreve/atualiza a tabela de resumo por combinação (métricas agregadas nos folds)
        roc_aucs = [r["roc_auc"] for r in rows if r.get("roc_auc") is not None]
        f1s = [r["f1"] for r in rows if r.get("f1") is not None]
        accs = [r["accuracy"] for r in rows if r.get("accuracy") is not None]
        precs = [r["precision"] for r in rows if r.get("precision") is not None]
        recs = [r["recall"] for r in rows if r.get("recall") is not None]

        n_ok = len(roc_aucs)
        if n_ok > 0:
            roc_auc_mean = float(np.mean(roc_aucs))
            roc_auc_std = float(np.std(roc_aucs, ddof=1)) if n_ok > 1 else 0.0
            # 95% t-interval
            if n_ok > 1:
                ci_low, ci_high = t.interval(0.95, n_ok - 1, loc=roc_auc_mean, scale=sem(roc_aucs))
            else:
                ci_low = ci_high = roc_auc_mean

            def _mean_std(arr):
                if len(arr) == 0:
                    return None, None
                m = float(np.mean(arr))
                s = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
                return m, s

            f1_mean, f1_std = _mean_std(f1s)
            acc_mean, acc_std = _mean_std(accs)
            prec_mean, prec_std = _mean_std(precs)
            rec_mean, rec_std = _mean_std(recs)

            # Arredonda agregados para até 3 casas decimais
            def r3(x):
                return None if x is None else round(float(x), 3)

            roc_auc_mean = r3(roc_auc_mean)
            roc_auc_std = r3(roc_auc_std)
            ci_low = r3(ci_low)
            ci_high = r3(ci_high)
            f1_mean, f1_std = r3(f1_mean), r3(f1_std)
            acc_mean, acc_std = r3(acc_mean), r3(acc_std)
            prec_mean, prec_std = r3(prec_mean), r3(prec_std)
            rec_mean, rec_std = r3(rec_mean), r3(rec_std)

            # use the first row for hyperparam descriptors (all rows share same HPs)
            r0 = rows[0]
            combo_info = {
                "machine_type": r0["machine_type"],
                "machine_id": r0["machine_id"],
                "feats": r0["feats"],
                "model": r0["model"],
                "embedding": r0.get("embedding"),
                "batch_size": r0.get("batch_size"),
                "dropout": r0.get("dropout"),
                "lr": r0["lr"],
                "disc_ratio": r0["disc_ratio"],
                "disc_lr": r0["disc_lr"],
                "encdec_layers": r0["encdec_layers"],
                "tcn_kernel": r0["tcn_kernel"],
                "encdec_hidden": r0["encdec_hidden"],
                "disc_layers": r0["disc_layers"],
                "disc_hidden": r0["disc_hidden"],
                "n_folds": n_ok,
                "roc_auc_mean": roc_auc_mean,
                "roc_auc_std": roc_auc_std,
                "roc_auc_ci_low": ci_low,
                "roc_auc_ci_high": ci_high,
                "f1_mean": f1_mean,
                "f1_std": f1_std,
                "accuracy_mean": acc_mean,
                "accuracy_std": acc_std,
                "precision_mean": prec_mean,
                "precision_std": prec_std,
                "recall_mean": rec_mean,
                "recall_std": rec_std,
            }
            write_summary_csv_row(combo_info, csv_summary_out)

        # Para respeitar o limite de execuções também fora do loop de folds
        if max_runs is not None and total_runs >= max_runs:
            break

    print(f"Concluído. CSV: {csv_out}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Grid search + K-fold cross-validation para WAE"
    )
    p.add_argument(
        "--feats", default="all", help="analog | digital | all (usa sufixo _feats internamente)"
    )
    p.add_argument("--machine_type", default="slider")
    p.add_argument("--machine_id", default="id_00")
    p.add_argument("--folds", type=int, default=10)
    p.add_argument(
        "--max_runs",
        type=int,
        default=None,
        help="Limita o número total de execuções (debug)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    grid_search_kfold(
        feats=args.feats,
        machine_type=args.machine_type,
        machine_id=args.machine_id,
        n_folds=args.folds,
        max_runs=args.max_runs,
    )