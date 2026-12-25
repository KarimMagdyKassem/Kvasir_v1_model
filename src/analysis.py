"""Result tables built from the finished runs."""
import numpy as np
import pandas as pd

from . import config as C
from .experiments import _score, best_variant, bonus_runs, cv_runs, tuning_runs
from .train import run


def load_npz(cfg):
    return np.load(C.RUNS_DIR / f"{cfg.name}.npz")


def tuning_table(model):
    rows = []
    for factor, runs in tuning_runs(model).items():
        for value, cfg in runs:
            r = run(cfg)
            kept = r["history"][r["kept_epoch"] - 1]
            rows.append({
                "factor": factor, "value": "off" if value is None else f"{value:g}",
                "batch": cfg.batch_size, "lr": f"{cfg.lr:g}", "max epochs": cfg.epochs, "epochs run": r["epochs_run"],
                "kept epoch": r["kept_epoch"], "train_accuracy": kept["train_acc"], "val_accuracy": r["val"]["accuracy"],
                "val_loss": kept["val_loss"], "val_f1": r["val"]["f1"], "seconds": round(r["seconds"]),
            })
    return pd.DataFrame(rows)


def bonus_scores(model, part="test", metric="accuracy"):
    return {v: [run(c)[part][metric] for c in cfgs] for v, cfgs in bonus_runs(model).items()}


def bonus_table(model):
    rows = []
    for v, cfgs in bonus_runs(model).items():
        rs = [run(c) for c in cfgs]
        row = {"variant": v}
        for part, m in (("val", "accuracy"), ("test", "accuracy"), ("test", "f1")):
            s = np.array([r[part][m] for r in rs])
            row[f"{part} {m}"], row[f"{part} {m} sd"] = s.mean(), s.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def final_config(model):
    """The final model: best variant, seed with the best validation accuracy (a tie is decided by the validation loss)."""
    return min(bonus_runs(model)[best_variant(model)], key=_score)


def baseline_config(model):
    """Baseline trained with the same seed as the final model."""
    seed = final_config(model).seed
    return next(c for c in bonus_runs(model)["baseline"] if c.seed == seed)


def cv_table(model):
    """Mean and spread over the 5 folds."""
    rows = []
    for v, cfgs in cv_runs(model).items():
        acc = np.array([run(c)["val"]["accuracy"] for c in cfgs])
        f1 = np.array([run(c)["val"]["f1"] for c in cfgs])
        rows.append({"variant": v, **{f"fold {k + 1}": a for k, a in enumerate(acc)}, "mean accuracy": acc.mean(),
                     "sd": acc.std(ddof=1), "mean F1": f1.mean(), "F1 sd": f1.std(ddof=1)})
    return pd.DataFrame(rows)
