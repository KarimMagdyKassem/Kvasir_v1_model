"""All experiments of the report.

    python -m src.experiments --model endovlm --stage tuning      # then: --stage bonus, --stage cv
    python -m src.experiments --model cnn --stage tuning          # then: --stage bonus, --stage cv

A finished run is saved in results/runs and is not repeated.
Only validation scores are used to choose anything; the test set is never used to choose.
"""
import argparse
from dataclasses import replace

import numpy as np

from .train import RunConfig, run

MODEL_A = "endovlm"                  # transfer learning
MODEL_B = "cnn"                      # hand-crafted
# Settings that are not tuned. For the large pretrained network, bigger images, a warm-up epoch,
# stronger weight decay and label smoothing are the usual choices for fine-tuning.
COMMON = {MODEL_A: dict(size=384, warmup=1, weight_decay=0.05, label_smoothing=0.1, tta=True), MODEL_B: {}}
BASE = {MODEL_A: dict(lr=3e-5, batch_size=12, epochs=12),
        MODEL_B: dict(lr=1e-3, batch_size=32, epochs=30)}
# The CNN grid was extended to lower learning rates because 1e-4, the lowest value of
# the first grid, was the best one.
GRID = {
    MODEL_A: dict(lr=[1e-5, 3e-5, 1e-4], batch_size=[4, 8, 12], epochs=[6, 12, 20], patience=[None, 2, 4]),
    MODEL_B: dict(lr=[3e-5, 1e-4, 3e-4, 1e-3, 1e-2], batch_size=[16, 32, 64], epochs=[10, 30, 50], patience=[None, 4, 8]),
}
SEEDS = (0, 1, 2)
VARIANTS = {"baseline": False, "augment": True}   # bonus study: name -> data augmentation on or off


def _score(cfg):
    """Sort key: highest validation accuracy first, then lowest validation loss."""
    r = run(cfg)
    return -r["val"]["accuracy"], r["history"][r["kept_epoch"] - 1]["val_loss"]


def tuning_runs(model):
    """{factor: [(value, RunConfig), ...]}. One setting changes at a time.

    The learning rate has the largest effect, so it is chosen first (with the BASE
    settings). Batch size, epochs and early stopping are then tested at that rate.
    """
    grid, out = GRID[model], {}

    def config(**change):
        kw = {**BASE[model], **change}
        name = f"{model}_tune_bs{kw['batch_size']}_lr{kw['lr']:g}_ep{kw['epochs']}_es{kw.get('patience') or 'off'}"
        # Model A is tuned with augmentation, Model B without it.
        return RunConfig(name=name, model=model, augment=model == MODEL_A, **COMMON[model], **kw)

    out["lr"] = [(v, config(lr=v)) for v in grid["lr"]]
    lr = min(out["lr"], key=lambda t: _score(t[1]))[0]
    out["batch_size"] = [(v, config(lr=lr, batch_size=v)) for v in grid["batch_size"]]
    out["epochs"] = [(v, config(lr=lr, epochs=v)) for v in grid["epochs"]]
    longest = max(grid["epochs"])           # early stopping is tested on the longest training
    out["patience"] = [(v, config(lr=lr, epochs=longest, patience=v)) for v in grid["patience"]]
    return out


def best_settings(model):
    """Best value of each factor on the validation set."""
    runs = tuning_runs(model)
    batch = min(runs["batch_size"], key=lambda t: _score(t[1]))[1]
    length = min(runs["epochs"] + runs["patience"], key=lambda t: _score(t[1]))[1]
    return dict(batch_size=batch.batch_size, lr=batch.lr, epochs=length.epochs, patience=length.patience)


# Follow-up for the small CNN. Its settings were tuned without augmentation, but augmented
# images are harder and need longer training. Both versions get the same extra search.
LONG_EPOCHS, LONG_LR = 100, (1e-4, 3e-4)


def long_runs(model):
    """{variant: [RunConfig for each seed]}: with and without augmentation, 100 epochs."""
    out = {}
    for v, augment in VARIANTS.items():

        def config(lr, seed):
            return RunConfig(name=f"{model}_long_{v}_lr{lr:g}_s{seed}", model=model, augment=augment, seed=seed,
                             lr=lr, batch_size=best_settings(model)["batch_size"], epochs=LONG_EPOCHS,
                             save_test=True, save_model=True, **COMMON[model])

        lr = min(LONG_LR, key=lambda x: _score(config(x, SEEDS[0])))     # chosen with one seed
        out[f"{v} ({LONG_EPOCHS} epochs)"] = [config(lr, s) for s in SEEDS]
    return out


def bonus_runs(model):
    """{variant: [RunConfig for each seed]}: with and without data augmentation."""
    best = best_settings(model)
    runs = {
        v: [RunConfig(name=f"{model}_bonus_{v}_s{s}", model=model, augment=a, seed=s,
                      save_test=True, save_model=True, **COMMON[model], **best) for s in SEEDS]
        for v, a in VARIANTS.items()
    }
    return {**runs, **long_runs(model)} if model == MODEL_B else runs


def best_variant(model):
    """Variant with the best mean validation accuracy over the seeds."""
    runs = bonus_runs(model)
    return max(runs, key=lambda v: np.mean([run(c)["val"]["accuracy"] for c in runs[v]]))


def cv_runs(model):
    """5-fold cross-validation of the final variant and of the baseline (for the small CNN, both baselines)."""
    runs, final, out = bonus_runs(model), best_variant(model), {}
    for v in dict.fromkeys(("baseline", final) if model == MODEL_A else ("baseline", f"baseline ({LONG_EPOCHS} epochs)", final)):
        short = v.replace(" (", "_").replace(" epochs)", "")
        out[v] = [replace(runs[v][0], name=f"{model}_cv_{short}_f{k}", fold=k, seed=RunConfig.seed,
                          save_test=False, save_model=False)
                  for k in range(5)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=(MODEL_A, MODEL_B), required=True)
    ap.add_argument("--stage", choices=("tuning", "bonus", "cv"), required=True)
    a = ap.parse_args()
    for group, runs in {"tuning": tuning_runs, "bonus": bonus_runs, "cv": cv_runs}[a.stage](a.model).items():
        for item in runs:
            cfg = item[1] if isinstance(item, tuple) else item
            r = run(cfg)
            test = f" test {r['test']['accuracy']:.4f}" if "test" in r else ""
            print(f"{group:16s} {cfg.name:52s} val {r['val']['accuracy']:.4f}{test} "
                  f"epochs {r['epochs_run']} {r['seconds']:.0f}s", flush=True)
    if a.stage == "tuning":
        print("best settings:", best_settings(a.model))
    if a.stage == "bonus":
        print("best variant:", best_variant(a.model))


if __name__ == "__main__":
    main()
