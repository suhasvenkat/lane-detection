"""
Optuna hyperparameter search for ERFNet and PolyLaneNet.
Run: python tune_hyperparams.py --model erfnet --data /path/to/data --trials 30
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))

import optuna
from optuna.pruners import MedianPruner
from train_engine import train

SEARCH_SPACE = {
    "erfnet": {
        "lr":             ("float",  1e-4, 5e-3, True),   # log scale
        "weight_decay":   ("float",  0.0,  1e-3, False),
        "batch_size":     ("cat",    [4, 8, 16]),
        "scheduler":      ("cat",    ["cosine", "step"]),
        "lovasz_weight":  ("float",  0.0,  1.0,  False),
        "dropout":        ("float",  0.0,  0.3,  False),
    },
    "polylane": {
        "lr":             ("float",  1e-4, 2e-3, True),
        "weight_decay":   ("float",  0.0,  1e-3, False),
        "batch_size":     ("cat",    [2, 4, 8]),
        "scheduler":      ("cat",    ["cosine", "step"]),
        "vis_weight":     ("float",  0.5,  5.0,  False),
    },
}


def objective(trial, model_name, data_root, out_dir, fast_epochs):
    space = SEARCH_SPACE[model_name]
    # Smaller resolution + limited samples for fast tuning trials
    cfg = {"model": model_name, "epochs": fast_epochs, "num_workers": 0,
           "img_h": 144, "img_w": 400, "max_samples": 300}

    for name, spec in space.items():
        if spec[0] == "float":
            _, lo, hi, log = spec
            cfg[name] = trial.suggest_float(name, lo, hi, log=log)
        elif spec[0] == "cat":
            _, choices = spec
            cfg[name] = trial.suggest_categorical(name, choices)

    trial_dir = os.path.join(out_dir, f"trial_{trial.number}")
    try:
        val_loss = train(cfg, data_root, trial_dir, trial=trial)
    except optuna.exceptions.TrialPruned:
        raise

    return val_loss


def run_study(model_name, data_root, n_trials, fast_epochs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    storage = f"sqlite:///{out_dir}/{model_name}_study.db"

    study = optuna.create_study(
        study_name=f"{model_name}_tuning",
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=3),
    )

    print(f"\n{'='*60}")
    print(f"  Optuna search: {model_name}  |  {n_trials} trials  |  {fast_epochs} epochs each")
    print(f"{'='*60}\n")

    study.optimize(
        lambda t: objective(t, model_name, data_root, out_dir, fast_epochs),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    print("\nBest trial:")
    best = study.best_trial
    print(f"  val_loss : {best.value:.5f}")
    print(f"  params   : {best.params}")

    import json
    result = {"best_val_loss": best.value, "best_params": best.params,
              "n_trials": n_trials, "model": model_name}
    out_file = os.path.join(out_dir, f"{model_name}_best_params.json")
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved best params → {out_file}")
    return best.params


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="erfnet", choices=["erfnet", "polylane"])
    p.add_argument("--data",         default="/Users/suhasvenkat/Projects/Lane_detection/data/SyntheticLane")
    p.add_argument("--trials",       type=int, default=20)
    p.add_argument("--fast_epochs",  type=int, default=8,
                   help="Epochs per trial (short for tuning, full run uses more)")
    p.add_argument("--out",          default="/Users/suhasvenkat/Projects/Lane_detection/training/optuna_runs")
    args = p.parse_args()
    run_study(args.model, args.data, args.trials, args.fast_epochs, args.out)
