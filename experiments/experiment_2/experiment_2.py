import contextlib
import hashlib
import io
import json
import os
import unittest
import warnings
 
import numpy as np
import optuna
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel, wilcoxon

from algorithms.fsom import FSOM
from algorithms.satsom_adapter import SatSOMAdapter
from loaders.split_cifar100_feature_loader import SplitCIFAR100FeatureLoader
from util.helper import find_r_metrices_combined, label_neurons, evaluate_accuracy
from tqdm.auto import tqdm

optuna.logging.set_verbosity(optuna.logging.WARNING)

warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

METHOD = os.environ.get("METHOD", "fsom")          
N_TRIALS = int(os.environ.get("N_TRIALS", 40))
TUNE_SEEDS = (100, 101, 102)                      
EVAL_SEEDS = range(10)
T, EPOCHS, BETA, VAL_FRAC = 10, 5, 0.5, 0.2
FEAT_DIR = "features\\cifar_100"
OUT = "tuning_results"
CACHE = f"{OUT}/cache_eval"
STORAGE = f"sqlite:///{OUT}/optuna_{METHOD}_split_cifar100.db"   # resumable
os.makedirs(CACHE, exist_ok=True)

# Current hand-picked configs (enqueued as trial 0 so tuning can only match or beat them).
DEFAULTS = {
    "fsom":   {"learning_rate": 0.2,  "lam_rel": 0.5 * 0.2, "fisher_sigma": 5.0},
    "satsom": {"learning_rate": 0.5,  "sigma": 10.0, "Lr": 0.01, "Lr_sigma": 0.2},
}


def suggest(trial, method):
    if method == "fsom":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.05, 1.0, log=True),   # eta_max
            # lam_rel = eta_max * lambda. The explicit anchor update is stable only if
            # eta * lambda * F < 2 (F is normalised to <= 1), so bounding the product keeps
            # every trial numerically valid.
            "lam_rel": trial.suggest_float("lam_rel", 5e-3, 1.9, log=True),
            "fisher_sigma": trial.suggest_float("fisher_sigma", 0.0, 10.0),
        }
    if method == "satsom":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.1, 1.0),
            "sigma": trial.suggest_float("sigma", 2.0, 15.0),
            "Lr": trial.suggest_float("Lr", 1e-3, 1e-1, log=True),
            "Lr_sigma": trial.suggest_float("Lr_sigma", 1e-2, 1.0, log=True),
        }
    raise ValueError(method)


def decode(method, raw):
    p = dict(raw)
    if method == "fsom":
        p["ewc_lambda"] = raw["lam_rel"] / raw["learning_rate"]
    return p


def build(method, raw, seed):
    p = decode(method, raw)
    if method == "fsom":
        return FSOM(m=20, n=20, dim=512, learning_rate=p["learning_rate"], seed=seed, ewc_lambda=p["ewc_lambda"], fisher_sigma=p["fisher_sigma"])
    if method == "satsom":
        return SatSOMAdapter(m=20, n=20, dim=512, seed=seed, learning_rate=p["learning_rate"],
                             sigma=p["sigma"], Lr=p["Lr"], Lr_sigma=p["Lr_sigma"])
    raise ValueError(method)

class ValidationLoader:
    def __init__(self, base, val_frac=VAL_FRAC, seed=0):
        rng = np.random.default_rng(seed)
        self.T = base.T
        self.train_task_data, self.test_task_data = {}, {}      # "test" slot holds validation data
        for t in range(self.T):
            X, y = base.train_task_data[t]
            idx = rng.permutation(len(X))
            n_val = int(len(X) * val_frac)
            self.test_task_data[t] = (X[idx[:n_val]], y[idx[:n_val]])
            self.train_task_data[t] = (X[idx[n_val:]], y[idx[n_val:]])

    def stream(self):
        for t in range(self.T):
            X, y = self.train_task_data[t]
            yield t, X, y


_VAL = {}
def val_loader(seed):
    if seed not in _VAL:
        base = SplitCIFAR100FeatureLoader(feat_dir=FEAT_DIR, tasks=T, classes_per_task=10, seed=seed)
        _VAL[seed] = ValidationLoader(base, seed=seed)
    return _VAL[seed]


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def evaluate_trial(method, raw, seed, loader, trial=None, desc=""):
    """Final AIA (frozen-label accuracy) on validation data; reports per-task values for pruning."""
    som = build(method, raw, seed)
    label_maps, am = {}, []
    with tqdm(loader.stream(), total=loader.T, desc=desc, leave=False, position=1,
              dynamic_ncols=True) as bar:
        for t, X, y in bar:
            with quiet():
                som.fit(X, epochs=EPOCHS, shuffle=True, random_state=seed + t)
            label_maps[t] = label_neurons(som, X, y)
            accs = [evaluate_accuracy(som, *loader.test_task_data[j], label_maps[j]) for j in range(t + 1)]
            am.append(float(np.mean(accs)))
            aia = float(np.mean(am))
            bar.set_postfix(val_AIA=f"{aia:.4f}")
            if trial is not None:
                trial.report(aia, step=t)
                if trial.should_prune():
                    raise optuna.TrialPruned()
    if not np.isfinite(aia):
        raise optuna.TrialPruned()
    return aia


def objective(trial):
    raw = suggest(trial, METHOD)
    scores = []
    for i, seed in enumerate(TUNE_SEEDS):
        # prune on the first seed only; the remaining seeds average out seed noise
        scores.append(evaluate_trial(METHOD, raw, seed, val_loader(seed), trial if i == 0 else None, desc=f"trial {trial.number} | seed {seed}"))
        trial.set_user_attr(f"val_aia_seed{seed}", scores[-1])
    return float(np.mean(scores))

def aim(M):
    am = np.array([np.nanmean(M[k, :k + 1]) for k in range(len(M))])
    return np.cumsum(am) / np.arange(1, len(M) + 1)


def run_one(tag, raw, seed):
    path = f"{CACHE}/{METHOD}_{tag}_seed{seed}.npz"
    if os.path.exists(path):
        d = np.load(path)
        return d["bmu"], d["topo"], d["acc"]
    loader = SplitCIFAR100FeatureLoader(feat_dir=FEAT_DIR, tasks=T, classes_per_task=10, seed=seed)
    with quiet():
        Rb, Rt, R = find_r_metrices_combined(build(METHOD, raw, seed), loader, T, beta=BETA, seed=seed)
    np.savez(path, bmu=Rb, topo=Rt, acc=R)
    return Rb, Rt, R

def log_trial(study, trial):
    try:
        best = f"{study.best_value:.4f} (trial {study.best_trial.number})"
    except ValueError:                                   # no completed trial yet
        best = "n/a"
    state = "pruned" if trial.state == optuna.trial.TrialState.PRUNED else f"{trial.value:.4f}"
    params = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in trial.params.items()}
    tqdm.write(f"[trial {trial.number:3d}] val AIA {state} | best {best} | {params}")


class Experiment02(unittest.TestCase):
    # unittest runs methods alphabetically: tune first, then evaluate.
    def test_1_tune(self):
        study = optuna.create_study(
            study_name=f"{METHOD}_split_cifar100", storage=STORAGE, load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=10, multivariate=True),
            pruner=optuna.pruners.HyperbandPruner(min_resource=3, max_resource=T, reduction_factor=3))
        if len(study.trials) == 0:
            study.enqueue_trial(DEFAULTS[METHOD])

        done = sum(t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
                   for t in study.trials)
        if N_TRIALS - done > 0:
            study.optimize(objective, n_trials=N_TRIALS - done, gc_after_trial=True, show_progress_bar=True, callbacks=[log_trial])

        best = study.best_trial
        result = {"method": METHOD, "best_val_aia": best.value, "raw": best.params,
                  "decoded": decode(METHOD, best.params), "n_trials": len(study.trials),
                  "tune_seeds": list(TUNE_SEEDS), "val_frac": VAL_FRAC, "epochs": EPOCHS}
        with open(f"{OUT}/{METHOD}_best.json", "w") as f:
            json.dump(result, f, indent=2)
        study.trials_dataframe().to_csv(f"{OUT}/{METHOD}_trials.csv", index=False)
        print(json.dumps(result, indent=2))

        # Optimisation history and parameter importance
        vals = [t.value for t in study.trials if t.value is not None]
        fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8), dpi=200)
        axes[0].plot(vals, "o", alpha=0.5, label="trial")
        axes[0].plot(np.maximum.accumulate(vals), "-", label="best so far")
        axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Validation AIA"); axes[0].legend(frameon=False)
        try:
            imp = optuna.importance.get_param_importances(study)
            axes[1].barh(list(imp.keys()), list(imp.values()))
            axes[1].set_xlabel("Importance")
        except Exception as e:                      
            axes[1].text(0.1, 0.5, f"importance unavailable:\n{type(e).__name__}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/{METHOD}_tuning.pdf", bbox_inches="tight")

    def test_2_evaluate(self):
        path = f"{OUT}/{METHOD}_best.json"
        self.assertTrue(os.path.exists(path), "run test_1_tune first")
        best = json.load(open(path))["raw"]
        tag_t = "tuned_" + hashlib.md5(json.dumps(best, sort_keys=True).encode()).hexdigest()[:8]
        configs = {"default": DEFAULTS[METHOD], tag_t: best}

        jobs = [(k, raw, s) for k, raw in configs.items() for s in EVAL_SEEDS]
        runs = {k: [] for k in configs}
        for k, raw, s in tqdm(jobs, desc=f"{METHOD} test evaluation", dynamic_ncols=True):
            runs[k].append(run_one(k, raw, s))
        BMAX = max(np.nanmax(Rb) for k in runs for Rb, _, _ in runs[k])          # shared normaliser

        final = {}
        for k, rs in runs.items():
            f = {"acc": [], "bwse": [], "tpe": [], "comb": []}
            for Rb, Rt, R in rs:
                comb = R / (1 + BETA * (Rb / BMAX) + (1 - BETA) * Rt)
                f["acc"].append(aim(R)[-1] * 100); f["bwse"].append(aim(Rb)[-1])
                f["tpe"].append(aim(Rt)[-1]); f["comb"].append(aim(comb)[-1])
            final[k] = {m: np.array(v) for m, v in f.items()}

        print(f"\n{METHOD}: tuned vs default, {len(EVAL_SEEDS)} test seeds (final average incremental metric)")
        for m in ("acc", "bwse", "tpe", "comb"):
            a, b = final[tag_t][m], final["default"][m]
            r = ttest_rel(a, b)
            lo, hi = r.confidence_interval(0.95)
            print(f"{m:5s} tuned {a.mean():.3f}±{a.std(ddof=1):.3f} | default {b.mean():.3f}±{b.std(ddof=1):.3f}"
                  f" | diff {np.mean(a - b):+.3f} [95% CI {lo:+.3f}, {hi:+.3f}]"
                  f" | paired t p={r.pvalue:.2g} | Wilcoxon p={wilcoxon(a, b).pvalue:.2g}")


if __name__ == "__main__":
    unittest.main()