import os
import unittest
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm

from algorithms.fsom import FSOM
from loaders.split_cifar100_feature_loader import SplitCIFAR100FeatureLoader
from util.helper import find_r_metrices_combined

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2,3,4,5").split(",")]
ALL_SEEDS = list(range(6))
DIM = 512
T, BETA = 10, 0.5
LR = 0.216
EWC_LAMBDA = 3.113            # tuned value (also a grid poi nt)
FISHER_SIGMA = 0.19
LAMBDAS = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, EWC_LAMBDA, 10.0, 30.0, 100.0]

CACHE = "cache_exp5_split_cifar100"                 
CACHE_EXP2 = "cache_exp3_split_cifar100"             
REUSE_EXP2 = True 
SAVE_DIR = r'results\\experiment_5'
os.makedirs(CACHE, exist_ok=True)

def cache_path(lam, seed):
    if REUSE_EXP2 and lam == 0.0:
        return f"{CACHE_EXP2}/fsom_base_seed{seed}.npz"
    if REUSE_EXP2 and lam == EWC_LAMBDA:
        return f"{CACHE_EXP2}/fsom_seed{seed}.npz"
    return f"{CACHE}/lam{lam:g}_seed{seed}.npz"

def build(lam, seed):
    return FSOM(m=20, n=20, dim=DIM, learning_rate=LR, seed=seed, ewc_lambda=lam, fisher_sigma=FISHER_SIGMA)

def run_one(lam, seed):
    path = cache_path(lam, seed)
    if os.path.exists(path):
        d = np.load(path); return d["bmu"], d["topo"], d["acc"]
    loader = SplitCIFAR100FeatureLoader(feat_dir="features\\cifar_100", tasks=T, classes_per_task=10, seed=seed)
    Rb, Rt, R = find_r_metrices_combined(build(lam, seed), loader, T, beta=BETA, seed=seed)
    tmp = path + ".tmp.npz"                      # atomic write: safe to interrupt and resume
    np.savez(tmp, bmu=Rb, topo=Rt, acc=R)
    os.replace(tmp, path)
    return Rb, Rt, R

def aim(M):
    am = np.array([np.nanmean(M[k, :k + 1]) for k in range(len(M))])
    return np.cumsum(am) / np.arange(1, len(M) + 1)

def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj

def save_fig(fig, name):
    os.makedirs(SAVE_DIR, exist_ok=True)
    base = os.path.join(SAVE_DIR, name)
    fig.savefig(base + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

class Experiment05(unittest.TestCase):
    def test_experiment_05(self):
        # ---- compute (resumable); this process only runs its own SEEDS
        jobs = [(lam, s) for s in SEEDS for lam in LAMBDAS]
        for lam, s in tqdm(jobs, desc="Exp IV"):
            run_one(lam, s)

        missing = [(l, s) for s in ALL_SEEDS for l in LAMBDAS if not os.path.exists(cache_path(l, s))]
        if missing:
            print(f"{len(missing)} runs still missing (e.g. {missing[:3]}); analysis skipped.")
            return

        runs = {lam: [run_one(lam, s) for s in ALL_SEEDS] for lam in LAMBDAS}
        BMAX = max(np.nanmax(Rb) for lam in runs for Rb, _, _ in runs[lam])   # shared normalizer (this table only)

        # ---- per-seed summaries: mean over tasks of the AIA curve (old "AAIA") and final AIA
        out = {}
        for lam, rs in runs.items():
            c = {"acc": [], "bwse": [], "tpe": [], "comb": [], "acc_final": []}
            for Rb, Rt, R in rs:
                comb = R / (1 + BETA * (Rb / BMAX) + (1 - BETA) * Rt)
                a = aim(R) * 100
                c["acc"].append(a.mean()); c["acc_final"].append(a[-1])
                c["bwse"].append(aim(Rb).mean()); c["tpe"].append(aim(Rt).mean()); c["comb"].append(aim(comb).mean())
            out[lam] = {k: np.array(v) for k, v in c.items()}

        # ---- table + paired tests vs lambda=0 (Holm over the non-zero lambdas)
        nonzero = [l for l in LAMBDAS if l != 0.0]
        for key in ("acc_final", "acc", "bwse", "tpe", "comb"):
            ps = [stats.ttest_rel(out[l][key], out[0.0][key]).pvalue for l in nonzero]
            adj = dict(zip(nonzero, holm(ps)))
            print(f"\n[{key}]  mean over seeds ± s.d.   (paired t vs lambda=0, Holm-adjusted p)")
            for lam in LAMBDAS:
                v = out[lam][key]
                nbad = int((~np.isfinite(v)).sum())
                tail = "" if lam == 0.0 else f" | p_Holm={adj[lam]:.2g}"
                print(f"  lam={lam:<7g} {np.nanmean(v):8.3f} ± {np.nanstd(v, ddof=1):.3f}"
                      f"{tail}{'  (non-finite seeds: %d)' % nbad if nbad else ''}")

        # ---- figures
        mpl.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 12.0,
            "axes.titlesize": 12.0,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 12.0,
            "ytick.labelsize": 12.0,
            "legend.fontsize": 12.0,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "lines.markersize": 5.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })
        x = np.array(LAMBDAS)
        panels = [("acc",  "Mean AIA (%)",                  "Accuracy",                         "EWC_Lambda_AIA_Split_CIFAR100"),
                  ("bwse", "Mean Avg. Incr. BWSE",    "BMU Weight Shift Error",           "EWC_Lambda_BWSE_Split_CIFAR100"),
                  ("tpe",  "Mean Avg. Incr. TPE",     "Topography Preservation Error",    "EWC_Lambda_TPE_Split_CIFAR100"),
                  ("comb", "Mean Avg. Incr. Combined", "Combined Metric",                 "EWC_Lambda_Combined_Split_CIFAR100")]
        for key, ylabel, title, name in panels:
            mu = np.array([np.nanmean(out[l][key]) for l in LAMBDAS])
            sd = np.array([np.nanstd(out[l][key], ddof=1) for l in LAMBDAS])
            fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
            ax.plot(x, mu, color='#0072B2', marker='o')
            ax.fill_between(x, mu - sd, mu + sd, color='#0072B2', alpha=0.15, linewidth=0)
            ax.axvline(EWC_LAMBDA, color='#D55E00', linestyle='--', linewidth=0.8, label=r'tuned $\lambda$')
            ax.set_xscale('symlog', linthresh=0.01)          # lambda=0 stays on the axis
            ax.set_xticks(LAMBDAS); ax.set_xticklabels([f"{l:g}" for l in LAMBDAS], rotation=60, fontsize=7)
            ax.minorticks_off()
            ax.set_xlabel(r'Elasticity factor $\lambda$'); ax.set_ylabel(ylabel)
            # ax.set_title(title, pad=6, fontweight='bold')
            ax.grid(True, axis='y'); ax.legend(frameon=False)
            fig.tight_layout()
            save_fig(fig, name)

if __name__ == '__main__':
    unittest.main()