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

N_SEEDS = 6
ALL_SEEDS = list(range(N_SEEDS))
SEEDS = [int(s) for s in os.environ.get("SEEDS", ",".join(map(str, ALL_SEEDS))).split(",")]
DIM = 512
T, BETA = 10, 0.5
LR = 0.216
EWC_LAMBDA = 3.113
FISHER_SIGMA = 0.19            
SIGMAS = [0.0, FISHER_SIGMA, 1.0, 3.0, 5.0, 10.0, 100.0]
PLOT_STAT = "mean"          

CACHE = "cache_exp6_split_cifar100"                  
CACHE_EXP2 = "cache_exp3_split_cifar100"             
REUSE_EXP2 = True   
SAVE_DIR = r'results\\experiment_6'
os.makedirs(CACHE, exist_ok=True)

def cache_path(sigma, seed):
    if REUSE_EXP2 and sigma == FISHER_SIGMA:
        return f"{CACHE_EXP2}/fsom_seed{seed}.npz"
    return f"{CACHE}/sig{sigma:g}_seed{seed}.npz"

def build(sigma, seed):
    return FSOM(m=20, n=20, dim=DIM, learning_rate=LR, seed=seed, ewc_lambda=EWC_LAMBDA, fisher_sigma=sigma)

def run_one(sigma, seed):
    path = cache_path(sigma, seed)
    if os.path.exists(path):
        d = np.load(path); return d["bmu"], d["topo"], d["acc"]
    loader = SplitCIFAR100FeatureLoader(feat_dir="features\\cifar_100", tasks=T, classes_per_task=10, seed=seed)
    Rb, Rt, R = find_r_metrices_combined(build(sigma, seed), loader, T, beta=BETA, seed=seed)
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

def summarize(Rb, Rt, R):
    """Per-run scalars. Plasticity/stability use tasks 2..T (as in Exp III); acc in %."""
    a, b, t = aim(R) * 100, aim(Rb), aim(Rt)
    return {"acc_final": a[-1], "acc_mean": a.mean(),
            "bwse_final": b[-1], "bwse_mean": b.mean(),
            "tpe_final": t[-1], "tpe_mean": t.mean(),
            "plast": np.diag(R)[1:].mean() * 100,
            "stab": np.mean([np.nanmean(R[k, :k]) for k in range(1, len(R))]) * 100}

def save_fig(fig, name):
    os.makedirs(SAVE_DIR, exist_ok=True)
    base = os.path.join(SAVE_DIR, name)
    fig.savefig(base + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

class Experiment06(unittest.TestCase):
    def test_experiment_06(self):
        # ---- compute (resumable); this process only runs its own SEEDS
        jobs = [(sg, s) for s in SEEDS for sg in SIGMAS]
        for sg, s in tqdm(jobs, desc="Exp V"):
            run_one(sg, s)

        missing = [(g, s) for s in ALL_SEEDS for g in SIGMAS if not os.path.exists(cache_path(g, s))]
        if missing:
            print(f"{len(missing)} runs still missing (e.g. {missing[:3]}); analysis skipped.")
            return

        summ = {sg: [summarize(*run_one(sg, s)) for s in ALL_SEEDS] for sg in SIGMAS}
        out = {sg: {k: np.array([r[k] for r in summ[sg]]) for k in summ[sg][0]} for sg in SIGMAS}

        # ---- table: mean ± s.d., paired difference vs the tuned sigma, Holm over the other sigmas
        others = [g for g in SIGMAS if g != FISHER_SIGMA]
        for key in out[FISHER_SIGMA]:
            v = out[FISHER_SIGMA][key]
            print(f"\n[{key}]  mean ± s.d.;  diff vs tuned sigma={FISHER_SIGMA:g} [95% CI], paired-t p (Holm)")
            print(f"  sigma={FISHER_SIGMA:<6g} {v.mean():8.3f} ± {v.std(ddof=1):.3f}   (reference)")
            rows = []
            for sg in others:
                d = out[sg][key] - v
                lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
                rows.append((sg, d.mean(), lo, hi, stats.ttest_rel(out[sg][key], v).pvalue))
            adj = holm([r[4] for r in rows])
            for (sg, dm, lo, hi, p), a in zip(rows, adj):
                w = out[sg][key]
                print(f"  sigma={sg:<6g} {w.mean():8.3f} ± {w.std(ddof=1):.3f}   "
                      f"diff {dm:+.3f} [{lo:+.3f}, {hi:+.3f}]  p={p:.2g} (Holm {a:.2g})")

        # ---- figures (four separate files, same style as Exp IV)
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
        tag = "Final" if PLOT_STAT == "final" else "Mean"
        x = np.array(SIGMAS)
        panels = [(f"acc_{PLOT_STAT}",  f"{tag} AIA (%)",                  "Accuracy",                       "Fisher_Sigma_AIA_Split_CIFAR100"),
                  (f"bwse_{PLOT_STAT}", f"{tag} Avg. Incr. BWSE",    "BMU Weight Shift Error",         "Fisher_Sigma_BWSE_Split_CIFAR100"),
                  (f"tpe_{PLOT_STAT}",  f"{tag} Avg. Incr. TPE",     "Topography Preservation Error",  "Fisher_Sigma_TPE_Split_CIFAR100"),
                  ("plast",             "Mean plasticity (%)",             "Plasticity",                     "Fisher_Sigma_Plasticity_Split_CIFAR100")]
        for key, ylabel, title, name in panels:
            mu = np.array([out[g][key].mean() for g in SIGMAS])
            sd = np.array([out[g][key].std(ddof=1) for g in SIGMAS])
            fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
            ax.plot(x, mu, color='#0072B2', marker='o')
            ax.fill_between(x, mu - sd, mu + sd, color='#0072B2', alpha=0.15, linewidth=0)
            ax.axvline(FISHER_SIGMA, color='#D55E00', linestyle='--', linewidth=0.8, label=r'tuned $\sigma_{\mathrm{fisher}}$')
            ax.set_xscale('symlog', linthresh=0.1)           # sigma=0 stays on the axis
            ax.set_xticks(SIGMAS); ax.set_xticklabels([f"{g:g}" for g in SIGMAS], rotation=60, fontsize=7)
            ax.minorticks_off()
            ax.set_xlabel(r'Consolidation width $\sigma_{\mathrm{fisher}}$'); ax.set_ylabel(ylabel)
            # ax.set_title(title, pad=6, fontweight='bold')
            ax.grid(True, axis='y'); ax.legend(frameon=False)
            fig.tight_layout()
            save_fig(fig, name)

if __name__ == '__main__':
    unittest.main()