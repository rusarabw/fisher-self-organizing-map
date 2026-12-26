import os
import unittest
import numpy as np
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
from scipy import stats

from algorithms.fsom_base import FSOM_BASE
from algorithms.fsom import FSOM
from loaders.cifar100_superclass_loader import CIFAR100SuperclassFeatureLoader
from util.helper import find_r_metrices_combined

SEEDS = range(10)
DIM = 2048
T, BETA = 20, 0.5
LR = 0.216
EWC_LAMBDA = 3.113
FISHER_SIGMA = 0.19
CACHE = "cache_exp3_cifar100_superclass"
os.makedirs(CACHE, exist_ok=True)

def build(name, seed):
    if name == "fsom":
        return FSOM(m=20, n=20, dim=DIM, learning_rate=LR, seed=seed, ewc_lambda=EWC_LAMBDA, fisher_sigma=FISHER_SIGMA)
    if name == "fsom_base":
        return FSOM_BASE(m=20, n=20, dim=DIM, learning_rate=LR, seed=seed)
    raise ValueError(name)

def run_one(name, seed):
    path = f"{CACHE}/{name}_seed{seed}.npz"
    if os.path.exists(path):
        d = np.load(path); return d["bmu"], d["topo"], d["acc"]
    loader = CIFAR100SuperclassFeatureLoader(feat_dir="features\\cifar_100", tasks=T, classes_per_task=5, seed=seed)
    Rb, Rt, R = find_r_metrices_combined(build(name, seed), loader, T, beta=BETA, seed=seed)
    tmp = path + ".tmp.npz"               
    np.savez(tmp, bmu=Rb, topo=Rt, acc=R)
    os.replace(tmp, path)
    return Rb, Rt, R

def stab_plast(R):
    """R: (T,T) accuracy matrix. Stability at k = mean R[k,:k] (k>=1); plasticity at k = R[k,k]. Both in %."""
    S = np.array([np.nanmean(R[k, :k]) for k in range(1, len(R))]) * 100
    P = np.diag(R) * 100
    return S, P

def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj

class ReviewExperiment04B(unittest.TestCase):
    def test_review_experiment_04_B(self):
        methods = ("fsom_base", "fsom")
        runs = {m: [run_one(m, s) for s in SEEDS] for m in methods}

        S, P = {}, {}
        for m, rs in runs.items():
            sp = [stab_plast(R) for _, _, R in rs]
            S[m] = np.stack([s for s, _ in sp])       # (seeds, T-1)  tasks 2..T
            P[m] = np.stack([p for _, p in sp])       # (seeds, T)    tasks 1..T

        # Scalar summaries over the same checkpoints k=2..T (stability is undefined at k=1)
        S_bar = {m: S[m].mean(1) for m in methods}
        P_bar = {m: P[m][:, 1:].mean(1) for m in methods}

        # Paired tests, FSOM vs base, Holm over the 2 tests
        rows = []
        for name, v in (("stability", S_bar), ("plasticity", P_bar)):
            a, b = v["fsom"], v["fsom_base"]; d = a - b
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
            rows.append((name, a, b, d.mean(), lo, hi, stats.ttest_rel(a, b).pvalue, stats.wilcoxon(a, b).pvalue))
        pt, pw = holm([r[6] for r in rows]), holm([r[7] for r in rows])
        for (name, a, b, dm, lo, hi, p_t, p_w), h1, h2 in zip(rows, pt, pw):
            print(f"{name:10s} FSOM {a.mean():.2f}±{a.std(ddof=1):.2f} | base {b.mean():.2f}±{b.std(ddof=1):.2f} | "
                  f"diff {dm:+.2f} [{lo:+.2f}, {hi:+.2f}] | paired t p={p_t:.2g} (Holm {h1:.2g}) | "
                  f"Wilcoxon p={p_w:.2g} (Holm {h2:.2g})")

        # ---- figure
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

        styles = [("fsom_base", "#0072B2", "o", "-",  "FSOM-Base"),
                  ("fsom",      "#D55E00", "s", "--", "FSOM")]
        x_S, x_P = np.arange(2, T + 1), np.arange(1, T + 1)

        def save_fig(fig, name):
            base = rf"results\experiment_4\{name}"
            os.makedirs(os.path.dirname(base), exist_ok=True)
            fig.savefig(base + ".pdf", bbox_inches="tight", format="pdf")
            fig.savefig(base + ".png", dpi=300, bbox_inches="tight")
            plt.close(fig)

        def curve_fig(x, data, ylabel, title, name):
            fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
            for m, col, mk, ls, lab in styles:
                mu, sd = data[m].mean(0), data[m].std(0, ddof=1)
                ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.14, linewidth=0, zorder=2)
                ax.plot(
                    x, mu, color=col, marker=mk, linestyle=ls, label=lab,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3
                )
            # ax.set_title(title, pad=6, fontweight="bold")
            ax.set_xlabel("Task")
            ax.set_ylabel(ylabel)
            ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#CCCCCC", alpha=0.7, zorder=0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False)
            fig.tight_layout()
            save_fig(fig, name)

        # ---- Figure 1: stability, Figure 2: plasticity
        curve_fig(x_S, S, 'Stability (%)',  'Stability',  'Stability_CIFAR100_Superclass')
        curve_fig(x_P, P, 'Plasticity (%)', 'Plasticity', 'Plasticity_CIFAR100_Superclass')

        # ---- Figure 3: paired per-seed difference (FSOM - Base), replaces the trade-off plot
        fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
        rng = np.random.default_rng(0)
        for i, (name, a, b, dm, lo, hi, *_) in enumerate(rows):
            d = a - b                                            # one value per seed
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=10, color='gray', alpha=0.6, zorder=2)
            ax.errorbar(i, dm, yerr=[[dm - lo], [hi - dm]], color='#D55E00', marker='s',
                        capsize=4, markersize=5, zorder=3)       # mean and 95% CI
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0].capitalize() for r in rows])
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_ylabel('FSOM $-$ Base (pp)')
        # ax.set_title('Paired Difference', pad=6, fontweight='bold')
        ax.grid(True, axis='y')
        fig.tight_layout()
        save_fig(fig, 'StabPlast_Difference_CIFAR100_Superclass')

if __name__ == '__main__':
    unittest.main()