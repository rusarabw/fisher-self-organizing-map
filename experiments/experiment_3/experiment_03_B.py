import os
import unittest
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import ttest_rel

from algorithms.fsom_base import FSOM_BASE
from algorithms.fsom import FSOM
from algorithms.satsom_adapter import SatSOMAdapter
from loaders.cifar100_superclass_loader import CIFAR100SuperclassFeatureLoader
from util.helper import find_r_metrices_combined

SEEDS = range(10)
DIM = 512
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
    if name == "satsom":
        return SatSOMAdapter(m=20, n=20, dim=DIM, seed=seed)
    raise ValueError(name)

def aim(M):
    am = np.array([np.nanmean(M[k, :k + 1]) for k in range(len(M))])
    return np.cumsum(am) / np.arange(1, len(M) + 1)

def run_one(name, seed):
    path = f"{CACHE}/{name}_seed{seed}.npz"
    if os.path.exists(path):
        d = np.load(path); 
        print(f"{CACHE}/{name}_seed{seed}.npz")
        return d["bmu"], d["topo"], d["acc"]
    loader = CIFAR100SuperclassFeatureLoader(feat_dir="features\\cifar_100", tasks=T, classes_per_task=5, seed=seed)
    Rb, Rt, R = find_r_metrices_combined(build(name, seed), loader, T, beta=BETA, seed=seed)
    np.savez(path, bmu=Rb, topo=Rt, acc=R)
    return Rb, Rt, R

class Experiment03B(unittest.TestCase):
    def test_experiment_03_B(self):
        methods = ("fsom_base", "fsom", "satsom")
        runs = {m: [run_one(m, s) for s in SEEDS] for m in methods}

        BMAX = max(np.nanmax(Rb) for m in runs for Rb, _, _ in runs[m])   # shared normalizer

        curves = {}
        for m, rs in runs.items():
            c = {"bwse": [], "tpe": [], "acc": [], "comb": []}
            for Rb, Rt, R in rs:
                comb = R / (1 + BETA * (Rb / BMAX) + (1 - BETA) * Rt)
                c["bwse"].append(aim(Rb)); c["tpe"].append(aim(Rt))
                c["acc"].append(aim(R) * 100); c["comb"].append(aim(comb))
            curves[m] = {k: np.stack(v) for k, v in c.items()}

        # Final-task table + paired tests (FSOM vs each competitor)
        for k in ("acc", "bwse", "tpe", "comb"):
            for other in ("fsom_base", "satsom"): 
                a, b = curves["fsom"][k][:, -1], curves[other][k][:, -1]
                _, p = ttest_rel(a, b)
                print(f"{k:5s} FSOM {a.mean():.3f}±{a.std(ddof=1):.3f} | "
                      f"{other:7s} {b.mean():.3f}±{b.std(ddof=1):.3f} | paired t p={p:.2g}")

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

        tasks = np.arange(1, T + 1)

        styles = [
            ("fsom_base", "#0072B2", "o", "-",  "FSOM-Base"),
            ("fsom",      "#D55E00", "s", "--", "FSOM"),
            ("satsom",    "#009E73", "^", ":",  "SatSOM"),
        ]

        panels = [
            ((0, 0), "bwse", "BMU Weight Shift Error",        "Avg. Incr. BWSE"),
            ((0, 1), "tpe",  "Topography Preservation Error", "Avg. Incr. TPE"),
            ((1, 0), "acc",  "Average Incremental Accuracy",  "AIA (%)"),
            ((1, 1), "comb", "Combined Metric",               "Avg. Incr. Combined Metric"),
        ]

        fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.6), dpi=300, sharex=True)

        for (row, col), key, title, ylabel in panels:
            ax = axes[row, col]
            for m, color, mk, ls, lab in styles:
                c = curves[m][key]
                mu, sd = c.mean(0), c.std(0, ddof=1)
                ax.fill_between(
                    tasks, mu - sd, mu + sd,
                    color=color, alpha=0.14, linewidth=0, zorder=2
                )
                ax.plot(
                    tasks, mu,
                    color=color, marker=mk, linestyle=ls, label=lab,
                    markeredgecolor="white", markeredgewidth=0.5,
                    zorder=3
                )

            # ax.set_title(title, pad=6, fontweight="bold")
            ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("Task")

            ax.set_xlim(0.5, T + 0.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#CCCCCC", alpha=0.7, zorder=0)

            # Remove top and right spines
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", length=3, width=0.75)

        # Single shared legend centered above all subplots
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.02),
            ncol=len(styles), frameon=False, handlelength=2.2, columnspacing=1.8
        )

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        base = r"results\\experiment_3\\cifar100_superclass"
        plt.savefig(base + ".pdf", bbox_inches="tight", format="pdf")
        plt.savefig(base + ".png", dpi=300, bbox_inches="tight")

if __name__ == '__main__':
    unittest.main()