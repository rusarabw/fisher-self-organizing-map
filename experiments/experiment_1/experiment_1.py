import os
import unittest
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import cdist
from tqdm import tqdm

from algorithms.som import SOM
from util.helper import label_neurons, evaluate_accuracy

SEEDS = range(10)
LR, EWC_LAMBDA, FISHER_SIGMA = 0.216, 3.113, 0.19
EPS = np.concatenate([[0.0], np.geomspace(0.03, 3.0, 11)]) 
N_DRAWS = 5
DATASETS = os.environ.get("DATASETS", "cifar100,superclass,cub,core50").split(",")
TITLES = {"cifar100": "Split CIFAR-100", "superclass": "CIFAR-100 Superclass",
          "cub": "CUB-200-2011", "core50": "CORe50"}

CACHE_A = "cache_v2_exp01A"
MAIN_CACHE = {"cifar100": "cache_v2_sota_split_cifar100", "superclass": "cache_v2_sota_cifar100_superclass",
              "cub": "cache_v2_sota_cub_200_2011", "core50": "cache_v2_sota_core50"}
SAVE_DIR = r'results\experiment_1'

def make_loader(dataset, seed):
    if dataset == "cifar100":
        from loaders.split_cifar100_feature_loader import SplitCIFAR100FeatureLoader
        return SplitCIFAR100FeatureLoader(feat_dir="features\\cifar_100", tasks=10, classes_per_task=10, seed=seed)
    if dataset == "superclass":
        from loaders.cifar100_superclass_loader import CIFAR100SuperclassFeatureLoader
        return CIFAR100SuperclassFeatureLoader(feat_dir="features\\cifar_100", tasks=20, classes_per_task=5, seed=seed)
    if dataset == "cub":
        from loaders.cub_200_2011_loader import CUB200Loader
        return CUB200Loader(feat_dir="features\\cub_200_2011", seed=seed)
    if dataset == "core50":
        from loaders.core50_nc_feature_loader import Core50NCFeatureLoader
        return Core50NCFeatureLoader(run=seed)
    raise ValueError(dataset)

# ----------------------------------------------------------------- helpers
def save_fig(fig, name):
    os.makedirs(SAVE_DIR, exist_ok=True)
    base = os.path.join(SAVE_DIR, name)
    fig.savefig(base + '.pdf', dpi=300, bbox_inches='tight', format='pdf')
    fig.savefig(base + '.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

def mean_ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan
    m = v.mean()
    lo, hi = stats.t.interval(0.95, len(v) - 1, loc=m, scale=stats.sem(v))
    return m, lo, hi

def spearman(a, b):
    return stats.spearmanr(a, b)[0]

def bmu_and_adjacency(Wf, X, n):
    """Wf: (m*n, dim) weights, X: (N, dim). Returns BMU index and 'BMU/2nd-BMU adjacent on grid' flag per sample."""
    two = np.argsort(cdist(X, Wf), axis=1)[:, :2]
    i1, j1 = divmod(two[:, 0], n)
    i2, j2 = divmod(two[:, 1], n)
    return two[:, 0], (np.abs(i1 - i2) + np.abs(j1 - j2) == 1)

def run_noise(dataset, seed):
    path = f"{CACHE_A}/{dataset}/seed{seed}.npz"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        try:
            d = np.load(path)
            if np.array_equal(d["eps"], EPS) and int(d["n_draws"]) == N_DRAWS:
                return {k: d[k] for k in ("bwse", "topo", "acc", "acc_ref", "slope")}
        except Exception:
            pass                                          # corrupt / half-written -> recompute

    loader = make_loader(dataset, seed)
    _, X0, y0 = next(iter(loader.stream()))               # task 1 only
    X0 = np.asarray(X0)
    if dataset == "cub":
        som = SOM(m=20, n=20, dim=2048, learning_rate=0.2, seed=seed)
    else:
        som = SOM(m=20, n=20, dim=512, learning_rate=0.2, seed=seed)
    som.fit(X0, epochs=5, shuffle=True, random_state=seed)   # same call as find_r_metrices_combined, task 0

    # frozen labels from the UNPERTURBED map and the task-1 training data
    label_map = label_neurons(som, X0, y0)
    lm = -np.ones((som.m, som.n), dtype=np.int64)
    for (a, b), lab in label_map.items():
        lm[a, b] = int(lab)
    lm = lm.reshape(-1)

    X_te, y_te = loader.test_task_data[0]
    X_te = np.stack(X_te).astype(np.float64); y_te = np.asarray(y_te)

    W0 = np.array(som.weights, dtype=np.float64)          # (m, n, dim) reference state
    dim = W0.shape[-1]
    b_ref, adj_ref = bmu_and_adjacency(W0.reshape(-1, dim), X_te, som.n)
    w_ref = W0.reshape(-1, dim)[b_ref]
    acc_ref = float(np.mean(lm[b_ref] == y_te))
    chk = evaluate_accuracy(som, X_te, y_te, label_map)
    if abs(chk - acc_ref) > 0.005:
        print(f"[warn] {dataset} seed {seed}: vectorised acc {acc_ref:.4f} != evaluate_accuracy {chk:.4f}")

    sd = X0.astype(np.float64).std(axis=0)                # per-dimension feature std, shape (dim,)
    slope = float(np.sqrt((sd ** 2).sum()))               # BWSE ~ eps * slope while BMUs do not change

    L = len(EPS)
    bw, tp, ac = (np.zeros((L, N_DRAWS)) for _ in range(3))
    for dr in range(N_DRAWS):
        Z = np.random.default_rng([seed, dr]).standard_normal(W0.shape)   # same Z for every eps (nested noise)
        for e, eps in enumerate(EPS):
            Wf = (W0 + eps * sd * Z).reshape(-1, dim)
            b1, adj = bmu_and_adjacency(Wf, X_te, som.n)
            bw[e, dr] = np.linalg.norm(Wf[b1] - w_ref, axis=1).mean()
            tp[e, dr] = np.mean(adj != adj_ref)
            ac[e, dr] = np.mean(lm[b1] == y_te)

    tmp = path + ".tmp.npz"                               # atomic write
    np.savez(tmp, eps=EPS, n_draws=N_DRAWS, bwse=bw, topo=tp, acc=ac, acc_ref=acc_ref, slope=slope)
    os.replace(tmp, path)
    return {"bwse": bw, "topo": tp, "acc": ac, "acc_ref": acc_ref, "slope": slope}

def analyse_noise(dataset):
    res = [run_noise(dataset, s) for s in tqdm(SEEDS, desc=f"Exp I-A [{dataset}]")]
    bw = np.stack([r["bwse"].mean(1) for r in res])                    # (seeds, levels), mean over noise draws
    tp = np.stack([r["topo"].mean(1) for r in res])
    ac = np.stack([r["acc"].mean(1) for r in res])
    ref = np.array([float(r["acc_ref"]) for r in res])
    slope = np.array([float(r["slope"]) for r in res])
    drop = (ref[:, None] - ac) * 100                                   # accuracy drop in percentage points
    title = TITLES[dataset]

    # ---- numbers
    print(f"\n=== Exp I-A [{title}]  seeds={len(res)}  draws={N_DRAWS}  acc at eps=0: {ref.mean()*100:.1f} ± {ref.std(ddof=1)*100:.1f}")
    for name, v in (("BWSE", bw), ("TPE", tp)):
        m, lo, hi = mean_ci([spearman(v[s], drop[s]) for s in range(len(res))])
        print(f"  Spearman({name}, ACC drop) over eps levels: {m:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    mu = lambda v: v.mean(0)
    def eps90(v):
        c = mu(v); return EPS[np.argmax(c >= 0.9 * c.max())]
    print(f"  eps reaching 90% of the maximum:  BWSE {eps90(bw):.3g} | TPE {eps90(tp):.3g} | ACC drop {eps90(drop):.3g}")
    ratio = (bw[:, 1:] / (EPS[None, 1:] * slope[:, None])).mean(0)
    print("  BWSE / (eps*||sd||_2) per eps (≈1 while BMUs are unchanged): " + " ".join(f"{r:.2f}" for r in ratio))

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
    thr = EPS[1]
    def style_x(ax):
        ax.set_xscale('symlog', linthresh=thr)
        ax.set_xticks(EPS); ax.set_xticklabels([f"{e:.3g}" for e in EPS], rotation=60, fontsize=6)
        ax.minorticks_off(); ax.set_xlabel(r'Perturbation $\varepsilon$ (in feature std)')
        ax.grid(True, axis='y')
    def band(ax, v, col, mk, ls, lab):
        m, s = v.mean(0), v.std(0, ddof=1)
        ax.plot(EPS, m, color=col, marker=mk, linestyle=ls, label=lab)
        ax.fill_between(EPS, m - s, m + s, color=col, alpha=0.15, linewidth=0)
    def norm(v):
        mx = v.max(axis=1, keepdims=True); return v / np.where(mx > 0, mx, 1)

    # (1) normalised overlay
    fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
    band(ax, norm(bw),   '#0072B2', 'o', '-',  'BWSE')
    band(ax, norm(tp),   '#D55E00', 's', '--', 'TPE')
    band(ax, norm(drop), '#009E73', '^', ':',  'ACC drop')
    style_x(ax); ax.set_ylabel('Normalised value'); ax.legend(frameon=False)
    # ax.set_title(f'Synthetic Forgetting', pad=6, fontweight='bold', fontsize=8)
    fig.tight_layout(); save_fig(fig, f'Exp1_Overlay_{dataset}')

    # (2) raw BWSE against the analytical prediction
    fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
    band(ax, bw, '#0072B2', 'o', '-', 'BWSE (measured)')
    ax.plot(EPS, EPS * slope.mean(), color='black', linestyle='--', linewidth=0.8, label=r'$\varepsilon\,\|\sigma\|_2$')
    style_x(ax); ax.set_ylabel('BWSE'); ax.legend(frameon=False)
    # ax.set_title(f'BWSE vs Prediction', pad=6, fontweight='bold', fontsize=8)
    fig.tight_layout(); save_fig(fig, f'Exp1_BWSE_Theory_{dataset}')

    # (3) pairwise: metric vs ACC drop (one point per seed and eps level)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), dpi=300)
    for ax, v, name, col in ((axes[0], bw, 'BWSE', '#0072B2'), (axes[1], tp, 'TPE', '#D55E00')):
        ax.scatter(drop.ravel(), v.ravel(), s=6, color=col, alpha=0.5)
        ax.set_xlabel('ACC drop (pp)'); ax.set_ylabel(name); ax.grid(True, axis='y')
        # ax.set_title(f'{name} vs ACC Drop', pad=6, fontweight='bold', fontsize=8)
    fig.tight_layout(); save_fig(fig, f'Exp1_Scatter_{dataset}')

class ReviewExperiment01A(unittest.TestCase):
    def test_review_experiment_00_A(self):
        for dataset in DATASETS:
            analyse_noise(dataset)

if __name__ == '__main__':
    unittest.main()