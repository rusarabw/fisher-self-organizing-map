import numpy as np
import torch
from algorithms.satsom import SatSOM, SatSOMParameters


class SatSOMAdapter:
    """NumPy-facing wrapper so SatSOM plugs into find_r_metrices_combined unchanged."""

    def __init__(self, m, n, dim, learning_rate=0.5, sigma=30.0, seed=None, Lr=0.01, Lr_bias=0.2, Lr_sigma=0.05, q=0.005, p=10.0, n_classes=100):
        self.m, self.n, self.dim = m, n, dim
        self._n_classes = n_classes
        torch.manual_seed(0 if seed is None else seed)
        self._som = SatSOM(SatSOMParameters(
            grid_shape=(m, n), input_dim=dim, output_dim=n_classes,
            initial_lr=learning_rate, initial_sigma=sigma,
            Lr=Lr, Lr_bias=Lr_bias, Lr_sigma=Lr_sigma, q=q, p=p))

        init = np.random.default_rng(seed).random((m, n, dim))
        self._som.weights.data = torch.from_numpy(init.reshape(-1, dim)).float()

    @property
    def weights(self):
        """(m, n, dim) NumPy view; row-major, so divmod(idx, n) matches helper.py."""
        return self._som.weights.detach().cpu().numpy().reshape(self.m, self.n, self.dim)

    def find_bmu(self, x):
        with torch.no_grad():
            flat = int(self._som.find_bmu(
                torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).item())
        i, j = divmod(flat, self.n)
        return (i, j), float(np.linalg.norm(self.weights[i, j] - x))

    def neighborhood(self, bmu_idx, sigma_t):
        """Standard Gaussian over the grid (API parity with EWCTASOM; SatSOM trains with its own)."""
        ii, jj = np.meshgrid(np.arange(self.m), np.arange(self.n), indexing="ij")
        sq = (ii - bmu_idx[0]) ** 2 + (jj - bmu_idx[1]) ** 2
        return np.exp(-sq / (2 * sigma_t ** 2 + 1e-9))

    def map_vects(self, data, chunk=4096):
        data = np.asarray(data)
        out = []
        with torch.no_grad():
            for s in range(0, len(data), chunk):
                x = torch.as_tensor(data[s:s + chunk], dtype=torch.float32)
                out.append(self._som.find_bmu(x).cpu().numpy())
        flat = np.concatenate(out)
        return np.stack(np.divmod(flat, self.n), axis=1)         # (N, 2) coordinates

    def fit(self, data, epochs=10, shuffle=True, random_state=42, labels=None):
        """Same signature as EWCTASOM.fit. Labels are optional and never affect the map."""
        data = np.asarray(data)
        n_samples = len(data)
        if n_samples == 0:
            return
        X = torch.as_tensor(data, dtype=torch.float32)
        Y = None
        if labels is not None:
            Y = torch.nn.functional.one_hot(
                torch.as_tensor(labels, dtype=torch.long), self._n_classes).float()

        self._som.train()
        rng = np.random.default_rng(random_state)
        for epoch in range(epochs):
            idx = rng.permutation(n_samples) if shuffle else np.arange(n_samples)
            print(f"SatSOM epoch {epoch + 1}/{epochs}")
            for k in idx:
                self._som.step(X[k], None if Y is None else Y[k])