import numpy as np


class _FeatureLoader:
    """Shared logic: class-incremental split of pre-extracted features.
    Labels stay the original class ids; seed permutes the class order (None = natural order)."""

    def __init__(self, X_tr, y_tr, X_te, y_te, n_classes, sizes, seed):
        classes = np.unique(y_tr)
        assert len(classes) == n_classes, f"expected {n_classes} classes, found {len(classes)}"
        assert set(classes) == set(np.unique(y_te)), "train/test class sets differ"
        assert sum(sizes) == n_classes

        order = classes if seed is None else np.random.default_rng(seed).permutation(classes)
        bounds = np.cumsum([0] + list(sizes))
        self.T = len(sizes)
        self.dim = X_tr.shape[1]
        self.task_classes = [order[bounds[t]:bounds[t + 1]] for t in range(self.T)]

        self.train_task_data, self.test_task_data = {}, {}
        for t in range(self.T):
            m_tr = np.isin(y_tr, self.task_classes[t])
            m_te = np.isin(y_te, self.task_classes[t])
            self.train_task_data[t] = (X_tr[m_tr], y_tr[m_tr])
            self.test_task_data[t] = (X_te[m_te], y_te[m_te])

    def stream(self):
        """Yields (task_id, X_train, y_train)."""
        for t in range(self.T):
            X_tr, y_tr = self.train_task_data[t]
            yield t, X_tr, y_tr