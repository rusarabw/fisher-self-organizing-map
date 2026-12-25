import os
import numpy as np

class SplitCIFAR100FeatureLoader:
    """
    Loader for pre-extracted CIFAR-100 features saved as .npz.
    Splits into 10 tasks of 10 classes each.
    """
    def __init__(self, feat_dir, tasks=10, classes_per_task=10, seed=None): 
        self.T = tasks
        self.C = classes_per_task

        train = np.load(os.path.join(feat_dir, 'cifar100_train_feats.npz'))
        test  = np.load(os.path.join(feat_dir, 'cifar100_test_feats.npz'))

        X_tr, y_tr = train['X'], train['y']
        X_te, y_te = test['X'], test['y']

        # class order: identity if seed is None, otherwise a per-seed permutation
        order = np.arange(100) if seed is None else np.random.default_rng(seed).permutation(100)
        self.task_classes = [order[t * self.C:(t + 1) * self.C] for t in range(self.T)]

        self.train_task_data = {}
        self.test_task_data  = {}

        for t in range(self.T):
            mask_tr = np.isin(y_tr, self.task_classes[t])
            mask_te = np.isin(y_te, self.task_classes[t])

            self.train_task_data[t] = (X_tr[mask_tr], y_tr[mask_tr])
            self.test_task_data [t] = (X_te[mask_te], y_te[mask_te])

    def stream(self):
        """Yields (task_id, X_train, y_train) for t=0..T-1"""
        for t in range(self.T):
            X_tr, y_tr = self.train_task_data[t]
            yield t, X_tr, y_tr