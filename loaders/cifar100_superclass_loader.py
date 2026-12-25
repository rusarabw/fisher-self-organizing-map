import os
import numpy as np

class CIFAR100SuperclassFeatureLoader:
    """
    CIFAR-100 Superclass benchmark from pre-extracted features: 20 tasks, one per coarse label
    (5 fine classes each). Labels returned are FINE labels.
    seed=None keeps the standard superclass order; otherwise the ORDER of superclasses is permuted.
    """
    def __init__(self, feat_dir, tasks=20, classes_per_task=5, seed=None, coarse_map_path=None):
        self.T, self.C = tasks, classes_per_task
        coarse_map = np.load(coarse_map_path or os.path.join(feat_dir, 'cifar100_coarse_map.npy'))

        train = np.load(os.path.join(feat_dir, 'cifar100_train_feats.npz'))
        test  = np.load(os.path.join(feat_dir, 'cifar100_test_feats.npz'))
        X_tr, y_tr = train['X'], train['y']
        X_te, y_te = test['X'], test['y']

        order = np.arange(20) if seed is None else np.random.default_rng(seed).permutation(20)
        self.task_superclasses = order[:self.T]
        self.task_classes = [np.flatnonzero(coarse_map == s) for s in self.task_superclasses]

        self.train_task_data, self.test_task_data = {}, {}
        for t in range(self.T):
            mask_tr = np.isin(y_tr, self.task_classes[t])
            mask_te = np.isin(y_te, self.task_classes[t])
            self.train_task_data[t] = (X_tr[mask_tr], y_tr[mask_tr])
            self.test_task_data[t]  = (X_te[mask_te], y_te[mask_te])
            assert len(self.task_classes[t]) == self.C
            assert len(self.train_task_data[t][0]) == 500 * self.C   # 2500 train per task
            assert len(self.test_task_data[t][0])  == 100 * self.C   # 500 test per task

    def stream(self):
        for t in range(self.T):
            X_tr, y_tr = self.train_task_data[t]
            yield t, X_tr, y_tr