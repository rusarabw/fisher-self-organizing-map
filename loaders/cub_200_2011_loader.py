import os
import numpy as np
from loaders.super_loader import _FeatureLoader

class CUB200Loader(_FeatureLoader):
    """Pre-extracted CUB-200-2011 features (ResNet-50, 2048-d). 20 tasks x 10 classes by default."""

    def __init__(self, feat_dir, tasks=20, classes_per_task=10, seed=None):
        train = np.load(os.path.join(feat_dir, 'cub200_train_feats.npz'))
        test = np.load(os.path.join(feat_dir, 'cub200_test_feats.npz'))
        X_tr, y_tr, X_te, y_te = train['X'], train['y'], test['X'], test['y']

        lo = min(y_tr.min(), y_te.min())
        y_tr, y_te = y_tr - lo, y_te - lo
        assert y_tr.max() == 199, "unexpected CUB label range"

        super().__init__(X_tr, y_tr, X_te, y_te, 200, [classes_per_task] * tasks, seed)