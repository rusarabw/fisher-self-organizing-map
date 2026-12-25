import glob, os, re
import numpy as np

TRAIN_SESSIONS, TEST_SESSIONS = {1, 2, 4, 5, 6, 8, 9, 11}, {3, 7, 10}

class Core50NCFeatureLoader:
    """
    CORe50 New Classes (NC) schedule, 
    runs 0-9: 9 batches (10 classes, then 8 x 5). 
    Training = all training-session frames of the batch's classes. 
    Official session split (train: 1,2,4,5,6,8,9,11; test: 3,7,10). 
    Per-task test sets give task-incremental (Multi-Task NC-style) evaluation; 
    `full_test` holds the complete 50-class test set (original NC evaluation).
    Labels are object numbers - 1 (0..49).
    """
    def __init__(self, feat_dir="features\\core50", run=0, filelist_dir="datasets\\core50\\batches_filelists", train_stride=1):
        train = np.load(os.path.join(feat_dir, "core50_train_feats.npz"))
        test = np.load(os.path.join(feat_dir, "core50_test_feats.npz"))
        assert "sess" in train.files and "sess" in test.files, \
            "these features have no session info: re-run extract_core50_features.py"
        assert set(map(int, np.unique(train["sess"]))) == TRAIN_SESSIONS
        assert set(map(int, np.unique(test["sess"]))) == TEST_SESSIONS
        X_tr, y_tr = train["X"], train["y"].astype(np.int64)
        X_te, y_te = test["X"], test["y"].astype(np.int64)
        assert y_tr.min() == 0 and y_tr.max() == 49 and len(np.unique(y_tr)) == 50

        batches = self._official_batches(filelist_dir, run)            

        self.T, self.dim, self.run = len(batches), X_tr.shape[1], run
        self.task_classes = [np.array(b) - 1 for b in batches]
        self.full_test = (X_te, y_te)                                  

        self.train_task_data, self.test_task_data = {}, {}
        for t, cls in enumerate(self.task_classes):
            idx_tr = np.flatnonzero(np.isin(y_tr, cls))[::train_stride]  
            idx_te = np.flatnonzero(np.isin(y_te, cls))
            self.train_task_data[t] = (X_tr[idx_tr], y_tr[idx_tr])
            self.test_task_data[t] = (X_te[idx_te], y_te[idx_te])

    @staticmethod
    def _official_batches(filelist_dir, run):
        out = []
        for b in range(9):
            pat = os.path.join(filelist_dir, "**", "NC_inc", f"run{run}", f"train_batch_{b:02d}_filelist.txt")
            hits = glob.glob(pat, recursive=True)
            if not hits:
                raise FileNotFoundError(f"no file matching {pat}")
            objs = set()
            with open(hits[0]) as f:
                for ln in f:
                    m = re.search(r"s\d+[/\\]o(\d+)[/\\]", ln) or re.search(r"C_\d+_(\d+)_\d+", ln)
                    if m:
                        objs.add(int(m.group(1)))
            out.append(sorted(objs))
        assert [len(b) for b in out] == [10] + [5] * 8, [len(b) for b in out]
        assert sorted(o for b in out for o in b) == list(range(1, 51))
        return out

    def stream(self):
        """Yields (task_id, X_train, y_train)."""
        for t in range(self.T):
            X_tr, y_tr = self.train_task_data[t]
            yield t, X_tr, y_tr