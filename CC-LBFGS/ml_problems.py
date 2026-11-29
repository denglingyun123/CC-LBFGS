"""
Test problems for the application experiments of CC-LBFGS.

  * Regularized logistic regression on LIBSVM binary data sets
        l(x) = (1/N) sum_i log(1 + exp(-b_i a_i^T x)) + mu ||x||^2,  mu = 1e-2/N
  * Sparse signal recovery (basis pursuit) through the smooth dual of
        min ||x||_1 + ||x||^2/(2 alpha)  s.t.  Ax = b:
        phi(y) = -b^T y + (alpha/2) ||A^T y - P_[-1,1](A^T y)||^2

Every objective returns (f, g), as required by the fmin*_Loop solvers.
"""

import os
import urllib.request

import numpy as np
import scipy.sparse as sp

# ---------------------------------------------------------------------------
# LIBSVM data sets
# ---------------------------------------------------------------------------
LIBSVM_URL = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"

# name used in the paper -> (local file names tried in order, official download file)
DATASETS = {
    "australian":    (["australian_scale.test", "australian_scale"], "australian_scale"),
    "ijcnn1":        (["ijcnn1.test", "ijcnn1.t", "ijcnn1.t.bz2"], "ijcnn1.t.bz2"),
    "ionosphere":    (["ionosphere.test", "ionosphere_scale"], "ionosphere_scale"),
    "splice":        (["splice.test", "splice.t"], "splice.t"),
    "duke":          (["duke", "duke.bz2"], "duke.bz2"),
    "real-sim":      (["real-sim", "real-sim.bz2"], "real-sim.bz2"),
    "rcv1.binary":   (["rcv1_train.binary", "rcv1_train.binary.bz2"], "rcv1_train.binary.bz2"),
    "news20.binary": (["news20.binary", "news20.binary.bz2"], "news20.binary.bz2"),
}
PAPER_DATASETS = list(DATASETS)


def find_dataset(name, data_dir):
    """Return the path of a local copy of data set `name`, or None."""
    names = DATASETS[name][0] if name in DATASETS else [name]
    for fn in names:
        p = os.path.join(data_dir, fn)
        if os.path.isfile(p):
            return p
    return None


def download_dataset(name, data_dir):
    """Download the official LIBSVM file of `name` into data_dir (kept compressed)."""
    fn = DATASETS[name][1]
    dst = os.path.join(data_dir, fn)
    if not os.path.isfile(dst):
        os.makedirs(data_dir, exist_ok=True)
        print(f"  downloading {LIBSVM_URL + fn} ...", flush=True)
        urllib.request.urlretrieve(LIBSVM_URL + fn, dst + ".part")
        os.replace(dst + ".part", dst)
    return dst


def _read_libsvm_python(path):
    """Plain-Python LIBSVM reader (fallback when scikit-learn is unavailable)."""
    import bz2, gzip
    opener = bz2.open if path.endswith(".bz2") else gzip.open if path.endswith(".gz") else open
    labels, rows, cols, vals = [], [], [], []
    with opener(path, "rt") as fh:
        for i, line in enumerate(fh):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            labels.append(float(parts[0]))
            r = len(labels) - 1
            for tok in parts[1:]:
                j, v = tok.split(":")
                rows.append(r); cols.append(int(j) - 1); vals.append(float(v))
    n = max(cols) + 1 if cols else 0
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(labels), n))
    return A, np.asarray(labels)


def read_libsvm(path):
    """Read a LIBSVM file (.bz2/.gz also accepted). Returns (A csr, labels)."""
    try:
        from sklearn.datasets import load_svmlight_file
        A, b = load_svmlight_file(path)
        return sp.csr_matrix(A, dtype=np.float64), np.asarray(b, dtype=np.float64)
    except ImportError:
        return _read_libsvm_python(path)


def normalize_binary_labels(b):
    """Map binary labels (e.g. 0/1, 1/2) to {-1,+1}; standard rule."""
    b = np.asarray(b, dtype=np.float64).ravel()
    classes = np.unique(b)
    if classes.size != 2:
        raise ValueError("logistic regression expects a binary data set, "
                         f"found {classes.size} classes")
    if classes[0] == -1 and classes[1] == 1:
        return b
    return np.where(b == classes[-1], 1.0, -1.0)


class LogisticRegression:
    """l(x) = (1/N) sum log(1+exp(-b_i a_i^T x)) + mu ||x||^2.

    The loss is evaluated in an overflow-free form (logaddexp / expit), and
    A^T is formed once.
    """

    def __init__(self, A, b, mu=None):
        self.A = sp.csr_matrix(A)
        self.At = self.A.T.tocsr()
        self.b = normalize_binary_labels(b)
        self.N, self.n = self.A.shape
        self.mu = 1e-2 / self.N if mu is None else float(mu)

    def __call__(self, x):
        z = self.b * (self.A @ x)
        f = np.mean(np.logaddexp(0.0, -z)) + self.mu * float(x @ x)
        # d/dz log(1+exp(-z)) = -1/(1+exp(z)) = -expit(-z)
        w = -self.b * _expit(-z)
        g = (self.At @ w) / self.N + 2.0 * self.mu * x
        return f, g


def _expit(t):
    out = np.empty_like(t)
    pos = t >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-t[pos]))
    e = np.exp(t[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def load_logistic(name, data_dir, download=False):
    """Build the logistic regression problem of data set `name`."""
    path = find_dataset(name, data_dir)
    if path is None:
        if not download:
            raise FileNotFoundError(
                f"data set '{name}' not found in {data_dir} "
                f"(looked for {DATASETS.get(name, ([name],))[0]}); "
                "use --download or copy the LIBSVM file there")
        path = download_dataset(name, data_dir)
    A, b = read_libsvm(path)
    return LogisticRegression(A, b), path


# ---------------------------------------------------------------------------
# Sparse signal recovery (basis pursuit dual)
# ---------------------------------------------------------------------------
class BasisPursuitDual:
    """phi(y) = -b^T y + (alpha/2) ||A^T y - P(A^T y)||^2, P = projection onto [-1,1]^q."""

    def __init__(self, A, b, alpha):
        self.A = np.asarray(A, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.alpha = float(alpha)

    def primal(self, y):
        """x(y) = alpha (A^T y - P(A^T y))."""
        aty = self.A.T @ y
        return self.alpha * (aty - np.clip(aty, -1.0, 1.0))

    def __call__(self, y):
        aty = self.A.T @ y
        d = aty - np.clip(aty, -1.0, 1.0)
        f = -float(self.b @ y) + 0.5 * self.alpha * float(d @ d)
        g = -self.b + self.A @ (self.alpha * d)
        return f, g


def make_bp_instance(seed, p=512, q=1024, sparsity=0.1):
    """Random basis-pursuit instance, as in demo_basis_pursuit.m.

    A has i.i.d. N(0,1) entries; u has round(sparsity*q) nonzeros at random
    positions with N(0,1) values; b = A u; x0 ~ N(0,I); y0 = A x0 - b.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, q))
    k = int(round(sparsity * q))
    u = np.zeros(q)
    idx = rng.choice(q, size=k, replace=False)
    u[idx] = rng.standard_normal(k)
    b = A @ u
    x0 = rng.standard_normal(q)
    y0 = A @ x0 - b
    return A, u, b, y0
