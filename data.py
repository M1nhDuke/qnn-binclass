"""MNIST 0-vs-1 -> standardize -> PCA(8) -> scale to [0, pi]. All transforms fit on train only."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torchvision.datasets import MNIST

N_COMPONENTS = 8


def load_digits01(root="data", train=True):
    ds = MNIST(root, train=train, download=True)
    mask = (ds.targets == 0) | (ds.targets == 1)
    x = ds.data[mask].reshape(-1, 28 * 28).numpy().astype(np.float32) / 255.0
    return x, ds.targets[mask].numpy().astype(np.float32)


def make_pipeline_pca(seed=0):
    # MinMax is fit on train, so test features may fall slightly outside [0, pi]; clip in prepare().
    return make_pipeline(
        StandardScaler(),
        PCA(N_COMPONENTS, random_state=seed),
        MinMaxScaler((0, np.pi)),
    )


def prepare(n_train=500, seed=0, root="data"):
    """Returns (x_train, y_train, x_test, y_test, fitted_pipeline)."""
    x_tr, y_tr = load_digits01(root, train=True)
    x_te, y_te = load_digits01(root, train=False)
    idx = np.random.default_rng(seed).choice(len(x_tr), size=min(n_train, len(x_tr)), replace=False)
    x_tr, y_tr = x_tr[idx], y_tr[idx]
    pipe = make_pipeline_pca(seed).fit(x_tr)
    f_tr = np.clip(pipe.transform(x_tr), 0, np.pi).astype(np.float32)  # float rounding can dip just below 0
    f_te = np.clip(pipe.transform(x_te), 0, np.pi).astype(np.float32)
    return f_tr, y_tr, f_te, y_te, pipe
