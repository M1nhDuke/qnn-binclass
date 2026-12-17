import numpy as np
import torch

from data import N_COMPONENTS, prepare
from model import QNNClassifier


def test_pipeline_shapes_and_ranges():
    f_tr, y_tr, f_te, y_te, pipe = prepare(n_train=200, seed=0)
    assert f_tr.shape == (200, N_COMPONENTS) and f_te.shape[1] == N_COMPONENTS
    assert set(np.unique(y_tr)) <= {0.0, 1.0} and set(np.unique(y_te)) == {0.0, 1.0}
    for f in (f_tr, f_te):
        assert f.min() >= 0 and f.max() <= np.pi + 1e-6
    # fit on train only: the pipeline saw exactly the 200 training samples
    assert pipe.named_steps["standardscaler"].n_samples_seen_ == 200


def test_qnn_forward_returns_probabilities():
    model = QNNClassifier(reps=1)
    p = model(torch.rand(4, N_COMPONENTS) * np.pi)
    assert p.shape == (4,)
    assert torch.all((p >= 0) & (p <= 1))
