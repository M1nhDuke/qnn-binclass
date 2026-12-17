# qnn-binclass

An 8-qubit quantum neural network (Qiskit) that classifies MNIST digits **0 vs 1** after compressing each image to 8 features with PCA, compared against classical baselines on the same features.

## Pipeline

1. MNIST digits 0 and 1 (torchvision). Random training subset (default 500, `--n-train`); full official test split (2115 images).
2. Pixels / 255 → `StandardScaler` → `PCA(8)` → `MinMaxScaler` to [0, π]. Every step is fit on the training subset only.
3. **Encoding:** one `RY(xᵢ)` per qubit (angle encoding).
4. **Ansatz:** `real_amplitudes`, 8 qubits, reps=3, linear entanglement → 32 trainable parameters.
5. **Readout:** `EstimatorQNN` measuring ⟨Z⟩ on qubit 0, mapped to p(digit = 1) = (1 − ⟨Z⟩) / 2.
6. **Training:** `TorchConnector` + Adam (lr 0.05), binary cross-entropy, batch 32, 10 epochs. Exact statevector simulation (no shots, no noise).
7. **Baselines:** logistic regression and a tiny MLP (8→3→1, 31 parameters), trained on the same 8 features.

![circuit](results/figures/circuit.png)

## Results

| model | trainable params | test accuracy |
|---|---|---|
| QNN (8 qubits) | 32 | 99.10% |
| MLP 8→3→1 | 31 | 98.96% |
| Logistic regression | 9 | 99.62% |

Trained on 500 images, tested on 2115. PCA(8) keeps 53.1% of the variance.

![curves](results/figures/curves.png)

| Confusion matrix (QNN) | PCA explained variance |
|---|---|
| ![confusion](results/figures/confusion_qnn.png) | ![pca](results/figures/pca_variance.png) |

**Takeaway:** 0 vs 1 is nearly linearly separable after PCA, so the QNN matching the classical baselines shows that the quantum pipeline works end to end, not that it has a quantum advantage.

## Run it

```bash
python -m venv --system-site-packages .venv   # or a plain venv
# install torch + torchvision for your machine first, e.g. CPU:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

pytest -q                       # pipeline + QNN forward checks
python train.py                 # ~40 min on CPU; writes results/metrics.json
jupyter nbconvert --to notebook --execute --inplace results.ipynb   # figures -> results/figures/
```

`train.py` flags: `--n-train`, `--epochs`, `--reps`, `--lr`, `--batch-size`, `--seed`, `--out`.

**Why training is slow:** the parameter-shift gradient runs 2 × 32 circuits per sample, and Qiskit's `StatevectorEstimator` simulates each one gate by gate in Python (~11 ms per circuit), which works out to about 13 s per batch of 32.
