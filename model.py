"""8-qubit QNN: RY angle encoding + RealAmplitudes ansatz, readout <Z> on qubit 0."""
import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN

N_QUBITS = 8


def build_circuit(reps=3):
    x = ParameterVector("x", N_QUBITS)
    qc = QuantumCircuit(N_QUBITS)
    for i in range(N_QUBITS):
        qc.ry(x[i], i)
    ansatz = real_amplitudes(N_QUBITS, reps=reps, entanglement="linear")
    qc.compose(ansatz, inplace=True)
    return qc, list(x), list(ansatz.parameters)


class QNNClassifier(torch.nn.Module):
    """forward(x) -> p(digit == 1) = (1 - <Z_0>) / 2, shape (batch,)."""

    def __init__(self, reps=3, seed=0):
        super().__init__()
        qc, inputs, weights = build_circuit(reps)
        self.circuit = qc
        # Qiskit is little-endian: qubit 0 is the rightmost Pauli character.
        obs = SparsePauliOp("I" * (N_QUBITS - 1) + "Z")
        qnn = EstimatorQNN(
            circuit=qc,
            estimator=StatevectorEstimator(),
            observables=obs,
            input_params=inputs,
            weight_params=weights,
            default_precision=0.0,  # exact expectation values; >0 makes StatevectorEstimator add noise
        )
        init = np.random.default_rng(seed).uniform(-0.1, 0.1, qnn.num_weights)
        self.qnn = TorchConnector(qnn, initial_weights=init)

    def forward(self, x):
        return ((1 - self.qnn(x)) / 2).squeeze(-1)


def tiny_mlp(n_in=8, hidden=3):
    """Classical baseline with a comparable parameter count (8*3+3 + 3+1 = 31 vs QNN's 32)."""
    return torch.nn.Sequential(
        torch.nn.Linear(n_in, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1), torch.nn.Sigmoid(), torch.nn.Flatten(0)
    )
