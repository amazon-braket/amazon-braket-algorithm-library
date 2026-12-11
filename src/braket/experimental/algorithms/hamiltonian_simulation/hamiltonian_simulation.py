# Copyright Amazon.com Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.

from typing import Any

import numpy as np
from scipy.linalg import expm

from braket.circuits import Circuit
from braket.devices import Device
from braket.experimental.algorithms.variational_quantum_eigensolver import (
    hamiltonian_matrix,
    pauli_rotation,
)
from braket.tasks import QuantumTask

# A Hamiltonian is a mapping from Pauli strings to real coefficients, e.g.
# {"ZZ": 1.0, "XI": 0.5, "IX": 0.5}. The i-th character acts on qubit i. This is the
# same format as used by the variational quantum eigensolver.
Hamiltonian = dict[str, float]


def trotter_circuit(
    hamiltonian: Hamiltonian,
    time: float,
    n_steps: int = 1,
    order: int = 1,
    initial_state: list[int] | None = None,
) -> Circuit:
    """Circuit approximating exp(-i * time * H) with a Trotter-Suzuki product formula.

    The Hamiltonian H = sum_j c_j P_j is split into its Pauli terms and the evolution is
    divided into n_steps steps of length dt = time / n_steps. Each step applies the
    product formula of the requested order:

    - order 1 (Lie-Trotter): S_1(dt) = prod_j exp(-i * c_j * dt * P_j)
    - order 2 (Strang): S_2(dt) = prod_j exp(-i * c_j * dt / 2 * P_j) followed by the
      same product in reverse order
    - order 2k for k > 1 (Suzuki): S_2k(dt) = S_(2k-2)(p_k dt)^2 S_(2k-2)((1 - 4 p_k) dt)
      S_(2k-2)(p_k dt)^2 with p_k = 1 / (4 - 4^(1 / (2k - 1)))

    The error of the full evolution scales as O(time^(order + 1) / n_steps^order).
    Identity terms only add a global phase and are omitted. Consecutive rotations about
    the same Pauli string, such as the two halves at the boundary of second-order steps,
    are merged into one rotation.

    Args:
        hamiltonian (Hamiltonian): Mapping from Pauli strings to real coefficients.
        time (float): Evolution time.
        n_steps (int): Number of Trotter steps. Defaults to 1.
        order (int): Order of the product formula, either 1 or a positive even number.
            Defaults to 1.
        initial_state (list[int] | None): Computational basis state to start from, e.g.
            [1, 0, 0]. Defaults to the all-zero state.

    Returns:
        Circuit: The Trotterized time evolution circuit.
    """
    n_qubits = _validate_hamiltonian(hamiltonian)
    if not isinstance(n_steps, int | np.integer) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer.")
    if not isinstance(order, int | np.integer) or order < 1 or (order > 1 and order % 2):
        raise ValueError("order must be 1 or a positive even integer.")
    _validate_initial_state(initial_state, n_qubits)

    terms = [(p, c) for p, c in hamiltonian.items() if set(p) != {"I"}]
    dt = time / n_steps
    exponentials = []
    for _ in range(n_steps):
        exponentials.extend(_product_formula(terms, dt, order))

    circ = Circuit()
    if initial_state is not None:
        for qubit, bit in enumerate(initial_state):
            if bit:
                circ.x(qubit)
    for pauli_string, weight in _merge_consecutive(exponentials):
        # pauli_rotation(P, angle) implements exp(-i * angle / 2 * P)
        circ.add_circuit(pauli_rotation(pauli_string, 2 * weight))

    unused_qubits = sorted(set(range(n_qubits)) - {int(q) for q in circ.qubits})
    if unused_qubits:
        circ.i(unused_qubits)
    return circ


def exact_time_evolution(
    hamiltonian: Hamiltonian, time: float, initial_state: list[int] | None = None
) -> np.ndarray:
    """State exp(-i * time * H)|initial_state> computed by exact matrix exponentiation.

    This scales exponentially with the number of qubits and is intended as a reference
    for small systems.

    Args:
        hamiltonian (Hamiltonian): Mapping from Pauli strings to real coefficients.
        time (float): Evolution time.
        initial_state (list[int] | None): Computational basis state to start from.
            Defaults to the all-zero state.

    Returns:
        np.ndarray: The evolved state vector, with qubit 0 as the most significant bit.
    """
    n_qubits = _validate_hamiltonian(hamiltonian)
    _validate_initial_state(initial_state, n_qubits)
    index = int("".join(str(b) for b in initial_state), 2) if initial_state else 0
    state = np.zeros(2**n_qubits, dtype=complex)
    state[index] = 1
    return expm(-1j * time * hamiltonian_matrix(hamiltonian)) @ state


def run_hamiltonian_simulation(circuit: Circuit, device: Device, shots: int = 1000) -> QuantumTask:
    """Run a Hamiltonian simulation circuit on a device.

    With shots=0 a state vector result type is added to the circuit, which requires a
    simulator that supports it, such as the local state vector simulator. With shots > 0
    all qubits are measured in the computational basis.

    Args:
        circuit (Circuit): Circuit returned by `trotter_circuit`.
        device (Device): Braket device to run on.
        shots (int): Number of measurement shots. Defaults to 1000.

    Returns:
        QuantumTask: The task running the circuit.
    """
    if shots == 0:
        circuit = circuit.copy().state_vector()
    return device.run(circuit, shots=shots)


def get_hamiltonian_simulation_results(
    task: QuantumTask,
    hamiltonian: Hamiltonian,
    time: float,
    initial_state: list[int] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compare the result of `run_hamiltonian_simulation` with exact time evolution.

    Args:
        task (QuantumTask): Task returned by `run_hamiltonian_simulation`.
        hamiltonian (Hamiltonian): The simulated Hamiltonian.
        time (float): The evolution time.
        initial_state (list[int] | None): The initial computational basis state.
            Defaults to the all-zero state.
        verbose (bool): Whether to print a summary. Defaults to False.

    Returns:
        dict[str, Any]: Dictionary containing:
            - probabilities: Measured (or, for shots=0, simulated) probability of each
              computational basis state
            - exact_probabilities: Probabilities from exact time evolution
            - total_variation_distance: Half the L1 distance between both distributions
            - fidelity: |<exact|simulated>|^2, only available for shots=0, else None
    """
    exact_state = exact_time_evolution(hamiltonian, time, initial_state)
    exact_probabilities = np.abs(exact_state) ** 2
    n_qubits = len(next(iter(hamiltonian)))

    result = task.result()
    fidelity = None
    if result.task_metadata.shots == 0:
        state = np.asarray(result.values[0])
        probabilities = np.abs(state) ** 2
        fidelity = float(np.abs(np.vdot(exact_state, state)) ** 2)
    else:
        if [int(q) for q in result.measured_qubits] != list(range(n_qubits)):
            raise ValueError("All qubits of the Hamiltonian must be measured in order.")
        probabilities = np.zeros(2**n_qubits)
        for bitstring, probability in result.measurement_probabilities.items():
            probabilities[int(bitstring, 2)] = probability

    total_variation_distance = float(0.5 * np.sum(np.abs(probabilities - exact_probabilities)))
    if verbose:
        print(f"Total variation distance to exact evolution: {total_variation_distance:.4f}")
        if fidelity is not None:
            print(f"Fidelity with exact evolution: {fidelity:.6f}")
    return {
        "probabilities": probabilities,
        "exact_probabilities": exact_probabilities,
        "total_variation_distance": total_variation_distance,
        "fidelity": fidelity,
    }


def _product_formula(
    terms: list[tuple[str, float]], dt: float, order: int
) -> list[tuple[str, float]]:
    """Sequence of (Pauli string, weight) pairs, each standing for exp(-i * weight * P)."""
    if order == 1:
        return [(p, c * dt) for p, c in terms]
    if order == 2:
        half_step = [(p, c * dt / 2) for p, c in terms]
        return half_step + half_step[::-1]
    p_k = 1 / (4 - 4 ** (1 / (order - 1)))
    outer = _product_formula(terms, p_k * dt, order - 2)
    middle = _product_formula(terms, (1 - 4 * p_k) * dt, order - 2)
    return outer + outer + middle + outer + outer


def _merge_consecutive(exponentials: list[tuple[str, float]]) -> list[tuple[str, float]]:
    merged = []
    for pauli_string, weight in exponentials:
        if merged and merged[-1][0] == pauli_string:
            merged[-1] = (pauli_string, merged[-1][1] + weight)
        else:
            merged.append((pauli_string, weight))
    return merged


def _validate_hamiltonian(hamiltonian: Hamiltonian) -> int:
    if not hamiltonian:
        raise ValueError("The Hamiltonian must contain at least one term.")
    lengths = {len(p) for p in hamiltonian}
    if len(lengths) != 1:
        raise ValueError("All Pauli strings must have the same length.")
    if not all(set(p) <= set("IXYZ") for p in hamiltonian):
        raise ValueError("Pauli strings may only contain the characters I, X, Y and Z.")
    if not all(np.isclose(np.imag(c), 0) for c in hamiltonian.values()):
        raise ValueError("Hamiltonian coefficients must be real.")
    return lengths.pop()


def _validate_initial_state(initial_state: list[int] | None, n_qubits: int) -> None:
    if initial_state is None:
        return
    if len(initial_state) != n_qubits:
        raise ValueError("initial_state must have one entry per qubit.")
    if not set(initial_state) <= {0, 1}:
        raise ValueError("initial_state may only contain 0 and 1.")
