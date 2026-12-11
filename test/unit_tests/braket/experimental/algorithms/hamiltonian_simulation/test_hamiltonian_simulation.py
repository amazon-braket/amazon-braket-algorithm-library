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

from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

from braket.devices import LocalSimulator
from braket.experimental.algorithms.hamiltonian_simulation import (
    exact_time_evolution,
    get_hamiltonian_simulation_results,
    run_hamiltonian_simulation,
    trotter_circuit,
)

PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}

# Transverse-field Ising chain with an extra YY coupling so that not all terms commute
ISING = {"ZZI": 1.0, "IZZ": 1.0, "XII": 0.7, "IXI": 0.7, "IIX": 0.7, "YYI": 0.3}


def _matrix(hamiltonian):
    return sum(c * reduce(np.kron, [PAULIS[p] for p in s]) for s, c in hamiltonian.items())


def _trotter_error(order, n_steps, time=1.0):
    exact = expm(-1j * time * _matrix(ISING))
    circ = trotter_circuit(ISING, time, n_steps=n_steps, order=order)
    return np.linalg.norm(circ.to_unitary() - exact, 2)


def test_first_order_single_step_is_product_of_exponentials():
    circ = trotter_circuit(ISING, 0.4)
    expected = np.eye(8)
    for pauli_string, coefficient in ISING.items():
        expected = expm(-1j * 0.4 * coefficient * _matrix({pauli_string: 1.0})) @ expected
    assert np.allclose(circ.to_unitary(), expected)


def test_second_order_single_step_is_symmetric_product():
    hamiltonian = {"ZZ": 0.8, "XI": 0.5, "IX": -0.3}
    circ = trotter_circuit(hamiltonian, 0.6, order=2)
    half = [expm(-1j * 0.3 * c * _matrix({p: 1.0})) for p, c in hamiltonian.items()]
    expected = reduce(np.matmul, half) @ reduce(np.matmul, half[::-1])
    assert np.allclose(circ.to_unitary(), expected)


@pytest.mark.parametrize("hamiltonian", [{"ZZ": 1.0, "ZI": 0.5}, {"XYZ": 0.3}])
@pytest.mark.parametrize("order", [1, 2, 4])
def test_commuting_terms_are_exact(hamiltonian, order):
    circ = trotter_circuit(hamiltonian, 1.3, order=order)
    assert np.allclose(circ.to_unitary(), expm(-1j * 1.3 * _matrix(hamiltonian)))


@pytest.mark.parametrize("order, rate", [(1, 2), (2, 4), (4, 16)])
def test_error_scales_with_order(order, rate):
    # Doubling the number of steps reduces the error by about 2**order
    ratio = _trotter_error(order, 4) / _trotter_error(order, 8)
    assert rate * 0.8 < ratio < rate * 1.25


def test_higher_order_is_more_accurate():
    errors = [_trotter_error(order, 4) for order in (1, 2, 4)]
    assert errors[0] > errors[1] > errors[2]


def test_consecutive_rotations_are_merged():
    circ = trotter_circuit({"Z": 1.0, "X": 1.0}, 1.0, n_steps=3, order=2)
    # Three Strang steps Z/2 X Z/2 merge into Z/2 X Z X Z X Z/2
    assert [i.operator.name for i in circ.instructions].count("Rz") == 7
    expected = expm(-1j * 1.0 * _matrix({"Z": 1.0, "X": 1.0}))
    assert np.linalg.norm(circ.to_unitary() - expected, 2) < 0.05


def test_initial_state_and_unused_qubits():
    circ = trotter_circuit({"ZII": 1.0, "III": 2.0}, 0.5, initial_state=[1, 0, 1])
    assert circ.qubit_count == 3
    state = circ.to_unitary()[:, 0]
    expected = exact_time_evolution({"ZII": 1.0, "III": 2.0}, 0.5, [1, 0, 1])
    assert np.isclose(np.abs(np.vdot(expected, state)), 1)


def test_exact_time_evolution():
    state = exact_time_evolution({"X": 1.0}, np.pi / 4, [0])
    assert np.allclose(state, [np.cos(np.pi / 4), -1j * np.sin(np.pi / 4)])
    assert np.allclose(exact_time_evolution({"ZZ": 1.0}, 0.0), [1, 0, 0, 0])


def test_run_and_results_exact():
    circ = trotter_circuit(ISING, 1.0, n_steps=10, order=2, initial_state=[1, 0, 0])
    task = run_hamiltonian_simulation(circ, LocalSimulator(), shots=0)
    results = get_hamiltonian_simulation_results(task, ISING, 1.0, [1, 0, 0], verbose=True)
    assert results["fidelity"] > 0.999
    assert results["total_variation_distance"] < 0.01
    assert np.isclose(np.sum(results["probabilities"]), 1)
    assert np.isclose(np.sum(results["exact_probabilities"]), 1)


def test_run_and_results_with_shots():
    circ = trotter_circuit(ISING, 1.0, n_steps=10, order=2)
    task = run_hamiltonian_simulation(circ, LocalSimulator(), shots=2000)
    results = get_hamiltonian_simulation_results(task, ISING, 1.0, verbose=True)
    assert results["fidelity"] is None
    assert results["total_variation_distance"] < 0.1
    assert np.isclose(np.sum(results["probabilities"]), 1)


def test_results_verbose_output(capsys):
    circ = trotter_circuit({"X": 1.0}, 0.3)
    get_hamiltonian_simulation_results(
        run_hamiltonian_simulation(circ, LocalSimulator(), shots=0), {"X": 1.0}, 0.3
    )
    assert capsys.readouterr().out == ""
    get_hamiltonian_simulation_results(
        run_hamiltonian_simulation(circ, LocalSimulator(), shots=0), {"X": 1.0}, 0.3, verbose=True
    )
    assert "Fidelity with exact evolution: 1.000000" in capsys.readouterr().out


def test_results_require_all_qubits_measured():
    circ = trotter_circuit({"ZZ": 1.0}, 1.0)
    circ.measure(1)
    task = LocalSimulator().run(circ, shots=10)
    with pytest.raises(ValueError, match="measured"):
        get_hamiltonian_simulation_results(task, {"ZZ": 1.0}, 1.0)


@pytest.mark.parametrize(
    "hamiltonian, message",
    [
        ({}, "at least one term"),
        ({"ZZ": 1.0, "Z": 1.0}, "same length"),
        ({"ZA": 1.0}, "characters"),
        ({"ZZ": 1j}, "real"),
    ],
)
def test_invalid_hamiltonian(hamiltonian, message):
    with pytest.raises(ValueError, match=message):
        trotter_circuit(hamiltonian, 1.0)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_steps": 0}, "n_steps"),
        ({"n_steps": 1.5}, "n_steps"),
        ({"order": 0}, "order"),
        ({"order": 3}, "order"),
        ({"initial_state": [1]}, "one entry per qubit"),
        ({"initial_state": [2, 0]}, "only contain 0 and 1"),
    ],
)
def test_invalid_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        trotter_circuit({"ZZ": 1.0}, 1.0, **kwargs)
