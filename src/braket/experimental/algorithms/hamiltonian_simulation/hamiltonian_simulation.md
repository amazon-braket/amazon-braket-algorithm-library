Hamiltonian simulation approximates the time evolution exp(-iHt) of a quantum system on a quantum computer. When the Hamiltonian is a sum of Pauli terms, Trotter-Suzuki product formulas split the evolution into short steps and approximate each step by a product of exponentials of the individual terms, each implemented as a Pauli rotation. This example implements the first-order Lie-Trotter formula and Suzuki formulas of any even order, simulates the dynamics of a transverse-field Ising chain and shows how the error decreases with the number of steps and the order of the formula.

<!--
[metadata-name]: Hamiltonian Simulation
[metadata-tags]: Advanced
[metadata-url]: https://github.com/amazon-braket/amazon-braket-algorithm-library/tree/main/src/braket/experimental/algorithms/hamiltonian_simulation
-->
