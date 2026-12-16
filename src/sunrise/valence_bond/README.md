# valence_bond – valence bond methods

Methods built on SPA-type circuits, which pair up orbitals along the edges of a graph, one electron pair per edge. Each lives in its own subpackage; choosing the edges is done in [`graph_selection`](../graph_selection).

| Subpackage | What it does | Entry point |
|---|---|---|
| `fastspa` | SPA with orbital optimization, with the (HCB) expectation values split into smaller pieces to speed it up | `sun.SPAFP.run_spa` |
| `MCVBT` | multi-configurational valence bond theory: several graphs combined into one wavefunction | `sun.mcvbt` |

## fastspa – fast SPA through circuit decomposition

An SPA circuit factorizes over clusters of orbitals, so its expectation values (usually of the hard-core boson Hamiltonian) can be split into smaller ones.
Each RDM element is expanded in Pauli strings, $\langle O\rangle_U = \sum_k c_k \langle P_k\rangle_U$, and each $\langle P_k\rangle_U$ is the product of the expectation values on the clusters, $\langle P_{k,0}\rangle_{U_0} \langle P_{k,1}\rangle_{U_1} \cdots$.
Only these local expectation values are computed, instead of simulating the full system.
It works on qubit (hard-core boson / Jordan-Wigner) circuits; fermionic circuits (`FCircuit`) are not decomposed.

- `run_spa` – optimize an SPA circuit together with the orbitals, using the decomposition for the RDMs. `grouping=` sets the clusters: None follows the circuit connectivity, a number groups blocks of about that size, a list sets them by hand.
- `decompose`, `make_decomposed_clusters`, `make_decomposed_circuits` – split a circuit and its expectation values into independent clusters
- `fast_rdm`, `fast_qtensor` – RDMs and tensors of expectation values from the decomposed circuits
- `spa_solve_graph`, `spa_angles_for_graph`, `spa_rdms`, `spa_rdms_bosonic` – classical SPA solution of a graph and its (spin-free or bosonic) RDMs, without simulating any circuit

```python
import sunrise as sun
from numpy import eye

geometry = "".join(f"H 0 0 {i}\n" for i in range(8))
mol = sun.Molecule(
    geometry=geometry, basis_set="sto-3g", units="a"
).use_native_orbitals()
edges = [(2 * i, 2 * i + 1) for i in range(mol.n_orbitals // 2)]  # H-H H-H H-H H-H

initial_guess = eye(mol.n_orbitals)  # bonding/antibonding pair on each edge
for i, j in edges:
    initial_guess[i, j] = 1
    initial_guess[j, i] = -1

opt = sun.SPAFP.run_spa(mol, edges, initial_guess=initial_guess.T, silent=True)
print(opt.energy)  # -4.2620 (Hartree)
```

For larger molecules, combine it with the CLPO orbitals and edges (see [`orbital_transformations`](../orbital_transformations)).

**See also:** [example](../../../examples/fastspa/fastspa_example.py) · [VB embedding example](../../../examples/VB_embedding/embedding.py) · [tests](../../../tests/test_fastspa.py)

## MCVBT – multi-configurational valence bond theory

A single pair-ansatz circuit (e.g. SPA) describes one "bonding pattern" of a molecule. MCVBT combines **several graphs** (several valence-bond structures, like resonance structures) into one wavefunction

$$|\Psi\rangle = \sum_k c_k\, U_k |0\rangle$$

and finds the coefficients $c_k$ by solving a small generalized eigenvalue problem (`solve_gem` in `MCVBT/gem.py`) built from the overlaps and Hamiltonian matrix elements between the circuits (`MCVBT/big_exp.py`).

```python
import sunrise as sun

mol = sun.Molecule(
    geometry="H 1.5 0 0\nH 0 0 0\nH 1.5 0 1.5\nH 0 0 1.5", basis_set="sto-6g"
).use_native_orbitals()
graphs = [[(0, 1), (2, 3)], [(0, 3), (1, 2)], [(0, 2), (1, 3)]]
solver = sun.mcvbt(mol=mol, graphs=graphs, solver="qulacs")
solver.calculate_groundstate()
solver.compare_to_fci()
```

<p align="center"><img src="mcvbt_graphs.png" width="560" alt="Three H4 graphs"/></p>

*The three H₄ graphs of the snippet: each one is an SPA circuit $U_k$, and MCVBT mixes them like resonance structures.*

Results are also written to a CSV file (`filename=`).

**Background:** [Kottmann & Scala, *Quantum Algorithmic Approach to Multiconfigurational Valence Bond Theory: Insights from Interpretable Circuit Design*, JCTC 2024](https://doi.org/10.1021/acs.jctc.3c00565) · **See also:** [example](../../../examples/MCVBT/MCVBT_example.py)
