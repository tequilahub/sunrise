import sys

import pytest
import tequila as tq
from numpy import allclose, eye, isclose

import sunrise as sun
from sunrise.valence_bond.fastspa.spa_classical_solver import spa_energy_for_graph


@pytest.mark.parametrize(
    "geom",
    [
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
        "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116",
    ],
)
@pytest.mark.parametrize("nature", ["qubit", "hybrid"])
def test_fast_spa_opt(geom, nature):
    tqmol = sun.Molecule(geometry=geom, basis_set="sto-3g", units="a", backend="pyscf")
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", units="a", nature=nature, backend="pyscf"
    )

    tqmol, tqedges = sun.CLPO.generate_CLPO_molecule_edges(mol=tqmol)
    snmol, snedges = sun.CLPO.generate_CLPO_molecule_edges(mol=snmol)

    tqU = tqmol.make_ansatz("SPA", edges=tqedges) + tqmol.UC(1, 2, "a")
    snU = snmol.make_ansatz("SPA", edges=snedges) + snmol.UC(1, 2, "a")

    tqres = tq.minimize(
        tq.ExpectationValue(H=tqmol.make_hamiltonian(), U=tqU), silent=True
    )
    snres = sun.minimize(
        sun.SPAFP.decompose(H=snmol.make_hamiltonian(), U=snU, grouping=4),
        silent=True,
        gradient="2-point",
        method_options={"finite_diff_rel_step": 1.0e-4},
    )

    assert isclose(tqres.energy, snres.energy)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
        "O 0.00000 0.00000 0.11779\nH 0.00000 0.75545 -0.47116\nH 0.00000 -0.75545 -0.47116",
    ],
)
@pytest.mark.parametrize("nature", ["qubit", "hybrid"])
def test_fast_spa_opt_orb(geom, nature):
    tqmol = sun.Molecule(geometry=geom, basis_set="sto-3g", units="a", backend="pyscf")
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", units="a", nature=nature, backend="pyscf"
    )

    tqmol, tqedges = sun.CLPO.generate_CLPO_molecule_edges(mol=tqmol)
    snmol, snedges = sun.CLPO.generate_CLPO_molecule_edges(mol=snmol)

    tqopt = sun.optimize_orbitals(
        molecule=tqmol,
        circuit=tqmol.make_ansatz("HCB-SPA", edges=tqedges),
        silent=True,
        use_hcb=True,
    )
    snopt = sun.SPAFP.run_spa(
        mol=snmol, edges=snedges, silent=True, initial_guess=False, grouping=4
    )

    assert isclose(tqopt.energy, snopt.energy)


def test_run_spa_cholesky():
    # with Cholesky vectors the orbitals are optimized without four-index tensors
    geom = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5\nH 0 0 6.0\nH 0 0 7.5"
    edges = [(0, 1), (2, 3), (4, 5)]
    exact = sun.Molecule(geometry=geom, basis_set="sto-3g", backend="pyscf")
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", backend="pyscf", cholesky_tolerance=1e-10
    )
    reference = sun.SPAFP.run_spa(mol=exact, edges=edges)
    opt = sun.SPAFP.run_spa(mol=mol, edges=edges)
    assert isclose(opt.energy, reference.energy, atol=1e-6)
    # the returned molecule and angles give the returned energy
    theta = list(opt.variables.values())
    energy = spa_energy_for_graph(opt.molecule, edges, theta)
    assert isclose(energy, opt.energy, atol=1e-8)

    
@pytest.mark.parametrize("grouping", [None, 4])
def test_run_spa_circuit_matches_classical(grouping):
    # a circuit instead of plain edges goes through decompose and fast_rdm
    geometry = "".join(f"H 0 0 {1.5 * i}\n" for i in range(6))
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", units="a")
    mol = mol.use_native_orbitals()
    edges = [(0, 1), (2, 3), (4, 5)]
    guess = eye(mol.n_orbitals)
    for i, j in edges:
        guess[i, j], guess[j, i] = 1.0, -1.0

    classical = sun.SPAFP.run_spa(mol, edges, initial_guess=guess.T, silent=True)
    U = mol.make_ansatz(name="HCB-SPA", edges=edges)
    circuit = sun.SPAFP.run_spa(
        mol, U, initial_guess=guess.T, silent=True, grouping=grouping
    )

    assert isclose(classical.energy, circuit.energy)


def test_decompose_list_of_hamiltonians():
    geometry = "".join(f"H 0 0 {1.5 * i}\n" for i in range(6))
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", units="a")
    mol = mol.use_native_orbitals()
    U = mol.make_ansatz(name="HCB-SPA", edges=[(0, 1), (2, 3), (4, 5)])
    H = [
        mol.make_hardcore_boson_hamiltonian(),
        tq.paulis.Z(0) + 2.0 * tq.paulis.Z(0) * tq.paulis.Z(5),
        tq.paulis.X(0) * tq.paulis.X(1) + 0.5,
        tq.paulis.I() * 2.5,
    ]
    variables = {k: 0.1 * (i + 1) for i, k in enumerate(U.extract_variables())}

    X = sun.SPAFP.decompose(H=H, U=U, nolist=False, grouping=4)
    ref = tq.ExpectationValue(H=H, U=U, shape=[len(H)])

    assert allclose(tq.simulate(X, variables), tq.simulate(ref, variables))


def test_decompose_large_circuit_default_recursion_limit():
    # 40 qubits used to need a raised recursion limit
    geometry = "".join(f"H 0 0 {1.5 * i}\n" for i in range(40))
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", units="a")
    mol = mol.use_native_orbitals()
    edges = [(2 * i, 2 * i + 1) for i in range(20)]
    variables, energy = sun.SPAFP.spa_solve_graph(mol=mol, graph=edges)
    U = mol.make_ansatz(name="HCB-SPA", edges=edges)

    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(1000)
    try:
        E = sun.SPAFP.decompose(H=mol.make_hardcore_boson_hamiltonian(), U=U)
        assert isclose(tq.simulate(E, variables), energy)
    finally:
        sys.setrecursionlimit(limit)
