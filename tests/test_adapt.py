"""ADAPT tests that depend on chemistry.

Migrated from tequila (tests/test_adapt.py) together with the chemistry module.
The purely qubit-based ADAPT tests stay in tequila.
"""

from itertools import combinations

import numpy
import openfermion
import pytest

import sunrise as sun


def make_test_molecule(nature):
    one = numpy.array([[-1.94102524, -0.31651552], [-0.31651552, -0.0887454]])
    two = numpy.array(
        [
            [
                [[1.02689005, 0.31648659], [0.31648659, 0.22767214]],
                [[0.31648659, 0.22767214], [0.85813498, 0.25556095]],
            ],
            [
                [[0.31648659, 0.85813498], [0.22767214, 0.25556095]],
                [[0.22767214, 0.25556095], [0.25556095, 0.76637672]],
            ],
        ]
    )

    return sun.Molecule(
        geometry="He 0.0 0.0 0.0",
        backend="base",
        one_body_integrals=one,
        two_body_integrals=two,
        nature=nature,
    )


@pytest.mark.parametrize("nature", ["qubit", "hybrid", "fermionic"])
def test_molecular_example(nature):
    mol = make_test_molecule(nature)
    if nature == "hybrid":
        mol.update_select("FF")
    Upost = mol.make_excitation_gate(angle="a", indices=[(0, 2)])
    Upost += mol.make_excitation_gate(angle="a", indices=[(1, 3)])
    operator_pool = sun.ADAPT.MolecularPool(molecule=mol, indices="UpCCSD")
    H = mol.make_hamiltonian()
    if nature == "fermionic":
        H = "H"
    solver = sun.ADAPT.Adapt(
        H=H,
        Upre=mol.prepare_reference(),
        Upost=Upost,
        operator_pool=operator_pool,
    )
    result = solver(operator_pool=operator_pool, label=0)
    energy = mol.compute_energy("fci")
    assert numpy.isclose(result.energy, energy, atol=1.0e-4)


@pytest.mark.parametrize("nature", ["qubit", "hybrid", "fermionic"])
def test_molecular_excited_example(nature):
    mol = make_test_molecule(nature)
    if nature == "hybrid":
        mol.update_select("FF")
    H = mol.make_hamiltonian()
    if nature == "fermionic":
        sparse_mat = openfermion.get_sparse_operator(
            H, n_qubits=2 * mol.n_orbitals
        ).toarray()
        eigenvalues, eigenvectors = numpy.linalg.eigh(sparse_mat)
        n_qubits = 2 * mol.n_orbitals
        H = "H"
    else:
        eigenvalues, eigenvectors = numpy.linalg.eigh(H.to_matrix())
        n_qubits = H.n_qubits
    reference_basis_state = 2 ** (n_qubits - 1) + 2 ** (n_qubits - 2)
    energies = []
    for i in range(len(eigenvalues)):
        if not numpy.isclose(
            eigenvectors[:, i][reference_basis_state], 0.0, atol=1.0e-4
        ):
            energies.append(eigenvalues[i])

    operator_pool = sun.ADAPT.MolecularPool(molecule=mol, indices="UpCCSD")

    circuits = []
    variables = {}
    for state in range(3):
        Upre = mol.prepare_reference()
        objective_factory = sun.ADAPT.ObjectiveFactorySequentialExcitedState(
            Upre=Upre,
            H=H,
            circuits=circuits,
            factors=[100.0] * len(circuits),
            molecule=mol,
        )
        solver = sun.ADAPT.Adapt(
            objective_factory=objective_factory,
            Upre=Upre,
            operator_pool=operator_pool,
        )
        result = solver(
            operator_pool=operator_pool, label=state, static_variables=variables
        )
        circuits.append(result.U)
        variables = {**variables, **result.variables}
        assert numpy.isclose(result.energy, energies[state], atol=1.0e-4)


@pytest.mark.parametrize(
    "nature, select, count",
    [
        ("qubit", "FFFF", 90),
        ("fermionic", "FFFF", 90),
        ("fermionic", "FFFFFF", 570),
        ("hybrid", "FFFF", 90),
        ("hybrid", "FFBF", 27),
    ],
)
def test_unpaired_pools(nature, select, count):
    n_orbitals = len(select)
    mol = sun.Molecule(
        backend="base",
        one_body_integrals=numpy.eye(n_orbitals),
        two_body_integrals=numpy.zeros([n_orbitals] * 4),
        nuclear_repulsion=0.0,
        n_electrons=4,
        nature=nature,
    )
    if nature == "hybrid":
        mol.update_select(select)

    # all spin-conserving singles and doubles, as the two sets of orbitals they connect:
    # bosonic orbitals (B) only take part in paired doubles
    excitations = set()
    for n in (1, 2):
        for p, q in combinations(combinations(range(2 * n_orbitals), n), 2):
            paired = n == 2 and all(x[0] % 2 == 0 and x[1] == x[0] + 1 for x in (p, q))
            if (
                not set(p) & set(q)
                and sum(i % 2 for i in p) == sum(i % 2 for i in q)
                and (paired or all(select[i // 2] == "F" for i in p + q))
            ):
                excitations.add(frozenset([frozenset(p), frozenset(q)]))
    assert len(excitations) == count
    occupied = set(range(4))
    from_occupied = {
        x
        for x in excitations
        if any(k <= occupied for k in x) and any(not k & occupied for k in x)
    }

    for indices, expected in [("UCCGSD", excitations), ("UCCSD", from_occupied)]:
        pool = sun.ADAPT.MolecularPool(molecule=mol, indices=indices).generators
        assert all(p % 2 == q % 2 for idx in pool for p, q in idx)
        # nothing twice, nothing missing
        assert len(pool) == len(expected)
        assert {frozenset(frozenset(x) for x in zip(*idx)) for idx in pool} == expected


@pytest.mark.parametrize("nature", ["qubit", "hybrid", "fermionic"])
def test_molecular_adapt_default_pool(nature):
    mol = make_test_molecule(nature)
    if nature == "hybrid":
        mol.update_select("FF")
    result = sun.ADAPT.run_molecular_adapt(mol)
    assert numpy.isclose(result.energy, mol.compute_energy("fci"), atol=1.0e-4)
