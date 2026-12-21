import numpy
import openfermion
import pytest
import tequila as tq

import sunrise as sun
from sunrise.fermionic_operations import gates, operators

HAS_PYSCF = "pyscf" in sun.qubit_base.INSTALLED_QCHEMISTRY_BACKENDS


def difference(a, b):
    return max(map(abs, openfermion.normal_ordered(a - b).terms.values()), default=0.0)


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
def test_integrals_round_trip():
    mol = sun.Molecule(geometry="Li 0 0 0\nH 0 0 1.6", basis_set="sto-3g")
    c, h, g = mol.get_integrals(ordering="openfermion")
    H = operators.operator_from_integrals(c, h, g.elems)
    # the same operator as openfermion builds from the molecule
    reference = openfermion.get_fermion_operator(mol.make_molecular_hamiltonian())
    assert difference(H, reference) < 1e-10
    c2, h2, g2 = operators.integrals_from_operator(H)
    assert numpy.isclose(c, c2)
    assert numpy.allclose(h, h2)
    assert numpy.allclose(g.elems, g2)


def test_spin_operators():
    n = 3
    assert difference(operators.sz_op(n), openfermion.sz_operator(n)) < 1e-10
    assert difference(operators.sp_op(n), openfermion.s_plus_operator(n)) < 1e-10
    assert difference(operators.s2_op(n), openfermion.s_squared_operator(n)) < 1e-10
    assert (
        difference(
            operators.sm_op(n),
            openfermion.hermitian_conjugated(openfermion.s_plus_operator(n)),
        )
        < 1e-10
    )
    assert (
        difference(sun.number_op(3), sun.creation_op(3) * sun.annihilation_op(3)) == 0
    )


@pytest.mark.parametrize(
    ("hamiltonian", "message"),
    [
        (sun.number_op(0), "not spin-adapted"),  # spin up only
        (
            sun.creation_op(0) * sun.annihilation_op(1)
            + sun.creation_op(1) * sun.annihilation_op(0),
            "not spin-adapted",
        ),
        (
            sun.creation_op(0) * sun.creation_op(1)
            + sun.annihilation_op(1) * sun.annihilation_op(0),
            "terms other",
        ),
        (sun.creation_op(0, 1j) * sun.annihilation_op(0), "not hermitian"),
        (
            sun.creation_op(0, 1j) * sun.annihilation_op(2)
            + sun.creation_op(2, -1j) * sun.annihilation_op(0)
            + sun.creation_op(1, 1j) * sun.annihilation_op(3)
            + sun.creation_op(3, -1j) * sun.annihilation_op(1),
            "complex",
        ),
    ],
)
def test_integrals_from_operator_errors(hamiltonian, message):
    with pytest.raises(tq.TequilaException, match=message):
        operators.integrals_from_operator(hamiltonian)


GEOMETRY = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize("backend", sorted(sun.expval.INSTALLED_FERMIONIC_BACKENDS))
def test_expectation_value_without_molecule(backend):
    mol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", nature="fermionic")
    c, h, g = mol.get_integrals(ordering="openfermion")
    H = operators.operator_from_integrals(c, h, g.elems)
    U = mol.make_ansatz("UpCCGSD")
    variables = {k: 0.1 * (i + 1) for i, k in enumerate(U.extract_variables())}
    # orbitals from the operator, electrons from the initial state of U
    without = sun.simulate(sun.ExpectationValue(U=U, H=H), variables, backend=backend)
    with_mol = sun.simulate(
        sun.ExpectationValue(U=U, mol=mol), variables, backend=backend
    )
    assert numpy.isclose(without, with_mol)
    with pytest.raises(tq.TequilaException, match="initial_state"):
        sun.ExpectationValue(U=sun.gates.UR(0, 1, "a"), H=H)


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
def test_exact_energy():
    mol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g")
    c, h, g = mol.get_integrals(ordering="openfermion")
    H = operators.operator_from_integrals(c, h, g.elems)
    assert numpy.isclose(operators.exact_energy(H, 4), mol.compute_energy("fci"))
    # odd number of electrons, which a sunrise molecule can not hold
    exact = openfermion.jw_get_ground_state_at_particle_number(
        openfermion.get_sparse_operator(H), 3
    )[0]
    assert numpy.isclose(operators.exact_energy(H, 3), exact)
    # a spin field is not spin-adapted: exact diagonalization of the sparse matrix instead
    H_field = H + 0.3 * operators.sz_op(mol.n_orbitals)
    exact = openfermion.jw_get_ground_state_at_particle_number(
        openfermion.get_sparse_operator(H_field), 4
    )[0]
    assert numpy.isclose(operators.exact_energy(H_field, 4), exact)
    with pytest.raises(tq.TequilaException, match="conserve"):
        operators.exact_energy(H + sun.creation_op(0) + sun.annihilation_op(0), 4)


@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_molecule_odd_electrons(nature):
    """Molecules are closed shell: an odd number of electrons raises instead of losing one."""
    with pytest.raises(tq.TequilaException, match="even number of electrons"):
        sun.Molecule(
            one_body_integrals=numpy.zeros((4, 4)),
            two_body_integrals=numpy.zeros((4, 4, 4, 4)),
            nuclear_repulsion=0.0,
            n_electrons=3,
            nature=nature,
        )
    # the operator itself still has a ground state with 3 electrons
    mol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g")
    c, h, g = mol.get_integrals(ordering="openfermion")
    H = operators.operator_from_integrals(c, h, g.elems)
    assert numpy.isfinite(operators.exact_energy(H, n_particles=3))


def test_qubits_without_molecule():
    """The qubit circuit and qubit operator (Jordan-Wigner) give the fermionic expectation value."""
    a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op
    H = sum(-(c(s) * a(2 + s) + c(2 + s) * a(s)) for s in (0, 1)) + sum(
        -(c(2 + s) * a(4 + s) + c(4 + s) * a(2 + s)) for s in (0, 1)
    )
    H += 2.0 * n(0) * n(1) + 0.5 * n(4)
    U = sun.FCircuit(initial_state="1*|110100>")  # 2 up, 1 down: odd particle number
    U += gates.UC(0, 1, "c") + gates.UR(0, 1, "a") + gates.UR(1, 2, "b")
    U += gates.FermionicExcitation([(0, 4)], "e")
    variables = {"a": 0.3, "b": -0.7, "c": 0.5, "e": 0.2}
    fermionic = sun.simulate(sun.ExpectationValue(U=U, H=H), variables)
    qubits = tq.ExpectationValue(U=U.to_qcircuit(), H=operators.jordan_wigner(H))
    assert numpy.isclose(tq.simulate(qubits, variables), fermionic)
    # an odd number of orbitals: the half-filled reference of the qubit mapping is odd too
    assert numpy.isclose(sun.simulate(U, variables, backend="tequila").norm(), 1.0)
    assert U.to_matrix(variables).shape == (64, 64)
