import numpy
import openfermion
import pytest
import tequila as tq

import sunrise as sun
from sunrise import operators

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
