import numpy as np
import pytest
import tequila as tq
from openfermion import FermionOperator, jordan_wigner

import sunrise as sun
from sunrise.expval import INSTALLED_FERMIONIC_BACKENDS
from sunrise.orbital_correlation.density_matrix_utils import (
    compute_one_orb_rdm,
    compute_one_spin_rdm,
    compute_two_orb_rdm,
    create_general_mixed_state,
    create_separable_mixed_state,
)
from sunrise.orbital_correlation.quantum_info_utils import (
    func,
    gradient_func,
    two_orbs_entanglement,
)

HAS_PYSCF = "pyscf" in sun.chemistry.INSTALLED_QCHEMISTRY_BACKENDS
GEOMETRY = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b != "tequila"]
)
def test_rdms_fcircuit(backend):
    # same UpCCSD state as qubit circuit (reference) and as FCircuit on a fermionic and a hybrid molecule
    qmol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf")
    fmol = sun.Molecule(
        geometry=GEOMETRY,
        basis_set="sto-3g",
        backend="pyscf",
        nature="fermionic",
        fermionic_backend=backend,
    )
    hmol = sun.Molecule(
        geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf", nature="hybrid"
    )
    Uq = qmol.make_ansatz("UpCCSD")
    Uf = fmol.make_ansatz("UpCCSD")
    variables = {k: 0.1 * (i + 1) for i, k in enumerate(Uq.extract_variables())}

    rho1 = compute_one_orb_rdm(qmol, Uq, variables, one_orb=1)
    rho2 = compute_two_orb_rdm(qmol, Uq, variables, p_orb=0, q_orb=2, PSSR=True)
    rhos = compute_one_spin_rdm(qmol, Uq, variables, one_orb=1, spin="down")
    assert np.allclose(compute_one_orb_rdm(fmol, Uf, variables, one_orb=1), rho1)
    assert np.allclose(
        compute_two_orb_rdm(fmol, Uf, variables, p_orb=0, q_orb=2, PSSR=True), rho2
    )
    assert np.allclose(
        compute_one_spin_rdm(fmol, Uf, variables, one_orb=1, spin="down"), rhos
    )
    # hybrid molecules with FCircuits measure the fermionic operators too, also on boson orbitals
    assert np.allclose(
        compute_two_orb_rdm(hmol, Uf, variables, p_orb=0, q_orb=2, PSSR=True), rho2
    )


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b != "tequila"]
)
@pytest.mark.parametrize("spin_free", [True, False])
def test_rdms_trafo_fcircuit(backend, spin_free):
    # rdm_trafo of a fermionic molecule is a FermionOperator, the qubit molecule takes its JW image
    qmol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf")
    fmol = sun.Molecule(
        geometry=GEOMETRY,
        basis_set="sto-3g",
        backend="pyscf",
        nature="fermionic",
        fermionic_backend=backend,
    )
    Uq = qmol.make_ansatz("UpCCSD")
    Uf = fmol.make_ansatz("UpCCSD")
    variables = {k: 0.1 * (i + 1) for i, k in enumerate(Uq.extract_variables())}
    T = (
        FermionOperator("")
        + 0.3 * (FermionOperator("0^ 2") + FermionOperator("2^ 0"))
        + 0.2 * FermionOperator("1^ 1")
    )
    ref = qmol.compute_rdms(
        Uq,
        variables,
        spin_free=spin_free,
        rdm_trafo=tq.QubitHamiltonian(jordan_wigner(T)),
    )
    rdms = fmol.compute_rdms(Uf, variables, spin_free=spin_free, rdm_trafo=T)
    plain = fmol.compute_rdms(Uf, variables, spin_free=spin_free)
    lazy = fmol.compute_rdms(
        Uf, variables, spin_free=spin_free, rdm_trafo=T, evaluate=False
    )
    for rdm, r, p, q in zip(rdms, ref, plain, lazy):
        assert np.allclose(rdm, r, atol=1.0e-10)
        assert not np.allclose(rdm, p)
        assert np.allclose(sun.simulate(q, variables, backend=backend), r, atol=1.0e-10)


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
def test_rdms_reordered_jordan_wigner():
    mol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf")
    rmol = sun.Molecule(
        geometry=GEOMETRY,
        basis_set="sto-3g",
        backend="pyscf",
        transformation="reordered-jordan-wigner",
    )
    U = mol.make_ansatz("UpCCSD")
    Ur = rmol.make_ansatz("UpCCSD")
    variables = {k: 0.1 * (i + 1) for i, k in enumerate(U.extract_variables())}
    assert np.allclose(
        compute_two_orb_rdm(rmol, Ur, variables, p_orb=0, q_orb=2),
        compute_two_orb_rdm(mol, U, variables, p_orb=0, q_orb=2),
    )


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize(
    "orb_a, orb_b, NSSR, reference",
    [(1, 2, False, 0.0724), (0, 2, False, 0.0), (0, 1, True, 0.3810)],
)
def test_two_orbs_entanglement(orb_a, orb_b, NSSR, reference):
    # exact ground state; mixtures of real product states only reach 0.181, 0.030 and 0.4215
    mol = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf")
    mol = mol.use_native_orbitals()
    _, wfn = mol.compute_fci(get_wfn=True)
    E = two_orbs_entanglement(
        mol, initial_state=wfn, orb_a=orb_a, orb_b=orb_b, NSSR=NSSR
    )
    assert np.isclose(E, reference, atol=1.0e-3)


def test_mixed_states_complex_vectors():
    # the same mixture of product states, from the vectors of each orbital and from those of the pair
    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(3, 2, 4)) + 1j * rng.normal(size=(3, 2, 4))
    probs = [0.5, 0.3, 0.2]
    general = create_general_mixed_state(
        [(p, np.kron(a, b)) for p, (a, b) in zip(probs, vecs)]
    )
    separable = create_separable_mixed_state(
        [(p, a, b) for p, (a, b) in zip(probs, vecs)]
    )
    assert np.abs(general.imag).max() > 1.0e-2
    assert np.allclose(general, separable)


def test_mixed_state_trace_almost_normalized_vectors():
    # a norm this close to 1 still has to be normalized, two_orbs_entanglement stopped at such vectors
    vec = np.array([1.0 - 9.0e-6, 0.0, 0.0, 0.0])
    rho = create_separable_mixed_state([(1.0, vec, vec)])
    assert np.isclose(np.trace(rho), 1.0, rtol=0.0, atol=1.0e-12)


def test_entanglement_gradient():
    # at a complex point, against central finite differences
    rng = np.random.default_rng(0)
    d = 16
    M = rng.normal(size=(16, 16)) + 1j * rng.normal(size=(16, 16))
    rho = M @ M.conj().T / np.linalg.norm(M) ** 2
    x = rng.normal(size=16 * d)
    numeric = [
        (func(x + h, d, rho) - func(x - h, d, rho)) / 2.0e-5
        for h in 1.0e-5 * np.eye(len(x))
    ]
    assert np.allclose(gradient_func(x, d, rho), numeric, atol=1.0e-7)
