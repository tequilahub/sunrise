import os

import numpy as np
import pytest
import tequila as tq
from numpy import isclose
from tequila.utils import to_float

import sunrise as sun
from sunrise.expval import INSTALLED_FERMIONIC_BACKENDS

# CI on tequila master sets TEQUILA_REF=master: the tests that need tequilahub/tequila#481 (only in tequila devel) skip there
TQ_MASTER = os.environ.get("TEQUILA_REF") == "master"


@pytest.mark.parametrize(
    "same_variables", [True, False], ids=["same_variables", "different_variables"]
)
@pytest.mark.parametrize("braket", [False, True], ids=["expval", "braket"])
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_mixed_objective(backend, braket, same_variables):
    # tequila master compiles this braket wrongly (fixed by tequilahub/tequila#481, only in tequila devel)
    if backend == "spex" and braket and TQ_MASTER:
        pytest.skip("needs tequilahub/tequila#481, not in tequila master")
    # <snU|snH|snU> + <tqU|tqH|tqU> simulated with sunrise, compared with the same objective built only with tequila
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8"
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="f"
    ).use_native_orbitals()
    # qubit version of snmol, for the tequila reference of the sunrise term
    refmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    # different geometry for the tequila term, so that mixing up the two Hamiltonians would be noticed
    tqgeom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    tqmol = sun.Molecule(
        geometry=tqgeom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()

    edges = {"bra": [(0, 1), (2, 3)], "ket": [(0, 2), (1, 3)]}
    snU = {
        k: sun.FCircuit.from_edges(edges=e, n_orb=snmol.n_orbitals)
        for k, e in edges.items()
    }
    refU = {
        k: refmol.make_ansatz("SPA", edges=e, optimize=False) for k, e in edges.items()
    }
    tqU = {
        k: tqmol.make_ansatz("SPA", edges=e, optimize=False) for k, e in edges.items()
    }
    if not same_variables:
        tqU = {
            k: U.map_variables(
                {v: tq.Variable(("tq", v)) for v in U.extract_variables()}
            )
            for k, U in tqU.items()
        }

    if braket:
        sn_term = sun.Braket(bra=snU["bra"], ket=snU["ket"], mol=snmol)
        ref_term = tq.BraKet(
            bra=refU["bra"], ket=refU["ket"], operator=refmol.make_hamiltonian()
        )
        # 4 Pauli strings: tequila splits the braket into expectation values, their number grows with the
        # strings (all 361 strings of H4 take minutes and over 1 GB); it only has to differ from the sunrise term
        tq_term = tq.BraKet(
            bra=tqU["bra"],
            ket=tqU["ket"],
            operator=tq.QubitHamiltonian.from_paulistrings(
                tqmol.make_hamiltonian().paulistrings[:4]
            ),
        )
    else:
        sn_term = sun.ExpectationValue(U=snU["ket"], mol=snmol)
        ref_term = tq.ExpectationValue(H=refmol.make_hamiltonian(), U=refU["ket"])
        tq_term = tq.ExpectationValue(H=tqmol.make_hamiltonian(), U=tqU["ket"])

    objective = sn_term + tq_term
    assert len(objective.extract_variables()) == len(sn_term.extract_variables()) * (
        1 if same_variables else 2
    )

    rng = np.random.default_rng(42)
    variables = {v: rng.uniform(-np.pi, np.pi) for v in objective.extract_variables()}
    reference = tq.simulate(ref_term + tq_term, variables=variables)
    result = sun.simulate(objective, variables=variables, backend=backend)
    # tq.BraKet is complex valued: isclose compares the whole complex number, so an imaginary part would fail
    assert isclose(result, reference)


@pytest.mark.parametrize(
    "same_variables", [True, False], ids=["same_variables", "different_variables"]
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_mixed_objective_minimize(backend, same_variables):
    # expectation values of test_mixed_objective, minimized with sunrise and compared with tq.minimize from the same
    # starting point. no braket: a transition element is complex in general and tq.minimize refuses complex objectives
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8"
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="f"
    ).use_native_orbitals()
    refmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    tqgeom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    tqmol = sun.Molecule(
        geometry=tqgeom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()

    edges = [(0, 2), (1, 3)]
    snU = sun.FCircuit.from_edges(edges=edges, n_orb=snmol.n_orbitals)
    refU = refmol.make_ansatz("SPA", edges=edges, optimize=False)
    tqU = tqmol.make_ansatz("SPA", edges=edges, optimize=False)
    if not same_variables:
        tqU = tqU.map_variables(
            {v: tq.Variable(("tq", v)) for v in tqU.extract_variables()}
        )

    sn_term = sun.ExpectationValue(U=snU, mol=snmol)
    ref_term = tq.ExpectationValue(H=refmol.make_hamiltonian(), U=refU)
    tq_term = tq.ExpectationValue(H=tqmol.make_hamiltonian(), U=tqU)

    # no to_float cast: tequila optimizers cannot differentiate through it on tequila devel
    objective = sn_term + tq_term
    rng = np.random.default_rng(42)
    initial_values = {
        v: rng.uniform(-np.pi, np.pi) for v in objective.extract_variables()
    }
    reference = tq.minimize(
        ref_term + tq_term, initial_values=initial_values, silent=True
    )
    result = sun.minimize(
        objective, initial_values=initial_values, backend=backend, silent=True
    )
    assert isclose(result.energy, reference.energy)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_mixed_objective_complex(backend):
    # tequila master compiles this braket wrongly (fixed by tequilahub/tequila#481, only in tequila devel)
    if backend == "spex" and TQ_MASTER:
        pytest.skip("needs tequilahub/tequila#481, not in tequila master")
    # an Rz on the ket gives the tequila braket an imaginary part, so the mixed objective is complex
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8"
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="f"
    ).use_native_orbitals()
    tqmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    H = tqmol.make_hamiltonian()

    edges = {"bra": [(0, 1), (2, 3)], "ket": [(0, 2), (1, 3)]}
    snU = {
        k: sun.FCircuit.from_edges(edges=e, n_orb=snmol.n_orbitals)
        for k, e in edges.items()
    }
    tqU = {
        k: tqmol.make_ansatz("SPA", edges=e, optimize=False) for k, e in edges.items()
    }

    sn_term = sun.Braket(bra=snU["bra"], ket=snU["ket"], mol=snmol)
    ref_term = tq.BraKet(bra=tqU["bra"], ket=tqU["ket"], operator=H)
    # 4 Pauli strings, see test_mixed_objective
    tq_term = tq.BraKet(
        bra=tqU["bra"],
        ket=tqU["ket"] + tq.gates.Rz(angle="phi", target=0),
        operator=tq.QubitHamiltonian.from_paulistrings(H.paulistrings[:4]),
    )

    rng = np.random.default_rng(42)
    variables = {
        v: rng.uniform(-np.pi, np.pi) for v in (sn_term + tq_term).extract_variables()
    }
    reference = tq.simulate(ref_term + tq_term, variables=variables)
    result = sun.simulate(sn_term + tq_term, variables=variables, backend=backend)
    assert not isclose(reference.imag, 0.0)
    assert isclose(result, reference)
    # the cast of test_mixed_objective refuses a result with an imaginary part
    with pytest.raises(TypeError):
        sun.simulate(
            (sn_term + tq_term).wrap(to_float), variables=variables, backend=backend
        )


def test_qubit_braket_matches_tequila():
    # sun.Braket and friends with qubit circuits are the tequila objectives, "H" is the qubit Hamiltonian of mol
    mol = sun.Molecule(geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.75", basis_set="sto-3g")
    H = mol.make_hamiltonian()
    ket = mol.make_ansatz("SPA", edges=[(0, 1)])
    bra = mol.prepare_reference() + tq.gates.Ry(angle="b", target=[0, 2])
    variables = {v: 0.3 for v in ket.extract_variables()} | {"b": 1.1}
    pairs = [
        (sun.ExpectationValue(H="H", U=ket, mol=mol), tq.ExpectationValue(H=H, U=ket)),
        (
            sun.Braket(ket=ket, bra=bra, mol=mol),
            tq.BraKet(ket=ket, bra=bra, operator=H),
        ),
        (sun.Overlap(ket=ket, bra=bra), tq.BraKet(ket=ket, bra=bra)),
        (sun.Fidelity(ket=ket, bra=bra), tq.Fidelity(bra=bra, ket=ket)),
        (
            sun.RealBraKet(ket=ket, bra=bra, operator=H),
            tq.RealBraKet(ket=ket, bra=bra, operator=H),
        ),
        (
            sun.ImagBraKet(ket=ket, bra=bra, operator=H),
            tq.ImagBraKet(ket=ket, bra=bra, operator=H),
        ),
    ]
    for sn_objective, tq_objective in pairs:
        assert isclose(
            sun.simulate(sn_objective, variables), tq.simulate(tq_objective, variables)
        )
