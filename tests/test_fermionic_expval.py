import importlib.util
import random
import sys
import warnings
from unittest import mock

import numpy as np
import pytest
import tequila as tq
from numpy import isclose
from openfermion import FermionOperator
from tequila.circuit.noise import BitFlip

import sunrise as sun
import sunrise.expval.minimize as sn_minimize
import sunrise.expval.simulate_circuit as sn_simulate_circuit
from sunrise.expval import (
    INSTALLED_FERMIONIC_BACKENDS,
    NOISE_SIMULATORS,
    SUPPORTED_FERMIONIC_BACKENDS,
    Braket,
)

HAS_TCC = "tcc" in INSTALLED_FERMIONIC_BACKENDS
HAS_SPEX = "spex" in INSTALLED_FERMIONIC_BACKENDS
HAS_FFSIM = "ffsim" in INSTALLED_FERMIONIC_BACKENDS


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_spa(geom, backend):
    mol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        backend="pyscf",
    ).use_native_orbitals()
    edges = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="hybrid", backend="pyscf"
    ).get_spa_edges()
    U = mol.make_ansatz("SPA", edges=edges, optimize=False)
    circuit = sun.FCircuit.from_edges(edges=edges, n_orb=mol.n_orbitals)
    expval = tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
    sunval = Braket(molecule=mol, ket=circuit)
    tqE = tq.minimize(expval, silent=True)
    e = sun.minimize(sunval, silent=True, backend=backend)
    sunE = e.energy
    tqwfn = tq.simulate(U, tqE.angles)
    sunwfn = sun.simulate(U, e.variables, backend=backend)
    assert isclose(tqE.energy, sunE)
    assert isclose(abs(tqwfn.inner(sunwfn)), 1, 1.0e-3)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_upccsd(geom, backend):
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    )
    U = mol.make_ansatz("UpCCSD")
    fmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="fermionic")
    circuit = fmol.make_ansatz("UpCCSD")
    expval = tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
    sunval = Braket(molecule=mol, ket=circuit)
    tqE = tq.minimize(expval, silent=True)
    snE = sun.minimize(sunval, silent=True, backend=backend)
    assert isclose(tqE.energy, snE.energy)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_transition(backend):
    geom = "H 0. 0. 0. \n H 0. 0. 1. \n H 0. 0. 2. \n H 0. 0. 3."
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    H = mol.make_hamiltonian()
    U1 = mol.make_ansatz("SPA", edges=[(0, 1), (2, 3)])
    U2 = mol.make_ansatz("SPA", edges=[(0, 2), (1, 3)])
    res1 = tq.minimize(tq.ExpectationValue(H=H, U=U1), silent=True)
    res2 = tq.minimize(tq.ExpectationValue(H=H, U=U2), silent=True)
    bra = sun.FCircuit.from_edges([(0, 1), (2, 3)], n_orb=mol.n_orbitals)
    ket = sun.FCircuit.from_edges([(0, 2), (1, 3)], n_orb=mol.n_orbitals)
    ov = tq.BraKet(bra=U1, ket=U2, H=H)
    res1.angles.update(res2.angles)
    tq_ov = tq.simulate(ov, variables=res1.angles)
    sn_ov = sun.simulate(
        Braket(molecule=mol, bra=bra, ket=ket), backend=backend, variables=res1.angles
    )
    assert isclose(tq_ov, sn_ov, atol=1.0e-3)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_transition_same_gates_different_states(backend):
    geom = "H 0. 0. 0. \n H 0. 0. 1. \n H 0. 0. 2. \n H 0. 0. 3."
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    H = mol.make_hamiltonian()
    gates = sun.gates.UR(0, 1, "a") + sun.gates.UC(1, 2, "b")
    bra = sun.FCircuit(gates=gates.gates, initial_state="1.0|11001100>")
    ket = sun.FCircuit(gates=gates.gates, initial_state="1.0|01100110>")
    assert bra == sun.FCircuit(gates=gates.gates, initial_state="1.0|11001100>")
    assert bra == sun.FCircuit(gates=gates.gates, initial_state=bra.initial_state)
    assert bra != ket
    assert bra != sun.FCircuit(gates=gates.gates, initial_state="-1.0|11001100>")
    variables = {"a": 0.3, "b": 0.7}
    ov = sun.simulate(
        Braket(molecule=mol, bra=bra, ket=ket, operator="I"),
        backend=backend,
        variables=variables,
    )
    assert isclose(ov, 0.0, atol=1.0e-6)
    tq_braket = tq.BraKet(bra=bra.to_qcircuit(mol), ket=ket.to_qcircuit(mol), H=H)
    sn_braket = Braket(molecule=mol, bra=bra, ket=ket)
    assert isclose(
        sun.simulate(sn_braket, backend=backend, variables=variables),
        tq.simulate(tq_braket, variables=variables),
        atol=1.0e-6,
    )
    grad = sun.simulate(sun.grad(sn_braket, "a"), backend=backend, variables=variables)
    eps = 1.0e-4
    fd = (
        sun.simulate(
            sn_braket, backend=backend, variables={**variables, "a": 0.3 + eps}
        )
        - sun.simulate(
            sn_braket, backend=backend, variables={**variables, "a": 0.3 - eps}
        )
    ) / (2 * eps)
    assert isclose(grad, fd, atol=1.0e-5)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_missing_initial_state_is_hartree_fock(backend):
    mol = sun.Molecule(
        geometry="H 0. 0. 0. \n H 0. 0. 1. \n H 0. 0. 2. \n H 0. 0. 3.",
        basis_set="sto-3g",
        backend="pyscf",
    ).use_native_orbitals()
    hf = "1.0|11001100>"
    x = "1.0|01100110>"
    same = sun.gates.UR(0, 1, "a") + sun.gates.UC(1, 2, "b")
    other = sun.gates.UR(0, 1, "a") + sun.gates.UC(2, 3, "b")
    variables = {"a": 0.3, "b": 0.7}

    def circuit(gates, state):
        return sun.FCircuit(gates=gates.gates, initial_state=state)

    for bra_state, ket_state in [
        (None, None),
        (None, hf),
        (hf, None),
        (None, x),
        (x, None),
    ]:
        for ket_gates in (same, other):
            # the braket with Hartree-Fock written explicitly, on the tequila path
            # which does not depend on the fix, is the reference
            for operator in ("I", "H"):
                braket = Braket(
                    molecule=mol,
                    bra=circuit(same, bra_state),
                    ket=circuit(ket_gates, ket_state),
                    operator=operator,
                )
                explicit = Braket(
                    molecule=mol,
                    bra=circuit(same, bra_state or hf),
                    ket=circuit(ket_gates, ket_state or hf),
                    operator=operator,
                )
                assert isclose(
                    sun.simulate(braket, backend=backend, variables=variables),
                    sun.simulate(explicit, backend="tequila", variables=variables),
                    atol=1.0e-6,
                )
                assert isclose(
                    sun.simulate(
                        sun.grad(braket, "a"), backend=backend, variables=variables
                    ),
                    sun.simulate(
                        sun.grad(explicit, "a"), backend="tequila", variables=variables
                    ),
                    atol=1.0e-6,
                )
    # an expectation value of a lone ket without initial state
    ket = circuit(same, None)
    explicit = circuit(same, hf)
    assert isclose(
        sun.simulate(
            Braket(molecule=mol, ket=ket), backend=backend, variables=variables
        ),
        sun.simulate(
            Braket(molecule=mol, ket=explicit), backend="tequila", variables=variables
        ),
        atol=1.0e-6,
    )
    # no initial state equals no initial state and nothing else
    assert circuit(same, None) == circuit(same, None)
    assert circuit(same, None) != circuit(same, hf)
    assert circuit(same, hf) != circuit(same, None)
    assert circuit(same, hf) == circuit(same, hf)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_mapped_variables(geom, backend):
    mol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        backend="pyscf",
    ).use_native_orbitals()
    edges = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="hybrid", backend="pyscf"
    ).get_spa_edges()
    U = mol.make_ansatz("SPA", edges=edges, optimize=False)
    mapa = {d: random.random() * np.pi for d in U.extract_variables()}
    U = U.map_variables(mapa)
    circuit = sun.FCircuit.from_edges(edges=edges, n_orb=mol.n_orbitals)
    circuit = circuit.map_variables(mapa)
    expval = tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
    sunval = Braket(molecule=mol, ket=circuit)
    tqE = tq.simulate(expval, {})
    sunE = sun.simulate(sunval, {}, backend=backend)
    assert isclose(tqE, sunE)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_optimize_orbitals(geom, backend):
    snmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f", backend="pyscf")
    snmol, edges = snmol.use_CLPO_orbitals_and_edges()
    tqmol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        backend="pyscf",
    )
    tqmol = sun.CLPO.generate_CLPO_molecule(tqmol)
    snU = snmol.make_ansatz("SPA", edges=edges)
    tqU = tqmol.make_ansatz("HCB-SPA", edges=edges)
    # the "tequila" backend computes the RDMs of each CASSCF step one braket per element (BeH2: about 30 s per step):
    # one step on both sides checks the same RDMs and rotations as the converged run
    kwargs = {}
    if backend == "tequila":
        kwargs["pyscf_arguments"] = {"max_cycle_macro": 1, "max_cycle_micro": 3}
    snopt = sun.optimize_orbitals(
        molecule=snmol, circuit=snU, backend=backend, silent=True, **kwargs
    )
    tqopt = sun.optimize_orbitals(
        molecule=tqmol, circuit=tqU, use_hcb=True, silent=True, **kwargs
    )
    assert isclose(snopt.energy, tqopt.energy)


@pytest.mark.parametrize(
    "geom", ["H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8"]
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_overlap_minimization(geom, backend):
    mol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        units="a",
    ).use_native_orbitals()
    U1 = mol.make_ansatz("SPA", edges=[(0, 1), (2, 3)])
    U2 = mol.make_ansatz("SPA", edges=[(0, 2), (1, 3)])
    bra = sun.FCircuit.from_edges([(0, 1), (2, 3)], n_orb=mol.n_orbitals)
    ket = sun.FCircuit.from_edges([(0, 2), (1, 3)], n_orb=mol.n_orbitals)
    S = tq.BraKet(bra=U1, ket=U2)
    # the overlap is stationary at zero angles: start towards its minimum -1
    start = {v: 0.5 for v in S.extract_variables()}
    start[S.extract_variables()[0]] = -0.5
    tqS = tq.minimize(S, silent=True, initial_values=start)
    snS = sun.minimize(
        sun.Overlap(ket=ket, bra=bra, mol=mol),
        backend=backend,
        silent=True,
        initial_values=start,
    )
    assert isclose(tqS.energy, -1.0, atol=1.0e-3)
    assert isclose(tqS.energy, snS.energy, atol=1.0e-3)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_gradient(geom, backend):
    tqmol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        units="a",
    ).use_native_orbitals()
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="f"
    ).use_native_orbitals()
    tqU = tqmol.make_ansatz("UpCCSD", hcb_optimization=False)
    snU = snmol.make_ansatz("UpCCSD")
    tqval = tq.ExpectationValue(H=tqmol.make_hamiltonian(), U=tqU)
    snval = sun.Braket(molecule=snmol, ket=snU)
    n = random.sample(range(len(tqval.extract_variables())), 5)
    variables = [tqval.extract_variables()[i] for i in n]
    values = {d: random.random() * np.pi for d in tqval.extract_variables()}
    tqg = [tq.simulate(tq.grad(tqval, v), variables=values) for v in variables]
    sng = [
        sun.simulate(sun.grad(snval, v), variables=values, backend=backend)
        for v in variables
    ]
    assert np.allclose(tqg, sng, atol=1.0e-5)


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_circuit_simulate(geom, backend):
    tqmol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        transformation="reordered-jordan-wigner",
        units="a",
    )
    snmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    tqU = tqmol.make_ansatz("UpCCSD", hcb_optimization=False)
    snU = snmol.make_ansatz("UpCCSD")
    variables = {d: random.random() * np.pi for d in tqU.extract_variables()}

    tq_wfn = tq.simulate(tqU, variables=variables)
    sn_wfn = sun.simulate(
        snU, variables=variables, n_orb=snmol.n_orbitals, backend=backend
    )

    assert isclose(tq_wfn.inner(sn_wfn), 1)


def test_map_qubits_keeps_initial_state():
    U = sun.FCircuit(initial_state="0.6|1100> - 0.8|0011>")
    mapped = U.map_qubits({0: 2, 1: 3, 2: 0, 3: 1})
    expected = tq.QubitWaveFunction.from_string("0.6|0011> - 0.8|1100>")
    assert mapped.initial_state.isclose(expected)


def test_to_matrix():
    U = sun.FCircuit.from_edges(edges=[(0, 1)], n_orb=2) + sun.gates.UR(0, 1, "r")
    variables = {v: 0.3 for v in U.extract_variables()}
    M = U.to_matrix(variables=variables)
    assert np.allclose(M.conj().T @ M, np.eye(16))
    # the column of the initial state |1010> is the simulated wavefunction
    wfn = sun.simulate(U, variables=variables, backend="tequila", n_orb=2)
    assert np.allclose(M[:, 0b1010], wfn.to_array())
    # an alpha-only excitation does not act on the last qubits, which are still included
    G = sun.FCircuit() + sun.gates.FermionicExcitation(indices=[(0, 2)], variables="a")
    M = G.to_matrix(variables={"a": 0.7})
    assert M.shape == (16, 16)
    U = sun.FCircuit(gates=G.gates, initial_state="1.0|1001>")
    wfn = sun.simulate(U, {"a": 0.7}, backend="tequila", n_orb=2)
    assert np.allclose(M[:, 0b1001], wfn.to_array())
    # Phase(p, v) is exp(-i*v/2*n_p) exactly, global phase included
    M = sun.gates.Phase(3, 1.0).to_matrix()
    assert np.allclose(np.diag(M), [1.0, np.exp(-0.5j)] * 8)


def test_to_qcircuit_initial_state():
    # the up-then-down initial state lands on the interleaved qubits of plain Jordan-Wigner,
    # empty first qubits and negative amplitudes are prepared too
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6", basis_set="sto-3g", nature="q"
    )
    for init, occupied in [("1.0|0110>", "0110"), ("-1.0|1010>", "1100")]:
        U = sun.FCircuit(initial_state=init)
        wfn = tq.simulate(U.to_qcircuit(mol))
        assert wfn.isclose(tq.QubitWaveFunction.from_string(f"1.0|{occupied}>"))
    # without one it starts from Hartree-Fock
    wfn = tq.simulate(sun.FCircuit().to_qcircuit(mol))
    assert wfn.isclose(tq.QubitWaveFunction.from_string("1.0|1100>"))


H4 = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
TO_QCIRCUIT_GATES = {
    "excitation": sun.gates.FermionicExcitation([(0, 6), (3, 5)], "a"),
    "UR": sun.gates.UR(1, 2, "a"),
    "UC": sun.gates.UC(0, 2, "a"),
    "Phase": sun.gates.UR(1, 2, "a")
    + sun.gates.Phase(2, "b")
    + sun.gates.UR(1, 2, "c"),
}


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize(
    "transformation",
    [
        "JordanWigner",
        "ReorderedJordanWigner",
        "BravyiKitaev",
        "ReorderedBravyiKitaev",
        "BravyiKitaevTree",
        "ReorderedBravyiKitaevTree",
    ],
)
def test_to_qcircuit_encodings(transformation):
    # the circuit follows the encoding of the molecule, which is not changed
    fmol = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="f")
    mol = sun.Molecule(geometry=H4, basis_set="sto-3g", transformation=transformation)
    H = mol.make_hamiltonian()
    variables = {"a": 0.4, "b": 0.7, "c": 0.3}
    for name, G in TO_QCIRCUIT_GATES.items():
        # Hartree-Fock (no initial state) and an excited, open-shell basis state
        for init in [None, "1.0|10100110>"]:
            U = sun.FCircuit(gates=G.gates, initial_state=init)
            Uq = U.to_qcircuit(mol)
            E = tq.simulate(tq.ExpectationValue(H=H, U=Uq), variables)
            ket = U if init else fmol.prepare_reference() + G
            ref = sun.simulate(
                Braket(molecule=fmol, ket=ket), variables, backend="spex"
            )
            assert isclose(E, ref), (name, init)
            if transformation == "ReorderedJordanWigner":
                # energies do not see the sign of the phase, the wavefunction does
                wfn = sun.simulate(ket, variables, backend="spex", n_orb=4)
                assert isclose(abs(tq.simulate(Uq, variables).inner(wfn)), 1), name
    assert mol.transformation.name == transformation


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("select", ["FFFF", "BFFB"])
def test_to_qcircuit_hybrid(select):
    # gates that keep the electron pairs of the bosonic orbitals 0 and 3
    fmol = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="f")
    mol = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="hybrid", select=select)
    H = mol.make_hamiltonian()
    G = sun.gates.Phase(0, "b") + sun.gates.UC(0, 3, "a") + TO_QCIRCUIT_GATES["Phase"]
    variables = {"a": 0.4, "b": 0.7, "c": 0.3}
    for init in [None, "1.0|10011001>"]:
        U = sun.FCircuit(gates=G.gates, initial_state=init)
        E = tq.simulate(tq.ExpectationValue(H=H, U=U.to_qcircuit(mol)), variables)
        ket = U if init else fmol.prepare_reference() + G
        ref = sun.simulate(Braket(molecule=fmol, ket=ket), variables, backend="spex")
        assert isclose(E, ref), init


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize(
    "transformation",
    [
        "JordanWigner",
        "ReorderedJordanWigner",
        "BravyiKitaev",
        "ReorderedBravyiKitaev",
        "BravyiKitaevTree",
        "ReorderedBravyiKitaevTree",
    ],
)
def test_to_qcircuit_gates(transformation):
    # every gate type gives the energy of a fermionic backend, for every qubit encoding
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    fmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    hop = FermionOperator("2^ 4") + FermionOperator("4^ 2")
    excitation = sun.gates.FermionicExcitation([(3, 5)], "a")
    gates = [
        sun.gates.UR(1, 2, "r"),
        sun.gates.UC(1, 2, "c"),
        excitation + sun.gates.Phase(3, 0.7),
        excitation + sun.gates.FSwap(2, 4),
        excitation + sun.gates.PairFSwap(1, 2),
        excitation + sun.gates.GenericFermionicOperation(hop, "g"),
    ]
    variables = {"a": 0.4, "r": 0.3, "c": 0.5, "g": 0.6}
    for U in gates:
        expected = sun.simulate(Braket(ket=U, mol=fmol), variables, backend="spex")
        mol = sun.Molecule(
            geometry=geom, basis_set="sto-3g", nature="q", transformation=transformation
        )
        Uq = U.to_qcircuit(mol)
        E = tq.ExpectationValue(H=mol.make_hamiltonian(), U=Uq)
        assert isclose(tq.simulate(E, variables), expected), U


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
def test_givens_circuit_signed_permutation():
    # swapping orbitals 0 and 3 needs rotations by pi/2 and a phase of pi on orbital 3
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    tqmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    )
    snmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    V = np.eye(4)
    V[[0, 3]] = V[[3, 0]]
    tqU = tqmol.make_ansatz("UpCCSD", hcb_optimization=False)
    snU = snmol.make_ansatz("UpCCSD")
    variables = {d: 0.1 + 0.3 * k for k, d in enumerate(tqU.extract_variables())}

    tq_wfn = tq.simulate(tqU + tqmol.get_givens_circuit(V), variables=variables)
    sn_wfn = sun.simulate(
        snU + snmol.get_givens_circuit(V),
        variables=variables,
        n_orb=snmol.n_orbitals,
        backend="spex",
    )
    # appended to tqU, which prepares the reference: start from the empty state, not Hartree-Fock
    givens = sun.FCircuit(gates=snmol.get_givens_circuit(V).gates, initial_state=0)
    qc_wfn = tq.simulate(tqU + givens.to_qcircuit(tqmol), variables=variables)

    # tequila drops the constant part of the number operator in n_rotation, a global phase
    assert isclose(abs(tq_wfn.inner(sn_wfn)), 1)
    assert isclose(abs(tq_wfn.inner(qc_wfn)), 1)


def test_reconstruct_matrix_symbolic_angles():
    # alpha and beta gates of a pair must share the angle, also when it is symbolic
    from sunrise.fermionic_operations.givens_rotations import (
        reconstruct_matrix_from_circuit,
    )

    a, b = tq.Variable("a"), tq.Variable("b")
    for alpha, beta in [(a, a), (0.5 * a, 0.5 * a)]:
        U = sun.gates.FermionicExcitation(indices=[(0, 2)], variables=alpha)
        U += sun.gates.FermionicExcitation(indices=[(1, 3)], variables=beta)
        reconstruct_matrix_from_circuit(U, norb=2)
    U = sun.gates.FermionicExcitation(indices=[(0, 2)], variables=a)
    U += sun.gates.FermionicExcitation(indices=[(1, 3)], variables=b)
    with pytest.raises(tq.TequilaException):
        reconstruct_matrix_from_circuit(U, norb=2)
    # angles with expectation values are not evaluated (that simulates circuits), a warning says so
    E = tq.ExpectationValue(H=tq.paulis.Z(0), U=tq.gates.Ry("c", 0))
    U = sun.gates.FermionicExcitation(indices=[(0, 2)], variables=a * E)
    U += sun.gates.FermionicExcitation(indices=[(1, 3)], variables=a * E)
    with pytest.warns(tq.TequilaWarning):
        reconstruct_matrix_from_circuit(U, norb=2)


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
def test_n_rotation_pi():
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5",
        basis_set="sto-3g",
        nature="f",
    )
    # orbital 0 is doubly and orbital 1 singly occupied, n_rotation(i, pi) gives (-1)^n_i
    state = "|11101000>"
    for i, sign in [(0, 1), (1, -1)]:
        ket = sun.FCircuit(initial_state=state) + mol.n_rotation(i, np.pi)
        ov = sun.simulate(
            Braket(
                molecule=mol,
                bra=sun.FCircuit(initial_state=state),
                ket=ket,
                operator="I",
            ),
            backend="spex",
        )
        assert isclose(ov, sign)


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("phases", [False, True])
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_backends_match(backend, phases):
    if phases and backend in ["tcc", "tequila"]:
        pytest.skip("tcc refuses phases, tequila drops their global phase")
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    qmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    )
    ket = mol.make_ansatz("UpCCGSD")
    if phases:
        ket += sun.gates.Phase(1, "a") + sun.gates.Phase(6, "b")
    bra = mol.make_ansatz("UpCCD")
    rng = np.random.default_rng(7)
    variables = {
        v: rng.uniform(-1, 1) for v in ket.extract_variables() + bra.extract_variables()
    }
    fop = FermionOperator("0^ 2", 0.3) + FermionOperator("2^ 0", 0.3)
    for operator in ["H", "I", qmol.make_hamiltonian(), fop, 0.5]:
        E = Braket(ket=ket, bra=bra, operator=operator, mol=mol)
        value = sun.simulate(E, variables, backend=backend)
        expected = sun.simulate(E, variables, backend="spex")
        # the tequila backend returns brakets as complex numbers
        assert isclose(np.real(value), expected, atol=1.0e-10)
    wfn = sun.simulate(ket, variables, backend=backend, n_orb=mol.n_orbitals)
    expected = sun.simulate(ket, variables, backend="spex", n_orb=mol.n_orbitals)
    assert isclose(expected.inner(wfn), 1)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_fermionic_wavefunction(backend):
    # the CI vector stands for the same state as the up-then-down QubitWaveFunction
    qwfn = tq.QubitWaveFunction.from_string("0.6|11001100> - 0.8|10101010>")
    fwfn = sun.FermionicWaveFunction(qwfn)  # n_orb and nelec are inferred
    dwfn = sun.FermionicWaveFunction(qwfn, dense=True)  # the CI vector of the sector
    assert (fwfn.n_orb, fwfn.nelec) == (4, (2, 2)) and not fwfn.dense and dwfn.dense
    assert len(dwfn._state) == 36 and fwfn.isclose(dwfn) and dwfn.isclose(fwfn)
    assert sun.FermionicWaveFunction.from_string(str(qwfn)).isclose(qwfn)
    assert fwfn.isclose(qwfn) and qwfn.isclose(fwfn)
    assert fwfn.to_qubit_wavefunction().isclose(qwfn)
    assert isclose(fwfn.inner(2.0 * fwfn), 2.0)
    with pytest.raises(tq.TequilaException):
        fwfn[0b1] = 1.0  # one electron
    with pytest.raises(tq.TequilaException):
        dwfn[0b1] = 1.0

    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7",
        basis_set="sto-3g",
        nature="f",
    )
    U = mol.make_ansatz("UpCCGSD")
    variables = {v: 0.1 * i for i, v in enumerate(U.extract_variables())}
    for initial_state in [qwfn, fwfn, dwfn]:
        U.initial_state = initial_state
        wfn = sun.simulate(U, variables, backend=backend, n_orb=4)
        E = sun.simulate(
            Braket(ket=U, operator="H", mol=mol), variables, backend=backend
        )
        if initial_state is qwfn:
            expected_wfn, expected_E = wfn, E
    assert isclose(expected_wfn.inner(wfn), 1)
    assert isclose(np.real(E), np.real(expected_E))
    if backend != "tequila":
        assert isinstance(wfn, sun.FermionicWaveFunction)


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b != "tequila"]
)
def test_fermionic_backends_return_fermionic_wavefunctions(backend):
    # sampled counts and the empty state are fermionic wavefunctions too
    U = sun.FCircuit(initial_state="1.0|11001100>") + sun.gates.UC(0, 2, "a")
    counts = sun.simulate(U, {"a": 0.7}, backend=backend, n_orb=4, samples=200)
    assert isinstance(counts, sun.FermionicWaveFunction)
    assert isclose(sum(v for _, v in counts.raw_items()), 200)
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )  # fqe and tcc warn about the missing initial state
        empty = sun.simulate(sun.FCircuit(), {}, backend=backend, n_orb=4)
    assert isinstance(empty, sun.FermionicWaveFunction) and empty.length() == 0


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
def test_spex_wavefunction_leaves_the_sector():
    # spex is sparse and fixes only the electron number: a spin flip gives a state of another (n_alpha, n_beta)
    U = sun.FCircuit(initial_state="1.0|1010>")
    U += sun.gates.FermionicExcitation(indices=[(0, 3)], variables="a")
    wfn = sun.simulate(U, {"a": 0.4}, backend="spex", n_orb=2)
    assert isinstance(wfn, sun.FermionicWaveFunction) and not wfn.dense
    assert isclose(abs(wfn[0b0101]), np.cos(0.2)) and isclose(
        abs(wfn[0b1100]), np.sin(0.2)
    )
    assert isclose(wfn.norm(), 1)


@pytest.mark.parametrize("angle", [-0.5, 7.0])
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_fixed_angle_equals_variable(backend, angle):
    # the gates have period 4 pi: a fixed angle must not be wrapped at 2 pi (backend tcc did)
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 0.0 0.0 2.0\nH 0.0 0.0 3.0"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    # UC is a single pair rotation: a wrapped UR flips one sign per spin, which cancel on closed-shell states
    U = sun.FCircuit(initial_state="1.0|11001100>") + sun.gates.UR(1, 2, 1.0)
    U_fixed = U + sun.gates.UC(1, 3, angle) + sun.gates.UR(0, 1, "a")
    U_var = U + sun.gates.UC(1, 3, "c") + sun.gates.UR(0, 1, "a")
    variables = {"a": 0.4, "c": angle}
    E_fixed = Braket(ket=U_fixed, mol=mol)
    E_var = Braket(ket=U_var, mol=mol)
    e_fixed = sun.simulate(E_fixed, variables, backend=backend)
    e_var = sun.simulate(E_var, variables, backend=backend)
    assert isclose(np.real(e_fixed), np.real(e_var), atol=1.0e-10)
    g_fixed = sun.simulate(sun.grad(E_fixed, "a"), variables, backend=backend)
    g_var = sun.simulate(sun.grad(E_var, "a"), variables, backend=backend)
    assert isclose(np.real(g_fixed), np.real(g_var), atol=1.0e-10)
    ov = sun.simulate(
        Braket(bra=U_var, ket=U_fixed, mol=mol, operator="I"),
        variables,
        backend=backend,
    )
    assert isclose(np.real(ov), 1, atol=1.0e-10)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_hcb_operator(backend):
    # on a seniority-zero state the hardcore-boson Hamiltonian gives the same energy as H
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    ket = mol.make_ansatz("UpCCD")
    rng = np.random.default_rng(3)
    variables = {v: rng.uniform(-1, 1) for v in ket.extract_variables()}
    E = {
        op: sun.simulate(
            Braket(ket=ket, operator=op, mol=mol), variables, backend=backend
        )
        for op in ["H", "HCB"]
    }
    assert isclose(E["H"], E["HCB"], atol=1.0e-10)


@pytest.mark.skipif(not HAS_FFSIM, reason="ffsim not installed")
def test_ffsim_spin_flip_raises():
    # ffsim works in one (n_alpha, n_beta) sector: a+_beta a_alpha can not be simulated
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.9", basis_set="sto-3g", nature="f"
    )
    U = sun.gates.FermionicExcitation(indices=[(0, 3)], variables="a")
    with pytest.raises(tq.TequilaException):
        sun.simulate(Braket(ket=U, mol=mol), {"a": 0.1}, backend="ffsim")


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_rdms(backend):
    # the rdms are brakets of FermionOperators, used by optimize_orbitals
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7",
        basis_set="sto-3g",
        nature="f",
    )
    U = mol.make_ansatz("UpCCGSD")
    rng = np.random.default_rng(7)
    variables = {v: rng.uniform(-1, 1) for v in U.extract_variables()}
    for ordering in ["dirac", "mulliken"]:
        rdms = mol.compute_rdms(U, variables, backend=backend, ordering=ordering)
        expected = mol.compute_rdms(U, variables, backend="spex", ordering=ordering)
        assert np.allclose(rdms[0], expected[0], atol=1.0e-10)
        assert np.allclose(rdms[1], expected[1], atol=1.0e-10)


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("init", ["1.0|1010>", "0.6|1010> - 0.8|0101>"])
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_initial_state(backend, init):
    # initial states given as string (MSB numbering) keep their qubit order and relative sign
    if backend == "tequila" and "0101" in init:
        pytest.skip("the tequila backend can not prepare superpositions")
    G = sun.FCircuit.from_edges(edges=[(0, 1)], n_orb=2) + sun.gates.UR(0, 1, "r")
    variables = {v: 0.3 for v in G.extract_variables()}
    U = sun.FCircuit(gates=G.gates, initial_state=init)
    wfn = sun.simulate(U, variables=variables, backend=backend, n_orb=2)
    expected = sun.simulate(U, variables=variables, backend="spex", n_orb=2)
    assert np.allclose(wfn.to_array(), expected.to_array())


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize(
    "backend",
    # the tequila backend can not prepare superpositions
    [b for b in INSTALLED_FERMIONIC_BACKENDS if b != "tequila"],
)
def test_open_shell(backend):
    # open-shell initial state and an alpha-only excitation: alpha and beta stay apart
    G = sun.FCircuit.from_edges(edges=[(0, 1)], n_orb=2) + sun.gates.UR(0, 1, "r")
    G += sun.gates.FermionicExcitation(indices=[(0, 2)], variables="a")
    variables = {v: 0.3 + 0.2 * k for k, v in enumerate(G.extract_variables())}
    init = "0.6|1001> - 0.8|0110>"
    U = sun.FCircuit(gates=G.gates, initial_state=init)
    wfn = sun.simulate(U, variables=variables, backend=backend, n_orb=2)
    expected = sun.simulate(U, variables=variables, backend="spex", n_orb=2)
    assert np.allclose(wfn.to_array(), expected.to_array())


@pytest.mark.parametrize(
    "geom",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        "H 0. 0. 0.\n Be 0. 0. 1.6\n H 0. 0. 3.2",
    ],
)
@pytest.mark.parametrize(
    "backend", ["statevector", "civector", "civector-large", "pyscf", "tensornetwork"]
)
@pytest.mark.skipif(condition=not HAS_TCC, reason="test specific for tcc")
def test_tcc_backends_grandients(geom, backend):
    import tencirchem

    if not hasattr(tencirchem.utils.misc, "get_null_projector_active_mask"):
        pytest.skip(
            "Main tcc installation detected, this test is only for our custom one."
        )
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    snmol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", nature="f"
    ).use_native_orbitals()
    H = mol.make_hamiltonian()
    tqO = tq.ExpectationValue(H=H, U=mol.make_ansatz("UpCCSD", hcb_optimization=False))
    snO = sun.ExpectationValue(U=snmol.make_ansatz("UpCCSD"), mol=mol)
    variables = tqO.extract_variables()
    point = {d: random.random() * np.pi for d in variables}
    tqgrad = [np.real(tq.simulate(tq.grad(tqO, v), variables=point)) for v in variables]
    sngrad = [
        np.real(
            sun.simulate(
                sun.grad(snO, v),
                variables=point,
                backend="tcc",
                backend_kwargs={"engine": backend},
            )
        )
        for v in variables
    ]
    assert np.allclose(tqgrad, sngrad, atol=1.0e-6)


@pytest.mark.skipif(not HAS_TCC, reason="tcc not installed")
@pytest.mark.parametrize(
    "kwargs", [{"fbackend": "tcc"}, {"fermionic_backend": "tcc"}, {"backend": "tcc"}]
)
def test_minimize_respects_fermionic_backend(kwargs):
    # all fermionic backends give the same energy, so check the backend handed to compile
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        basis_set="sto-3g",
        nature="f",
        backend="pyscf",
    )
    mol, edges = mol.use_CLPO_orbitals_and_edges()
    U = mol.make_ansatz("SPA", edges=edges)
    with mock.patch.object(
        sn_minimize, "compile", wraps=sn_minimize.compile
    ) as compile_spy:
        sun.minimize(
            Braket(molecule=mol, ket=U, operator="H"), maxiter=2, silent=True, **kwargs
        )
    assert {
        c.kwargs.get("fbackend") or c.kwargs.get("backend")
        for c in compile_spy.call_args_list
    } == {"tcc"}


@pytest.mark.skipif(not HAS_TCC, reason="tcc not installed")
@pytest.mark.parametrize("kwargs", [{"fermionic_backend": "tcc"}, {"backend": "tcc"}])
def test_optimize_orbitals_respects_fermionic_backend(kwargs):
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8",
        basis_set="sto-3g",
        nature="f",
        backend="pyscf",
    )
    mol, edges = mol.use_CLPO_orbitals_and_edges()
    U = mol.make_ansatz("SPA", edges=edges)
    with mock.patch.object(
        sn_minimize, "compile", wraps=sn_minimize.compile
    ) as compile_spy:
        sun.optimize_orbitals(
            molecule=mol,
            circuit=U,
            silent=True,
            pyscf_arguments={"max_cycle_macro": 1},
            **kwargs,
        )
    # compile also takes the fermionic backend through `backend` (used for the RDMs)
    assert {
        c.kwargs.get("fbackend") or c.kwargs.get("backend")
        for c in compile_spy.call_args_list
    } == {"tcc"}


@pytest.mark.parametrize(
    "backend, module",
    [
        ("spex", "spex_tequila"),
        ("tcc", "tencirchem"),
        ("fqe", "fqe"),
        ("ffsim", "ffsim"),
    ],
)
def test_installed_fermionic_backends(backend, module):
    # the backends are registered in a try/except ImportError, so if the library is installed
    # but the backend fails to import, its tests would just disappear
    pytest.importorskip(module)
    assert backend in INSTALLED_FERMIONIC_BACKENDS


def test_pick_backend_default():
    # without a backend the first installed one in SUPPORTED_FERMIONIC_BACKENDS is chosen, spex first
    expected = next(
        b for b in SUPPORTED_FERMIONIC_BACKENDS if b in INSTALLED_FERMIONIC_BACKENDS
    )
    assert sun.pick_backend() == expected
    assert SUPPORTED_FERMIONIC_BACKENDS[0] == "spex"


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_pick_backend_verifies(backend, fake_noise_simulator):
    assert sun.pick_backend(backend) == backend
    assert sun.pick_backend(backend.upper()) == backend
    assert sun.pick_backend(backend, samples=100) == backend
    if backend != "tequila":
        # only the tequila backend can simulate noise
        with pytest.raises(tq.TequilaException):
            sun.pick_backend(backend, noise="device")


@pytest.fixture
def fake_noise_simulator():
    # the routing tests mock tequila's simulation, they only need qiskit to look installed for noise
    with mock.patch.dict(
        tq.simulators.simulator_api.INSTALLED_NOISE_SAMPLERS, {"qiskit": None}
    ):
        yield


def test_pick_backend_samples_noise(fake_noise_simulator):
    # every fermionic backend samples, only noise and devices need the tequila backend
    assert sun.pick_backend(samples=100) == sun.pick_backend()
    assert sun.pick_backend(noise="device") == "tequila"
    assert sun.pick_backend(device="some_device") == "tequila"
    assert sun.pick_backend("tequila", samples=100) == "tequila"
    with pytest.raises(tq.TequilaException):
        sun.pick_backend("not_a_backend")


def test_pick_backend_qubit_simulator():
    # the name of a tequila qubit simulator selects the tequila fermionic backend, spex stays fermionic
    assert sun.pick_backend("qulacs") == "tequila"
    assert sun.pick_backend("QULACS", samples=100) == "tequila"
    assert sun.pick_backend("spex") == "spex"


def _h2_upccd():
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    )
    U = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f").make_ansatz("UpCCD")
    return mol, U, {v: 0.3 for v in U.extract_variables()}


def test_pick_backend_needs_noise_simulator():
    # without a tequila simulator that applies noise, say what to install
    with (
        mock.patch.dict(
            tq.simulators.simulator_api.INSTALLED_NOISE_SAMPLERS, clear=True
        ),
        pytest.raises(tq.TequilaException, match="qiskit-aer"),
    ):
        sun.pick_backend(noise=BitFlip(0.1, 1))


@pytest.mark.parametrize(
    "kwargs", [{"noise": BitFlip(0.1, 1)}, {"device": "some_device"}]
)
def test_braket_noise_device_reach_tequila(kwargs, fake_noise_simulator):
    # noise and devices are simulated by tequila: check they reach its compile with the qubit braket
    mol, U, variables = _h2_upccd()
    with mock.patch.object(sn_minimize, "tq_compile") as tq_compile:
        sun.simulate(Braket(molecule=mol, ket=U), variables, samples=100, **kwargs)
    assert tq_compile.call_count == 2  # the braket, then the whole objective
    braket = tq_compile.call_args_list[0].kwargs["objective"]
    assert isinstance(braket.args[0], tq.objective.objective.ExpectationValueImpl)
    for c in tq_compile.call_args_list:
        assert c.kwargs["samples"] == 100
        for k, v in kwargs.items():
            assert c.kwargs[k] is v
        if "noise" in kwargs:
            # tequila only falls back to cirq or pyquil, sunrise prefers qiskit
            assert c.kwargs["backend"] == "qiskit"


def test_fcircuit_noise_device_reach_tequila(fake_noise_simulator):
    mol, U, variables = _h2_upccd()
    noise = BitFlip(0.1, 1)
    with mock.patch.object(sn_simulate_circuit, "tq_simulate") as tq_simulate:
        sun.simulate(U, variables, samples=100, noise=noise, mol=mol)
        sun.simulate(U, variables, samples=100, device="some_device", mol=mol)
    assert tq_simulate.call_count == 2
    for c in tq_simulate.call_args_list:
        assert isinstance(c.args[0], tq.QCircuit)
        assert c.kwargs["samples"] == 100
    assert tq_simulate.call_args_list[0].kwargs["noise"] is noise
    assert tq_simulate.call_args_list[0].kwargs["backend"] == "qiskit"
    assert tq_simulate.call_args_list[1].kwargs["device"] == "some_device"
    if HAS_SPEX:
        with pytest.raises(tq.TequilaException):
            sun.simulate(U, variables, samples=100, noise=noise, backend="spex")


def test_minimize_noise_device_reach_tequila(fake_noise_simulator):
    mol, U, _ = _h2_upccd()
    noise = BitFlip(0.1, 1)
    with mock.patch.object(sn_minimize, "tminimize") as tminimize:
        sun.minimize(Braket(molecule=mol, ket=U), samples=100, noise=noise)
    # noise picks the tequila backend: the braket reaches tequila's minimize as a qubit expectation value,
    # with the noise, the samples and qiskit (the fallback noise simulator)
    kwargs = tminimize.call_args.kwargs
    assert all(
        isinstance(arg, tq.objective.objective.ExpectationValueImpl)
        for arg in kwargs["objective"].args
    )
    assert kwargs["noise"] is noise
    assert kwargs["samples"] == 100
    assert kwargs["backend"] == "qiskit"
    if HAS_SPEX:
        with pytest.raises(tq.TequilaException):
            sun.minimize(
                Braket(molecule=mol, ket=U), samples=100, noise=noise, backend="spex"
            )


def test_sampled_gradient_tequila_backend():
    # the gradient of <U|H|U> sums transition elements <U|H|U(x+s)> and their conjugates: sampled separately,
    # their imaginary parts did not cancel and tequila's optimizers raised "imaginary part detected"
    mol, U, variables = _h2_upccd()
    E = Braket(molecule=mol, ket=U)
    dE = sun.grad(E, U.extract_variables()[0])
    assert np.isreal(sun.simulate(dE, variables, samples=1000, fbackend="tequila"))


NOISE_BACKENDS = [
    b
    for b in NOISE_SIMULATORS
    if b in tq.simulators.simulator_api.INSTALLED_NOISE_SAMPLERS
]


@pytest.mark.skipif(not NOISE_BACKENDS, reason="no tequila noise backend installed")
def test_noisy_braket_matches_tequila():
    mol, U, variables = _h2_upccd()
    noise = BitFlip(0.2, 1)
    backend = NOISE_BACKENDS[0]
    # without a backend sunrise picks the first installed noise simulator
    E = sun.simulate(Braket(molecule=mol, ket=U), variables, samples=10000, noise=noise)
    # the same qubit circuit the tequila fermionic backend builds
    qU = U.to_upthendown(mol.n_orbitals).to_qcircuit(mol)
    tqE = tq.simulate(
        tq.ExpectationValue(H=mol.make_hamiltonian(), U=qU),
        variables,
        samples=10000,
        noise=noise,
        backend=backend,
    )
    assert isclose(E, tqE, atol=0.1)


# TODO: remove the tequila check once tequilahub/tequila#486 is in a tequila release
HAS_FAKE_DEVICES = (
    "qiskit" in NOISE_BACKENDS
    and importlib.util.find_spec("qiskit_ibm_runtime") is not None
    and hasattr(
        sys.modules.get("tequila.simulators.simulator_qiskit"), "HAS_FAKE_DEVICES"
    )
)


@pytest.mark.skipif(
    not HAS_FAKE_DEVICES,
    reason="needs qiskit-ibm-runtime and tequilahub/tequila#486 for fake IBM devices",
)
@pytest.mark.parametrize(
    "kwargs", [{"device": "fake_manila"}, {"noise": "device", "device": "fake_manila"}]
)
def test_braket_fake_device(kwargs):
    mol, U, variables = _h2_upccd()
    E = Braket(molecule=mol, ket=U)
    exact = sun.simulate(E, variables)
    noisy = sun.simulate(E, variables, samples=4000, backend="qiskit", **kwargs)
    assert abs(noisy - exact) < 0.3  # the device noise shifts the energy, not more


def test_compile_uses_picked_backend():
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6",
        basis_set="sto-3g",
        nature="f",
        backend="pyscf",
    )
    compiled = sn_minimize.compile(
        Braket(molecule=mol, ket=mol.make_ansatz("UpCCSD"), operator="H")
    )
    assert isinstance(
        compiled.args[0], INSTALLED_FERMIONIC_BACKENDS[sun.pick_backend()]
    )


def test_simulate_fcircuit_initial_state():
    # on every backend, initial_state gives the same result as a circuit storing that state
    pytest.importorskip("qulacs")
    gate = sun.gates.UR(0, 1, "r")
    stored = tq.QubitWaveFunction.from_string("1.0|1010>")
    U = sun.FCircuit(initial_state=stored) + gate
    variables = {"r": 0.3}
    for backend in [
        *sn_simulate_circuit.INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR,
        "qulacs",
    ]:
        before = sun.simulate(U, variables=variables, backend=backend, n_orb=2)
        for initial_state, state in [
            (0b0101, "1.0|0101>"),
            (tq.QubitWaveFunction.from_string("1.0|0110>"), "1.0|0110>"),
        ]:
            result = sun.simulate(
                U,
                variables=variables,
                backend=backend,
                n_orb=2,
                initial_state=initial_state,
            )
            V = sun.FCircuit(initial_state=state) + gate
            expected = sun.simulate(V, variables=variables, backend=backend, n_orb=2)
            assert result.isclose(expected)
        # without initial_state the stored one is used, and it was never overwritten
        assert sun.simulate(U, variables=variables, backend=backend, n_orb=2).isclose(
            before
        )
        assert U.initial_state.isclose(stored)
    # qubit circuits start from 0 unless initial_state is given
    V = tq.gates.X(target=0)
    assert sun.simulate(V, backend="qulacs").isclose(
        tq.QubitWaveFunction.from_string("1.0|1>")
    )
    assert sun.simulate(V, backend="qulacs", initial_state=1).isclose(
        tq.QubitWaveFunction.from_string("1.0|0>")
    )


def test_simulate_nested_lists():
    pytest.importorskip("qulacs")
    U = tq.gates.X(target=0)
    result = sun.simulate([U, [U, []]], backend="qulacs", initial_state=1)
    expected = tq.QubitWaveFunction.from_string("1.0|0>")
    assert len(result) == 2
    assert len(result[1]) == 2
    assert result[0].isclose(expected)
    assert result[1][0].isclose(expected)
    assert result[1][1] == []
    with pytest.raises(tq.TequilaException, match="forgot to pass down the variables"):
        sun.simulate([[tq.gates.Ry(angle="a", target=0)]], backend="qulacs")


def test_simulate_fcircuit_uses_picked_backend():
    picked = sun.pick_backend()
    if picked not in sn_simulate_circuit.INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR:
        pytest.skip(f"{picked} has no fermionic circuit simulator")
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6",
        basis_set="sto-3g",
        nature="f",
        backend="pyscf",
    )
    U = mol.make_ansatz("UpCCSD")
    variables = {v: 0.1 for v in U.extract_variables()}
    simulator = mock.Mock(
        wraps=sn_simulate_circuit.INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR[picked]
    )
    with mock.patch.dict(
        sn_simulate_circuit.INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR, {picked: simulator}
    ):
        sun.simulate(U, variables)
    simulator.assert_called_once()


@pytest.mark.parametrize(
    "kwargs, fermionic, qubit",
    [
        ({"backend": "spex"}, "spex", "spex"),
        ({"fbackend": "tequila", "backend": "spex"}, "tequila", "spex"),
        ({"fbackend": "tcc", "backend": "spex"}, "tcc", "spex"),
        ({"backend": "tcc"}, "tcc", None),
    ],
)
def test_compile_keeps_spex_for_tequila(kwargs, fermionic, qubit):
    # spex is also a tequila backend: backend='spex' uses it for both, and an explicit fbackend is not overridden
    if fermionic not in INSTALLED_FERMIONIC_BACKENDS:
        pytest.skip(f"{fermionic} not installed")
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6",
        basis_set="sto-3g",
        nature="f",
        backend="pyscf",
    )
    E = Braket(molecule=mol, ket=mol.make_ansatz("UpCCSD"), operator="H")
    with (
        mock.patch.object(
            sn_minimize, "compile_fexpval", wraps=sn_minimize.compile_fexpval
        ) as fspy,
        mock.patch.object(
            sn_minimize, "tq_compile", wraps=sn_minimize.tq_compile
        ) as qspy,
    ):
        sn_minimize.compile(E, **kwargs)
    assert {c.kwargs["backend"] for c in fspy.call_args_list} == {fermionic}
    assert {c.kwargs["backend"] for c in qspy.call_args_list} == {qubit}


def test_braket_operator_list():
    # a list of operators gives a QTensor, evaluated like the single brakets
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6", basis_set="sto-3g", nature="f"
    )
    U = mol.make_ansatz("SPA", edges=[(0, 1)])
    variables = {v: 0.3 for v in U.extract_variables()}
    ops = [
        "H",
        FermionOperator("0^ 0"),
        FermionOperator("2^ 2"),
        FermionOperator("1^ 1"),
    ]
    E = Braket(ket=U, operator=ops, mol=mol)
    assert isinstance(E, tq.QTensor) and E.shape == (4,)
    assert Braket(ket=U, operator=ops, mol=mol, shape=(2, 2)).shape == (2, 2)
    for backend in INSTALLED_FERMIONIC_BACKENDS:
        expected = [
            sun.simulate(
                Braket(ket=U, operator=op, mol=mol), variables, backend=backend
            )
            for op in ops
        ]
        assert np.allclose(sun.simulate(E, variables, backend=backend), expected)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_samples(backend):
    # sampled brakets and circuits approach the exact values
    np.random.seed(1)
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6", basis_set="sto-3g", nature="f"
    )
    U = mol.make_ansatz("UpCCGSD")
    V = mol.make_ansatz("SPA", edges=[(0, 1)])
    variables = {
        v: 0.3 + 0.1 * k
        for k, v in enumerate(U.extract_variables() + V.extract_variables())
    }
    for E in [Braket(ket=U, mol=mol), Braket(ket=U, bra=V, mol=mol)]:
        exact = sun.simulate(E, variables, backend=backend)
        sampled = sun.simulate(E, variables, backend=backend, samples=100000)
        assert isclose(sampled, exact, atol=1.0e-2)
    if backend != "tequila":
        wfn = sun.simulate(U, variables, backend=backend, n_orb=2)
        counts = sun.simulate(U, variables, backend=backend, n_orb=2, samples=100000)
        probabilities = np.abs(wfn.to_array()) ** 2
        assert np.allclose(counts.to_array().real / 100000, probabilities, atol=1.0e-2)


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_operators(backend):
    # Pauli strings, qubit Hamiltonians and numbers give the same on every backend
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6", basis_set="sto-3g", nature="f"
    )
    U = mol.make_ansatz("UpCCGSD")
    V = mol.make_ansatz("SPA", edges=[(0, 1)])
    variables = {
        v: 0.3 + 0.1 * k
        for k, v in enumerate(U.extract_variables() + V.extract_variables())
    }
    H = tq.paulis.Z(1) + 0.5 * tq.paulis.X(0) * tq.paulis.X(2)
    # X(0) changes the number of electrons: zero
    for op in ["Z(0)Z(2)", H, "X(0)", 2, 2.5]:
        for bra in [None, V]:
            E = sun.simulate(
                Braket(ket=U, bra=bra, operator=op, mol=mol), variables, backend=backend
            )
            expected = sun.simulate(
                Braket(ket=U, bra=bra, operator=op, mol=mol), variables, backend="spex"
            )
            # the tequila backend returns brakets as complex numbers
            assert isclose(np.real(E), expected, atol=1.0e-8)


@pytest.mark.parametrize("backend", INSTALLED_FERMIONIC_BACKENDS)
def test_constant_fermion_operator(backend):
    # fqe used to give c + 1 for an operator that is only a constant c, and 1 for an empty one
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 1.6", basis_set="sto-3g", nature="f"
    )
    U = mol.make_ansatz("UpCCD")
    V = mol.make_ansatz("SPA", edges=[(0, 1)])
    variables = {
        v: 0.4 + 0.5 * k
        for k, v in enumerate(U.extract_variables() + V.extract_variables())
    }
    c, n = FermionOperator((), 2.5), FermionOperator("0^ 0")

    def evaluate(op, bra):
        E = Braket(ket=U, bra=bra, operator=op, mol=mol)
        # the tequila backend returns brakets as complex numbers
        return np.real(sun.simulate(E, variables, backend=backend))

    for bra in [None, V]:
        overlap = evaluate("I", bra)
        assert isclose(evaluate(c, bra), 2.5 * overlap)
        assert isclose(evaluate(FermionOperator(), bra), 0.0, atol=1.0e-10)
        assert isclose(evaluate(c + n, bra), 2.5 * overlap + evaluate(n, bra))
        # only a constant after normal ordering
        assert isclose(evaluate(n + FermionOperator("0 0^"), bra), overlap)


def test_minimize_save_to(tmp_path):
    # TODO: once tequilahub/tequila#482 is in tequila master (or in a new tequila release), remove this skip
    if not hasattr(sun.Variables, "load"):
        pytest.skip("change when tequilahub/tequila#482 is in tequila master")
    # the saved variables have to load back into a new circuit with the same energy
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6\nH 0.0 0.0 3.2\nH 0.0 0.0 4.8"
    mol = sun.Molecule(
        geometry=geom, basis_set="sto-3g", transformation="reordered-jordan-wigner"
    ).use_native_orbitals()
    fmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="fermionic")
    E = Braket(molecule=mol, ket=fmol.make_ansatz("UpCCD"))
    result = sun.minimize(E, silent=True, save_to=str(tmp_path / "run"))
    assert (tmp_path / "run_history.txt").read_text().startswith("iteration\tenergy")
    variables = sun.Variables.load(tmp_path / "run_variables.json")
    E2 = Braket(molecule=mol, ket=fmol.make_ansatz("UpCCD"))
    assert isclose(sun.simulate(E2, variables=variables), result.energy)


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b != "ffsim"]
)
def test_spin_flip_operator(backend):
    # 0^ 5^ 4 1 is not spin-restricted: tcc used to contract it as if it were (0.011 instead of 0)
    geom = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    hf = mol.make_ansatz("UpCCSD").initial_state
    U = sun.FCircuit(gates=sun.gates.UX([(2, 4)], 0.3).gates, initial_state=hf)
    op = 0.5 * (FermionOperator("0^ 5^ 4 1") + FermionOperator("1^ 4^ 5 0"))
    E = sun.simulate(sun.ExpectationValue(U=U, H=op, mol=mol), {}, backend=backend)
    assert isclose(E, 0.0, atol=1.0e-10)


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b not in ("tcc", "tequila")]
)
def test_generic_fermionic_operation(backend):
    # the generators of a double excitation and of a phase, in one generic gate, give the same state
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    base = mol.make_ansatz("UpCCD")
    explicit = sun.gates.FermionicExcitation([(0, 4), (1, 5)], "g") + sun.gates.Phase(
        2, "g"
    )
    G = sum((g.generators[0] for g in explicit.gates), FermionOperator())
    variables = {v: 0.3 for v in base.extract_variables()} | {"g": 0.7}
    for reordered in (False, True):
        U = sun.gates.GenericFermionicOperation(G, "g")
        if reordered:
            U = sun.gates.GenericFermionicOperation(
                U.to_upthendown(mol.n_orbitals).gates[0].generators[0],
                "g",
                reordered=True,
            )
        E = Braket(ket=base + U, bra=base + explicit, mol=mol, operator="I")
        assert isclose(sun.simulate(E, variables, backend=backend), 1.0)
    # a hop from 1 to 7 conditioned on mode 3 (needs spex-tequila >= 1.1.3), against the qubit simulation
    G = FermionOperator("7^ 3^ 3 1", 0.4) + FermionOperator("1^ 3^ 3 7", 0.4)
    E = Braket(ket=base + sun.gates.GenericFermionicOperation(G, "g"), mol=mol)
    assert isclose(
        sun.simulate(E, variables, backend=backend),
        sun.simulate(E, variables, backend="tequila"),
    )
    # two commuting three-body pairs: fqe's time_evolve of their sum was off by 5e-5
    G = (
        FermionOperator("6^ 3^ 2^ 2 3 0", 0.6)
        + FermionOperator("0^ 3^ 2^ 2 3 6", 0.6)
        + FermionOperator("7^ 5^ 4^ 4 5 1", 0.4)
        + FermionOperator("1^ 5^ 4^ 4 5 7", 0.4)
    )
    E = Braket(ket=base + sun.gates.GenericFermionicOperation(G, "g"), mol=mol)
    assert isclose(
        sun.simulate(E, variables, backend=backend),
        sun.simulate(E, variables, backend="tequila"),
    )


def test_generic_fermionic_operation_raises():
    for G in [
        FermionOperator("2^ 0"),  # not Hermitian
        FermionOperator("1^ 0") + FermionOperator("0^ 1"),  # flips a spin
    ]:
        with pytest.raises(tq.TequilaException):
            sun.gates.GenericFermionicOperation(G, "g")
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.9", basis_set="sto-3g", nature="f")
    hop = FermionOperator("2^ 0") + FermionOperator("0^ 2")
    for G in (hop, hop + FermionOperator("2^ 2")):  # commuting terms, then not
        U = mol.make_ansatz("UpCCD") + sun.gates.GenericFermionicOperation(G, "g")
        if HAS_TCC:
            with pytest.raises(tq.TequilaException):
                sun.simulate(Braket(ket=U, mol=mol), {"g": 0.1}, backend="tcc")


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b not in ("tcc", "tequila")]
)
@pytest.mark.parametrize("kind", ["excitations", "hamiltonian", "controlled"])
def test_generic_fermionic_operation_noncommuting(backend, kind):
    from openfermion import hermitian_conjugated

    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    if kind == "hamiltonian":  # the full Hamiltonian, kept small so that fqe is fast
        geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    # a single and a double excitation sharing mode 0
    T = FermionOperator("2^ 0", 0.7) + FermionOperator("6^ 5^ 1 0", 0.4)
    G = mol.make_hamiltonian() if kind == "hamiltonian" else T + hermitian_conjugated(T)

    def gate(angle, steps=1):
        U = sun.gates.GenericFermionicOperation(G, angle, trotter_steps=steps)
        if kind == "controlled":
            # control on the occupied mode 3 and on the empty mode 7, which G does not touch
            U = U.add_controls(control=[3], anti_control=[7])
        return U

    assert not gate("a").gates[0].commuting
    ref = mol.prepare_reference()
    # exact: e^{-i a G/2} e^{-i b G/2} = e^{-i (a+b) G/2}, which a product of the terms breaks
    E = Braket(
        bra=ref + gate("a") + gate("b"), ket=ref + gate("c"), mol=mol, operator="I"
    )
    assert isclose(
        sun.simulate(E, {"a": 0.8, "b": 1.2, "c": 2.0}, backend=backend), 1.0
    )
    # the qubit circuit (a Trotter product, tequila backend) converges to the same value;
    # not H itself: e^{-i H t} commutes with it, the energy would not change
    O = FermionOperator("0^ 0") + 0.5 * (
        FermionOperator("0^ 2") + FermionOperator("2^ 0")
    )
    value = sun.simulate(
        Braket(ket=ref + gate("g"), mol=mol, operator=O), {"g": 2.0}, backend=backend
    )
    trotter = Braket(ket=ref + gate("g", steps=64), mol=mol, operator=O)
    assert isclose(
        value, sun.simulate(trotter, {"g": 2.0}, backend="tequila"), atol=1e-3
    )
    assert not isclose(
        value, sun.simulate(trotter, {"g": 0.0}, backend="tequila"), atol=1e-2
    )


def test_generic_fermionic_operation_noncommuting_qubits_and_grad():
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.9", basis_set="sto-3g", nature="f")
    G = FermionOperator("2^ 0") + FermionOperator("0^ 2") + FermionOperator("2^ 2")
    O = FermionOperator("0^ 0")
    U = sun.gates.GenericFermionicOperation(G, "g")
    exact = sun.simulate(Braket(ket=U, mol=mol, operator=O), {"g": 0.6})
    errors = []
    for steps in (
        1,
        16,
    ):  # the qubit circuit is a Trotter product: it converges to the exact gate
        U = sun.gates.GenericFermionicOperation(G, "g", trotter_steps=steps)
        E = Braket(ket=U, mol=mol, operator=O)
        errors.append(abs(sun.simulate(E, {"g": 0.6}, backend="tequila") - exact))
    assert errors[1] < 1e-2 * errors[0] and errors[1] < 1e-3
    # the gradient is the one of the Trotter circuit, taken by tequila
    dE = sun.simulate(sun.grad(E, "g"), {"g": 0.6}, backend="tequila")
    f = lambda x: sun.simulate(E, {"g": x}, backend="tequila")
    assert isclose(dE, (f(0.6 + 1e-4) - f(0.6 - 1e-4)) / 2e-4, atol=1e-6)


def test_generic_fermionic_operation_list():
    # the list input gives the same generator as openfermion, strings included
    G = FermionOperator("7^ 3^ 3 1", 0.4) + FermionOperator("1^ 3^ 3 7", 0.4)
    for terms in (
        [[0.4, [7, 3, 3, 1]], [0.4, [1, 3, 3, 7]]],
        [[0.4, "7^ 3^ 3 1"], [0.4, "1^ 3^ 3 7"]],
    ):
        U = sun.gates.GenericFermionicOperation(terms, "g")
        assert (
            U.gates[0].generators[0]
            == sun.gates.GenericFermionicOperation(G, "g").gates[0].generators[0]
        )
    with pytest.raises(tq.TequilaException):
        sun.gates.GenericFermionicOperation([[1.0, [2, 0]]], "g")  # not Hermitian


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b not in ("tcc", "tequila")]
)
def test_generic_fermionic_operation_grad(backend):
    # coefficients that are not 1, a complex pair, a phase and a conditioned hop, against finite differences
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    base = mol.make_ansatz("UpCCD")
    G = (
        FermionOperator("2^ 0", 0.5)
        + FermionOperator("0^ 2", 0.5)
        + FermionOperator("5^ 3", 0.3j)
        + FermionOperator("3^ 5", -0.3j)
        + FermionOperator("7^ 6^ 6 1", 0.8)
        + FermionOperator("1^ 6^ 6 7", 0.8)
    )
    if backend != "tequila":
        # shortcut: the tequila backend gets the gradient of phases wrong, Phase gates too; add it there once fixed
        G += FermionOperator("6^ 6", 1.7)
    U = base + sun.gates.GenericFermionicOperation(G, "g")
    variables = {v: 0.3 for v in base.extract_variables()} | {"g": 0.7}
    for E in (Braket(ket=U, mol=mol), Braket(ket=U, bra=base, mol=mol, operator="I")):
        dE = sun.simulate(sun.grad(E, "g"), variables, backend=backend)
        h = 1.0e-4
        fd = (
            sun.simulate(E, variables | {"g": 0.7 + h}, backend=backend)
            - sun.simulate(E, variables | {"g": 0.7 - h}, backend=backend)
        ) / (2 * h)
        assert isclose(dE, fd, atol=1.0e-6)


def test_fswap_matrix():
    # FSwap(i, j) is 1 + a+_i a_j + a+_j a_i - n_i - n_j, also for modes that are not neighbours
    from openfermion import get_sparse_operator, reorder, up_then_down

    n = 8
    for i, j in [(0, 2), (1, 7), (6, 0), (0, 1)]:
        op = (
            FermionOperator("")
            + FermionOperator(f"{i}^ {j}")
            + FermionOperator(f"{j}^ {i}")
        )
        op -= FermionOperator(f"{i}^ {i}") + FermionOperator(f"{j}^ {j}")
        exact = get_sparse_operator(reorder(op, up_then_down, num_modes=n), n_qubits=n)
        M = (sun.gates.FSwap(i, j) + sun.gates.Phase(n - 1, 0.0)).to_matrix()
        assert np.allclose(M, exact.toarray())


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b not in ("tcc", "tequila")]
)
def test_fswap(backend):
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    mol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    base = mol.make_ansatz("UpCCSD")
    variables = {v: 0.3 for v in base.extract_variables()}
    ket = base + sun.gates.FSwap(0, 4) + sun.gates.PairFSwap(1, 3)
    E = Braket(ket=ket, mol=mol)
    assert isclose(
        sun.simulate(E, variables, backend=backend),
        sun.simulate(E, variables, backend="tequila"),
    )
    # PairFSwap is one gate, the FSwap of each spin
    pair = sun.gates.PairFSwap(1, 3)
    assert len(pair.gates) == 1
    E = Braket(ket=base + pair, mol=mol)
    two = Braket(ket=base + sun.gates.FSwap(2, 6) + sun.gates.FSwap(3, 7), mol=mol)
    assert isclose(
        sun.simulate(E, variables, backend=backend),
        sun.simulate(two, variables, backend=backend),
    )
    # swapping twice restores the energy
    E = Braket(
        ket=base + sun.gates.PairFSwap(0, 2) + sun.gates.PairFSwap(0, 2), mol=mol
    )
    assert isclose(
        sun.simulate(E, variables, backend=backend),
        sun.simulate(Braket(ket=base, mol=mol), variables, backend=backend),
    )


@pytest.mark.skipif(not HAS_TCC, reason="tcc not installed")
def test_tcc_refuses_phase():
    # tcc reads an (i, i) excitation as its own gradient phase, not as Phase
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.9", basis_set="sto-3g", nature="f")
    for gate in [sun.gates.Phase(0, 0.7), sun.gates.FSwap(0, 2)]:
        ket = mol.make_ansatz("UpCCD") + gate
        variables = {v: 0.1 for v in ket.extract_variables()}
        with pytest.raises(tq.TequilaException, match="excitation gates"):
            sun.simulate(Braket(ket=ket, mol=mol), variables, backend="tcc")


def test_fcircuit_save_load(tmp_path):
    U = sun.FCircuit.from_edges([(0, 1), (2, 3)], n_orb=4)
    U += sun.gates.UC(0, 1, "a") + sun.gates.UR(1, 2, tq.Variable("b") * 2 + 1)
    # with jax, * and / are different kinds of function: both have to be pickled
    U += sun.gates.UR(0, 3, tq.Variable("b") / 2 - tq.Variable("a"))
    U.save(tmp_path / "U.bin")
    U2 = sun.load_circuit(tmp_path / "U.bin")
    assert U2.extract_variables() == U.extract_variables()
    values = {k: 0.3 for k in U.extract_variables()}
    for g, h in zip(U.gates, U2.gates, strict=True):
        assert (g.name, g.indices, g.reordered) == (h.name, h.indices, h.reordered)
        assert g.variables(values) == h.variables(values)
    assert U2.initial_state.isclose(U.initial_state)


def _n(p):
    return FermionOperator(f"{p}^ {p}")


@pytest.mark.parametrize(
    "backend", [b for b in INSTALLED_FERMIONIC_BACKENDS if b not in ("tcc", "tequila")]
)
def test_controlled_gates(backend):
    # energy against the controlled qubit gates and a generator built by hand, gradient against finite differences
    geom = "H 0.0 0.0 0.0\nH 0.0 0.0 0.9\nH 0.0 0.0 1.8\nH 0.0 0.0 2.7"
    fmol = sun.Molecule(geometry=geom, basis_set="sto-3g", nature="f")
    qmol = sun.Molecule(
        geometry=geom,
        basis_set="sto-3g",
        nature="q",
        transformation="ReorderedJordanWigner",
    )
    base = fmol.make_ansatz("UpCCSD")
    variables = {v: 0.3 for v in base.extract_variables()} | {"g": 0.7}
    Uq = base.to_qcircuit(qmol)

    def q(p):  # qubit of spin orbital p in up-then-down ordering
        return p // 2 + (p % 2) * fmol.n_orbitals

    def generator(U):
        return U.gates[0].generators[0]

    exc = sun.gates.FermionicExcitation([(0, 4)], "g")
    uc = sun.gates.UC(1, 2, "g")
    cases = [
        # excitation 0 -> 4 if spin orbital 3 is occupied
        (
            fmol.make_excitation_gate([(0, 4)], "g", control=3),
            _n(3) * generator(exc),
            qmol.make_excitation_gate([(0, 4)], "g", control=q(3)),
        ),
        # phase on 2 if 5 is occupied, Ph(g) = exp(-i g/2 n) and tq Phase(a) = exp(i a n)
        (
            sun.gates.Phase(2, "g").add_controls(5),
            _n(5) * _n(2),
            tq.gates.Phase(target=q(2), control=q(5), angle=-0.5 * tq.Variable("g")),
        ),
        # pair excitation if orbital 0 is doubly occupied and orbital 3 empty
        (
            fmol.UC(1, 2, "g", control=0, anti_control=3),
            _n(0)
            * _n(1)
            * (FermionOperator("") - _n(6))
            * (FermionOperator("") - _n(7))
            * generator(uc),
            tq.gates.X([q(6), q(7)])
            + qmol.make_excitation_gate(
                uc.gates[0].indices[0], "g", control=[q(0), q(1), q(6), q(7)]
            )
            + tq.gates.X([q(6), q(7)]),
        ),
        # orbital rotation if orbital 0 is doubly occupied, against the tequila backend
        (
            fmol.UR(1, 2, "g", control=0),
            _n(0)
            * _n(1)
            * sum(sun.gates.UR(1, 2, "g").gates[0].generators, FermionOperator()),
            None,
        ),
    ]
    H = qmol.make_hamiltonian()
    for k, (U, G, Ucq) in enumerate(cases):
        E = Braket(ket=base + U, mol=fmol)
        energy = sun.simulate(E, variables, backend=backend)
        hand = sun.gates.GenericFermionicOperation(G, "g")
        expected = sun.simulate(
            Braket(ket=base + hand, mol=fmol), variables, backend=backend
        )
        assert isclose(energy, expected), U
        if Ucq is None:
            Eq = sun.simulate(E, variables, backend="tequila")
        else:
            Eq = tq.simulate(tq.ExpectationValue(H=H, U=Uq + Ucq), variables)
        assert isclose(energy, Eq), U
        if backend == "tequila" and k == 1:
            continue  # shortcut: the tequila backend gets the gradient of phases wrong, add it once fixed
        dE = sun.simulate(sun.grad(E, "g"), variables, backend=backend)
        h = 1.0e-4
        fd = (
            sun.simulate(E, variables | {"g": 0.7 + h}, backend=backend)
            - sun.simulate(E, variables | {"g": 0.7 - h}, backend=backend)
        ) / (2 * h)
        assert isclose(dE, fd, atol=1.0e-6), U


def test_controlled_gates_raise():
    with pytest.raises(tq.TequilaException):
        sun.gates.UX([(0, 2)], "g").add_controls(2)  # the gate acts on the control
    with pytest.raises(tq.TequilaException):
        sun.gates.UX([(0, 2)], "g").add_controls(4, anti_control=4)
    U = sun.gates.UR(0, 1, "g")
    C = U.add_controls([4, 5])
    # a copy, the two spin parts of UR as two gates, and no control is no change
    assert U.gates[0].name == "UR" and not U.gates[0].is_controlled()
    assert [g.control for g in C.gates] == [((4, True), (5, True))] * 2
    # the first factor draws the uncontrolled UR, the second nothing
    assert C.gates[0].drawn == U.gates[0] and C.gates[1].drawn is False
    assert U.add_controls() == U
    # control= of a gate on spatial orbitals: the spatial orbital is doubly occupied
    assert sun.gates.UR(0, 1, "g", control=2) == C
    # controls in up-then-down ordering give the same gate once interleaved
    up_down = sun.gates.UX([(0, 2)], "g", reordered=True)
    up_down = up_down.add_controls([1, 5]).to_udud(4)
    udud = sun.gates.UX([(0, 4)], "g", control=[2, 3])
    assert up_down.gates[0].generators == udud.gates[0].generators
    assert up_down.gates[0].control == udud.gates[0].control


def _spex_reference(self, basis, bra, ket, angles_bra, angles_ket):
    """The braket evaluated gate by gate and term by term with spex, instead of ``SpexExpval._evaluate``."""
    import spex_tequila as spex

    states = []
    for initial, circuit, angles in [
        (self._init_state_bra, bra, angles_bra),
        (self._init_state_ket, ket, angles_ket),
    ]:
        state = {k: complex(v) for k, v in initial.items()}
        for (_, ops, _), theta in zip(circuit.gates, angles):
            for creation, annihilation, w in ops:
                if annihilation is None:
                    phase = np.exp(-0.5j * theta * w)
                    state = {
                        k: v * phase if k & creation == creation else v
                        for k, v in state.items()
                    }
                else:
                    term = spex.FermionTerm(creation, annihilation, w)
                    state = spex.apply_fermion_excitation(state, term, theta)
        states.append(state)
    terms = self.operator
    if callable(terms):
        terms = [spex.FermionTerm([], [], 1.0)]
    return spex.expectation_value_fermionic(*states, terms).real


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
@pytest.mark.parametrize("matrix", [True, False])
def test_spex_brakets_against_gate_by_gate(monkeypatch, matrix):
    # energy and gradient of a quotient of transition elements, with the brakets that are evaluated
    from sunrise.expval.spex import spex_expval

    if not matrix:
        monkeypatch.setattr(spex_expval, "_MAX_MATRIX_DIM", 0)
    mol = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="f")
    U = sun.FCircuit.from_edges([(0, 1), (2, 3)], n_orb=4)
    U += sun.gates.UR(0, 1, "r") + sun.gates.UR(1, 2, "s") + sun.gates.UC(1, 2, "c")
    U += sun.gates.UR(1, 2, -np.pi / 2) + sun.gates.Phase(2, "p")
    U += sun.gates.FermionicExcitation([(1, 5), (0, 4)], "d")
    hop = FermionOperator("2^ 4", 0.3 + 0.4j) + FermionOperator("4^ 2", 0.3 - 0.4j)
    U += sun.gates.GenericFermionicOperation(hop + FermionOperator("6^ 6"), "g")
    V = U + sun.gates.UR(0, 3, np.pi) + sun.gates.UR(1, 2, np.pi)
    E = Braket(bra=U, ket=U, mol=mol) + Braket(bra=U, ket=V, mol=mol)
    E = E / (1.5 + Braket(bra=U, ket=V, mol=mol, operator="I"))
    variables = {v: 0.3 + 0.2 * k for k, v in enumerate(E.extract_variables())}
    objectives = [E, *sun.grad(E).values()]

    evaluated = []
    fast = spex_expval.SpexExpval._evaluate

    def run(evaluate):
        def record(self, basis, bra, ket, *angles):
            evaluated.append((bra.structure, ket.structure, angles, len(terms(self))))
            return evaluate(self, basis, bra, ket, *angles)

        def terms(self):
            return [] if callable(self.operator) else self.operator

        monkeypatch.setattr(spex_expval.SpexExpval, "_evaluate", record)
        evaluated.clear()
        values = [sun.simulate(o, variables, backend="spex") for o in objectives]
        return values, list(evaluated)

    expected, reference_list = run(_spex_reference)
    values, fast_list = run(fast)
    assert np.allclose(values, expected, rtol=0, atol=1e-10)
    assert fast_list == reference_list


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
def test_spex_minimize_evaluates_each_braket_once(monkeypatch):
    from sunrise.expval.spex.spex_expval import SpexExpval

    mol = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="f")
    U = sun.FCircuit.from_edges([(0, 1), (2, 3)], n_orb=4) + sun.gates.UR(1, 2, "r")
    V = U + sun.gates.UR(0, 3, np.pi)
    E = Braket(bra=U, ket=V, mol=mol) / Braket(bra=U, ket=V, mol=mol, operator="I")
    calls = []
    evaluate = SpexExpval._evaluate

    def record(self, basis, bra, ket, *angles):
        calls.append((bra.structure, ket.structure, angles, callable(self.operator)))
        return evaluate(self, basis, bra, ket, *angles)

    monkeypatch.setattr(SpexExpval, "_evaluate", record)
    result = sun.minimize(E, initial_values=0.3, maxiter=1, backend="spex")
    assert len(calls) == len(set(calls))
    # 2 brakets, and the 4 shifts of 3 variables in bra and ket
    steps = len(result.history.energy_calls)
    assert len(calls) == steps * (2 + 2 * 4 * 2 * 3)


@pytest.mark.skipif(not HAS_SPEX, reason="spex not installed")
def test_spex_more_than_64_spin_orbitals():
    # the bitstrings do not fit in 64 bits
    n, theta = 40, 0.7
    U = sun.gates.UR(0, 39, theta)
    state = tq.QubitWaveFunction(n_qubits=2 * n, numbering=tq.BitNumbering.LSB)
    state[1 | 1 << n | 1 << 5] = 1.0
    U.initial_state = state
    wfn = sun.simulate(U, {}, backend="spex", n_orb=n)
    # the electron in spatial orbital 5 gives the hop of the up electron a sign
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    amplitudes = {int(k): v for k, v in wfn.items()}
    expected = {
        1 | 1 << 5 | 1 << n: c * c,
        1 << 39 | 1 << 5 | 1 << n: -s * c,
        1 | 1 << 5 | 1 << 79: c * s,
        1 << 39 | 1 << 5 | 1 << 79: -s * s,
    }
    assert amplitudes.keys() == expected.keys()
    for k, v in expected.items():
        assert isclose(amplitudes[k], v)
