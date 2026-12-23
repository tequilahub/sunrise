import glob
import itertools
import os
import sys
import warnings

import numpy
import openfermion
import pytest
import scipy.sparse.linalg
import tequila as tq
import tequila.simulators.simulator_api
import tequila.tools.random_generators as rg
from tequila.objective import ExpectationValue
from tequila.simulators.simulator_api import simulate

import sunrise as sun
import sunrise.molecules.qubit_base as qc
import sunrise.molecules.qubit_base.chemistry_tools
import sunrise.molecules.qubit_base.qc_base as qcb
from sunrise.molecules.qubit_base.chemistry_tools import CholeskyTensor

HAS_PYSCF = "pyscf" in qc.INSTALLED_QCHEMISTRY_BACKENDS
HAS_PSI4 = "psi4" in qc.INSTALLED_QCHEMISTRY_BACKENDS
HAS_FRAYED = "frayedends" in qc.INSTALLED_QCHEMISTRY_BACKENDS
HAS_NWCHEM = "nwchem" in qc.INSTALLED_QCHEMISTRY_BACKENDS

standard_trafos = ["JordanWigner", "ReorderedJordanWigner", "BravyiKitaev"]
trafos = standard_trafos + ["BravyiKitaevFast"]
# trafos = list(known_encodings().keys() # currently issues with openfermion


def teardown_function(function):
    [os.remove(x) for x in glob.glob("data/*.pickle")]
    [os.remove(x) for x in glob.glob("data/*.out")]
    [os.remove(x) for x in glob.glob("data/*.hdf5")]
    [os.remove(x) for x in glob.glob("*.clean")]
    [os.remove(x) for x in glob.glob("data/*.npy")]
    [os.remove(x) for x in glob.glob("*.npy")]
    [os.remove(x) for x in glob.glob("qvm.log")]
    [os.remove(x) for x in glob.glob("*.dat")]


def test_UR_and_UC(chemistry_backend):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="h 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        units="angstrom",
        basis_set="sto-3g",
    )
    mol = mol.use_native_orbitals()
    H = mol.make_hamiltonian()
    U = mol.prepare_reference()
    U += mol.UC(0, 1)
    U += mol.UR(0, 1)
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(E)
    fci = mol.compute_energy("fci")
    assert numpy.isclose(result.energy, fci)


@pytest.mark.parametrize("trafo", trafos)
def test_base(trafo):
    obt = numpy.asarray([[-1.94102524, -0.31651552], [-0.31651552, -0.0887454]])
    tbt = numpy.asarray(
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
    np = 0.0
    molecule = sun.Molecule(
        backend="base",
        geometry="he 0.0 0.0 0.0",
        units="angstrom",
        basis_set="whatever",
        transformation=trafo,
        one_body_integrals=obt,
        two_body_integrals=tbt,
        nuclear_repulsion=np,
        n_orbitals=2,
    )
    H = molecule.make_hamiltonian()
    eigvals = numpy.linalg.eigvalsh(H.to_matrix())
    assert numpy.isclose(eigvals[0], -2.87016214e00)
    if trafo in standard_trafos:  # others change spectrum outside of the groundstate
        assert numpy.isclose(eigvals[-1], 7.10921141e-01)
        assert len(eigvals) == 16


@pytest.mark.parametrize("trafo", trafos)
def test_prepare_reference(chemistry_backend, trafo):
    if trafo == "BravyiKitaevFast":
        pytest.skip(
            "BravyiKitaevFast needs one qubit per edge between two spin orbitals, N(N-1)/2: 45 for LiH"
        )
    geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.5"
    basis_set = "sto-3g"
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set=basis_set,
        transformation=trafo,
    )
    H = mol.make_hamiltonian()
    U = mol.prepare_reference()
    E = tq.ExpectationValue(H=H, U=U)
    energy = tq.simulate(E)
    hf_energy = mol.compute_energy("hf")
    assert numpy.isclose(energy, hf_energy, atol=1.0e-4)
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set=basis_set,
        transformation=trafo,
    )
    H = mol.make_hamiltonian()
    U = mol.prepare_reference()
    E = tq.ExpectationValue(H=H, U=U)
    energy2 = tq.simulate(E)
    assert numpy.isclose(energy, energy2, atol=1.0e-4)


def test_orbital_types(chemistry_backend):
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 2.0\nH 0.0 0.0 4.0\nH 0.0 0.0 6.0"

    mol1 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
    )
    mol2 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        orbital_type="hf",
    )
    mol3 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        orbital_type="native",
    )

    energy = mol1.compute_energy("fci")
    for mol in [mol1, mol2, mol3]:
        fci = mol.compute_energy("fci")
        e0 = numpy.linalg.eigvalsh(mol.make_hamiltonian().to_matrix())[0]
        assert numpy.isclose(fci, energy)
        assert numpy.isclose(e0, energy)

    # test initialization
    geometry = "Be 0.0 0.0 0.0\nH 0.0 0.0 2.0\nH 0.0 0.0 1.5"

    mol1 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
    )
    mol2 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        orbital_type="hf",
    )
    mol3 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        orbital_type="native",
    )


@pytest.mark.parametrize(
    "trafo_args",
    [
        {"transformation": "JordanWigner"},
        {"transformation": "BravyiKitaev"},
        {"transformation": "bravyi_kitaev_fast"},
        {"transformation": "TaperedBinary"},
        {
            "transformation": "TaperedBravyiKitaev",
            "transformation__active_orbitals": 4,
            "transformation__active_fermions": 2,
        },
    ],
)
def test_transformations(chemistry_backend, trafo_args):
    geomstring = "H 0.0 0.0 0.0\nH 0.0 0.0 0.7"
    molecule = sun.Molecule(
        backend=chemistry_backend,
        geometry=geomstring,
        units="angstrom",
        basis_set="sto-3g",
        **trafo_args,
    )
    gs = numpy.linalg.eigvalsh(molecule.make_hamiltonian().to_matrix())[0]
    assert numpy.isclose(gs, -1.1361894540879054)


@pytest.mark.dependencies
def test_dependencies():
    for key in qc.SUPPORTED_QCHEMISTRY_BACKENDS:
        # nwchem and frayedends (needs MADNESS built from source, aliases madness and frayed) have their own workflows
        assert key in qc.INSTALLED_QCHEMISTRY_BACKENDS or key in (
            "nwchem",
            "frayedends",
            "madness",
            "frayed",
        )


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_default_backend(nature):
    # pyscf, also if psi4 and nwchem are installed
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.7", basis_set="sto-3g", nature=nature)
    assert isinstance(mol, sun.molecules.NATURE_BACKENDS[nature]["pyscf"])


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_default_backend_nwchem(nature, monkeypatch):
    # chosen if it is the only one
    backends = sun.molecules.NATURE_BACKENDS[nature]
    for k in ("pyscf", "psi4"):
        monkeypatch.delitem(backends, k, raising=False)
    mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.7", basis_set="sto-3g", nature=nature)
    assert isinstance(mol, backends["nwchem"])


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_molecule_without_geometry(nature):
    # 4-site open Hubbard chain at half filling, given only by its integrals
    t, U, L = 1.0, 4.0, 4
    h = numpy.diag(numpy.full(L - 1, -t), 1) + numpy.diag(numpy.full(L - 1, -t), -1)
    g = numpy.zeros((L,) * 4)
    for i in range(L):
        g[i, i, i, i] = U
    kwargs = {
        "one_body_integrals": h,
        "two_body_integrals": g,
        "nuclear_repulsion": 0.0,
        "n_electrons": 4,
        "ordering": "chem",
        "nature": nature,
    }
    mol = sun.Molecule(**kwargs)
    dummy = sun.Molecule(geometry="He 0 0 0", **kwargs)
    hubbard = openfermion.fermi_hubbard(1, L, t, U, periodic=False)
    exact = openfermion.jw_get_ground_state_at_particle_number(
        openfermion.get_sparse_operator(hubbard), 4
    )[0]
    assert mol.n_electrons == 4
    assert numpy.isclose(mol.compute_energy("fci"), exact)
    assert numpy.isclose(dummy.compute_energy("fci"), exact)
    if nature == "qubit":
        H = openfermion.get_sparse_operator(mol.make_hamiltonian().to_openfermion())
        assert numpy.isclose(
            openfermion.jw_get_ground_state_at_particle_number(H, 4)[0], exact
        )
    if nature == "fermionic":
        # the fermionic circuit energy equals the one of the qubit circuit at the same angles
        braket = sun.Braket(molecule=mol, ket=mol.make_ansatz("UpCCGSD"))
        variables = {k: 0.1 * (i + 1) for i, k in enumerate(braket.extract_variables())}
        qmol = sun.Molecule(
            **{**kwargs, "nature": "qubit"}, transformation="reordered-jordan-wigner"
        )
        qubit_energy = tq.ExpectationValue(
            H=qmol.make_hamiltonian(), U=qmol.make_ansatz("UpCCGSD")
        )
        assert numpy.isclose(
            sun.simulate(braket, variables=variables),
            tq.simulate(qubit_energy, variables=variables),
        )
    with pytest.raises(tq.TequilaException, match="no geometry"):
        sun.MoleculeToPyscf(mol)
    del kwargs["n_electrons"]
    with pytest.raises(tq.TequilaException, match="n_electrons is required"):
        sun.Molecule(**kwargs)


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_molecule_from_fermion_operator(nature):
    # the Hamiltonian of a molecule, written with creation and annihilation operators,
    # gives the same molecule as its geometry
    geometry = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"
    ref = sun.Molecule(geometry=geometry, basis_set="sto-3g", nature=nature)
    c, h, g = ref.get_integrals(ordering="openfermion")
    a, ad = sun.annihilation_op, sun.creation_op
    n = ref.n_orbitals
    H = c
    for p, q, s in itertools.product(range(n), range(n), range(2)):
        H += ad(2 * p + s, h[p, q]) * a(2 * q + s)
    for p, q, r, t, s, u in itertools.product(*[range(n)] * 4, range(2), range(2)):
        H += (
            ad(2 * p + s, 0.5 * g.elems[p, q, r, t])
            * ad(2 * q + u)
            * a(2 * r + u)
            * a(2 * t + s)
        )
    mol = sun.Molecule(hamiltonian=H, n_electrons=4, nature=nature)
    assert numpy.isclose(mol.compute_energy("fci"), ref.compute_energy("fci"))
    energies = []
    for m in (mol, ref):
        U_circuit = m.make_ansatz("UpCCGSD")
        variables = {
            k: 0.1 * (i + 1) for i, k in enumerate(U_circuit.extract_variables())
        }
        energies.append(
            sun.simulate(sun.ExpectationValue(U=U_circuit, mol=m), variables=variables)
        )
    assert numpy.isclose(*energies)
    with pytest.raises(tq.TequilaException, match="not spin-adapted"):
        # one-body term of spin up only
        sun.Molecule(
            hamiltonian=-(ad(0) * a(2) + ad(2) * a(0)),
            n_electrons=2,
            nature=nature,
        )


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_molecule_geometry_and_integrals(nature):
    geometry = "Li 0 0 0\nH 0 0 1.6"
    ref = sun.Molecule(geometry=geometry, basis_set="sto-3g", frozen_core=False)
    c, h, g = ref.get_integrals()
    # the atoms do not freeze a core in given integrals
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        one_body_integrals=h,
        two_body_integrals=g,
        nuclear_repulsion=c,
        nature=nature,
    )
    assert mol.n_electrons == 4
    assert mol.n_orbitals == 6
    assert numpy.isclose(mol.compute_energy("fci"), ref.compute_energy("fci"))
    # more orbitals than the basis of the geometry
    with pytest.raises(tq.TequilaException, match="do not match"):
        sun.Molecule(
            geometry="H 0 0 0\nH 0 0 0.7",
            basis_set="sto-3g",
            one_body_integrals=h,
            two_body_integrals=g,
            nature=nature,
        )
    # more electrons from the atoms than fit into the orbitals
    with pytest.raises(tq.TequilaException, match="do not fit"):
        sun.Molecule(
            geometry="Ne 0 0 0",
            one_body_integrals=h[:2, :2],
            two_body_integrals=g.elems[:2, :2, :2, :2],
            ordering=g.ordering,
            nature=nature,
        )


def test_interface(chemistry_backend):
    sun.Molecule(
        backend=chemistry_backend,
        basis_set="sto-3g",
        geometry="data/h2.xyz",
        units="angstrom",
        transformation="JordanWigner",
    )


def test_h2_hamiltonian(chemistry_backend):
    mol = sun.Molecule(
        geometry="data/h2.xyz",
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    )
    vals = numpy.linalg.eigvalsh(mol.make_hamiltonian().to_matrix())
    assert numpy.isclose(vals[0], -1.1368354639104123, atol=1.0e-4)
    assert numpy.isclose(vals[1], -0.52718972, atol=1.0e-4)
    assert numpy.isclose(vals[2], -0.52718972, atol=1.0e-4)
    assert numpy.isclose(vals[-1], 0.9871391, atol=1.0e-4)


@pytest.mark.skipif(condition=not HAS_PSI4, reason="you don't have psi4")
@pytest.mark.parametrize(
    "backend, trafo",
    [
        (k, t)
        for k in tequila.simulators.simulator_api.INSTALLED_SIMULATORS
        for t in trafos
        # the symbolic simulator takes minutes on the Bravyi-Kitaev circuits (6 qubits for BravyiKitaevFast),
        # the other simulators cover them
        if not (k == "symbolic" and t in ("BravyiKitaev", "BravyiKitaevFast"))
    ],
)
def test_ucc_psi4(trafo, backend):
    parameters_qc = sunrise.molecules.qubit_base.chemistry_tools.ParametersQC(
        geometry="data/h2.xyz", units="angstrom", basis_set="sto-3g"
    )
    do_test_ucc(
        qc_interface=qc.QuantumChemistryPsi4,
        parameters=parameters_qc,
        result=-1.1368354639104123,
        trafo=trafo,
        backend=backend,
    )


@pytest.mark.skipif(condition=not HAS_PSI4, reason="you don't have psi4")
def test_ucc_singles_psi4():
    parameters_qc = sunrise.molecules.qubit_base.chemistry_tools.ParametersQC(
        geometry="data/h2.xyz", units="angstrom", basis_set="6-31G"
    )
    # default backend is fine
    # will not converge if singles are not added
    do_test_ucc(
        qc_interface=qc.QuantumChemistryPsi4,
        parameters=parameters_qc,
        result=-1.15016,
        trafo="JordanWigner",
        backend=None,
    )


def do_test_ucc(qc_interface, parameters, result, trafo, backend="qulacs"):
    # check examples for comments
    psi4_interface = qc_interface(parameters=parameters, transformation=trafo)
    amplitudes = psi4_interface.compute_ccsd_amplitudes()
    U = psi4_interface.make_uccsd_ansatz(
        trotter_steps=1, initial_amplitudes=amplitudes, include_reference_ansatz=True
    )
    variables = amplitudes.make_parameter_dictionary()
    H = psi4_interface.make_hamiltonian()
    ex = ExpectationValue(U=U, H=H)
    energy = simulate(ex, variables=variables, backend=backend)
    assert numpy.isclose(energy, result, atol=1.0e-3)


def test_mp2_amplitudes(chemistry_backend):
    # the number might be wrong ... its definetely not what the backends produce
    # however, no reason to expect projected MP2 is the same as UCC with MP2 amplitudes
    mol = sun.Molecule(
        geometry="data/h2.xyz",
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    )
    amplitudes = mol.compute_mp2_amplitudes()
    variables = amplitudes.make_parameter_dictionary()
    U = mol.make_uccsd_ansatz(
        trotter_steps=1, initial_amplitudes=amplitudes, include_reference_ansatz=True
    )
    O = ExpectationValue(U=U, H=mol.make_hamiltonian())
    energy = simulate(objective=O, variables=variables)
    assert numpy.isclose(energy, -1.1344497203826904)


@pytest.mark.skipif(condition=not HAS_PSI4, reason="you don't have psi4")
@pytest.mark.parametrize("method", ["cc2", "ccsd", "cc3"])
def test_amplitudes_psi4(method):
    results = {
        "mp2": -1.1279946983462537,
        "cc2": -1.1344484090805054,
        "ccsd": None,
        "cc3": None,
    }
    # the number might be wrong ... its definitely not what psi4 produces
    # however, no reason to expect projected MP2 is the same as UCC with MP2 amplitudes
    parameters_qc = sunrise.molecules.qubit_base.chemistry_tools.ParametersQC(
        geometry="data/h2.xyz", units="angstrom", basis_set="sto-3g"
    )
    do_test_amplitudes(
        method=method,
        qc_interface=qc.QuantumChemistryPsi4,
        parameters=parameters_qc,
        result=results[method],
    )


def do_test_amplitudes(method, qc_interface, parameters, result):
    # check examples for comments
    psi4_interface = qc_interface(parameters=parameters)
    psi4_interface.make_hamiltonian()
    if result is None:
        result = psi4_interface.compute_energy(method=method)
    amplitudes = psi4_interface.compute_amplitudes(method=method)
    variables = amplitudes.make_parameter_dictionary()

    U = psi4_interface.make_uccsd_ansatz(
        trotter_steps=1, initial_amplitudes=amplitudes, include_reference_ansatz=True
    )
    H = psi4_interface.make_hamiltonian()
    O = ExpectationValue(U=U, H=H)

    energy = simulate(objective=O, variables=variables)
    assert numpy.isclose(energy, result)


# LiH/STO-3G
REFERENCE_ENERGIES = {
    "hf": -7.861864774,
    "mp2": -7.874768868,
    "mp3": -7.879340293,
    "mp4": -7.881065450,
    "cisd": -7.882310988,
    "cisdt": -7.882321352,
    "ccsd": -7.882313822,
    "ccsd(t)": -7.882322258,
    "fci": -7.882324381,
}


@pytest.mark.parametrize("method", REFERENCE_ENERGIES)
def test_energies(chemistry_backend, method):
    if chemistry_backend == "pyscf" and method in ("mp3", "mp4", "cisdt"):
        pytest.skip(f"the pyscf interface has no {method}")
    mol = sun.Molecule(
        geometry="Li 0.0 0.0 0.0\nH 0.0 0.0 1.6",
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
        frozen_core=False,
        point_group="c1",  # psi4 needs it for mp3 and mp4
    )
    # psi4 uses density fitting in the hf calculation
    atol = 1.0e-4 if chemistry_backend == "psi4" else 1.0e-6
    assert numpy.isclose(
        mol.compute_energy(method), REFERENCE_ENERGIES[method], rtol=0.0, atol=atol
    )


@pytest.mark.skipif(condition=not HAS_PSI4, reason="psi4 not found")
@pytest.mark.parametrize("method", ["cc2", "cc3"])
def test_energies_psi4(method):
    # only psi4 has these methods
    mol = sun.Molecule(
        geometry="data/h2.xyz", units="angstrom", basis_set="6-31g", backend="psi4"
    )
    assert mol.compute_energy(method=method) is not None


@pytest.mark.skipif(condition=not HAS_PSI4, reason="psi4 not found")
def test_restart_psi4():
    h2 = sun.Molecule(
        backend="psi4", geometry="data/h2.xyz", units="angstrom", basis_set="6-31g"
    )
    wfn = h2.logs["hf"].wfn
    h2x = sun.Molecule(
        geometry="data/h2x.xyz", units="angstrom", basis_set="6-31g", guess_wfn=wfn
    )
    wfnx = h2x.logs["hf"].wfn
    # new psi4 version changed printout
    # can currently only test if it does not crash (no guarantee that it actually read in)
    # with open(h2x.logs['hf'].filename, "r") as f:
    #     found = False
    #     for line in f:
    #         if "Reading orbitals from file 180" in line:
    #             found = True
    #             break
    #     assert found

    wfnx.to_file("data/test_wfn.npy")
    h2 = sun.Molecule(
        geometry="data/h2.xyz",
        units="angstrom",
        basis_set="6-31g",
        name="data/andreasdorn",
        guess_wfn="data/test_wfn.npy",
    )
    # with open(h2.logs['hf'].filename, "r") as f:
    #     found = False
    #     for line in f:
    #         if "Reading orbitals from file 180" in line:
    #             found = True
    #             break
    #     assert found


@pytest.mark.skipif(condition=not HAS_PSI4, reason="psi4 not found")
@pytest.mark.parametrize(
    "active",
    [{"A1": [2, 3]}, {"B2": [0], "B1": [0]}, {"A1": [0, 1, 2, 3]}, {"B1": [0]}],
)
def test_psi4_active_spaces(active):
    mol = sun.Molecule(
        backend="psi4",
        geometry="data/h2o.xyz",
        units="angstrom",
        basis_set="sto-3g",
        active_orbitals=active,
    )
    H = mol.make_hamiltonian()
    Uhf = mol.prepare_reference()
    hf = tequila.simulators.simulator_api.simulate(tq.ExpectationValue(U=Uhf, H=H))
    assert tq.numpy.isclose(hf, mol.energies["hf"], atol=1.0e-4)
    qubits = 2 * sum([len(v) for v in active.values()])
    assert H.n_qubits == qubits


@pytest.mark.skipif(condition=not HAS_PSI4, reason="psi4 not found")
def test_rdms_psi4():
    rdm1_ref = numpy.array([[1.97710662, 0.0], [0.0, 0.02289338]])
    rdm2_ref = numpy.array(
        [
            [[[1.97710662, 0.0], [0.0, -0.21275021]], [[0.0, 0.0], [0.0, 0.0]]],
            [[[0.0, 0.0], [0.0, 0.0]], [[-0.21275021, 0.0], [0.0, 0.02289338]]],
        ]
    )
    mol = qc.Molecule(
        geometry="data/h2.xyz",
        units="angstrom",
        basis_set="sto-3g",
        backend="psi4",
        transformation="jordan-wigner",
    )
    # Check matrices by psi4
    mol.compute_rdms(
        U=None,
        psi4_method="detci",
        psi4_options={"detci__ex_level": 2, "detci__opdm": True, "detci__tpdm": True},
    )
    rdm1, rdm2 = mol.rdm1, mol.rdm2
    assert numpy.allclose(rdm1, rdm1_ref, atol=1e-8)
    assert numpy.allclose(rdm2, rdm2_ref, atol=1e-8)


@pytest.mark.parametrize("trafo", trafos)
def test_rdms_encodings(chemistry_backend, trafo):
    # the rdms of the same state do not depend on the encoding
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    jw = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend=chemistry_backend)
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend=chemistry_backend,
        transformation=trafo,
    )
    U = {m: m.make_ansatz("UpCCGSD") for m in [jw, mol]}
    variables = {v: 0.1 * (k + 1) for k, v in enumerate(U[jw].extract_variables())}
    for m in [jw, mol]:
        m.compute_rdms(U=U[m], variables=variables)
    assert numpy.allclose(jw.rdm1, mol.rdm1, atol=1.0e-6)
    assert numpy.allclose(jw.rdm2, mol.rdm2, atol=1.0e-6)


@pytest.mark.parametrize("geometry", ["H 0.0 0.0 0.0\nH 0.0 0.0 0.7"])
@pytest.mark.parametrize("trafo", trafos)
def test_upccgsd(chemistry_backend, geometry, trafo):
    molecule = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        transformation=trafo,
    )
    if not molecule.supports_ucc():
        pytest.skip(f"{trafo} has no UCC support")
    energy = do_test_upccgsd(molecule)
    fci = molecule.compute_energy("fci")
    assert numpy.isclose(fci, energy, atol=1.0e-3)
    energy2 = do_test_upccgsd(molecule, label="asd", order=2)
    assert numpy.isclose(fci, energy2, atol=1.0e-3)


@pytest.mark.parametrize("trafo", ["TaperedBinary", "ReorderedTaperedBinary"])
def test_upccd_tapered_binary(chemistry_backend, trafo):
    # the HCB qubit of the tapered orbital is implicit, so the HCB doubles into it depend on the occupation
    # of the other orbitals; UpCCD with and without HCB optimization, and HCB-UpCCD with the HCB Hamiltonian,
    # have to give the same energies as in Jordan-Wigner
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    energies = []
    variables = None
    for transformation in ["JordanWigner", trafo]:
        mol = sun.Molecule(
            geometry=geometry,
            basis_set="sto-3g",
            transformation=transformation,
            backend=chemistry_backend,
        ).use_native_orbitals()
        for name, hcb_optimization, H in [
            ("UpCCD", True, mol.make_hamiltonian()),
            ("UpCCD", False, mol.make_hamiltonian()),
            ("HCB-UpCCD", True, mol.make_hardcore_boson_hamiltonian()),
        ]:
            U = mol.make_upccgsd_ansatz(name=name, hcb_optimization=hcb_optimization)
            if variables is None:
                variables = {
                    v: 0.1 * (i + 1) for i, v in enumerate(U.extract_variables())
                }
            E = tq.ExpectationValue(H=H, U=U)
            energies.append(tq.simulate(E, variables=variables))
    assert numpy.allclose(energies[:3], energies[3:], atol=1.0e-8)


@pytest.mark.parametrize("trafo", ["TaperedBinary", "ReorderedTaperedBinary"])
def test_upccgsd_singles_tapered_binary(chemistry_backend, trafo):
    # with one explicit orbital per spin the P0 projector of the singles vanishes in the tapered
    # encodings, so the gradients have to come from a shift rule without P0 and match Jordan-Wigner
    gradients = []
    variables = None
    for transformation in ["JordanWigner", trafo]:
        mol = sun.Molecule(
            geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.7",
            basis_set="sto-3g",
            transformation=transformation,
            backend=chemistry_backend,
        )
        U = mol.make_upccgsd_ansatz(name="UpCCGSD")
        if variables is None:
            variables = {v: 0.1 * (i + 1) for i, v in enumerate(U.extract_variables())}
        E = tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
        dE = tq.grad(E)
        gradients.append({k: tq.simulate(dE[k], variables=variables) for k in dE})
    for k in variables:
        assert numpy.isclose(gradients[0][k], gradients[1][k], atol=1.0e-8)


def test_upccgsd_singles(chemistry_backend):
    molecule = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.7",
        units="angstrom",
        basis_set="6-31G",
    )
    H = molecule.make_hamiltonian()
    energy1 = numpy.linalg.eigvalsh(H.to_matrix())[0]
    energy2 = do_test_upccgsd(molecule)
    fci = molecule.compute_energy("fci")
    assert numpy.isclose(fci, energy1, atol=1.0e-3)
    assert numpy.isclose(fci, energy2, atol=1.0e-3)


def do_test_upccgsd(molecule, *args, **kwargs):
    U = molecule.make_upccgsd_ansatz(*args, **kwargs)
    H = molecule.make_hamiltonian()
    E = tq.ExpectationValue(U=U, H=H)

    result = tq.minimize(
        objective=E,
        initial_values=0.0,
        gradient="2-point",
        method="bfgs",
        method_options={"finite_diff_rel_step": 1.0e-4, "eps": 1.0e-4},
    )

    # test variable map in action
    variables = result.variables
    vm = {k: str(k) + "X" for k in E.extract_variables()}
    variables2 = {vm[k]: v for k, v in variables.items()}
    E2 = E.map_variables(vm)
    print(E.extract_variables())
    print(E2.extract_variables())
    energy1 = tq.simulate(E, variables=variables)
    energy2 = tq.simulate(E2, variables=variables2)
    assert numpy.isclose(energy1, energy2, atol=1.0e-4)

    return result.energy


@pytest.mark.parametrize(
    "backend", tq.simulators.simulator_api.INSTALLED_SIMULATORS.keys()
)
def test_hamiltonian_reduction(chemistry_backend, backend):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.7",
        units="angstrom",
        basis_set="6-31G",
    )
    hf = mol.compute_energy("hf")
    U = mol.prepare_reference()
    H = mol.make_hamiltonian()
    E = tq.simulate(tq.ExpectationValue(H=H, U=U), backend=backend)
    assert numpy.isclose(E, hf, atol=1.0e-4)
    for q in range(8):
        U2 = (
            U
            + tq.gates.X(target=q)
            + tq.gates.Y(target=q)
            + tq.gates.Y(target=q)
            + tq.gates.X(target=q)
        )
        E = tq.simulate(tq.ExpectationValue(H=H, U=U2), backend=backend)
        assert numpy.isclose(E, hf, atol=1.0e-4)


@pytest.mark.parametrize("assume_real", [True, False])
@pytest.mark.parametrize(
    "trafo",
    [
        "jordan_wigner",
        "bravyi_kitaev",
        "reordered_jordan_wigner",
        "TaperedBinary",
        "REORDEREDTAPEREDBINARY",
    ],
)
def test_fermionic_gates(chemistry_backend, assume_real, trafo):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.7\nLi 0.0 0.0 0.0",
        units="angstrom",
        basis_set="sto-3g",
        transformation=trafo,
    )
    U1 = mol.prepare_reference()
    U2 = mol.prepare_reference()
    variable_count = {}
    for i in [0, 1, 0]:
        for a in numpy.random.randint(2, 5, 3):
            idx = [(2 * i, 2 * a), (2 * i + 1, 2 * a + 1)]
            U1 += mol.make_excitation_gate(
                indices=idx, angle=(i, a), assume_real=assume_real
            )
            g = mol.make_excitation_generator(indices=idx)
            U2 += tq.gates.Trotterized(generator=g, angle=(i, a), steps=1)
            if (i, a) in variable_count:
                variable_count[(i, a)] += 1
            else:
                variable_count[(i, a)] = 1

    a = numpy.random.choice(U1.extract_variables(), 1)[0]

    H = mol.make_hamiltonian()
    E = tq.ExpectationValue(H=H, U=U1)
    dE = tq.grad(E, a)
    if not assume_real:
        assert dE.count_expectationvalues() == 4 * variable_count[a.name]
    else:
        assert dE.count_expectationvalues() == 2 * variable_count[a.name]

    E2 = tq.ExpectationValue(H=H, U=U2)
    dE2 = tq.grad(E2, a)

    variables = {
        k: numpy.random.uniform(0.0, 2.0 * numpy.pi, 1)[0]
        for k in E.extract_variables()
    }
    test1 = tq.simulate(E, variables=variables)
    test1x = tq.simulate(E2, variables=variables)
    test2 = tq.simulate(dE, variables=variables)
    test2x = tq.simulate(dE2, variables=variables)

    assert numpy.isclose(test1, test1x, atol=1.0e-6)
    assert numpy.isclose(test2, test2x, atol=1.0e-6)


@pytest.mark.parametrize("trafo", trafos)
def test_hcb(chemistry_backend, trafo):
    if trafo == "BravyiKitaevFast":
        pytest.skip(
            "BravyiKitaevFast needs one qubit per edge between two spin orbitals, N(N-1)/2: 66 for BeH2"
        )
    geomstring = "Be 0.0 0.0 0.0\n H 0.0 0.0 1.6\n H 0.0 0.0 -1.6"
    mol1 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geomstring,
        units="angstrom",
        active_orbitals=[1, 2, 3, 4, 5, 6],
        basis_set="sto-3g",
        transformation="ReorderedJordanWigner",
    )
    H = mol1.make_hardcore_boson_hamiltonian()
    U = mol1.make_upccgsd_ansatz(name="HCB-UpCCGD")

    E = tq.ExpectationValue(H=H, U=U)
    energy1 = tq.minimize(E).energy
    assert numpy.isclose(energy1, -15.527740838656282, atol=1.0e-3)

    mol2 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geomstring,
        units="angstrom",
        active_orbitals=[1, 2, 3, 4, 5, 6],
        basis_set="sto-3g",
        transformation=trafo,
    )
    H = mol2.make_hamiltonian()
    U = mol2.make_upccgsd_ansatz(name="UpCCGD", hcb_optimization=False)
    # U = mol2.prepare_reference() + mol2.make_excitation_gate(indices=[(0,4),(1,5)], angle="a")# tq.gates.QubitExcitation(angle="a", target=[0,2,6,8])
    print(U)
    E = tq.ExpectationValue(H=H, U=U)
    energy2 = tq.minimize(E).energy

    assert numpy.isclose(energy1, energy2)


# cross testing
@pytest.mark.parametrize("method", ["hf", "mp2", "ccsd", "ccsd(t)", "fci"])
@pytest.mark.parametrize(
    "geometry",
    [
        "h 0.0 0.0 0.0\nh 0.0 0.0 0.7",
        "li 0.0 0.0 0.0\nh 0.0 0.0 1.5",
        "Be 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 -1.5",
    ],
)
@pytest.mark.parametrize("basis_set", ["sto-3g"])
def test_crosscheck_methods(chemistry_backend, method, geometry, basis_set):
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set=basis_set,
        backend=chemistry_backend,
    )
    e1 = mol.compute_energy(method=method)

    # pyscf with the integrals of the backend
    mol = sun.MoleculeFromSunrise(mol=mol, backend="pyscf")
    e2 = mol.compute_energy(method)
    assert numpy.isclose(e1, e2, atol=1.0e-4)

    # and with its own
    mol = sun.Molecule(
        geometry=geometry, units="angstrom", basis_set=basis_set, backend="pyscf"
    )
    e3 = mol.compute_energy(method)
    assert numpy.isclose(e1, e3, atol=1.0e-4)


BACKENDS_AND_BASIS_SETS = [
    pytest.param(
        "pyscf",
        "sto-3g",
        marks=pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found"),
    ),
    pytest.param(
        "psi4",
        "sto-3g",
        marks=pytest.mark.skipif(condition=not HAS_PSI4, reason="psi4 not found"),
    ),
    pytest.param(
        "nwchem",
        "sto-3g",
        marks=pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found"),
    ),
    pytest.param(
        "frayedends",
        "sto-3g",
        marks=pytest.mark.skipif(
            condition=not HAS_FRAYED, reason="frayedends not found"
        ),
    ),
]


@pytest.mark.parametrize("backend, basis_set", BACKENDS_AND_BASIS_SETS)
def test_fermionic_backends(backend, basis_set, tmp_path, monkeypatch):
    # madness writes its files into the working directory
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.75"
    qmol = sun.Molecule(
        geometry=geometry,
        basis_set=basis_set,
        units="angstrom",
        backend=backend,
        transformation="ReorderedJordanWigner",
    )
    mol = sun.Molecule(
        geometry=geometry,
        basis_set=basis_set,
        units="angstrom",
        backend=backend,
        nature="fermionic",
    )
    assert mol.n_orbitals == qmol.n_orbitals
    assert numpy.isclose(mol.compute_energy("fci"), qmol.compute_energy("fci"))

    # the fermionic hamiltonian has the spectrum of the qubit hamiltonian
    H = openfermion.get_sparse_operator(
        mol.make_hamiltonian(), n_qubits=2 * mol.n_orbitals
    ).toarray()
    assert numpy.allclose(
        numpy.linalg.eigvalsh(H),
        numpy.linalg.eigvalsh(qmol.make_hamiltonian().to_matrix()),
    )

    # H2 has two orbitals with every backend, so SPA is exact
    U = mol.make_spa_ansatz(edges=[(0, 1)]).to_qcircuit(molecule=qmol)
    result = tq.minimize(
        tq.ExpectationValue(H=qmol.make_hamiltonian(), U=U), silent=True
    )
    assert numpy.isclose(result.energy, qmol.compute_energy("fci"), atol=1.0e-5)


@pytest.mark.parametrize("backend, basis_set", BACKENDS_AND_BASIS_SETS)
def test_hybrid_backends(backend, basis_set, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.75"
    qmol = sun.Molecule(
        geometry=geometry, basis_set=basis_set, units="angstrom", backend=backend
    )
    mol = sun.Molecule(
        geometry=geometry,
        basis_set=basis_set,
        units="angstrom",
        backend=backend,
        select="BF",
        nature="hybrid",
    )
    assert mol.n_orbitals == qmol.n_orbitals
    assert numpy.isclose(mol.compute_energy("fci"), qmol.compute_energy("fci"))

    # H2 has two orbitals with every backend, so SPA is exact
    U = mol.make_ansatz("SPA", edges=[(0, 1)])
    result = tq.minimize(
        tq.ExpectationValue(H=mol.make_hamiltonian(), U=U), silent=True
    )
    assert numpy.isclose(result.energy, qmol.compute_energy("fci"), atol=1.0e-5)


@pytest.mark.parametrize("backend, basis_set", BACKENDS_AND_BASIS_SETS)
def test_zmatrix_geometry(backend, basis_set, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # the same H4 twisted by a 90 degree dihedral, as Z-matrix and as xyz
    zmatrix = "H\nH 1 0.75\nH 2 1.5 1 90\nH 3 0.75 2 90 1 90"
    xyz = "H 0 0 0\nH 0 0 0.75\nH 1.5 0 0.75\nH 1.5 0.75 0.75"
    zmol, mol = (
        sun.Molecule(
            geometry=geometry, basis_set=basis_set, units="angstrom", backend=backend
        )
        for geometry in (zmatrix, xyz)
    )
    coordinates = [
        numpy.array([c for _, c in m.parameters.get_geometry()]) for m in (zmol, mol)
    ]
    distances = [
        numpy.linalg.norm(c[:, None] - c[None, :], axis=-1) for c in coordinates
    ]
    assert numpy.allclose(*distances)
    assert zmol.parameters.get_atoms() == mol.parameters.get_atoms()
    assert numpy.isclose(zmol.compute_energy("fci"), mol.compute_energy("fci"))

    # back to a Z-matrix and again to coordinates: the same molecule, not its mirror image
    back = numpy.array(
        [
            c
            for _, c in sun.Molecule(
                geometry=mol.get_zmatrix(),
                basis_set=basis_set,
                units="angstrom",
                backend=backend,
            ).parameters.get_geometry()
        ]
    )
    original = coordinates[1]
    assert numpy.allclose(
        numpy.linalg.norm(back[:, None] - back[None, :], axis=-1), distances[1]
    )
    assert numpy.isclose(
        numpy.linalg.det(back[1:] - back[0]),
        numpy.linalg.det(original[1:] - original[0]),
    )


def _ground_state_energy(mol):
    # lowest eigenvalue of the hamiltonian, whatever the nature returns
    H = mol.make_hamiltonian()
    if isinstance(H, tq.QubitHamiltonian):
        H = H.to_openfermion()
    H = openfermion.get_sparse_operator(H)
    return scipy.sparse.linalg.eigsh(H, k=1, which="SA")[0][0]


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
@pytest.mark.parametrize(
    "geometry, basis_set, kwargs",
    [
        ("Li 0.0 0.0 0.0\nH 0.0 0.0 1.6", "6-31g", {"frozen_core": True}),
        (
            "O 0.0 0.0 0.0\nH 0.0 0.0 0.96",
            "sto-3g",
            {"charge": -1, "active_orbitals": [2, 3, 4, 5]},
        ),
        ("H 0.0 0.0 0.0\nH 0.0 0.0 0.75\nghost:H 0.0 0.0 2.0", "sto-3g", {}),
    ],
)
def test_nwchem_integrals(geometry, basis_set, kwargs):
    from sunrise.molecules.qubit_base.pyscf_order import _find_order

    kwargs = {"geometry": geometry, "basis_set": basis_set, **kwargs}
    mol = sun.Molecule(backend="nwchem", **kwargs)
    ref = sun.Molecule(backend="pyscf", **kwargs)

    # NWChem orders the atomic orbitals differently, bring the pyscf ones into its order
    m, m_ref = mol.integral_manager, ref.integral_manager
    order = _find_order(
        (m.overlap_integrals, m.one_body_integrals),
        (m_ref.overlap_integrals, m_ref.one_body_integrals),
        ref.pyscf_molecule,
        "nwchem",
    )
    assert numpy.allclose(
        m.two_body_integrals.elems,
        m_ref.two_body_integrals.elems[numpy.ix_(*[order] * 4)],
        atol=1.0e-5,
    )
    assert numpy.allclose(
        [o.energy for o in mol.integral_manager.orbitals],
        [o.energy for o in ref.integral_manager.orbitals],
        atol=1.0e-5,
    )

    # frozen orbitals and charge are passed to NWChem, not computed by the base class
    for method in ["hf", "mp2", "ccsd(t)"]:
        assert numpy.isclose(
            mol.compute_energy(method), ref.compute_energy(method), atol=1.0e-5
        ), method
        assert method in mol.logs


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
def test_nwchem_fallback():
    # NWChem can only freeze the lowest and highest HF orbitals, the base class computes the other cases
    kwargs = {"geometry": "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6", "basis_set": "sto-3g"}
    # (CCSD does not converge with native orbitals)
    for method, orbitals in (
        ("ccsd", {"active_orbitals": [0, 1, 2, 5]}),
        ("hf", {"orbital_type": "native"}),
    ):
        mol = sun.Molecule(backend="nwchem", **kwargs, **orbitals)
        ref = sun.Molecule(backend="pyscf", **kwargs, **orbitals)
        with pytest.warns(tq.TequilaWarning, match="computed from its integrals"):
            energy = mol.compute_energy(method)
        assert numpy.isclose(energy, ref.compute_energy(method), atol=1.0e-5)


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
def test_nwchem_environment_not_activated(monkeypatch):
    # Jupyter kernels and IDEs run the python of an environment without adding it to the PATH
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    if not os.path.exists(os.path.join(sys.prefix, "bin", "nwchem")):
        pytest.skip("nwchem is not in the environment of python")
    mol = sun.Molecule(
        geometry="H 0 0 0\nH 0 0 0.75", basis_set="sto-3g", backend="nwchem"
    )
    assert numpy.isclose(mol.compute_energy("mp2"), -1.129, atol=1.0e-2)


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
@pytest.mark.parametrize("basis_set", ["6-31g", "cc-pvdz"])
def test_janpa_nwchem(basis_set, tmp_path, monkeypatch):
    # JANPA reads the MOLDEN file of NWChem
    geometry = "O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0"
    kwargs = {"geometry": geometry, "basis_set": basis_set}
    ref = sun.Molecule(backend="pyscf", **kwargs)
    ref_clpo, ref_edges = ref.use_CLPO_orbitals_and_edges()
    ref_hao, ref_hao_edges = ref.use_HAO_orbitals_and_edges()

    mol = sun.Molecule(backend="nwchem", **kwargs)
    for m in (mol, save_and_load(mol, tmp_path, monkeypatch)):
        clpo, edges = m.use_CLPO_orbitals_and_edges()
        hao, hao_edges = m.use_HAO_orbitals_and_edges()
        assert edges == ref_edges
        assert hao_edges == ref_hao_edges
        # noise mixes orbitals of equal occupancy: compare the occupations, not the coefficients
        for x, x_ref in ((clpo, ref_clpo), (hao, ref_hao)):
            assert numpy.allclose(
                x.integral_manager.overlap_integrals,
                mol.integral_manager.overlap_integrals,
            )
            occupations = []
            for y, hf in ((x, mol), (x_ref, ref)):
                s = hf.integral_manager.overlap_integrals
                c = y.integral_manager.orbital_coefficients
                assert numpy.allclose(c.T @ s @ c, numpy.eye(len(s)), atol=1.0e-5)
                occupied = hf.integral_manager.orbital_coefficients[:, :5]
                occupations.append(((occupied.T @ s @ c) ** 2).sum(axis=0))
            assert numpy.allclose(*occupations, atol=1.0e-5)


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
def test_janpa_nwchem_mp2(tmp_path):
    from janpa.io.molden import MoldenFile
    from pyscf import mp, scf

    from sunrise.orbital_transformations.CLPO.nwchem_janpa_interface import (
        _mp2_occupations,
    )

    mol = sun.Molecule(
        geometry="Li 0 0 0\nH 0 0 1.6", basis_set="6-31g", backend="nwchem"
    )
    (tmp_path / "mol.molden").write_text(mol.molden)
    occupations = _mp2_occupations(mol, MoldenFile.load(tmp_path / "mol.molden"))
    rdm1 = mp.MP2(scf.RHF(sun.MoleculeToPyscf(mol)).run()).run().make_rdm1()
    assert numpy.allclose(occupations, numpy.diag(rdm1), atol=1.0e-5)
    _, edges = mol.use_CLPO_orbitals_and_edges(use_mp2=True)
    assert edges == mol.use_CLPO_orbitals_and_edges()[1]


@pytest.mark.parametrize("basis_set", ["6-31g", "cc-pvdz"])
def test_plot_mo(chemistry_backend, basis_set, tmp_path, monkeypatch):
    # every backend orders the atomic orbitals differently, the plots are the same
    monkeypatch.chdir(tmp_path)

    def cubes(backend):
        # frame of psi4, so that it does not turn the molecule
        mol = sun.Molecule(
            geometry="O 0 0 0.1\nH 0 0.76 -0.5\nH 0 -0.76 -0.5",
            basis_set=basis_set,
            backend=backend,
            frozen_core=False,
        )
        sun.plot_MO(mol, filename=backend, orbital=[1, 2, 3, 4])
        for i in (1, 2, 3, 4):
            with open(f"{i}_{backend}_MO.cube") as f:
                # 6 header lines and 3 atoms
                cube = numpy.array(" ".join(f.readlines()[9:]).split(), dtype=float)
            yield cube / numpy.linalg.norm(cube)

    for a, b in zip(cubes(chemistry_backend), cubes("pyscf")):
        assert numpy.isclose(abs(a @ b), 1.0, atol=1.0e-4)


@pytest.mark.skipif(condition=not HAS_NWCHEM, reason="nwchem not found")
def test_nwchem_errors():
    with pytest.raises(tq.TequilaException, match="NWChem failed"):
        sun.Molecule(
            geometry="H 0 0 0\nH 0 0 0.75", basis_set="nonsense", backend="nwchem"
        )


@pytest.mark.skipif(condition=not HAS_FRAYED, reason="frayedends not found")
def test_frayedends_pno(tmp_path, monkeypatch):
    # the PNO molecule is saved as {name}_pno.h5 in the working directory, the other natures read it (n_pno="read")
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.75"
    qmol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        n_pno=2,
        transformation="ReorderedJordanWigner",
    )
    fmol = sun.Molecule(
        geometry=geometry, units="angstrom", n_pno="read", nature="fermionic"
    )
    hmol = sun.Molecule(
        geometry=geometry, units="angstrom", n_pno="read", select="BFB", nature="hybrid"
    )
    spa = qmol.compute_energy("SPA", silent=True)

    # one occupied orbital with its two PNOs
    assert fmol.n_orbitals == hmol.n_orbitals == qmol.n_orbitals == 3
    assert fmol.get_spa_edges() == hmol.get_spa_edges() == [(0, 1, 2)]
    # the MRA orbitals are read with the molecule, the natures share them
    assert len(qmol.mra_orbitals) == 3
    assert fmol.mra_orbitals == hmol.mra_orbitals == qmol.mra_orbitals
    assert fmol.mra_parameters == hmol.mra_parameters == qmol.mra_parameters

    U = fmol.make_spa_ansatz(edges=fmol.get_spa_edges())
    result = sun.minimize(sun.Braket(molecule=qmol, ket=U), silent=True)
    assert numpy.isclose(result.energy, spa, atol=1.0e-5)

    U = hmol.make_ansatz("SPA", edges=hmol.get_spa_edges())
    result = tq.minimize(
        tq.ExpectationValue(H=hmol.make_hamiltonian(), U=U), silent=True
    )
    assert numpy.isclose(result.energy, spa, atol=1.0e-5)


@pytest.mark.parametrize(
    "geometry",
    [
        "H 0.0 0.0 0.0\nHe 0.0 0.0 1.3\nH 0.0 0.0 2.6",
        "Li 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        "Be 0.0 0.0 0.0",
    ],
)
def test_wfn_fci(chemistry_backend, geometry):
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    )
    H = mol.make_hamiltonian()
    v, vv = numpy.linalg.eigh(H.to_matrix())

    # ground state wavefunction
    wfn = tq.QubitWaveFunction.from_array(vv[:, 0])
    energy = v[0]

    fci_energy, fci_wfn = mol.compute_fci(get_wfn=True)

    fidelity = abs(fci_wfn.inner(wfn)) ** 2
    assert numpy.isclose(fidelity, 1.0)
    assert numpy.isclose(fci_energy, energy)


def test_fci_guess_wfn(chemistry_backend):
    geometry = """H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"""
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    ).use_native_orbitals()

    H = mol.make_hamiltonian()
    v, vv = numpy.linalg.eigh(H.to_matrix())
    wfn = tq.QubitWaveFunction.from_array(vv[:, 0])
    energy = v[0]

    U = mol.make_ansatz(name="SPA", edges=[(0, 1), (2, 3)])
    E = tq.ExpectationValue(H=H, U=U)
    spa_energy = tq.minimize(E, silent=True)
    spa_wfn = tq.simulate(U, spa_energy.variables)
    fci_energy, fci_wfn = mol.compute_energy("fci", get_wfn=True, ci0=spa_wfn)

    fidelity = abs(fci_wfn.inner(wfn)) ** 2
    assert numpy.isclose(fidelity, 1.0)
    assert numpy.isclose(fci_energy, energy)


def test_fci_without_8fold_symmetry():
    # Richardson pairing model: a toy Hamiltonian for electron pairs, not a molecule.
    # Orbital energies are 0..7 and every pair of orbitals exchanges an electron pair with
    # the same strength -0.5. Only (pq|pq) is non-zero, so (pq|qp) != (pq|pq) and the
    # integrals have no 8-fold symmetry, unlike those of any real molecule. PySCF's
    # fci.direct_spin1 gave 0.889170 instead of 8.889170 here (it is only wrong when the CI
    # space has more than its pspace_size of 400 determinants, i.e. from 7 levels on).
    n = 8
    g = numpy.zeros((n,) * 4)
    for p in range(n):
        for q in range(n):
            g[p, q, p, q] = -0.5
    mol = sun.Molecule(
        backend="base",
        geometry="He 0.0 0.0 0.0",
        basis_set="dummy",
        nuclear_repulsion=0.0,
        one_body_integrals=numpy.diag(numpy.arange(n, dtype=float)),
        two_body_integrals=g,
        ordering="chem",
        n_orbitals=n,
        n_electrons=n,
    )
    # exact diagonalization restricted to the sector with n electrons
    H = openfermion.get_sparse_operator(
        mol.make_hamiltonian().to_openfermion(), 2 * n
    ).tocsr()
    idx = numpy.flatnonzero([i.bit_count() == n for i in range(2 ** (2 * n))])
    values, vectors = scipy.sparse.linalg.eigsh(H[idx][:, idx], k=2, which="SA")
    exact = values.min()
    assert numpy.isclose(exact, 8.889170, atol=1.0e-6)
    assert numpy.isclose(mol.compute_energy("fci"), exact)

    # wavefunction (the CI vectors of direct_nosym are flat) and excited states
    energy, wfn = mol.compute_energy("fci", get_wfn=True)
    assert numpy.isclose(energy, exact)
    ground_state = numpy.zeros(2 ** (2 * n), dtype=complex)
    ground_state[idx] = vectors[:, values.argmin()]
    ground_state = tq.QubitWaveFunction.from_array(
        ground_state, numbering=tq.BitNumbering.MSB
    )
    assert numpy.isclose(abs(wfn.inner(ground_state)) ** 2, 1.0)
    energies = mol.compute_energy("fci", nroots=2)
    assert numpy.allclose(sorted(energies), sorted(values))


def test_hf_without_8fold_symmetry_warns():
    # integrals of a pairing model: only (pq|pq) is non-zero, no 8-fold symmetry
    n = 4
    g = numpy.zeros((n,) * 4)
    for p in range(n):
        for q in range(n):
            g[p, q, p, q] = -0.5
    mol = sun.Molecule(
        backend="base",
        geometry="He 0.0 0.0 0.0",
        basis_set="dummy",
        nuclear_repulsion=0.0,
        one_body_integrals=numpy.diag(numpy.arange(n, dtype=float)),
        two_body_integrals=g,
        ordering="chem",
        n_orbitals=n,
        n_electrons=n,
    )
    with pytest.warns(tq.TequilaWarning, match="8-fold symmetry"):
        mol.compute_energy("hf")
    # FCI supports them, and molecules (8-fold symmetric) do not warn
    mol.compute_energy("fci")
    h2 = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.75", basis_set="sto-3g", backend="pyscf"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", tq.TequilaWarning)
        h2.compute_energy("hf")


@pytest.mark.parametrize("nature", ["fermionic", "hybrid"])
@pytest.mark.parametrize(
    "geometry, kwargs",
    [
        ("Li 0.0 0.0 0.0\nH 0.0 0.0 1.6", {"frozen_core": False}),
        ("Li 0.0 0.0 0.0\nH 0.0 0.0 1.6", {"frozen_core": True}),
        ("Li 0.0 0.0 0.0\nH 0.0 0.0 1.6", {"active_orbitals": [0, 1, 2, 5]}),
        ("H 0.0 0.0 0.0\nH 0.0 0.0 0.75\nghost:H 0.0 0.0 2.0", {}),
    ],
)
def test_natures(chemistry_backend, nature, geometry, kwargs, tmp_path, monkeypatch):
    # the three natures share the interface of the backend (e.g. PySCFMixin), so they have to agree with the
    # qubit molecule, and all backends have to agree with pyscf
    # the fermionic wavefunctions are ordered up then down, the hybrid ones as JordanWigner
    monkeypatch.chdir(tmp_path)
    transformation = (
        "ReorderedJordanWigner" if nature == "fermionic" else "JordanWigner"
    )
    given = {k: list(v) if isinstance(v, list) else v for k, v in kwargs.items()}
    common = {"geometry": geometry, "basis_set": "sto-3g", "units": "angstrom"}
    qmol = sun.Molecule(
        backend=chemistry_backend, transformation=transformation, **common, **kwargs
    )
    ref = sun.Molecule(backend="pyscf", **common, **kwargs)
    # the frozen orbitals are not removed from the list given by the user
    assert kwargs == given
    if nature == "hybrid":
        # all fermionic, same hamiltonian as the qubit molecule
        kwargs = {**kwargs, "select": "F" * qmol.n_orbitals}
    mol = sun.Molecule(backend=chemistry_backend, nature=nature, **common, **kwargs)

    assert mol.n_orbitals == qmol.n_orbitals == ref.n_orbitals
    assert mol.n_electrons == qmol.n_electrons == ref.n_electrons
    assert len(mol.parameters.get_geometry()) == len(qmol.parameters.get_geometry())
    assert [o.irrep for o in mol.integral_manager.orbitals] == [
        o.irrep for o in qmol.integral_manager.orbitals
    ]
    c, h, g = mol.get_integrals()
    qc_, qh, qg = qmol.get_integrals()
    assert numpy.isclose(c, qc_)
    assert numpy.allclose(h, qh)
    assert numpy.allclose(g.elems, qg.elems)

    # psi4 uses density fitting in the hf calculation
    atol = 1.0e-4 if chemistry_backend == "psi4" else 1.0e-5
    for method in ["hf", "mp2", "cisd", "ccsd", "fci"]:
        energy = mol.compute_energy(method)
        assert numpy.isclose(energy, qmol.compute_energy(method)), method
        # psi4 ignores active spaces it can not represent
        if chemistry_backend != "psi4" or "active_orbitals" not in kwargs:
            assert numpy.isclose(
                energy, ref.compute_energy(method), rtol=0.0, atol=atol
            ), method

    # the hamiltonian of each nature is built from the same (active space) integrals
    fci = ref.compute_energy("fci")
    assert numpy.isclose(_ground_state_energy(mol), fci, atol=1.0e-6)

    if chemistry_backend == "psi4":
        if "ghost" not in geometry:
            # the orbitals with ghost atoms are not canonical, the amplitudes can not be computed
            amplitudes = mol.compute_amplitudes("mp2")
            qamplitudes = qmol.compute_amplitudes("mp2")
            assert numpy.allclose(amplitudes.tIjAb, qamplitudes.tIjAb)

        psi4_options = {"detci__ex_level": 2, "detci__opdm": True, "detci__tpdm": True}
        mol.compute_rdms(U=None, psi4_method="detci", psi4_options=psi4_options)
        qmol.compute_rdms(U=None, psi4_method="detci", psi4_options=psi4_options)
        assert numpy.allclose(mol.rdm1, qmol.rdm1)
        assert numpy.allclose(mol.rdm2, qmol.rdm2)
    else:
        with pytest.raises(ValueError):
            mol.compute_energy("not-a-method")
        energy, wfn = mol.compute_fci(get_wfn=True)
        qenergy, qwfn = qmol.compute_fci(get_wfn=True)
        assert numpy.isclose(energy, qenergy)
        assert numpy.isclose(abs(wfn.inner(qwfn)) ** 2, 1.0)
        if chemistry_backend == "pyscf":
            assert numpy.allclose(
                mol.create_ci_vector(wfn), qmol.create_ci_vector(qwfn)
            )
        # the fci wavefunction as guess is already the solution
        assert numpy.isclose(mol.compute_fci(ci0=wfn), qenergy)


def test_fci_nroots(chemistry_backend):
    if chemistry_backend == "psi4":
        pytest.skip("the FCI of psi4 returns only the energy")
    geometry = """H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"""
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    )

    nroots = 7
    H = mol.make_hamiltonian()
    v, vv = numpy.linalg.eigh(H.to_matrix())
    wfns = [tq.QubitWaveFunction.from_array(vv[:, i]) for i in range(nroots)]
    energies = [v[0], v[1], v[4]]

    fci_energies, fci_wfns = mol.compute_energy("fci", get_wfn=True, nroots=nroots)

    fidelity = []
    fidelity.append(abs(fci_wfns[0].inner(wfns[0])) ** 2)
    fidelity.append(
        abs(fci_wfns[1].inner(wfns[1])) ** 2
        + abs(fci_wfns[1].inner(wfns[2])) ** 2
        + abs(fci_wfns[1].inner(wfns[3])) ** 2
    )
    fidelity.append(
        abs(fci_wfns[2].inner(wfns[4])) ** 2
        + abs(fci_wfns[2].inner(wfns[5])) ** 2
        + abs(fci_wfns[2].inner(wfns[6])) ** 2
    )

    assert numpy.allclose(fidelity, 1.0)
    assert numpy.allclose(fci_energies[:3], energies[:3])


def test_fci_hcb(chemistry_backend):
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 0.0 0.0 2.0\nH 0.0 0.0 3.0\nH 0.0 0.0 4.0\nH 0.0 0.0 5.0"
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
        transformation="reordered-jordan-wigner",
    ).use_native_orbitals()

    edges = [(0, 1), (2, 3), (4, 5)]
    guess = numpy.eye(6)
    guess[0][1] = 1
    guess[1][0] = -1
    guess[2][3] = 1
    guess[3][2] = -1
    guess[4][5] = 1
    guess[5][4] = -1

    # HCB SPA
    U = mol.make_ansatz(name="HCB-SPA", edges=edges)
    opt = sun.optimize_orbitals(
        molecule=mol, circuit=U, initial_guess=guess.T, silent=True, use_hcb=True
    )
    mol = opt.molecule
    H = mol.make_hardcore_boson_hamiltonian()
    E = tq.ExpectationValue(H=H, U=U)
    spa = tq.minimize(E, silent=True)
    spa_wfn = tq.simulate(U, spa.variables)

    # FCI projected onto HCB space
    _e_hcb, wfn_hcb = mol.compute_energy("fci", get_wfn=True, use_hcb=True)
    fidelity_hcb = abs(spa_wfn.inner(wfn_hcb)) ** 2

    # Fermionic SPA
    U = mol.make_ansatz(name="SPA", edges=edges)
    opt = sun.optimize_orbitals(
        molecule=mol, circuit=U, initial_guess=guess.T, silent=True
    )
    mol = opt.molecule
    H = mol.make_hamiltonian()
    E = tq.ExpectationValue(H=H, U=U)
    spa = tq.minimize(E, silent=True)
    spa_wfn = tq.simulate(U, spa.variables)

    # FCI in full fermionic space
    _e_full, wfn_full = mol.compute_energy("fci", get_wfn=True)
    fidelity = abs(spa_wfn.inner(wfn_full)) ** 2
    print(fidelity)

    assert numpy.isclose(fidelity, fidelity_hcb)


def test_orbital_optimization(chemistry_backend):
    from sunrise import optimize_orbitals

    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="Li 0.0 0.0 0.0\nH 0.0 0.0 3.0",
        units="angstrom",
        basis_set="STO-3G",
    )

    circuit = mol.make_upccgsd_ansatz(name="UpCCGD")
    mol2 = optimize_orbitals(molecule=mol, circuit=circuit).molecule
    mol2 = optimize_orbitals(molecule=mol2, circuit=circuit).molecule
    mol2 = optimize_orbitals(molecule=mol2, circuit=circuit).molecule
    H = mol2.make_hamiltonian()
    E = tq.ExpectationValue(H=H, U=circuit)
    result = tq.minimize(E, print_level=2)
    assert numpy.isclose(-7.79860454, result.energy, atol=1.0e-3)


def test_orbital_transformation(chemistry_backend):
    mol0 = sun.Molecule(
        backend=chemistry_backend,
        geometry="Li 0.0 0.0 0.0\nH 0.0 0.0 0.75",
        units="angstrom",
        basis_set="STO-3G",
        frozen_core=False,
    )
    mol0.print_basis_info()
    mol1 = mol0.orthonormalize_basis_orbitals()

    fci = mol0.compute_energy("fci")
    assert numpy.isclose(mol1.compute_energy("fci"), fci, atol=1.0e-4)

    U = (
        tq.gates.X([2])
        + tq.gates.Ry(angle="a", target=4)
        + tq.gates.CNOT(4, 2)
        + tq.gates.X([0, 1])
    )
    U += tq.gates.CNOT(2, 3)
    U += tq.gates.CNOT(4, 5)
    E0 = tq.ExpectationValue(H=mol0.make_hamiltonian(), U=U)

    hf = tq.simulate(E0, variables={"a": 0.0})

    guess = numpy.eye(mol0.n_orbitals)
    guess[1] = [0.001, 1.0, 1.0, 0.0, 0.0, 1.0]
    guess[2] = [0.001, 1.0, 1.0, 0.0, 0.0, -1.0]
    guess[5] = [0.000, 1.0, -1.0, 0.0, 0.0, 0.0]
    opt = sun.optimize_orbitals(
        circuit=U, molecule=mol1, initial_guess=guess, silent=True
    )
    print(opt.mo_coeff)

    mol2 = mol1.transform_orbitals(opt.mo_coeff)
    assert numpy.isclose(mol2.compute_energy("fci"), fci, atol=1.0e-4)
    E2 = tq.ExpectationValue(H=mol2.make_hamiltonian(), U=U)
    hf2 = tq.simulate(E2, variables={"a": 0.0})
    assert numpy.isclose(hf2, hf, atol=1.0e-4)

    mol3 = opt.molecule
    assert numpy.isclose(mol3.compute_energy("fci"), fci, atol=1.0e-4)
    E3 = tq.ExpectationValue(H=mol3.make_hamiltonian(), U=U)
    hf3 = tq.simulate(E3, variables={"a": 0.0})
    assert numpy.isclose(hf3, hf, atol=1.0e-4)


@pytest.mark.parametrize(
    "system", ["H 0.0 0.0 0.0\nHe 0.0 0.0 1.3\nH 0.0 0.0 2.6", "Be 0. 0. 0."]
)
@pytest.mark.parametrize("core", [[], [0], [0, 1]])
def test_native_active_space(chemistry_backend, system, core):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=system,
        units="angstrom",
        basis_set="sto-3g",
        frozen_core=False,
        frozen_orbitals=core,
    )
    eival, _eivect = numpy.linalg.eigh(mol.make_hamiltonian().to_matrix())
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=system,
        units="angstrom",
        basis_set="sto-3g",
        frozen_core=False,
    ).use_native_orbitals(core=core)
    eival1, _eivect1 = numpy.linalg.eigh(mol.make_hamiltonian().to_matrix())
    assert numpy.allclose(eival, eival1)


def test_native_active_space_frozen_core(chemistry_backend):
    # frozen, core and active are indices in the active space: no frozen_core=False molecule needed
    geometry = "H 0.0 0.0 0.0\nBe 0.0 0.0 1.3\nH 0.0 0.0 2.6"
    fc = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
    )
    full = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        frozen_core=False,
    )
    im = fc.integral_manager
    act_tot = [o.idx_total for o in im.orbitals if o.idx is not None]
    assert act_tot == [1, 2, 3, 4, 5, 6]
    default = sun.orbital_transformations.get_active(
        im.orbital_coefficients,
        sun.orbital_transformations.loewdin.get_native_coefficients(im),
        im.overlap_integrals,
        act_tot,
    )
    pairs = [
        (fc.use_native_orbitals(core=[1]), full.use_native_orbitals(core=[0, 2])),
        (
            fc.use_native_orbitals(active=[0, 1, 2, 3, 4]),
            full.use_native_orbitals(active=default[:5]),
        ),
        # unfreeze shrinks the frozen core
        (fc.use_native_orbitals(unfreeze=[0]), full.use_native_orbitals()),
        (
            fc.use_native_orbitals(unfreeze=[0], core=[0, 2]),
            full.use_native_orbitals(core=[0, 2]),
        ),
    ]
    for new, old in pairs:
        assert numpy.allclose(
            new.integral_manager.orbital_coefficients,
            old.integral_manager.orbital_coefficients,
        )
        assert numpy.isclose(new.compute_energy("fci"), old.compute_energy("fci"))
    # orbital 3 of the active space (4 in total) is virtual in Hartree-Fock:
    # frozen keeps it empty, core keeps it doubly occupied and takes two active electrons
    empty = fc.use_native_orbitals(frozen=[3])
    occupied = fc.use_native_orbitals(core=[3])
    for mol in (empty, occupied):
        frozen = [o.idx_total for o in mol.integral_manager.orbitals if o.idx is None]
        assert frozen == [0, 4]
    assert empty.n_electrons == 4
    assert occupied.n_electrons == 2
    assert 4 in [o.idx_total for o in occupied.integral_manager.reference_orbitals]
    # indices in any order and repeated; an orbital in both frozen and core is core
    same = [
        (
            fc.use_native_orbitals(frozen=[3, 1, 3]),
            fc.use_native_orbitals(frozen=[1, 3]),
        ),
        (fc.use_native_orbitals(core=[3, 1, 1]), fc.use_native_orbitals(core=[1, 3])),
        (
            fc.use_native_orbitals(frozen=[1, 3], core=[3]),
            fc.use_native_orbitals(frozen=[1], core=[3]),
        ),
        (
            fc.use_native_orbitals(active=[4, 0, 2, 1, 3, 0]),
            fc.use_native_orbitals(active=[0, 1, 2, 3, 4]),
        ),
    ]
    for new, old in same:
        assert numpy.allclose(
            new.integral_manager.orbital_coefficients,
            old.integral_manager.orbital_coefficients,
        )
        assert [o.idx_total for o in new.integral_manager.reference_orbitals] == [
            o.idx_total for o in old.integral_manager.reference_orbitals
        ]


def test_crosscheck_mp2(chemistry_backend):
    # Be has issues with degeneracies and ordering (t1-t2 is not necessarily 0)
    mol1 = sun.Molecule(
        geometry="he 0.0 0.0 0.0",
        units="angstrom",
        basis_set="6-31G",
        backend=chemistry_backend,
    )
    mol2 = sun.Molecule(
        geometry="he 0.0 0.0 0.0", units="angstrom", basis_set="6-31G", backend="pyscf"
    )
    t2_1, e1 = mol1.compute_mp2_amplitudes(return_energy=True)
    t2_2, e2 = mol2.compute_mp2_amplitudes(return_energy=True)
    assert numpy.isclose(e1, e2, atol=1.0e-4)
    assert numpy.isclose(numpy.linalg.norm(t2_1.tIjAb - t2_2.tIjAb), 0.0, atol=1.0e-4)


def test_crosscheck_cis(chemistry_backend):
    mol1 = sun.Molecule(
        geometry="he 0.0 0.0 0.0",
        units="angstrom",
        basis_set="6-31G",
        backend=chemistry_backend,
    )
    mol2 = sun.Molecule(
        geometry="he 0.0 0.0 0.0", units="angstrom", basis_set="6-31G", backend="pyscf"
    )
    r_1 = mol1.compute_cis_amplitudes()
    r_2 = mol2.compute_cis_amplitudes()
    for i in range(len(r_1.omegas)):
        assert numpy.isclose(r_1.omegas[i], r_2.omegas[i], atol=1.0e-4)
        x = r_1.amplitudes[i].tIA.T.dot(r_1.amplitudes[i].tIA)
        y = r_2.amplitudes[i].tIA.T.dot(r_2.amplitudes[i].tIA)
        assert numpy.isclose(numpy.linalg.norm(x - y), 0.0, atol=1.0e-4)


def test_crosscheck_cis_mp2_large(chemistry_backend):
    # only energies (degeneracies: orbitals change places)
    mol1 = sun.Molecule(
        geometry="be 0.0 0.0 0.0",
        units="angstrom",
        basis_set="6-31G",
        backend=chemistry_backend,
    )
    mol2 = sun.Molecule(
        geometry="be 0.0 0.0 0.0", units="angstrom", basis_set="6-31G", backend="pyscf"
    )
    r_1 = mol1.compute_cis_amplitudes()
    r_2 = mol2.compute_cis_amplitudes()
    for i in range(len(r_1.omegas)):
        assert numpy.isclose(r_1.omegas[i], r_2.omegas[i], atol=1.0e-4)
    _x, e_1 = mol1.compute_mp2_amplitudes(return_energy=True)
    _x, e_2 = mol2.compute_mp2_amplitudes(return_energy=True)
    assert e_1 is not None
    assert e_2 is not None
    assert numpy.isclose(e_1, e_2, atol=1.0e-4)


def test_spa_ansatz_be(chemistry_backend):
    edges = [(0,), (1, 2, 3, 4)]
    # doing without frozen-core to test explicitly if single-orbital pairs work
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="be 0.0 0.0 0.0",
        units="angstrom",
        basis_set="sto-3g",
        transformation="BravyiKitaev",
        frozen_core=False,
    )
    H = mol.make_hamiltonian()
    U = mol.make_ansatz(name="SPA", edges=edges)
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(E, silent=True)
    energy = result.energy

    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="be 0.0 0.0 0.0",
        units="angstrom",
        basis_set="sto-3g",
        frozen_core=False,
    )
    H = mol.make_hamiltonian()
    U0 = mol.make_ansatz(name="SPA", edges=edges)
    U1 = mol.make_ansatz(name="SPA", ladder=False, edges=edges)
    U2 = mol.make_ansatz(name="SPA", optimize=False, edges=edges)
    U3 = mol.make_ansatz(name="SPA", optimize=False, ladder=False, edges=edges)

    for U in [U0, U1, U2, U3]:
        E = tq.ExpectationValue(H=H, U=U)
        result = tq.minimize(E, silent=True)
        assert numpy.isclose(energy, result.energy)
        print("a")


@pytest.mark.parametrize("name", ["SPA", "HCB-SPA"])
@pytest.mark.parametrize("optimize", [True, False])
@pytest.mark.parametrize(
    "geometry",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 4.5",
        "Li 0.0 0.0 0.0\nH 0.0 0.0 3.0",
        "Be 0.0 0.0 0.0\nH 0.0 0.0 3.0\nH 0.0 0.0 -3.0",
    ],
)
@pytest.mark.parametrize("transformation", trafos)
def test_spa_consistency(chemistry_backend, geometry, name, optimize, transformation):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        transformation=transformation,
    ).use_native_orbitals()

    # test compares HCB and non-HCB SPA implementations, the HCB one needs hcb_to_me
    # (without it, HCB is not used in circuit optimization anyway)
    try:
        mol.transformation.hcb_to_me()
    except tq.TequilaException:
        pytest.skip(f"{transformation} has no hcb_to_me")

    # doesn't need to make physical sense for the test
    edges = []
    i = 0
    for i in range(mol.n_electrons // 2):
        a = i + mol.n_electrons // 2
        edge = (i, a)
        edges.append(edge)
    U = mol.make_ansatz("SPA", edges=edges, optimize=optimize)
    variables = {k: 1.0 for k in U.extract_variables()}
    wfn = tq.simulate(U, variables=variables)

    UX = mol.make_ansatz(name=name, edges=edges, optimize=optimize)
    wfnx = tq.simulate(UX, variables=variables)
    print(wfnx)
    if "HCB" in name:
        UX += mol.hcb_to_me()
    wfnx = tq.simulate(UX, variables=variables)
    F = abs(wfn.inner(wfnx)) ** 2
    if not numpy.isclose(F, 1.0):
        print(wfn)
        print(wfnx)
        print(UX)

    assert numpy.isclose(F, 1.0)


@pytest.mark.parametrize(
    "transformation", ["BravyiKitaevTree", "ReorderedBravyiKitaevTree"]
)
def test_bravyi_kitaev_tree_me_to_jw(chemistry_backend, transformation):
    # me_to_jw turns the Hamiltonian into the Jordan-Wigner one (6 spin orbitals, not a power of 2)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0"
    mol, jw = [
        sun.Molecule(
            geometry=geometry,
            basis_set="sto-3g",
            backend=chemistry_backend,
            charge=1,
            transformation=t,
        )
        for t in [
            transformation,
            transformation.replace("BravyiKitaevTree", "JordanWigner"),
        ]
    ]
    U = mol.transformation.me_to_jw()
    U.n_qubits = 2 * mol.n_orbitals
    U = U.to_matrix()
    H, H_jw = mol.make_hamiltonian().to_matrix(), jw.make_hamiltonian().to_matrix()
    assert numpy.allclose(U @ H @ U.conj().T, H_jw)


def test_tapered_bravyi_kitaev_me_to_jw(chemistry_backend):
    # me_to_jw turns the Hamiltonian, with the tapered qubits in |00>, into the Jordan-Wigner one
    # in the sector of the up and total electron parity of the molecule
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    mol, jw = [
        sun.Molecule(
            geometry=geometry,
            basis_set="sto-3g",
            backend=chemistry_backend,
            transformation=t,
        )
        for t in ["TaperedBravyiKitaev", "JordanWigner"]
    ]
    n = 2 * mol.n_orbitals
    U = mol.transformation.me_to_jw()
    U.n_qubits = n
    U = U.to_matrix()
    H = numpy.kron(mol.make_hamiltonian().to_matrix(), numpy.diag([1, 0, 0, 0]))
    bits = (numpy.arange(2**n)[:, None] >> numpy.arange(n)[::-1]) & 1  # qubit 0 first
    sector = (bits[:, 0::2].sum(1) % 2 == 0) & (
        bits.sum(1) % 2 == 0
    )  # 2 up, 4 electrons
    H_jw = jw.make_hamiltonian().to_matrix() * numpy.outer(sector, sector)
    assert numpy.allclose(U @ H @ U.conj().T, H_jw)


def test_variable_consistency(chemistry_backend):
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.0\nH 0.0 0.0 2.0\nH 0.0 0.0 3.0"
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        transformation="ReorderedJordanWigner",
    ).use_native_orbitals()
    U = mol.make_ansatz("SPA", edges=[(0, 1), (2, 3)])
    variables = {k: 1.0 for k in U.extract_variables()}

    H = mol.make_hamiltonian()
    E = tq.ExpectationValue(H=H, U=U)
    E1 = tq.simulate(E, variables=variables)

    U = mol.make_ansatz("HCB-SPA", edges=[(0, 1), (2, 3)])
    H = mol.make_hardcore_boson_hamiltonian(condensed=False)
    E = tq.ExpectationValue(H=H, U=U)
    E2 = tq.simulate(E, variables=variables)

    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        transformation="JordanWigner",
    ).use_native_orbitals()
    U = mol.make_ansatz("SPA", edges=[(0, 1), (2, 3)])
    H = mol.make_hamiltonian(condensed=False)
    E = tq.ExpectationValue(H=H, U=U)
    E3 = tq.simulate(E, variables=variables)

    U = mol.make_ansatz("HCB-SPA", edges=[(0, 1), (2, 3)])
    H = mol.make_hardcore_boson_hamiltonian(condensed=False)
    E = tq.ExpectationValue(H=H, U=U)
    E4 = tq.simulate(E, variables=variables)

    assert numpy.isclose(E1, E2, atol=1.0e-4)
    assert numpy.isclose(E1, E3, atol=1.0e-4)
    assert numpy.isclose(E1, E4, atol=1.0e-4)
    assert numpy.isclose(E2, E3, atol=1.0e-4)
    assert numpy.isclose(E2, E4, atol=1.0e-4)


@pytest.mark.parametrize(
    "geometry",
    [
        "H 0.0 0.0 0.0\nH 0.0 0.0 4.5",
        "Li 0.0 0.0 0.0\nH 0.0 0.0 3.0",
        "Be 0.0 0.0 0.0\nH 0.0 0.0 3.0\nH 0.0 0.0 -3.0",
    ],
)
@pytest.mark.parametrize("optimize", [True, False])
def test_hcb_rdms(chemistry_backend, geometry, optimize):
    mol1 = sun.Molecule(
        backend=chemistry_backend,
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        transformation="ReorderedJordanWigner",
    )
    H = mol1.make_hamiltonian()
    HCB = mol1.make_hardcore_boson_hamiltonian()

    if mol1.n_electrons == 4:
        edges = [(0, 2, 5), (1, 3, 4)]
    elif mol1.n_electrons == 2:
        edges = [(0, 1)]
    else:
        raise tq.TequilaException(
            f"test only created for n_electrons = 2,4 you gave {mol1.n_electrons}"
        )

    U1_1 = mol1.make_ansatz("SPA", edges=edges, optimize=optimize)
    U1_2 = mol1.make_ansatz("HCB-SPA", edges=edges, optimize=optimize)
    E1 = tq.ExpectationValue(H=H, U=U1_1)
    E2 = tq.ExpectationValue(H=HCB, U=U1_2)

    variables = {k: 1.0 for k in U1_1.extract_variables()}
    energy1 = tq.simulate(E1, variables=variables)
    energy2 = tq.simulate(E2, variables=variables)

    xrdm1_1, xrdm1_2 = mol1.compute_rdms(U1_1, variables=variables, use_hcb=False)
    yrdm1_1, yrdm1_2 = mol1.compute_rdms(U1_2, variables=variables, use_hcb=True)

    c, h1, h2 = mol1.get_integrals()
    # this is the default for RDMs
    # integrals are given in openfermion ordering
    h2 = h2.reorder(to="phys").elems

    energy3 = numpy.einsum("qp, pq", h1, xrdm1_1, optimize="greedy")
    energy3 += 1 / 2 * numpy.einsum("rspq, pqrs", h2, xrdm1_2, optimize="greedy")
    energy3 += c

    d1_1 = tq.numpy.linalg.norm(xrdm1_1 - yrdm1_1)
    d1_2 = tq.numpy.linalg.norm(xrdm1_2 - yrdm1_2)

    assert numpy.isclose(d1_1, 0.0, atol=1.0e-4)
    assert numpy.isclose(d1_2, 0.0, atol=1.0e-4)

    assert numpy.isclose(energy1, energy2, atol=1.0e-4)
    assert numpy.isclose(energy1, energy3, atol=1.0e-4)


@pytest.mark.parametrize(
    "geometry",
    ["Li 0.0 0.0 0.0\nH 0.0 0.0 3.0", "Be 0.0 0.0 0.0\nH 0.0 0.0 3.0\nH 0.0 0.0 -3.0"],
)
def test_orbital_optimization_hcb(chemistry_backend, geometry):
    mol = sun.Molecule(
        geometry=geometry,
        units="angstrom",
        basis_set="sto-3g",
        backend=chemistry_backend,
    )

    if mol.n_electrons == 4:
        edges = [(0, 2, 5), (1, 3, 4)]
    elif mol.n_electrons == 2:
        edges = [(0, 1)]
    else:
        raise tq.TequilaException(
            f"test only created for n_electrons = 2,4 you gave {mol.n_electrons}"
        )

    U1 = mol.make_ansatz(name="HCB-SPA", edges=edges)
    import time

    # tight convergence, otherwise both runs can stop at orbitals ~1e-4 apart
    pyscf_arguments = {
        "max_cycle_macro": 50,
        "max_cycle_micro": 3,
        "conv_tol": 1.0e-10,
        "conv_tol_grad": 1.0e-6,
    }
    start = time.time()
    opt1 = sun.optimize_orbitals(
        circuit=U1,
        molecule=mol,
        silent=True,
        use_hcb=True,
        pyscf_arguments=pyscf_arguments,
    )
    time1 = time.time() - start
    U2 = mol.make_ansatz(name="SPA", edges=edges)
    start = time.time()
    opt2 = sun.optimize_orbitals(
        circuit=U2, molecule=mol, silent=True, pyscf_arguments=pyscf_arguments
    )
    time2 = time.time() - start

    assert numpy.isclose(opt1.energy, opt2.energy, atol=1.0e-5)
    assert time1 < time2
    # the energy hardly depends on some orbital rotations, they converge less tightly
    assert (numpy.isclose(opt1.mo_coeff, opt2.mo_coeff, atol=1.0e-3)).all()


@pytest.mark.parametrize("transformation", trafos)
@pytest.mark.parametrize("size", [2, 8])
def test_givens_on_molecule(size, transformation):
    if transformation == "BravyiKitaevFast" and size > 2:
        pytest.skip(
            "BravyiKitaevFast needs one qubit per edge between two spin orbitals, N(N-1)/2: 120 for 8 orbitals"
        )
    # dummy one-electron integrals
    h = numpy.ones(shape=[size, size])
    # dummy two-electron integrals
    g = numpy.ones(shape=[size, size, size, size])

    U = rg.generate_random_unitary(size)

    # transformed integrals
    th = (U.T.dot(h)).dot(U)
    tg = numpy.einsum("ijkx, xl -> ijkl", g, U, optimize="greedy")
    tg = numpy.einsum("ijxl, xk -> ijkl", tg, U, optimize="greedy")
    tg = numpy.einsum("ixkl, xj -> ijkl", tg, U, optimize="greedy")
    tg = numpy.einsum("xjkl, xi -> ijkl", tg, U, optimize="greedy")

    # original molecule/H
    mol = sun.Molecule(
        geometry="He 0.0 0.0 0.0",
        units="angstrom",
        nuclear_repulsion=0.0,
        one_body_integrals=h,
        two_body_integrals=g,
        basis_set="dummy",
        transformation=transformation,
    )
    H = mol.make_hamiltonian()
    # transformed molecule/H
    tmol = sun.Molecule(
        geometry="He 0.0 0.0 0.0",
        units="angstrom",
        nuclear_repulsion=0.0,
        one_body_integrals=th,
        two_body_integrals=tg,
        basis_set="dummy",
        transformation=transformation,
    )
    tH = tmol.make_hamiltonian()

    # transformation in qubit space (this corresponds to the U above)
    UR = mol.get_givens_circuit(U)  # Works!

    # test circuit
    if transformation == "BravyiKitaevFast":
        # a random qubit circuit leaves the code space of BravyiKitaevFast: a fermionic state instead
        circuit = mol.prepare_reference()
        for indices in [[(0, 2)], [(1, 3)], [(0, 2), (1, 3)]]:
            circuit += mol.make_excitation_gate(
                indices=indices, angle=numpy.random.uniform(0, 2 * numpy.pi)
            )
    else:
        circuit = rg.make_random_circuit(size)

    # create expectation values and see if they are the same
    E1 = tq.ExpectationValue(U=circuit, H=tH)
    E2 = tq.ExpectationValue(U=circuit + UR, H=H)

    result1 = tq.simulate(E1)
    result2 = tq.simulate(E2)

    assert numpy.isclose(result1, result2)


@pytest.mark.parametrize("size", [2, 8])
def test_givens_decomposition(size):
    # generate random unitary
    unitary = rg.generate_random_unitary(size)

    # decompose givens
    theta_list, phi_list = qcb.get_givens_decomposition(unitary)

    # reconstruct original unitary from givens
    reconstructed_matrix = qcb.reconstruct_matrix_from_givens(
        unitary.shape[0], theta_list, phi_list
    )
    reconstructed_matrix = reconstructed_matrix.astype(numpy.float64)

    assert numpy.allclose(unitary, reconstructed_matrix)


def test_ghost_atom_far(chemistry_backend):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nLi 0.0 0.0 1.",
        units="angstrom",
        basis_set="6-31G",
    )
    fci0 = mol.compute_energy("fci")
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nLi 0.0 0.0 1.\n ghost:H 0. 0. 20.",
        units="angstrom",
        basis_set="6-31G",
    )
    fci1 = mol.compute_energy("fci")
    mol.make_molecule().get_molecular_hamiltonian()  # ensure that openfermion doesn't break with the ghost atom
    assert numpy.isclose(fci0, fci1, atol=1.0e-4)


def test_ghost_atom(chemistry_backend, tmp_path):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nLi 0.0 0.0 1.",
        units="angstrom",
        basis_set="6-31G",
    )
    fci0 = mol.compute_energy("fci")
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0.0 0.0 0.0\nLi 0.0 0.0 1.\n ghost:Li 0. 0.5 .5",
        units="angstrom",
        basis_set="6-31G",
    )
    fci1 = mol.compute_energy("fci")
    mol.make_molecule().get_molecular_hamiltonian()  # ensure that openfermion doesn't break with the ghost atom
    assert fci0 > fci1

    # the written geometries are read back with the ghost atom
    (tmp_path / "lih.xyz").write_text(mol.get_xyz())
    for geometry in (str(tmp_path / "lih.xyz"), mol.get_zmatrix()):
        parameters = sunrise.molecules.qubit_base.chemistry_tools.ParametersQC(
            geometry=geometry, units="angstrom", basis_set="6-31G"
        )
        assert parameters.get_atoms(ghost="pyscf") == mol.parameters.get_atoms(
            ghost="pyscf"
        )
        assert parameters.total_n_electrons == mol.parameters.total_n_electrons


def test_ghost_atom_formats(chemistry_backend):
    # every ghost input has to become a ghost in every backend
    energies = []
    for ghost in [
        "ghost:Li",
        "ghost-Li",
        "ghost_Li",
        "ghostLi",
        "X:Li",
        "X-Li",
        "X_Li",
        "Gh(Li)",
        "@Li",
    ]:
        mol = sun.Molecule(
            geometry=f"H 0.0 0.0 0.0\nH 0.0 0.0 0.75\n{ghost} 0.0 0.0 2.0",
            basis_set="sto-3g",
            backend=chemistry_backend,
        )
        assert mol.n_electrons == 2
        energies.append(mol.compute_energy("fci"))
    assert numpy.allclose(energies, energies[0])


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="you don't have pyscf")
def test_clpo_pyscf_ao_order():
    # cc-pVDZ has d shells, whose MOLDEN order (used by janpa) differs from the pyscf one
    from pyscf import scf

    from sunrise.orbital_transformations.CLPO.pyscf_janpa_interface import (
        _run_janpa_pipeline,
    )

    mol = sun.Molecule(
        geometry="O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0",
        basis_set="cc-pvdz",
        backend="pyscf",
    )
    pfmol = sun.MoleculeToPyscf(mol)
    mf = scf.RHF(pfmol).run()
    aho, clpo, _, _, _ = _run_janpa_pipeline(
        pfmol, mf.mo_coeff, mf.mo_occ, mf.mo_energy
    )
    s = pfmol.intor("int1e_ovlp")
    assert numpy.allclose(aho.T @ s @ aho, numpy.eye(pfmol.nao), atol=1.0e-8)
    assert numpy.allclose(clpo.T @ s @ clpo, numpy.eye(pfmol.nao), atol=1.0e-8)


def test_hao_molecule_edges(chemistry_backend):
    # the bonds of BeH2 are (Be hybrid, H), the HAOs are the two hybrids followed by the two H s orbitals
    mol = sun.Molecule(
        geometry="Be 0 0 0\nH 0 0 1.326\nH 0 0 -1.326",
        basis_set="sto-3g",
        backend=chemistry_backend,
        active_orbitals=[1, 2, 5, 6],
    )
    hao, edges = sun.CLPO.generate_HAO_molecule_edges(mol)
    assert edges == [(0, 2), (1, 3)]
    ref = sun.CLPO.generate_HAO_molecule(mol)
    # same orbitals up to order and sign: the two Be hybrids are equivalent, and two HF runs
    # (multithreaded BLAS) can swap them, so each orbital must match one of the other set
    c, c_ref = (m.integral_manager.orbital_coefficients for m in (hao, ref))
    # (psi4 molecules get another AO order than mol)
    overlap = abs(c.T @ hao.integral_manager.overlap_integrals @ c_ref)
    # the two equivalent hybrids can also come out rotated into each other: orbitals that match
    # no single orbital of the other set must span the same space as the unmatched ones there
    mixed, mixed_ref = (overlap.max(axis=a) < 1.0 - 1.0e-4 for a in (1, 0))
    assert mixed.sum() == mixed_ref.sum() <= 2
    assert numpy.allclose(
        (overlap[numpy.ix_(mixed, mixed_ref)] ** 2).sum(axis=1), 1.0, atol=1.0e-4
    )
    _, edges = mol.use_HAO_orbitals_and_edges()
    assert edges == [(0, 2), (1, 3)]


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="you don't have pyscf")
def test_clpo_uhf_spin_average_pyscf():
    # UHF on a closed shell has the RHF density, so the spin-averaged CLPOs are the RHF ones up to rotations among the
    # O hybrids of equal occupancy (2.0), which numerical noise decides: compare the CLPO occupations, not the
    # coefficients. Without spin_average UHF orbitals are refused
    from pyscf import scf

    mol = sun.Molecule(
        geometry="O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0",
        basis_set="sto-3g",
        backend="pyscf",
    )
    pfmol = sun.MoleculeToPyscf(mol)
    rhf = scf.RHF(pfmol).run(conv_tol=1.0e-12)
    uhf = scf.UHF(pfmol).run(conv_tol=1.0e-12)
    ref, ref_edges = sun.CLPO.generate_CLPO_molecule_edges(mol, pyscf_object=rhf)
    clpo, edges = sun.CLPO.generate_CLPO_molecule_edges(
        mol, pyscf_object=uhf, spin_average=True
    )
    assert edges == ref_edges
    s = pfmol.intor("int1e_ovlp")
    sds = s @ rhf.make_rdm1() @ s
    c, c_ref = (m.integral_manager.orbital_coefficients for m in (clpo, ref))
    assert numpy.allclose(c.T @ s @ c, numpy.eye(pfmol.nao), atol=1.0e-8)
    assert numpy.allclose(
        numpy.diag(c.T @ sds @ c), numpy.diag(c_ref.T @ sds @ c_ref), atol=1.0e-6
    )
    with pytest.raises(NotImplementedError, match="spin_average"):
        sun.CLPO.generate_CLPO_molecule_edges(mol, pyscf_object=uhf)
    with pytest.raises(NotImplementedError, match="spin_average"):
        sun.CLPO.generate_HAO_molecule(mol, pyscf_object=uhf)

    # broken-symmetry UHF of stretched H2: the spin-averaged density has ~1 electron on each H, so JANPA finds no bond.
    # Whether each half-filled H orbital counts as a lone pair (occupancy 1 against the > 1 cut) is noise, not checked
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 2.5", basis_set="sto-3g", backend="pyscf"
    )
    pfmol = sun.MoleculeToPyscf(mol)
    uhf = scf.UHF(pfmol)
    dm_a, dm_b = uhf.get_init_guess()
    dm_a[0, 0] += 0.5  # alpha on the first H, beta on the second
    dm_b[1, 1] += 0.5
    uhf.kernel((dm_a, dm_b))
    assert abs(uhf.spin_square()[0]) > 0.1  # the symmetry is broken
    clpo, edges = sun.CLPO.generate_CLPO_molecule_edges(
        mol, pyscf_object=uhf, spin_average=True
    )
    c = clpo.integral_manager.orbital_coefficients
    s = pfmol.intor("int1e_ovlp")
    assert numpy.allclose(c.T @ s @ c, numpy.eye(pfmol.nao), atol=1.0e-8)
    assert all(len(e) == 1 for e in edges)


@pytest.mark.parametrize("basis_set", ["6-31g", "cc-pvdz"])
def test_clpo(chemistry_backend, basis_set):
    # the programs order and orient their AOs differently, the CLPOs must be the same orbitals anyway
    geometry = "O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0"
    h = []
    for backend in ["pyscf", chemistry_backend]:
        mol = sun.Molecule(geometry=geometry, basis_set=basis_set, backend=backend)
        mol, edges = mol.use_CLPO_orbitals_and_edges()
        ## The orbitals and edges are adapted to each backed, so they cant be directly
        ## Compared further than via the energy they minimize
        _, energy = sun.SPAFP.spa_solve_graph(mol, edges)
        h.append(energy)
    assert numpy.allclose(h[0], h[1], atol=1.0e-5)


@pytest.mark.skipif(condition=not HAS_PSI4, reason="you don't have psi4")
def test_clpo_psi4_custom_wfn_and_mp2():
    # both crashed on psi4 molecules: a wfn kwarg was read with getattr on the kwargs dict, and use_mp2 used an
    # undefined psi4 molecule. Passing the molecule's own SCF wfn must give the default CLPOs
    geometry = "O 0.0 0.0 0.0\nH 0.757 0.586 0.0\nH -0.757 0.586 0.0"
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="psi4")
    default, edges = mol.use_CLPO_orbitals_and_edges()
    custom, custom_edges = mol.use_CLPO_orbitals_and_edges(wfn=mol.ref_wfn)
    assert custom_edges == edges
    assert numpy.allclose(
        custom.integral_manager.orbital_coefficients,
        default.integral_manager.orbital_coefficients,
        atol=1.0e-8,
    )
    mp2, mp2_edges = mol.use_CLPO_orbitals_and_edges(use_mp2=True)
    c = mp2.integral_manager.orbital_coefficients
    s = mp2.integral_manager.overlap_integrals
    assert numpy.allclose(c.T @ s @ c, numpy.eye(c.shape[1]), atol=1.0e-8)
    assert len(mp2_edges) == len(edges)


@pytest.mark.skipif(condition=not HAS_PSI4, reason="you don't have psi4")
def test_clpo_uhf_spin_average_psi4():
    # a UHF psi4 wavefunction on a closed shell has the RHF density: the same edges and CLPO occupations, up to
    # rotations among the O hybrids of equal occupancy (compare occupations, not coefficients). Without spin_average
    # it is refused. A sunrise psi4 molecule always runs the RHF itself, so the pipeline is called on the wavefunctions
    import psi4

    from sunrise.orbital_transformations.CLPO.psi4_janpa_interface import (
        _run_janpa_pipeline,
    )

    out = {}
    for reference in ["rhf", "uhf"]:
        psi4.core.clean()
        psi4.core.be_quiet()
        psi4.set_options(
            {"basis": "sto-3g", "reference": reference, "e_convergence": 1.0e-10}
        )
        pmol = psi4.geometry("O 0 0 0\nH 0.757 0.586 0\nH -0.757 0.586 0\nsymmetry c1")
        _, wfn = psi4.energy("scf", molecule=pmol, return_wfn=True)
        if reference == "uhf":
            with pytest.raises(NotImplementedError, match="spin_average"):
                _run_janpa_pipeline(wfn)
        _, clpo, edges, _, _ = _run_janpa_pipeline(wfn, spin_average=True)
        s = numpy.asarray(psi4.core.MintsHelper(wfn.basisset()).ao_overlap())
        d = numpy.asarray(wfn.Da()) + numpy.asarray(wfn.Db())
        assert numpy.allclose(clpo.T @ s @ clpo, numpy.eye(clpo.shape[1]), atol=1.0e-8)
        out[reference] = (edges, numpy.diag(clpo.T @ s @ d @ s @ clpo))
    assert out["uhf"][0] == out["rhf"][0]
    assert numpy.allclose(out["uhf"][1], out["rhf"][1], atol=1.0e-6)


def test_meao_orbitals(chemistry_backend):
    # the MEAOs only rotate the active orbitals, and the symmetry operations map them onto each other
    pytest.importorskip("MEAO.meao")
    from sunrise.symmetry_adaptation import FockSpaceState, IrrepAssigner

    mol = sun.Molecule(
        geometry="O 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161",
        basis_set="sto-3g",
        backend=chemistry_backend,
        frozen_core=True,
    )
    meao_mol = mol.use_MEAO_orbitals()
    c = meao_mol.integral_manager.orbital_coefficients
    s = meao_mol.integral_manager.overlap_integrals
    assert numpy.allclose(c.T @ s @ c, numpy.eye(c.shape[1]), atol=1.0e-8)
    assert numpy.isclose(meao_mol.compute_energy("fci"), mol.compute_energy("fci"))
    states = FockSpaceState.non_ionic_states(
        meao_mol, IrrepAssigner(meao_mol, "projection")
    )
    assert "A1" in {state.irrep for state in states}


def test_meao_orbitals_complement(chemistry_backend):
    # beyond the minimal basis the MEAOs are completed by their orthonormal complement
    pytest.importorskip("MEAO.meao")
    mol = sun.Molecule(
        geometry="O 0.0 0.0 0.117790\nH 0.0 0.755453 -0.471161\nH 0.0 -0.755453 -0.471161",
        basis_set="6-31g",
        backend=chemistry_backend,
    )
    mol.use_MEAO_orbitals(inplace=True)
    c = mol.integral_manager.orbital_coefficients
    s = mol.integral_manager.overlap_integrals
    assert c.shape == (13, 13)
    assert numpy.allclose(c.T @ s @ c, numpy.eye(13), atol=1.0e-8)


def test_use_orbitals(chemistry_backend):
    mol = sun.Molecule(
        backend=chemistry_backend,
        geometry="H 0 0 0\nH 0 0 0.7\nH 0 0 1.4\nH 0 0 2.1",
        basis_set="sto-3g",
    )
    native = mol.use_native_orbitals().integral_manager.orbital_coefficients
    for name in ("loewdin", "Native"):
        c = mol.use_orbitals(name).integral_manager.orbital_coefficients
        assert numpy.allclose(c, native)
    c = mol.use_orbitals("CLPO").integral_manager.orbital_coefficients
    c_clpo = mol.use_CLPO_orbitals().integral_manager.orbital_coefficients
    assert numpy.allclose(c, c_clpo)
    assert sun.CLPO is sun.orbital_transformations.CLPO
    with pytest.raises(ValueError, match="Unknown orbitals"):
        mol.use_orbitals("foo")


def save_and_load(mol, tmp_path, monkeypatch):
    mol.save(str(tmp_path / "molecule.h5"))
    # load it from another directory, the file must not depend on where it was written
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    return sun.load_molecule(str(tmp_path / "molecule.h5"))


def skip_if_not_installed(backend, nature="qubit"):
    if backend not in sun.molecules.NATURE_BACKENDS[nature]:
        pytest.skip(f"{backend} is not installed for the {nature} nature")


def save_and_load_psi4(mol, tmp_path, monkeypatch):
    # the psi4 wavefunction is loaded from the file, nothing is recomputed
    def fail(*args, **kwargs):
        pytest.fail("psi4 computed on load")

    with monkeypatch.context() as m:
        m.setattr(type(mol), "_run_psi4", fail)
        return save_and_load(mol, tmp_path, monkeypatch)


def assert_same_psi4(loaded, mol):
    import psi4

    assert isinstance(loaded.ref_wfn, psi4.core.Wavefunction)
    for k in ("Ca", "Da", "Fa", "H", "S"):
        assert numpy.allclose(
            getattr(loaded.ref_wfn, k)().to_array(dense=True),
            getattr(mol.ref_wfn, k)().to_array(dense=True),
        )
    assert loaded.ref_wfn.variables().keys() == mol.ref_wfn.variables().keys()
    assert loaded._psi4_point_group == mol._psi4_point_group
    assert loaded.irreps == mol.irreps
    assert numpy.isclose(loaded.energies["hf"], mol.energies["hf"])
    # the classical methods of psi4 run on the loaded wavefunction
    assert numpy.isclose(loaded.compute_energy("fci"), mol.compute_energy("fci"))


@pytest.mark.parametrize(
    "nature, kwargs",
    [
        ("qubit", {"transformation": "ReorderedJordanWigner"}),
        ("hybrid", {"select": "FBBF", "two_qubit": True}),
        ("fermionic", {}),
    ],
)
def test_save_load(chemistry_backend, tmp_path, monkeypatch, nature, kwargs):
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend=chemistry_backend,
        nature=nature,
        **kwargs,
    )
    if chemistry_backend == "psi4":
        loaded = save_and_load_psi4(mol, tmp_path, monkeypatch)
    else:
        loaded = save_and_load(mol, tmp_path, monkeypatch)

    assert type(loaded) is type(mol)
    assert loaded.parameters == mol.parameters
    assert loaded.make_hamiltonian() == mol.make_hamiltonian()
    if nature == "hybrid":
        assert loaded.select == mol.select
        assert loaded.two_qubit == mol.two_qubit
    if chemistry_backend == "psi4":
        assert_same_psi4(loaded, mol)
        # psi4 amplitudes from the loaded wavefunction (it is no psi4.core.RHF)
        amplitudes = loaded.compute_amplitudes("ccsd")
        assert isinstance(amplitudes, qc.chemistry_tools.ClosedShellAmplitudes)
        assert numpy.allclose(
            amplitudes.tIjAb, mol.compute_amplitudes("ccsd").tIjAb, atol=1.0e-6
        )


def test_save_load_transformed_orbitals(chemistry_backend, tmp_path, monkeypatch):
    # the orbitals, active space and point group of the molecule are kept, not the ones the backend computes
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="6-31g",
        backend=chemistry_backend,
        active_orbitals=[0, 1, 2, 3, 5],
    )
    if chemistry_backend == "psi4":
        # transform_orbitals returns a base molecule, transform them in place to keep the psi4 one
        n = len(mol.integral_manager.orbitals)
        U = numpy.linalg.qr(numpy.random.default_rng(1).normal(size=(n, n)))[0]
        mol.integral_manager.transform_orbitals(U, name="random")
    else:
        U = numpy.linalg.qr(
            numpy.random.default_rng(1).normal(size=(mol.n_orbitals, mol.n_orbitals))
        )[0]
        mol = mol.transform_orbitals(U, name="random")
    mol.point_group = "c2v"
    if chemistry_backend == "psi4":
        loaded = save_and_load_psi4(mol, tmp_path, monkeypatch)
    else:
        loaded = save_and_load(mol, tmp_path, monkeypatch)

    assert type(loaded) is type(mol)
    assert numpy.allclose(
        loaded.integral_manager.orbital_coefficients,
        mol.integral_manager.orbital_coefficients,
    )
    assert [o.idx_total for o in loaded.integral_manager.active_orbitals] == [
        0,
        1,
        2,
        3,
        5,
    ]
    assert loaded.integral_manager._orbital_type == "random"
    assert loaded.point_group.schoenflies_label == "C2v"
    assert loaded.make_hamiltonian() == mol.make_hamiltonian()
    if chemistry_backend == "psi4":
        # the psi4 active space (frozen orbitals per irrep) is rebuilt as well
        assert loaded.active_space.frozen_docc == mol.active_space.frozen_docc
        assert loaded.active_space.frozen_uocc == mol.active_space.frozen_uocc
        assert_same_psi4(loaded, mol)


def test_save_load_function_transformation(chemistry_backend, tmp_path, monkeypatch):
    # a function can not be saved, it is given again when the molecule is loaded
    import openfermion

    def transformation(op):
        return tq.QubitHamiltonian.from_openfermion(openfermion.jordan_wigner(op))

    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5"
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend=chemistry_backend,
        transformation=transformation,
    )
    with pytest.warns(Warning, match="can not be saved"):
        mol.save(str(tmp_path / "molecule.h5"))
    loaded = sun.load_molecule(
        str(tmp_path / "molecule.h5"), transformation=transformation
    )

    assert loaded.transformation is transformation
    assert loaded.make_hamiltonian() == mol.make_hamiltonian()


@pytest.mark.parametrize(
    "filename, content",
    [
        (
            "h4.xyz",
            "4\nhydrogen chain\nH 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5\n",
        ),
        ("h4.zmat", "H\nH 1 1.5\nH 2 1.5 1 180\nH 3 1.5 2 180 1 0\n"),
    ],
)
def test_save_load_geometry_file(
    chemistry_backend, filename, content, tmp_path, monkeypatch
):
    # the coordinates are stored, not the name of the file
    monkeypatch.chdir(tmp_path)
    with open(filename, "w") as f:
        f.write(content)
    # description=None used to crash with a geometry file
    mol = sun.Molecule(
        geometry=filename,
        basis_set="sto-3g",
        backend=chemistry_backend,
        description=None,
    )
    H = mol.make_hamiltonian()
    loaded = save_and_load(mol, tmp_path, monkeypatch)

    assert loaded.parameters.name == "h4"
    assert loaded.make_hamiltonian() == H


def test_basis_convention(chemistry_backend, tmp_path):
    # psi4 and pyscf order the AOs differently, the backend labels its orbital coefficients
    geometry = "H 0.0 0.0 0.0\nLi 0.0 0.0 1.6"
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend=chemistry_backend)
    assert mol.integral_manager._basis_convention == chemistry_backend
    mol.save(tmp_path / "mol.h5")
    loaded = sun.load_molecule(tmp_path / "mol.h5")
    assert loaded.integral_manager._basis_convention == chemistry_backend
    # own integrals are labelled by the user
    integrals = {
        k: getattr(mol.integral_manager, k)
        for k in ("one_body_integrals", "two_body_integrals", "overlap_integrals")
    }
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend="base",
        basis_convention="custom",
        **integrals,
    )
    assert mol.integral_manager._basis_convention == "custom"
    with pytest.raises(tq.TequilaException):
        sun.Molecule(
            geometry=geometry,
            basis_set="sto-3g",
            backend="base",
            basis_convention="pyscff",
            **integrals,
        )


def test_nbody_tensor_getitem_setitem():
    n = 4
    elems = numpy.random.rand(n, n, n, n)
    # symmetrize to a valid chem ordering (pq|rs) = (qp|rs) = (pq|sr) = (rs|pq)
    elems = elems + elems.transpose(1, 0, 2, 3)
    elems = elems + elems.transpose(0, 1, 3, 2)
    elems = elems + elems.transpose(2, 3, 0, 1)
    g = qc.NBodyTensor(elems=elems.copy(), ordering="chem")

    assert g[0, 1, 2, 3] == elems[0, 1, 2, 3]
    assert numpy.allclose(g[:, 0, 1:3, 2], elems[:, 0, 1:3, 2])

    g[0, 1, 2, 3] = 5.0
    assert g.elems[0, 1, 2, 3] == 5.0
    g[1] = 0.0
    assert numpy.allclose(g.elems[1], 0.0)
    assert numpy.allclose(g.elems[0, 1, 2, 3], 5.0)


@pytest.mark.parametrize(
    # madness and frayed are aliases of frayedends
    "backend",
    [b for b in qc.INSTALLED_QCHEMISTRY_BACKENDS if b not in ("madness", "frayed")],
)
def test_cholesky_integrals(backend, tmp_path, monkeypatch):
    geometry = "O 0 0 0\nH 0 0.76 0.59\nH 0 -0.76 0.59"
    kwargs = {
        "geometry": geometry,
        "basis_set": "6-31g",
        "active_orbitals": [1, 2, 3, 4, 5, 6],
    }
    if backend == "base":
        # dense integrals given directly are decomposed
        skip_if_not_installed("pyscf")
        c, h, g = sun.Molecule(**kwargs, backend="pyscf").get_integrals(
            ignore_active_space=True
        )
        kwargs.update(one_body_integrals=h, two_body_integrals=g, nuclear_repulsion=c)
    skip_if_not_installed(backend)
    exact = sun.Molecule(**kwargs, backend=backend)
    mol = sun.Molecule(**kwargs, backend=backend, cholesky_tolerance=1e-8)
    # Cholesky vectors are stored, not the four-index tensor
    L = mol.integral_manager.two_body_integrals
    assert isinstance(L, CholeskyTensor)
    assert L.tolerance == 1e-8
    assert numpy.allclose(
        L.to_dense().elems, exact.integral_manager.two_body_integrals.elems, atol=1e-6
    )
    c, h, g = mol.get_integrals()
    c0, h0, g0 = exact.get_integrals()
    assert numpy.isclose(c, c0, atol=1e-6)
    assert numpy.allclose(h, h0, atol=1e-6)
    assert numpy.allclose(g.elems, g0.elems, atol=1e-6)
    # same integrals without the four-index tensor
    c1, h1, L = mol.get_cholesky_integrals()
    assert numpy.isclose(c1, c)
    assert numpy.allclose(h1, h)
    g = mol.get_integrals(ordering="chem")[2].elems
    assert numpy.allclose(L.to_dense().elems, g)
    J, K = L.pair_integrals()
    assert numpy.allclose(J, numpy.einsum("ppqq -> pq", g))
    assert numpy.allclose(K, numpy.einsum("pqqp -> pq", g))
    H = mol.make_hardcore_boson_hamiltonian() - exact.make_hardcore_boson_hamiltonian()
    assert all(abs(x) < 1e-6 for x in H.simplify(0.0).values())
    if backend == "pyscf":
        for method in ["hf", "mp2", "cisd", "ccsd"]:
            assert numpy.isclose(
                mol.compute_energy(method), exact.compute_energy(method), atol=1e-6
            )
    loaded = save_and_load(mol, tmp_path, monkeypatch)
    assert numpy.allclose(loaded.get_integrals(ordering="chem")[2].elems, g)
    assert loaded.integral_manager.two_body_integrals.tolerance == 1e-8


def test_cholesky_automatic(chemistry_backend, monkeypatch):
    if chemistry_backend == "nwchem":
        pytest.skip("nwchem always computes the exact integrals")
    kwargs = {
        "geometry": "H 0 0 0\nH 0 0 0.74",
        "basis_set": "sto-3g",
        "backend": chemistry_backend,
    }
    # small molecules keep the exact integrals
    small = sun.Molecule(**kwargs).integral_manager.two_body_integrals
    assert not isinstance(small, CholeskyTensor)
    # above the threshold the Cholesky vectors are stored, unless switched off
    monkeypatch.setattr(CholeskyTensor, "auto_bytes", 0.0)
    with pytest.warns(tq.TequilaWarning, match="Cholesky"):
        mol = sun.Molecule(**kwargs)
    assert isinstance(mol.integral_manager.two_body_integrals, CholeskyTensor)
    exact = sun.Molecule(**kwargs, cholesky_tolerance=False)
    assert not isinstance(exact.integral_manager.two_body_integrals, CholeskyTensor)


@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_non_square_orbital_coefficients(nature):
    # fewer orbitals than basis functions (e.g. spherical orbitals on cartesian functions): LiH with 5 of its 6 HF orbitals
    geo = "Li 0 0 0\nH 0 0 1.6"
    ref = sun.Molecule(geometry=geo, basis_set="sto-3g", backend="pyscf", nature=nature)
    small = sun.Molecule(
        geometry=geo,
        basis_set="sto-3g",
        backend="pyscf",
        nature=nature,
        active_orbitals=[1, 2, 3, 4],
    )
    im = ref.integral_manager
    C = im.orbital_coefficients[:, :5]
    mol = type(ref)(
        parameters=ref.parameters,
        transformation=ref.transformation,
        one_body_integrals=im.one_body_integrals,
        two_body_integrals=im.two_body_integrals,
        overlap_integrals=im.overlap_integrals,
        orbital_coefficients=C,
        nuclear_repulsion=im.constant_term,
    )
    assert len(mol.integral_manager.orbitals) == 5 and mol.n_orbitals == 4
    fci = small.compute_energy("fci")
    assert numpy.isclose(mol.compute_energy("fci"), fci)
    U = numpy.linalg.qr(numpy.random.default_rng(0).normal(size=(4, 4)))[0]
    assert numpy.isclose(mol.transform_orbitals(U).compute_energy("fci"), fci)
    # native orbitals: as many as orbitals, orthonormal, inside the span of C
    D = mol.use_native_orbitals().integral_manager.orbital_coefficients
    S = im.overlap_integrals
    assert D.shape == C.shape
    assert numpy.allclose(D.T @ S @ D, numpy.eye(5))
    assert numpy.allclose(C @ C.T @ S @ D, D)


@pytest.mark.skipif(condition=not HAS_PYSCF, reason="pyscf not found")
def test_cartesian_kept_by_transformations():
    # new orbitals are written in the same AOs: their order convention and cartesian d functions stay,
    # and JANPA (HAO/CLPO) refuses cartesian d functions with a clear error
    import pyscf

    from sunrise.orbital_transformations.orbital_transformation import transform

    pyscf_mol = pyscf.gto.M(
        atom="O 0 0 0; H 0 0.76 0.59; H 0 -0.76 0.59",
        basis="6-31g*",
        cart=True,
        verbose=0,
    )
    mol = sun.MoleculeFromPyscf(
        pyscf_mol, mo_coeff=pyscf.scf.RHF(pyscf_mol).run().mo_coeff
    )
    native = mol.use_native_orbitals()
    transformed, _ = transform(original=mol, modified=native, orbital_type="test")
    for m in (mol, native, transformed):
        assert m.integral_manager._basis_convention == "pyscf"
        assert m.integral_manager._cartesian is True
    for method in ("use_HAO_orbitals", "use_CLPO_orbitals"):
        with pytest.raises(ValueError, match="spherical basis functions"):
            getattr(mol, method)()
