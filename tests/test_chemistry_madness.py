import os
import subprocess
import sys
import warnings

import numpy
import pytest
import tequila as tq

import sunrise as sun
from sunrise.molecules.qubit_base import INSTALLED_QCHEMISTRY_BACKENDS

# frayedends (needs MADNESS built from source) is tested in its own workflow, without it this module cannot be imported
pytest.importorskip("frayedends", reason="frayedends is not installed")

from sunrise.molecules.qubit_base.frayedends_interface import (
    SunriseFrayedEndsException,
    SunriseFrayedEndWarning,
)

has_pyscf = "pyscf" in INSTALLED_QCHEMISTRY_BACKENDS
has_frayedends = "frayedends" in INSTALLED_QCHEMISTRY_BACKENDS

# frayedends runs only in the frayedends worker process, check once that it starts (e.g. MRA_DATA_DIR pointing to a missing folder breaks it)
madness_error = None
if has_frayedends:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import frayedends as fe; world = fe.MadWorld(ndims=3); del world",
        ],
        capture_output=True,
        text=True,
        check=False,  # the error is reported by test_madness_runs
    )
    if proc.returncode != 0:
        madness_error = proc.stderr[-2000:]
has_madness = has_frayedends and madness_error is None


def test_madness_runs():
    # frayedends installed but madness does not start: fail here instead of skipping all madness tests silently
    # (importorskip above passed, so frayedends imports: the backend has to be registered too)
    assert has_frayedends, (
        "frayedends imports but sunrise did not register the backend, see the warning of sunrise.molecules.qubit_base"
    )
    if madness_error is not None:
        raise tq.TequilaException(
            f"frayedends is installed but madness does not start:\n{madness_error}"
        )


def test_madness_he_data():
    geomstring = "He 0.0 0.0 0.0"
    molecule = sun.Molecule(
        name="data/madness/he", geometry=geomstring, units="angstrom", n_pno="read"
    )
    H = molecule.make_hamiltonian()
    UHF = molecule.prepare_reference()
    EHF = tq.simulate(tq.ExpectationValue(H=H, U=UHF))
    assert numpy.isclose(-2.861522e00, EHF, atol=1.0e-5)
    U = molecule.make_upccgsd_ansatz()
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(method="bfgs", objective=E, initial_values=0.0, silent=True)
    print(result.energy)
    assert numpy.isclose(-2.87761809, result.energy, atol=1.0e-5)


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_frozen_core(tmp_path, monkeypatch):
    # the molecule saves {name}_pno.h5 in the cwd, keep tests/ clean
    monkeypatch.chdir(tmp_path)
    molecule = sun.chemistry.Molecule(
        geometry="Li 0.0 0.0 0.0\nLi 0.0 0.0 1.6", units="angstrom"
    )
    assert molecule.n_orbitals == 2
    assert molecule.parameters.get_number_of_core_electrons() == 4


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_full_he(tmp_path, monkeypatch):
    # the molecule saves {name}_pno.h5 in the cwd, keep tests/ clean
    monkeypatch.chdir(tmp_path)
    # relies on madness being compiled and MAD_ROOT_DIR exported
    # or pno_integrals in the path
    geomstring = "He 0.0 0.0 0.0"
    molecule = sun.Molecule(geometry=geomstring, n_pno=1, units="angstrom")
    H = molecule.make_hamiltonian()
    UHF = molecule.prepare_reference()
    EHF = tq.simulate(tq.ExpectationValue(H=H, U=UHF))
    assert numpy.isclose(-2.8616792, EHF, atol=1.0e-5)  # numerical HF limit -2.8616800
    U = molecule.make_upccgsd_ansatz()
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(method="bfgs", objective=E, initial_values=0.0, silent=True)
    assert numpy.isclose(-2.8777604, result.energy, atol=1.0e-5)
    # the next molecule reads the file, the name comes from the geometry
    read = sun.Molecule(geometry=geomstring, n_pno="read", units="angstrom")
    assert read.make_hamiltonian() == H


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_data_io(tmp_path, monkeypatch):
    # the molecule saves {name}_pno.h5 in the cwd, keep tests/ clean
    monkeypatch.chdir(tmp_path)
    # the automatic name is tested in test_madness_full_he
    sun.Molecule(
        geometry="he 0.0 0.0 0.0", datadir="1/2/3", name="asd", units="angstrom"
    )
    sun.Molecule(
        geometry="he 0.0 0.0 0.0",
        datadir="1/2/3",
        name="asd",
        n_pno="read",
        units="angstrom",
    )


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_full_li_plus(tmp_path, monkeypatch):
    # the molecule saves {name}_pno.h5 in the cwd, keep tests/ clean
    monkeypatch.chdir(tmp_path)
    # relies on madness being compiled and MAD_ROOT_DIR exported
    # or pno_integrals in the path
    geomstring = "Li 0.0 0.0 0.0"
    molecule = sun.Molecule(
        name="li+",
        geometry=geomstring,
        units="angstrom",
        n_pno=1,
        charge=1,
        frozen_core=False,
    )  # need to deactivate frozen_core, otherwise there is no active orbital
    H = molecule.make_hamiltonian()
    UHF = molecule.prepare_reference()
    EHF = tq.simulate(tq.ExpectationValue(H=H, U=UHF))
    assert numpy.isclose(-7.2364144, EHF, atol=1.0e-5)  # numerical HF limit -7.2364152
    U = molecule.make_upccgsd_ansatz()
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(method="bfgs", objective=E, initial_values=0.0, silent=True)
    assert numpy.isclose(-7.2513397, result.energy, atol=1.0e-5)


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_full_be(madness_be_frozen_core_dir, monkeypatch):
    monkeypatch.chdir(madness_be_frozen_core_dir)
    # relies on madness being compiled and MAD_ROOT_DIR exported
    # or pno_integrals in the path
    geomstring = "Be 0.0 0.0 0.0"
    molecule = sun.chemistry.Molecule(
        geometry=geomstring, units="angstrom", n_pno="read", frozen_core=True
    )
    H = molecule.make_hamiltonian()
    UHF = molecule.prepare_reference()
    EHF = tq.simulate(tq.ExpectationValue(H=H, U=UHF))
    assert numpy.isclose(
        -14.5730220, EHF, atol=1.0e-5
    )  # numerical HF limit -14.5730232
    U = molecule.make_upccgsd_ansatz()
    E = tq.ExpectationValue(H=H, U=U)
    result = tq.minimize(method="bfgs", objective=E, initial_values=0.0, silent=True)
    assert numpy.isclose(-14.614662051580321, result.energy, atol=1.0e-3)


@pytest.mark.parametrize(
    "trafo",
    [
        "BravyiKitaev",
        "JordanWigner",
        "BravyiKitaevTree",
        "ReorderedJordanWigner",
        "ReorderedBravyiKitaev",
    ],
)
def test_madness_upccgsd(trafo, madness_be_dir, monkeypatch):
    # all encodings read the PNOs of one madness calculation (as the balanced_be_*.npy files of the old interface did)
    monkeypatch.chdir(madness_be_dir)
    mol = sun.chemistry.Molecule(
        **MADNESS_ANSATZ_CASES["be"][0],
        n_pno="read",
        transformation=trafo,
    )

    H = mol.make_hardcore_boson_hamiltonian()
    oigawert = numpy.linalg.eigvalsh(H.to_matrix())[0]
    U = mol.make_upccgsd_ansatz(name="HCB-UpCCGD", direct_compiling=True)
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 3
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)

    U = mol.make_upccgsd_ansatz(name="HCB-PNO-UpCCD")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 2
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)

    H = mol.make_hamiltonian()
    oigawert = numpy.linalg.eigvalsh(H.to_matrix())[0]
    U = mol.make_upccgsd_ansatz(name="SPA-D")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 2
    variables = result.variables
    energy = tq.simulate(E, variables)
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)
    assert numpy.isclose(energy, oigawert, atol=1.0e-3)
    e3 = mol.compute_energy(method="SPA")
    assert numpy.isclose(result.energy, e3)
    e3 = mol.compute_energy(method="HCB-SPA")
    assert numpy.isclose(result.energy, e3)
    e3 = mol.compute_energy(method="SPA-UpCCD")
    assert numpy.isclose(result.energy, e3)

    U = mol.make_upccgsd_ansatz(name="SPA-UpCCSD")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 4
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, -14.60266198, atol=1.0e-3)

    U = mol.make_upccgsd_ansatz(name="SPA-UpCCGSD")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 6
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, -14.60266198, atol=1.0e-3)

    U = mol.make_upccgsd_ansatz(name="UpCCSD")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 4
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)

    U = mol.make_upccgsd_ansatz(name="UpCCGSD")
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 6
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)

    U = mol.make_upccgsd_ansatz(name="UpCCGSD", direct_compiling=False)
    E = tq.ExpectationValue(H=H, U=U)
    assert len(E.extract_variables()) == 6
    result = tq.minimize(E)
    assert numpy.isclose(result.energy, oigawert, atol=1.0e-3)


@pytest.fixture(scope="module")
def madness_be_dir(tmp_path_factory):
    # one madness calculation, the molecules of the natures read its files
    if not has_madness:
        pytest.skip("madness was not found")
    path = tmp_path_factory.mktemp("madness_be")
    cwd = os.getcwd()
    os.chdir(path)
    try:
        # PNOs need a tight MRA threshold (1e-5, also the MadWorld default)
        sun.Molecule(**MADNESS_ANSATZ_CASES["be"][0], n_pno=2, thresh=1.0e-5)
    finally:
        os.chdir(cwd)
    return path


@pytest.fixture(scope="module")
def madness_be_frozen_core_dir(tmp_path_factory):
    # one madness calculation (Be with 3 PNOs, frozen core), the tests read its file
    path = tmp_path_factory.mktemp("madness_be_frozen_core")
    cwd = os.getcwd()
    os.chdir(path)
    try:
        sun.Molecule(geometry="Be 0.0 0.0 0.0", units="angstrom", n_pno=3)
    finally:
        os.chdir(cwd)
    return path


# molecule keyword arguments, number of orbitals and number of variables of the ansatz names
MADNESS_ANSATZ_CASES = {
    "he": (
        {"name": "data/madness/he", "geometry": "He 0.0 0.0 0.0", "units": "angstrom"},
        2,
        {"SPA-D": 1, "SPA-UpCCSD": 2, "UpCCGD": 1, "UpCCGSD": 2},
    ),
    "be": (
        {
            "name": "be",
            "geometry": "Be 0.0 0.0 0.0",
            "units": "angstrom",
            "frozen_core": False,
            # maxrank = number of PNOs: both PNOs go to the 2s pair, the 1s (no PNOs) is frozen
            "pno": {"diagonal": True, "maxrank": 2},
        },
        3,
        {"SPA-D": 2, "SPA-UpCCSD": 4, "UpCCGD": 3, "UpCCGSD": 6},
    ),
}


def _ansatz_energy(mol, U):
    if isinstance(U, tq.QCircuit):
        E = tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
        return tq.minimize(E, silent=True).energy
    # fermionic circuit
    return sun.minimize(sun.Braket(molecule=mol, ket=U), silent=True).energy


@pytest.mark.parametrize("case", ["he", "be"])
@pytest.mark.parametrize(
    "nature,select",
    [("qubit", None), ("fermionic", None), ("hybrid", "F"), ("hybrid", "B")],
)
def test_madness_upccgsd_natures(case, nature, select, request, monkeypatch):
    # the PNO restricted ansatzes give the same circuits and energies in all natures
    if case == "be":
        monkeypatch.chdir(request.getfixturevalue("madness_be_dir"))
    kwargs, n_orbitals, n_variables = MADNESS_ANSATZ_CASES[case]
    kwargs = {**kwargs, "n_pno": "read"}
    reference = sun.Molecule(**kwargs)
    if select is not None:
        kwargs["select"] = select * n_orbitals
    mol = sun.Molecule(**kwargs, nature=nature)

    # the bosonic orbitals only hold electron pairs, no singles
    # seniority zero ansatzes have the same energy with the hardcore boson Hamiltonian
    names = [x for x in n_variables if select != "B" or "S" not in x.split("-")[-1]]
    energies = {}
    for name in names:
        U = mol.make_upccgsd_ansatz(name=name)
        assert len(U.extract_variables()) == n_variables[name], name
        energies[name] = _ansatz_energy(mol, U)
        reference_energy = _ansatz_energy(
            reference, reference.make_upccgsd_ansatz(name=name)
        )
        assert numpy.isclose(energies[name], reference_energy, atol=1.0e-5), name
    if case == "he" and "UpCCGSD" in energies:
        assert numpy.isclose(energies["UpCCGSD"], -2.87761809, atol=1.0e-5)

    # the excitations within the PNO pairs are the SPA
    U = mol.make_pno_upccgsd_ansatz(name="UpCCD")
    assert len(U.extract_variables()) == n_variables["SPA-D"]
    assert numpy.isclose(_ansatz_energy(mol, U), energies["SPA-D"], atol=1.0e-5)
    if select != "B":
        U = mol.make_pno_upccgsd_ansatz(name="UpCCSD")
        assert len(U.extract_variables()) == n_variables["SPA-UpCCSD"]
        assert numpy.isclose(
            _ansatz_energy(mol, U), energies["SPA-UpCCSD"], atol=1.0e-5
        )


@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_save_load(tmp_path, madness_be_frozen_core_dir, monkeypatch):
    # the PNO pair structure is saved with the molecule, it is loaded without madness files
    monkeypatch.chdir(madness_be_frozen_core_dir)
    geometry = "Be 0.0 0.0 0.0"
    molecules = {
        "qubit": sun.Molecule(
            geometry=geometry,
            n_pno="read",
            transformation="ReorderedJordanWigner",
            point_group="c2v",
        )
    }
    molecules["fermionic"] = sun.Molecule(
        geometry=geometry, n_pno="read", point_group="c2v", nature="fermionic"
    )
    molecules["hybrid"] = sun.Molecule(
        geometry=geometry,
        n_pno="read",
        point_group="c2v",
        select="FBBF",
        nature="hybrid",
    )
    for nature, mol in molecules.items():
        mol.save(str(tmp_path / f"be_{nature}.h5"))
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")

    for nature, mol in molecules.items():
        loaded = sun.load_molecule(str(tmp_path / f"be_{nature}.h5"))
        assert type(loaded) is type(mol)
        assert [(o.pair, o.occ, o.idx) for o in loaded.integral_manager.orbitals] == [
            (o.pair, o.occ, o.idx) for o in mol.integral_manager.orbitals
        ]
        assert loaded.point_group.schoenflies_label == "C2v"
        # the MRA orbitals (SavedFct bytes) and their world parameters come back unchanged
        assert mol.mra_orbitals is not None
        assert loaded.mra_orbitals == mol.mra_orbitals
        assert loaded.mra_parameters == mol.mra_parameters
        assert loaded.make_hamiltonian() == mol.make_hamiltonian()
        # the madness methods use the pair structure
        if nature == "qubit":
            assert loaded.make_spa_ansatz() == mol.make_spa_ansatz()
            assert loaded.make_upccgsd_ansatz("UpCCGSD") == mol.make_upccgsd_ansatz(
                "UpCCGSD"
            )
            assert loaded.local_qubit_map() == mol.local_qubit_map()
        else:
            assert loaded.get_spa_edges() == mol.get_spa_edges()
        if nature == "hybrid":
            assert loaded.select == mol.select


@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
def test_frayed_save_load(tmp_path, monkeypatch):
    # the MRA orbitals (SavedFct bytes) and their world parameters are saved with the molecule
    # built from integrals, so no madness worker is needed
    geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    c, h, g = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf", frozen_core=False
    ).get_integrals()
    mra_orbitals = [bytes([i, 0, 255]) * (i + 1) for i in range(h.shape[0])]
    mra_parameters = {"L": 30.0, "k": 7, "thresh": 1.0e-5}
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend="frayedends",
        one_body_integrals=h,
        two_body_integrals=g,
        nuclear_repulsion=c,
        active_orbitals=[1, 2, 3, 4, 5],
        transformation="ReorderedJordanWigner",
        mra_orbitals=mra_orbitals,
        mra_parameters=mra_parameters,
    )
    mol.save(str(tmp_path / "lih.h5"))
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path / "other")
    loaded = sun.load_molecule(str(tmp_path / "lih.h5"))

    assert type(loaded) is type(mol)
    assert loaded.mra_orbitals == mra_orbitals
    assert loaded.mra_parameters == mra_parameters
    assert [o.idx_total for o in loaded.integral_manager.active_orbitals] == [
        1,
        2,
        3,
        4,
        5,
    ]
    assert loaded.make_hamiltonian() == mol.make_hamiltonian()


@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
def test_frayed_pno_read_and_save(tmp_path, monkeypatch):
    # PNO route without madness: the worker result is faked (HF orbitals 0, 1 and two PNOs of the pair (1, 1))
    import json
    import tempfile

    from sunrise.molecules.qubit_base import frayedends_interface

    geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    c, h, g = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf", frozen_core=False
    ).get_integrals(ordering="mulliken")
    requests = []

    def fake_run_frayed(request):
        requests.append(request)
        workdir = tempfile.mkdtemp(dir=tmp_path)
        for i in range(4):
            with open(os.path.join(workdir, f"orbital_{i}"), "wb") as f:
                f.write(bytes([i]) * 5)
        with open(os.path.join(workdir, "mra_parameters.json"), "w") as f:
            json.dump({"L": 50.0, "k": 7}, f)
        return {
            "h": h[:4, :4],
            "g": g.elems[:4, :4, :4, :4],
            "nuclear_repulsion": numpy.float64(c),
            "occ": numpy.array([2.0, 2.0, 0.1, 0.05]),
            "pair": numpy.array([(0, 0), (1, 1), (1, 1), (1, 1)]),
            "workdir": workdir,
        }

    # the interface imports run_frayed at module level, patch the name it calls
    monkeypatch.setattr(frayedends_interface, "run_frayed", fake_run_frayed)
    monkeypatch.chdir(tmp_path)
    mol = sun.Molecule(
        geometry=geometry, backend="frayedends", name="lih", n_pno=2, pno={"maxrank": 2}
    )

    assert requests[0]["n_orbitals"] == 4
    assert requests[0]["madness"] == {"dft": {"charge": 0}, "pno": {"maxrank": 2}}
    # the Li 1s (no PNOs) is not active
    assert [o.idx_total for o in mol.integral_manager.active_orbitals] == [1, 2, 3]
    assert list(mol.integral_manager.active_space.reference_orbitals) == [0, 1]
    o1 = mol.integral_manager.orbitals[1]
    assert [x.idx_total for x in mol.get_pair_orbitals(o1, o1, exclude=o1)] == [2, 3]

    read = sun.Molecule(
        geometry=geometry, backend="frayedends", name="lih", n_pno="read"
    )
    assert len(requests) == 1
    assert read.make_hamiltonian() == mol.make_hamiltonian()
    assert read.mra_orbitals == mol.mra_orbitals
    assert [o.pair for o in read.integral_manager.orbitals] == [
        o.pair for o in mol.integral_manager.orbitals
    ]

    mol.save_mra_orbitals("act_SPA_orb", "orbs")
    assert sorted(os.listdir("orbs")) == [f"act_SPA_orb{i}.data" for i in range(4)]


@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.parametrize(
    "nature,select", [("qubit", None), ("fermionic", None), ("hybrid", "FFFF")]
)
def test_frayed_ansatz_natures_without_madness(nature, select):
    # frayed molecules from H4 integrals (no madness): without PNOs (as projected or refined orbitals) the ansatzes
    # of the base class, with a PNO structure (two pairs) the pair doubles of every pair, names in any case
    from sunrise.molecules.qubit_base.chemistry_tools import OrbitalData

    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    gaussian = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    c, h, g = gaussian.get_integrals()
    kwargs = dict(
        geometry=geometry,
        basis_set="sto-3g",
        backend="frayedends",
        one_body_integrals=h,
        two_body_integrals=g,
        nuclear_repulsion=c,
        nature=nature,
        **({} if select is None else {"select": select}),
    )
    mol = sun.Molecule(**kwargs)
    U = mol.make_upccgsd_ansatz("UpCCGSD")
    assert len(U.extract_variables()) == 12
    assert numpy.isclose(_ansatz_energy(mol, U), -1.909818, atol=1.0e-5)

    pairs = [
        OrbitalData(idx_total=0, pair=(0, 0), occ=2.0),
        OrbitalData(idx_total=1, pair=(1, 1), occ=2.0),
        OrbitalData(idx_total=2, pair=(0, 0), occ=0.1),
        OrbitalData(idx_total=3, pair=(1, 1), occ=0.1),
    ]
    mol = sun.Molecule(**kwargs, orbitals=pairs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fermionic: no HCB operations
        assert len(mol.make_hardcore_boson_pno_upccd_ansatz().extract_variables()) == 2
    assert len(mol.make_upccgsd_ansatz("upccgsd").extract_variables()) == 12

    removed = mol.remove_orbitals([3])  # a PNO deleted, the pair structure stays
    assert removed.n_orbitals == 3 and removed.get_spa_edges() == [(0, 2), (1,)]
    assert removed.integral_manager.one_body_integrals.shape == (3, 3)
    reference = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend="pyscf",
        active_orbitals=[0, 1, 2],
    )
    assert numpy.isclose(removed.compute_energy("fci"), reference.compute_energy("fci"))
    # active space indices by default: after freezing orbital 0, active index 2 is the total index 3
    frozen = mol.remove_orbitals([0])
    assert (
        frozen.remove_orbitals([2]).n_orbitals
        == frozen.remove_orbitals([3], use_active=False).n_orbitals
        == 2
    )
    # the frozen orbital 0 stays (core), the total index 3 is deleted
    assert [
        o.idx_total
        for o in frozen.remove_orbitals([2]).integral_manager.active_orbitals
    ] == [1, 2]
    assert numpy.isclose(
        frozen.remove_orbitals([2]).compute_energy("fci"),
        mol.remove_orbitals([0, 3]).compute_energy("fci"),
    )
    if nature == "fermionic":
        return  # no encoding
    # the encoding is rebuilt for the new orbital count
    reordered = sun.Molecule(
        **kwargs, orbitals=pairs, transformation="ReorderedJordanWigner"
    ).remove_orbitals([3])
    assert (
        reordered.transformation.n_orbitals == 3
        and reordered.transformation.name == "ReorderedJordanWigner"
    )
    assert numpy.isclose(reordered.compute_energy("fci"), removed.compute_energy("fci"))


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
def test_frayed_vqe_needs_a_circuit():
    from sunrise.molecules.qubit_base.frayed_solvers import vqd, vqe
    from sunrise.molecules.qubit_base.frayedends_interface import (
        SunriseFrayedEndsException,
    )

    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.74", basis_set="sto-3g", backend="pyscf"
    )
    with pytest.raises(SunriseFrayedEndsException, match="ansatz"):
        vqe(mol)
    # vqd: one circuit per root
    circuits = [mol.make_ansatz(name="UpCCGSD", label=k) for k in range(2)]
    with pytest.raises(SunriseFrayedEndsException, match="one circuit per root"):
        vqd(mol, n_roots=3, U=circuits)
    # vqd: the roots need their own variables (same circuit twice would merge them)
    with pytest.warns(SunriseFrayedEndWarning, match="own label"):
        vqd(mol, n_roots=2, U=[circuits[0], circuits[0]])


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.parametrize("solver", ["fci", "dmrg"])
def test_frayed_state_average_rdms(solver):
    # the state average rdms (dirac) give the mean energy of the roots
    from sunrise.molecules.qubit_base._frayed_worker import _SA_SOLVERS

    if solver == "dmrg":
        pytest.importorskip("pyblock2")
    mol = sun.Molecule(
        geometry="H 0.0 0.0 -1.5\nH 0.0 0.0 -0.5\nH 0.0 0.0 0.5\nH 0.0 0.0 1.5",
        basis_set="6-31g",
        backend="pyscf",
    )
    c, h, g = mol.get_integrals(ordering="chem")
    energies, rdm1, rdm2 = _SA_SOLVERS[solver](c, h, g.elems, mol.n_electrons, 3)
    e_rdm = (
        c
        + numpy.einsum("pq,pq", h, rdm1)
        + 0.5 * numpy.einsum("pqrs,prqs", rdm2, g.elems)
    )
    assert len(energies) == 3
    assert numpy.isclose(numpy.trace(rdm1), mol.n_electrons)
    assert numpy.isclose(e_rdm, numpy.mean(energies), atol=1.0e-8)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
def test_frayed_vqd_solver():
    # the VQD state average (refine_orbitals solver) gives the state average FCI of H2 and consistent rdms
    from sunrise.molecules.qubit_base._frayed_worker import sa_fci
    from sunrise.molecules.qubit_base.frayed_solvers import get_solver

    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.74", basis_set="sto-3g", backend="pyscf"
    )
    c, h, g = mol.get_integrals(ordering="chem")
    energies, _, _ = sa_fci(c, h, g.elems, mol.n_electrons, 2)

    # the excited root does not start at angle 0 (stationary point of the overlap penalty)
    initial_values = {
        **{
            v: 0.0 for v in mol.make_ansatz(name="UpCCGSD", label=0).extract_variables()
        },
        **{
            v: 0.1 for v in mol.make_ansatz(name="UpCCGSD", label=1).extract_variables()
        },
    }
    energy, rdm1, rdm2, _, _ = get_solver("vqd")(
        mol, n_roots=2, beta=2.0, initial_values=initial_values
    )
    e_rdm = (
        c
        + numpy.einsum("pq,pq", h, rdm1)
        + 0.5 * numpy.einsum("pqrs,prqs", rdm2, g.elems)
    )
    assert numpy.isclose(energy, numpy.mean(energies), atol=1.0e-5)
    assert numpy.isclose(e_rdm, energy, atol=1.0e-8)
    assert numpy.isclose(numpy.trace(rdm1), mol.n_electrons)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
def test_frayed_vqe_custom_circuit_and_hamiltonian():
    # refine_orbitals solvers take custom circuits (fixed or f(mol)) and hamiltonians (f(mol)), H2 UpCCGSD is exact
    from sunrise.molecules.qubit_base.frayed_solvers import get_solver, vqd, vqe

    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.74", basis_set="sto-3g", backend="pyscf"
    )
    fci = mol.compute_energy("fci")
    H = lambda m: m.make_hamiltonian()
    energy, _rdm1, _, U, variables = vqe(mol, U=mol.make_ansatz(name="UpCCGSD"), H=H)
    assert numpy.isclose(energy, fci, atol=1.0e-6)
    assert set(variables) == set(U.extract_variables())
    energy = vqe(mol, U=lambda m: m.make_ansatz(name="UpCCGSD"))[0]
    assert numpy.isclose(energy, fci, atol=1.0e-6)
    # vqd: a circuit per root, the variables of both roots come back together
    circuits = [mol.make_ansatz(name="UpCCGSD", label=k) for k in range(2)]
    initial_values = {
        **{v: 0.0 for v in circuits[0].extract_variables()},
        **{v: 0.1 for v in circuits[1].extract_variables()},
    }
    *_, Us, variables = vqd(
        mol, n_roots=2, U=circuits, H=H, beta=2.0, initial_values=initial_values
    )
    assert Us == circuits
    assert set(variables) == set(initial_values)
    # a circuit or a list of circuits as the refine_orbitals solver
    energy = get_solver(circuits[0])(mol)[0]
    assert numpy.isclose(energy, fci, atol=1.0e-6)
    *_, variables = get_solver(circuits)(mol, beta=2.0, initial_values=initial_values)
    assert set(variables) == set(initial_values)


# madness reads the AO basis files from $MRA_CHEMDATA_DIR, 6-31gss (d shell) is not installed by default
has_631gss = os.path.isfile(
    os.path.join(os.environ.get("MRA_CHEMDATA_DIR", ""), "6-31gss")
)


@pytest.mark.skipif(not has_madness, reason="madness was not found")
@pytest.mark.skipif(not has_631gss, reason="6-31gss not in $MRA_CHEMDATA_DIR")
@pytest.mark.parametrize(
    "backend,basis_set", [("pyscf", "6-31gss"), ("psi4", "6-31g**")]
)
def test_frayed_projected_hf_orbitals(backend, basis_set, tmp_path, monkeypatch):
    # gaussian HF orbitals projected on the madness AOs keep their HF energy, checks the AO order and the
    # normalization of the cartesian d functions (madness: every cartesian AO normalized to 1)
    if backend not in INSTALLED_QCHEMISTRY_BACKENDS:
        pytest.skip(f"{backend} not installed")
    monkeypatch.chdir(tmp_path)
    geometry = "O 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587"
    gaussian = sun.Molecule(
        geometry=geometry, basis_set=basis_set, backend=backend, frozen_core=False
    )
    projector = sun.Molecule(
        geometry=geometry, basis_set="6-31gss", backend="frayedends", frozen_core=False
    )
    projected = projector.transform_orbitals(source=gaussian)

    # energy of the closed shell determinant of the projected orbitals
    c, h, g = projected.get_integrals(ordering="chem")
    g, o = g.elems, projected.n_electrons // 2
    energy = (
        c
        + 2 * numpy.trace(h[:o, :o])
        + 2 * numpy.einsum("iijj", g[:o, :o, :o, :o])
        - numpy.einsum("ijji", g[:o, :o, :o, :o])
    )
    assert abs(energy - gaussian.compute_energy("hf")) < 1.0e-4


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_refine_orbitals(tmp_path, monkeypatch):
    # pyscf CLPO orbitals -> projected on the madness AOs -> refined with the SPA of the CLPO edges
    # BeH2 with frozen core: the Be 1s stays frozen, only the active orbitals are refined
    monkeypatch.chdir(tmp_path)
    geometry = "Be 0.0 0.0 0.0\nH 0.0 0.0 1.33\nH 0.0 0.0 -1.33"
    clpo, edges = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf"
    ).use_CLPO_orbitals_and_edges()
    projector = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="frayedends"
    )
    projected = projector.transform_orbitals(source=clpo)
    assert list(projected.integral_manager.active_space.frozen_reference_orbitals) == [
        0
    ]

    from sunrise.molecules.qubit_base.frayed_solvers import spa

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not converged in 1 iteration
        refined = projected.refine_orbitals(
            solver="spa", solver_kwargs={"edges": edges}, maxiter=1, silent=True
        )

    assert refined.integral_manager._orbital_type == "refined"
    assert [o.idx_total for o in refined.integral_manager.active_orbitals] == [
        o.idx_total for o in projected.integral_manager.active_orbitals
    ]
    assert list(refined.integral_manager.active_space.frozen_reference_orbitals) == [0]
    # the refinement minimizes the SPA energy, the refined orbitals are better than the minimal basis ones
    assert spa(refined, edges=edges)[0] < spa(projected, edges=edges)[0]
    assert refined.compute_energy("fci") < projected.compute_energy("fci")


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_refine_orbitals_vqd(tmp_path, monkeypatch):
    # state average refinement with the VQD solver: H2 HF orbitals projected on the madness AOs, ground + 1 excited state
    from sunrise.molecules.qubit_base._frayed_worker import sa_fci
    from sunrise.molecules.qubit_base.frayed_solvers import vqd

    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74"
    projected = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="frayedends"
    )

    # the excited root does not start at angle 0 (stationary point of the overlap penalty)
    initial_values = {
        **{
            v: 0.0
            for v in projected.make_ansatz(name="UpCCGSD", label=0).extract_variables()
        },
        **{
            v: 0.1
            for v in projected.make_ansatz(name="UpCCGSD", label=1).extract_variables()
        },
    }
    solver_kwargs = {"n_roots": 2, "beta": 2.0, "initial_values": initial_values}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not converged in 2 iterations
        refined = projected.refine_orbitals(
            solver="vqd",
            solver_kwargs=solver_kwargs,
            maxiter=2,
            silent=True,
            save_chkfile="checkpoint",
        )

    energy = vqd(refined, **solver_kwargs)[0]
    assert energy < vqd(projected, **solver_kwargs)[0]
    circuits = [projected.make_ansatz(name="UpCCGSD", label=k) for k in range(2)]
    start = (
        projected.project_orbitals()
    )  # MRA functions = orbitals, so maxiter=0 returns it unchanged
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        same = start.refine_orbitals(
            circuit=circuits,
            solver="vqd",
            solver_kwargs={"beta": 2.0, "initial_values": initial_values},
            maxiter=0,
            silent=True,
        )
    assert same is start
    # the checkpoint holds the last molecule (the refined one) with its variables, and the circuits in a dill file
    restart = sun.load_molecule("checkpoint.h5")
    # TODO: use tequila.load_variables once merged, no duplicate in sunrise
    variables = sun.load_variables("checkpoint.h5")
    assert set(variables) == set(initial_values)
    assert numpy.isclose(
        vqd(restart, **{**solver_kwargs, "initial_values": variables})[0],
        energy,
        atol=1.0e-5,
    )
    import dill

    with open("checkpoint_circuit.dill", "rb") as f:
        assert len(dill.load(f)) == 2
    # VQD stays exact for H2 with the refined orbitals
    c, h, g = refined.get_integrals(ordering="chem")
    energies, _, _ = sa_fci(c, h, g.elems, refined.n_electrons, 2)
    assert numpy.isclose(energy, numpy.mean(energies), atol=1.0e-5)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_integral_kwargs(tmp_path, monkeypatch):
    # the frayedends Integrals options of the molecule go to the molecules made from it, which can override them
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74"
    gaussian = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    projector = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="frayedends", coulomb_eps=1.0e-7
    )
    expected = {"truncation_tol": 1.0e-6, "coulomb_lo": 1.0e-3, "coulomb_eps": 1.0e-7}
    assert projector._integral_kwargs == expected
    projected = projector.transform_orbitals(source=gaussian)
    assert projected._integral_kwargs == expected
    assert projector.transform_orbitals(
        source=gaussian, truncation_tol=1.0e-7
    )._integral_kwargs == {
        **expected,
        "truncation_tol": 1.0e-7,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not converged in 1 iteration
        refined = projected.refine_orbitals(
            solver="fci",
            maxiter=1,
            silent=True,
            refinement_kwargs={"coulomb_lo": 1.0e-4},
        )
    assert refined._integral_kwargs == {**expected, "coulomb_lo": 1.0e-4}
    refined.save("refined.h5")
    assert sun.load_molecule("refined.h5")._integral_kwargs == refined._integral_kwargs


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_madness_pyscf_bridge(madness_be_dir, monkeypatch):
    monkeypatch.chdir(madness_be_dir)
    mol = sun.chemistry.Molecule(**MADNESS_ANSATZ_CASES["be"][0], n_pno="read")
    H = mol.make_hamiltonian()
    e1 = numpy.linalg.eigvalsh(H.to_matrix())[0]
    e2 = mol.compute_energy("fci")
    e3 = mol.compute_energy("ccsd")
    e4 = mol.compute_energy("ccsd(t)")
    assert numpy.isclose(e1, e2)
    # CCSD(T) and CCSD are not exact but close in this case
    # primarily testing a functioning interface and keywords here
    assert numpy.isclose(e1, e4, atol=1.0e-3)
    assert numpy.isclose(e3, e4, atol=1.0e-3)


@pytest.mark.skipif(condition=not has_pyscf, reason="pyscf not found")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
@pytest.mark.parametrize("restrict_to_hcb", [False, True])
def test_orbital_optimization(restrict_to_hcb):
    name = "data/beh2_{R}"
    R = 4.5
    n_pno = None
    if os.path.isfile(name.format(R=R) + "_pno.h5"):  # saved by the first run
        n_pno = "read"
    success = False
    for _ in range(10):
        mol = sun.Molecule(n_pno=n_pno, name=name.format(R=R))
        # the next attempts only change the random start, not the madness data
        n_pno = "read"
        U = mol.make_upccgsd_ansatz("SPA")
        if restrict_to_hcb:
            U = mol.make_upccgsd_ansatz("HCB-SPA")
        opt_mol = sun.optimize_orbitals(
            molecule=mol,
            circuit=U,
            silent=False,
            initial_guess="random_loc=0.0_scale=1.0",
            vqe_solver_arguments={"restrict_to_hcb": restrict_to_hcb},
        ).molecule
        if restrict_to_hcb:
            H = opt_mol.make_hardcore_boson_hamiltonian()
        else:
            H = opt_mol.make_hamiltonian()
        E = tq.ExpectationValue(H=H, U=U)
        result = tq.minimize(E, silent=False)
        success = numpy.isclose(result.energy, -15.562016590541667, atol=1.0e-2)
        if success:
            break
    assert success


@pytest.mark.skipif(not has_madness, reason="madness was not found")
@pytest.mark.skipif(condition=not has_pyscf, reason="pyscf not found")
def test_orbital_optimization_adapt():
    name = "data/beh2_{R}"
    R = 4.5
    n_pno = None
    if os.path.isfile(name.format(R=R) + "_pno.h5"):  # saved by the first run
        n_pno = "read"
    success = False
    for _ in range(10):
        mol = sun.Molecule(n_pno=n_pno, name=name.format(R=R))
        # the next attempts only change the random start, not the madness data
        n_pno = "read"
        U = mol.make_upccgsd_ansatz("SPA")
        operator_pool = sun.ADAPT.adapt.MolecularPool(molecule=mol, indices="UCCD")

        class AdaptWrapper:
            class ReturnWrapper:
                def __init__(self, circuit, variables, energy):
                    self.circuit = circuit
                    self.variables = variables
                    self.energy = energy

            def __init__(self, operator_pool, spa):
                self.operator_pool = operator_pool
                self.spa = spa

            def __call__(self, H, circuit, molecule, *args, **kwargs):
                solver = sun.adapt.Adapt(
                    H=H, Upre=self.spa, operator_pool=self.operator_pool, maxiter=1
                )
                result = solver(Upre=self.spa, operator_pool=self.operator_pool)
                final_circuit = self.spa + result.U
                return self.ReturnWrapper(
                    circuit=final_circuit,
                    variables=result.variables,
                    energy=result.energy,
                )

        result = sun.optimize_orbitals(
            molecule=mol,
            circuit=U,
            silent=False,
            initial_guess="random_loc=0.0_scale=1.0",
            vqe_solver=AdaptWrapper(operator_pool, U),
        )
        success = numpy.isclose(result.energy, -15.562016590541667, atol=1.0e-2)
        if success:
            break
    assert success


# TODO (2026-12-03): tests still missing, to be implemented
@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_state_average_refinement(tmp_path, monkeypatch):
    # VQD (circuits, in this process) and FCI (in the worker) state average refinement are the same algorithm:
    # H2 with UpCCGSD is exact for both roots, so they agree. Equal weights vs ground-only weights differ
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74"
    projected = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="frayedends"
    )
    circuits = [projected.make_ansatz(name="UpCCGSD", label=k) for k in range(2)]
    # the excited root does not start at angle 0 (stationary point of the overlap penalty)
    initial_values = {
        v: 0.0 if k == 0 else 0.1
        for k, U in enumerate(circuits)
        for v in U.extract_variables()
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not converged in 1 iteration
        _, fci_energies = projected.state_average_refinement(
            n_roots=2, solver="fci", maxiter=1, silent=True
        )
        _, vqd_energies = projected.state_average_refinement(
            n_roots=2,
            solver=circuits,
            solver_kwargs={"beta": 2.0, "initial_values": initial_values},
            maxiter=1,
            silent=True,
        )
        _, ground_energies = projected.state_average_refinement(
            n_roots=2,
            solver="fci",
            solver_kwargs={"weights": [1.0, 0.0]},
            maxiter=1,
            silent=True,
        )
    assert fci_energies.shape == (2, 2) and vqd_energies.shape == (2, 1)
    # before and after one refinement step
    assert numpy.allclose(vqd_energies[:, 0], fci_energies.mean(axis=1), atol=1.0e-4)
    # same orbitals in iteration 0, other rdms -> other refined orbitals
    assert numpy.allclose(ground_energies[0], fci_energies[0])
    assert not numpy.allclose(ground_energies[1], fci_energies[1], atol=1.0e-5)
    with pytest.raises(SunriseFrayedEndsException, match="one circuit per root"):
        projected.state_average_refinement(n_roots=3, solver=circuits)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_transform_orbitals_coefficients(tmp_path, monkeypatch):
    # transform_orbitals only changes the coefficients (same MRA functions), project_orbitals makes the MRA functions
    # the orbitals. The frayed use_*_orbitals run the pyscf ones and take their coefficients over, so they match the
    # pyscf molecule up to the MRA precision
    import importlib.util

    monkeypatch.chdir(tmp_path)
    geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    gaussian = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    ao = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="frayedends")
    reference = gaussian.compute_energy("fci")

    hf = ao.transform_orbitals(source=gaussian)
    assert hf.mra_orbitals == ao.mra_orbitals
    assert numpy.isclose(hf.compute_energy("fci"), reference, atol=1.0e-4)
    # a rotation of the active orbitals: other integrals, same FCI
    U = numpy.linalg.qr(numpy.random.default_rng(1).normal(size=(hf.n_orbitals,) * 2))[
        0
    ]
    rotated = hf.transform_orbitals(orbital_coefficients=U)
    assert not numpy.allclose(
        rotated.get_integrals()[1], hf.get_integrals()[1], atol=1.0e-3
    )
    assert numpy.isclose(rotated.compute_energy("fci"), reference, atol=1.0e-4)
    projected = rotated.project_orbitals()
    assert (
        projected._mra_orbitals_are_orbitals()
        and not rotated._mra_orbitals_are_orbitals()
    )
    assert numpy.isclose(projected.compute_energy("fci"), reference, atol=1.0e-4)

    methods = [
        "use_native_orbitals",
        "use_HAO_orbitals",
        "use_HAO_orbitals_and_edges",
        "use_CLPO_orbitals_and_edges",
    ]
    if importlib.util.find_spec("MEAO") is not None:
        methods.append("use_MEAO_orbitals")
    for method in methods:
        frayed, ref = getattr(hf, method)(), getattr(gaussian, method)()
        if isinstance(ref, tuple):
            (frayed, frayed_edges), (ref, ref_edges) = frayed, ref
            assert frayed_edges == ref_edges, method
        assert frayed.mra_orbitals == ao.mra_orbitals, method
        for a, b in zip(
            frayed.get_integrals(ordering="chem"), ref.get_integrals(ordering="chem")
        ):
            assert numpy.allclose(
                getattr(a, "elems", a), getattr(b, "elems", b), atol=1.0e-4
            ), method
    # inplace: same molecule and MRA functions, the orbitals of use_*_orbitals (JANPA may rotate the degenerate Li
    # px, py differently in each call: compare the sorted orbital energies <i|h|i>)
    hao = hf.use_HAO_orbitals()
    assert (
        hf.use_HAO_orbitals(inplace=True) is hf and hf.mra_orbitals == ao.mra_orbitals
    )
    assert hf.integral_manager._orbital_type == hao.integral_manager._orbital_type
    assert numpy.allclose(
        *(numpy.sort(numpy.diag(m.get_integrals()[1])) for m in (hf, hao)), atol=1.0e-6
    )


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
@pytest.mark.parametrize(
    "nature,select", [("qubit", None), ("fermionic", None), ("hybrid", "FFFFFF")]
)
def test_frayed_natures_projected_orbitals(nature, select, tmp_path, monkeypatch):
    # MADNESS-projected HF orbitals in every nature (hybrid: all fermionic) give the pyscf FCI, and the frayed
    # operations (project_orbitals, remove_orbitals) keep the nature
    monkeypatch.chdir(tmp_path)
    geometry = "Li 0.0 0.0 0.0\nH 0.0 0.0 1.6"
    gaussian = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    mol = sun.Molecule(
        geometry=geometry,
        basis_set="sto-3g",
        backend="frayedends",
        nature=nature,
        **({} if select is None else {"select": select}),
    ).transform_orbitals(source=gaussian)
    projected = mol.project_orbitals()
    assert type(projected) is type(mol) and projected._mra_orbitals_are_orbitals()
    for m in (mol, projected):
        assert numpy.isclose(
            m.compute_energy("fci"), gaussian.compute_energy("fci"), atol=1.0e-4
        )
    removed = projected.remove_orbitals([projected.n_orbitals - 1])
    assert type(removed) is type(mol) and removed.n_orbitals == projected.n_orbitals - 1


# test_frayed_natures_projected_orbitals partly overlaps test_frayed_ansatz_natures_without_madness, which already covers molecules without PNO pairs, built from integrals. The new one would only add real MADNESS-projected orbitals.


@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
def test_frayed_add_orbitals(tmp_path, monkeypatch):
    # extra MRA functions (here the 6-31g AOs) on the sto-3g orbitals: project_out keeps the orbitals so far,
    # without it all are orthonormalized together, same space so same FCI
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.74"
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="frayedends")
    extra = sun.Molecule(
        geometry=geometry, basis_set="6-31g", backend="frayedends"
    ).mra_orbitals
    new = mol.add_orbitals(extra)
    together = mol.add_orbitals(extra, project_out=False)
    assert new.n_orbitals == together.n_orbitals == 6
    assert len(new.integral_manager.active_orbitals) == 6

    def reference_energy(m):  # closed shell determinant of the first orbital
        c, h, g = m.get_integrals(ordering="chem")
        return c + 2 * h[0, 0] + g.elems[0, 0, 0, 0]

    assert abs(reference_energy(new) - mol.compute_energy("hf")) < 1.0e-5
    assert abs(new.compute_energy("fci") - together.compute_energy("fci")) < 1.0e-5
    assert new.compute_energy("fci") < mol.compute_energy("fci") - 1.0e-3


@pytest.mark.skipif(
    not has_frayedends or not has_pyscf, reason="frayedends or pyscf not installed"
)
def test_frayed_ghost_atoms(tmp_path, monkeypatch):
    # AOs on the ghost atom, no nuclear charge: as pyscf with the ghost atom, lower than without
    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.75\nghost:H 0.0 0.0 2.0"
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="frayedends")
    reference = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf")
    assert mol.n_orbitals == 3 and mol.n_electrons == 2
    assert numpy.isclose(
        mol.integral_manager.constant_term, reference.integral_manager.constant_term
    )
    assert numpy.isclose(
        mol.compute_energy("fci"), reference.compute_energy("fci"), atol=1.0e-5
    )
    assert numpy.isclose(
        mol.project_orbitals().compute_energy("fci"),
        reference.compute_energy("fci"),
        atol=1.0e-5,
    )
    # charged: H3+ (odd number of electrons of the neutral atoms, madness fails without the charge)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 0.75\nH 0.0 0.0 1.5"
    mol = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="frayedends", charge=1
    )
    reference = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf", charge=1
    )
    assert numpy.isclose(
        mol.compute_energy("fci"), reference.compute_energy("fci"), atol=1.0e-5
    )


@pytest.mark.skipif(
    not has_frayedends or not has_pyscf, reason="frayedends or pyscf not installed"
)
def test_frayed_run_spa(tmp_path, monkeypatch):
    # orbital optimization over pyscf: the result is again a frayedends molecule with its MRA functions
    from sunrise.molecules.qubit_base.frayed_solvers import spa_solve_graph

    monkeypatch.chdir(tmp_path)
    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    edges = [(0, 1), (2, 3)]
    mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="frayedends")
    result = sun.SPAFP.run_spa(mol, edges=edges, silent=True)
    assert (
        type(result.molecule) is type(mol) and result.molecule.mra_orbitals is not None
    )
    assert numpy.isclose(
        spa_solve_graph(mol=result.molecule, graph=edges)[1], result.energy, atol=1.0e-6
    )
    reference = sun.SPAFP.run_spa(
        sun.Molecule(geometry=geometry, basis_set="sto-3g", backend="pyscf"),
        edges=edges,
        silent=True,
    )
    assert numpy.isclose(result.energy, reference.energy, atol=1.0e-5)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_madness, reason="madness was not found")
def test_frayed_refine_chkfile_hcb(tmp_path, monkeypatch):
    # the arguments of sun.optimize_orbitals: checkpoint and restart, hardcore boson formulation
    monkeypatch.chdir(tmp_path)
    mol = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.75",
        basis_set="6-31g",
        backend="frayedends",
    ).project_orbitals()
    edges = [(0, 1)]
    U = mol.make_ansatz(name="HCB-SPA", edges=edges)
    open("spa_circuit.dill", "wb").close()  # an earlier run with a circuit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # not converged in 2 iterations
        refined = mol.refine_orbitals(
            solver="spa",
            solver_kwargs={"edges": edges},
            maxiter=2,
            silent=True,
            save_chkfile="spa",
        )
        # hardcore boson formulation of the refinement, the same for a seniority zero state
        hcb = mol.refine_orbitals(
            solver="spa",
            solver_kwargs={"edges": edges},
            maxiter=2,
            silent=True,
            use_hcb=True,
        )
        restarted = mol.refine_orbitals(
            solver="spa",
            solver_kwargs={"edges": edges},
            maxiter=1,
            silent=True,
            read_chkfile="spa.h5",
        )
    assert not os.path.exists("spa_circuit.dill")
    energy = refined.compute_energy("fci")
    assert numpy.isclose(hcb.compute_energy("fci"), energy, atol=1.0e-6)
    assert energy < mol.compute_energy("fci")
    # the restart refines the molecule of the checkpoint (the last one), not mol
    assert (
        restarted.compute_energy("fci")
        <= sun.load_molecule("spa.h5").compute_energy("fci") + 1.0e-6
    )
    with pytest.raises(SunriseFrayedEndsException, match="only for vqe and vqd"):
        mol.refine_orbitals(solver="fci", circuit=U)


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
def test_frayed_chkfile_solver_settings(tmp_path, monkeypatch, capsys):
    # the checkpoint keeps the solver settings: a restart without them gives the same energy. maxiter=0: only the
    # solver runs, no madness (placeholder MRA functions, the integrals of pyscf)
    from sunrise.molecules.qubit_base.frayedends_interface import (
        QuantumChemistryFrayed,
        _chkfile_solver,
    )

    monkeypatch.chdir(tmp_path)
    gaussian = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.75", basis_set="6-31g", backend="pyscf"
    )
    c, h, g = gaussian.get_integrals(ordering="mulliken")
    mol = QuantumChemistryFrayed(
        parameters=gaussian.parameters,
        one_body_integrals=h,
        two_body_integrals=g,
        nuclear_repulsion=c,
        mra_orbitals=[b"placeholder"] * gaussian.n_orbitals,
        mra_parameters={"L": 50.0, "k": 7},
    )

    def energy(**kwargs):
        # the energy refine_orbitals prints for the solver call (maxiter=0 returns the molecule only)
        capsys.readouterr()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # not converged in 0 iterations
            mol.refine_orbitals(maxiter=0, silent=False, **kwargs)
        return float(capsys.readouterr().out.split("energy")[-1].split()[0])

    edges = [
        (0, 1, 2, 3)
    ]  # more than 2 orbitals: HCB-SPA circuit with the HCB Hamiltonian
    U = mol.make_ansatz(name="HCB-SPA", edges=edges)
    reference = energy(solver="spa", solver_kwargs={"edges": edges}, save_chkfile="spa")
    assert _chkfile_solver("spa") == (
        "spa",
        {"edges": edges},
        {"refine_core": False, "use_hcb": False},
    )
    # use_hcb with an own HCB circuit: the HCB Hamiltonian (vqe defaults to the full one)
    with_circuit = energy(circuit=U, use_hcb=True, save_chkfile="circuit")
    assert _chkfile_solver("circuit") == (
        None,
        {"hcb": True},
        {"refine_core": False, "use_hcb": True},
    )
    # SPA with all four orbitals is close to FCI (two electrons), the full Hamiltonian on the HCB circuit is far off
    fci = mol.compute_energy("fci")
    for e in (
        reference,
        with_circuit,
        energy(read_chkfile="spa"),
        energy(read_chkfile="circuit"),
    ):
        assert abs(e - fci) < 1.0e-2, (e, fci)
    # given solver_kwargs override the saved ones
    assert (
        energy(read_chkfile="spa", solver_kwargs={"edges": [(0, 1)]})
        > reference + 1.0e-3
    )


@pytest.mark.skipif(not has_pyscf, reason="PySCF not installed")
@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
def test_frayed_hybrid_select_remove_add(tmp_path, monkeypatch):
    # remove_orbitals and add_orbitals of hybrid molecules keep the F/B letter of every orbital that stays, or take
    # a new select. No madness: placeholder MRA functions (they are the orbitals, no projection) and a fake worker
    import tempfile
    from unittest import mock

    from sunrise.molecules.hybrid_base.frayedends_interface import (
        QuantumChemistryFrayed as HybridFrayed,
    )
    from sunrise.molecules.qubit_base import frayedends_interface as interface

    monkeypatch.chdir(tmp_path)
    gaussian = sun.Molecule(
        geometry="H 0.0 0.0 0.0\nH 0.0 0.0 0.75", basis_set="6-31g", backend="pyscf"
    )
    c, h, g = gaussian.get_integrals(ordering="mulliken")
    mol = HybridFrayed(
        parameters=gaussian.parameters,
        one_body_integrals=h,
        two_body_integrals=g,
        nuclear_repulsion=c,
        mra_orbitals=[b"placeholder"] * gaussian.n_orbitals,
        mra_parameters={"L": 50.0, "k": 7},
        select="FBBF",
    )

    def select(m):
        return "".join(m.select.values())

    # orbital 0 is occupied (frozen, leaves the active space), 1 and 3 are virtuals (deleted)
    assert select(mol.remove_orbitals([0])) == "BBF"
    assert select(mol.remove_orbitals([0], use_active=False)) == "BBF"
    assert select(mol.remove_orbitals([1])) == "FBF"
    assert select(mol.remove_orbitals([3])) == "FBB"
    assert select(mol.remove_orbitals([1], select="FFB")) == "FFB"

    def worker(request):
        workdir = tempfile.mkdtemp()
        n = request["n_orbitals"] + request["n_extra"]
        for i in range(n):
            with open(os.path.join(workdir, f"orbital_{i}"), "wb") as f:
                f.write(b"placeholder")
        return {"h": numpy.eye(n), "g": numpy.zeros((n,) * 4), "workdir": workdir}

    with mock.patch.object(interface, "run_frayed", worker):
        assert select(mol.add_orbitals([b"a", b"b"])) == "FBBFBB"
        assert select(mol.add_orbitals([b"a", b"b"], select="FBBFFF")) == "FBBFFF"


@pytest.mark.skipif(not has_frayedends, reason="frayedends not installed")
def test_frayed_hcb_rdms():
    # pair rdms of refine_orbitals(use_hcb=True) from the full ones: as spa_rdms_bosonic for SPA (chains included)
    from sunrise.molecules.qubit_base.frayed_solvers import hcb_rdms
    from sunrise.valence_bond.fastspa import spa_rdms, spa_rdms_bosonic

    edges = [(0, 2, 4), (1, 3)]
    variables = {
        ((0, 2), "D", None): 0.3,
        ((2, 4), "D", None): -0.7,
        ((1, 3), "D", None): 1.1,
    }
    for a, b in zip(
        hcb_rdms(*spa_rdms(edges, variables, 5)), spa_rdms_bosonic(edges, variables, 5)
    ):
        assert numpy.allclose(a, b)


@pytest.mark.skipif(
    not has_frayedends or not has_pyscf, reason="frayedends or pyscf not installed"
)
def test_frayed_solvers_without_madness(monkeypatch):
    # solvers, ansatz helpers and the worker call without running madness
    from unittest import mock

    import sunrise.molecules.qubit_base._frayed_worker as worker
    import sunrise.molecules.qubit_base.frayedends_interface as interface
    from sunrise.molecules.qubit_base.chemistry_tools import OrbitalData
    from sunrise.molecules.qubit_base.frayed_solvers import fci_solver, spa, vqe

    geometry = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"
    c, h, g = sun.Molecule(
        geometry=geometry, basis_set="sto-3g", backend="pyscf"
    ).get_integrals()
    kwargs = {
        "geometry": geometry,
        "basis_set": "sto-3g",
        "backend": "frayedends",
        "one_body_integrals": h,
        "two_body_integrals": g,
        "nuclear_repulsion": c,
    }
    plain = sun.Molecule(**kwargs)
    pairs = [
        OrbitalData(idx_total=i, pair=(i % 2, i % 2), occ=2.0 if i < 2 else 0.1)
        for i in range(4)
    ]
    mol = sun.Molecule(**kwargs, orbitals=pairs)

    # HCB circuits: hardcore boson hamiltonian, same state as the fermionic pair doubles
    e_hcb, rdm1_hcb, _, _, _ = vqe(plain, ansatz="HCB-UpCCD")
    e_fer, rdm1_fer, _, _, _ = vqe(plain, ansatz="UpCCD")
    assert numpy.isclose(e_hcb, e_fer, atol=1.0e-6) and numpy.allclose(
        rdm1_hcb, rdm1_fer, atol=1.0e-4
    )
    # the singlet FCI
    assert numpy.isclose(fci_solver(plain)[0], plain.compute_energy("fci"))
    # silent is passed on (no "multiple values for silent"), circuit path of spa with a chain
    fermionic = sun.Molecule(**kwargs, nature="fermionic")
    assert spa(fermionic, edges=[(0, 2, 3), (1,)], silent=True)[
        0
    ] < fermionic.compute_energy("hf")
    # PNO ansatz only with pairs, the qubit map pair by pair
    with pytest.raises(SunriseFrayedEndsException, match="needs PNOs"):
        plain.make_pno_upccgsd_ansatz()
    assert mol.local_qubit_map() == {0: 0, 1: 1, 4: 2, 5: 3, 2: 4, 3: 5, 6: 6, 7: 7}
    assert mol.local_qubit_map(hcb=True) == {0: 0, 2: 1, 1: 2, 3: 3}

    # state average: solver names in any case go to the worker
    fake = sun.Molecule(**kwargs, mra_orbitals=[b""] * 4, mra_parameters={})
    requests = []

    def stop(request):
        requests.append(request)
        raise RuntimeError("stop")

    with (
        mock.patch.object(interface, "run_frayed", stop),
        pytest.raises(RuntimeError, match="stop"),
    ):
        fake.state_average_refinement(2, solver="FCI")
    assert requests[0]["solver"] == "fci" and requests[0]["n_roots"] == 2
    # restrict_to_active_space reaches the worker refinement, use_hcb is only for circuit solvers
    with (
        mock.patch.object(interface, "run_frayed", stop),
        pytest.raises(RuntimeError, match="stop"),
    ):
        fake.state_average_refinement(2, restrict_to_active_space=False)
    assert (
        requests[1]["solver"] == "fci"
        and requests[1]["refinement"]["refine_core"] is True
    )
    with pytest.raises(SunriseFrayedEndsException, match="only for circuit solvers"):
        fake.state_average_refinement(2, use_hcb=True)
    # circuits: state average VQD through refine_orbitals with the same arguments
    calls = []
    circuits = [mol.make_ansatz(name="UpCCD", label=k) for k in range(2)]
    with mock.patch.object(
        type(fake), "refine_orbitals", lambda self, **kw: calls.append(kw) or self
    ):
        fake.state_average_refinement(
            2, circuit=circuits, use_hcb=True, save_chkfile="x"
        )
    assert (
        calls[0]["use_hcb"]
        and calls[0]["save_chkfile"] == "x"
        # not given: refine_orbitals takes the saved one on restart, else only the active orbitals
        and calls[0]["restrict_to_active_space"] is None
        and "refine_core" not in calls[0]["refinement_kwargs"]
    )
    with pytest.raises(SunriseFrayedEndsException, match="one circuit per root"):
        fake.state_average_refinement(3, circuit=circuits)

    # an interrupted worker leaves no temporary directory
    made = []
    real_mkdtemp = worker.tempfile.mkdtemp
    monkeypatch.setattr(
        worker.tempfile,
        "mkdtemp",
        lambda **kw: made.append(real_mkdtemp(**kw)) or made[-1],
    )
    with (
        mock.patch.object(worker.subprocess, "run", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        worker.run_frayed({"task": "project"})
    assert made and not os.path.exists(made[0])
