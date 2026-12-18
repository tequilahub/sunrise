"""Open-shell (ROHF high-spin) molecules: electron counts, rebuild paths, encodings, guards and brakets."""

import os

import pytest
import tequila as tq
from pyscf import fci

import sunrise as sun
from sunrise import gates
from sunrise.molecules.qubit_base.encodings import known_encodings

H4 = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"
OH = "O 0 0 0\nH 0 0 0.97"


@pytest.fixture(scope="module")
def h3_integrals():
    c, h, g = sun.Molecule(
        geometry="H 0 0 0\nH 0 0 1.5\nH 0 0 3.0", basis_set="sto-3g"
    ).get_integrals()
    return {"one_body_integrals": h, "two_body_integrals": g, "nuclear_repulsion": c}


@pytest.mark.parametrize(
    "n_electrons, multiplicity, electrons",
    [(3, None, (2, 1)), (3, 4, (3, 0)), (2, 3, (2, 0)), (2, None, (1, 1))],
)
def test_electrons_from_integrals(h3_integrals, n_electrons, multiplicity, electrons):
    """An odd count without multiplicity is a doublet; the FCI energy is that of the sector."""
    kwargs = {} if multiplicity is None else {"multiplicity": multiplicity}
    mol = sun.Molecule(**h3_integrals, n_electrons=n_electrons, **kwargs)
    assert (mol.n_alpha, mol.n_beta) == electrons
    # the FCI energy is the lowest eigenvalue of the Hamiltonian in the (n_alpha, n_beta) sector
    c, h, g = mol.get_integrals(ordering="chem")
    exact = fci.direct_spin1.kernel(h, g.elems, mol.n_orbitals, electrons)[0] + c
    assert mol.compute_energy("fci") == pytest.approx(exact, abs=1e-8)


def test_multiplicity_errors(h3_integrals):
    with pytest.raises(tq.TequilaException, match="does not fit"):
        sun.Molecule(geometry=H4, basis_set="sto-3g", multiplicity=2)
    with pytest.raises(tq.TequilaException, match="does not fit"):
        sun.Molecule(**h3_integrals, n_electrons=3, multiplicity=3)


@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_rebuild_keeps_singly_occupied(nature, tmp_path):
    """save/load, MoleculeFromSunrise and native orbitals keep the singly occupied orbitals."""
    mol = sun.Molecule(geometry=OH, basis_set="sto-3g", nature=nature)
    energy = mol.compute_energy("hf")
    filename = os.path.join(tmp_path, "oh.h5")
    mol.save(filename)
    for other in [
        sun.load_molecule(filename),
        sun.MoleculeFromSunrise(mol, nature="qubit"),
    ]:
        assert (other.n_alpha, other.n_beta) == (4, 3)
        assert other.compute_energy("hf") == pytest.approx(energy, abs=1e-8)
    native = mol.use_native_orbitals()
    assert (native.n_alpha, native.n_beta) == (4, 3)


@pytest.mark.parametrize("nature", ["qubit", "hybrid"])
@pytest.mark.parametrize("multiplicity", [None, 4])
def test_encodings(h3_integrals, nature, multiplicity):
    """Every encoding prepares the same reference energy, or raises if it can not hold the spin state."""
    kwargs = {} if multiplicity is None else {"multiplicity": multiplicity}
    energies = {}
    encodings = (
        known_encodings()
        if nature == "qubit"
        else sun.molecules.hybrid_base.encodings.known_encodings()
    )
    for name in encodings:
        try:
            mol = sun.Molecule(
                **h3_integrals,
                n_electrons=3,
                transformation=name,
                nature=nature,
                **kwargs,
            )
            U = mol.prepare_reference()
            energies[name] = tq.simulate(
                tq.ExpectationValue(H=mol.make_hamiltonian(), U=U)
            )
        except tq.TequilaException as e:
            assert "Kitaev" in str(e) or "Binary" in str(e)
    assert "JORDANWIGNER" in energies
    for energy in energies.values():
        assert energy == pytest.approx(energies["JORDANWIGNER"], abs=1e-10)


@pytest.mark.parametrize("nature", ["qubit", "fermionic", "hybrid"])
def test_pair_methods_raise(nature):
    mol = sun.Molecule(geometry=OH, basis_set="sto-3g", nature=nature)
    for name in ["SPA", "UpCCGSD", "UCCSD"]:
        with pytest.raises(tq.TequilaException, match="closed shell"):
            mol.make_ansatz(name, edges=[(0, 1)]) if name == "SPA" else mol.make_ansatz(
                name
            )
    with pytest.raises(tq.TequilaException, match="closed shell"):
        mol.make_hardcore_boson_hamiltonian()


def test_hybrid_singly_occupied_is_fermionic():
    mol = sun.Molecule(geometry=OH, basis_set="sto-3g", nature="hybrid", select="BBBBB")
    assert mol.select[mol.singly_occupied_orbitals[0].idx] == "F"


@pytest.mark.parametrize("backend", sorted(sun.expval.INSTALLED_FERMIONIC_BACKENDS))
def test_expectation_values(backend):
    """Open-shell molecules and kets with odd or Sz != 0 electrons agree with the tequila backend."""
    oh = sun.Molecule(geometry=OH, basis_set="sto-3g", nature="fermionic")
    h4 = sun.Molecule(geometry=H4, basis_set="sto-3g", nature="fermionic")
    H_h4 = h4.make_hamiltonian()
    body = sun.FCircuit()
    body += gates.UR(0, 1, 0.3) + gates.UR(1, 2, 0.2) + gates.UC(1, 3, 0.25)
    body += gates.FermionicExcitation([(0, 2)], 0.21) + gates.FermionicExcitation(
        [(0, 4), (3, 7)], 0.33
    )
    cases = [
        (oh.prepare_reference() + gates.UR(0, 4, 0.2), oh.make_hamiltonian(), oh),
        (sun.FCircuit(initial_state="1*|11001000>") + body, H_h4, h4),  # 2 up, 1 down
        (sun.FCircuit(initial_state="1*|10001100>") + body, H_h4, h4),  # 1 up, 2 down
    ]
    for U, H, mol in cases:
        reference = sun.simulate(
            sun.ExpectationValue(U=U, H=H, mol=mol, backend="tequila")
        )
        value = sun.simulate(sun.ExpectationValue(U=U, H=H, mol=mol, backend=backend))
        assert value == pytest.approx(reference, abs=1e-8)
    assert sun.simulate(
        sun.ExpectationValue(
            U=oh.prepare_reference(),
            H=oh.make_hamiltonian(),
            molecule=oh,
            backend=backend,
        )
    ) == pytest.approx(oh.compute_energy("hf"), abs=1e-8)
    with pytest.raises(tq.TequilaException, match="closed shell"):
        sun.ExpectationValue(U=oh.prepare_reference(), H="HCB", mol=oh, backend=backend)
