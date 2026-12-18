import numpy as np
import pytest

import sunrise as sun


@pytest.mark.parametrize("nature", ["qubit", "fermionic"])
def test_vqd_h2(nature):
    # H2 ground state, then the doubly excited singlet (the one UpCCD reaches) via VQD, against exact diagonalization
    geometry = "H 0 0 0\nH 0 0 0.75"
    qmol = sun.Molecule(geometry=geometry, basis_set="sto-3g")
    matrix = qmol.make_hamiltonian().to_matrix()
    two_electrons = [i for i in range(len(matrix)) if i.bit_count() == 2]
    eigenvalues = np.linalg.eigvalsh(matrix[np.ix_(two_electrons, two_electrons)])
    if nature == "qubit":
        mol, H = qmol, qmol.make_hamiltonian()
    else:
        mol, H = sun.Molecule(geometry=geometry, basis_set="sto-3g", nature="f"), "H"

    U0 = mol.make_ansatz("UpCCD", label=0)
    E0 = sun.minimize(sun.excited_states.vqd_projection_method(H, U0, [], [], mol=mol))
    U0 = U0.map_variables(E0.variables)
    U1 = mol.make_ansatz("UpCCD", label=1)
    E1 = sun.minimize(
        sun.excited_states.vqd_projection_method(H, U1, [U0], [5.0], mol=mol),
        initial_values=1.0,
    )
    assert np.isclose(E0.energy, eigenvalues[0], atol=1.0e-4)
    assert np.isclose(E1.energy, eigenvalues[-1], atol=1.0e-4)
