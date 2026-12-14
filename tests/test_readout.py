import pytest
from numpy import isclose

import sunrise as sun

BENZENE = """
C 	0.0000 	1.3970 	0.0000
C 	1.2098 	0.6985 	0.0000
C 	1.2098 	-0.6985 	0.0000
C 	0.0000 	-1.3970 	0.0000
C 	-1.2098 	-0.6985 	0.0000
C 	-1.2098 	0.6985 	0.0000
H 	0.0000 	2.4810 	0.0000
H 	2.1486 	1.2405 	0.0000
H 	2.1486 	-1.2405 	0.0000
H 	0.0000 	-2.4810 	0.0000
H 	-2.1486 	-1.2405 	0.0000
H 	-2.1486 	1.2405 	0.0000"""

# the five non-crossing (Rumer) matchings of the pi orbitals on the ring 0-1-2-3-4-5
RUMER = [
    [(0, 1), (2, 3), (4, 5)],  # Kekule
    [(0, 5), (1, 2), (3, 4)],  # Kekule
    [(0, 1), (2, 5), (3, 4)],
    [(0, 3), (1, 2), (4, 5)],
    [(0, 5), (1, 4), (2, 3)],
]


@pytest.mark.parametrize(
    "iterations, reference",
    [(0, -227.9709786158), (1, -227.9797390330)],  # read-out only, one descent sweep
)
def test_multi_spa_readout_benzene(iterations, reference):
    mol = sun.Molecule(
        geometry=BENZENE,
        basis_set="sto-3g",
        active_orbitals=[16, 19, 20, 21, 22, 23],  # pi space
        backend="pyscf",
    ).use_native_orbitals()

    variables, energy, coeffs = sun.multi_spa_readout(
        mol, RUMER, iterations=iterations, silent=True
    )

    assert len(variables) == 3 * len(RUMER)
    assert isclose(sum(coeffs**2), 1.0)
    assert energy > mol.compute_energy("fci")
    assert isclose(energy, reference, atol=1e-6)
