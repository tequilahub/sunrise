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

    variables, energy, coeffs, circuits = sun.multi_spa_readout(
        mol, RUMER, iterations=iterations, silent=True
    )

    assert len(variables) == 3 * len(RUMER)
    assert len(circuits) == len(RUMER)
    assert isclose(sum(coeffs**2), 1.0)
    assert energy > mol.compute_energy("fci")
    assert isclose(energy, reference, atol=1e-6)


def test_multi_spa_readout_atom_graphs():
    # the Rumer structures as pi double bonds between atoms, through CLPOs
    mol = sun.Molecule(
        geometry=BENZENE,
        basis_set="sto-3g",
        active_orbitals=[16, 19, 20, 21, 22, 23],
        backend="pyscf",
    )
    atom_graphs = [[bond for bond in graph for _ in range(2)] for graph in RUMER]

    _, energy, _, circuits = sun.multi_spa_readout(
        mol, atom_graphs=atom_graphs, iterations=0, silent=True
    )

    assert len(circuits) == len(RUMER)
    assert energy > mol.compute_energy("fci")
    assert isclose(energy, -227.9700660589, atol=1e-6)  # read-out only


def test_multi_spa_readout_graphs_or_atom_graphs():
    mol = sun.Molecule(
        geometry="H 0 0 0\nH 0 0 0.75", basis_set="sto-3g", backend="pyscf"
    )
    with pytest.raises(ValueError):
        sun.multi_spa_readout(mol)
    with pytest.raises(ValueError):
        sun.multi_spa_readout(mol, graphs=[[(0, 1)]], atom_graphs=[[(0, 1)]])
