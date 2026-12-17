import sunrise as sun

# benzene, pi space in sto-3g
geometry = """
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
mol = sun.Molecule(
    geometry=geometry,
    basis_set="sto-3g",
    active_orbitals=[16, 19, 20, 21, 22, 23],
    backend="pyscf",
).use_native_orbitals()

# the five non-crossing (Rumer) matchings on the ring 0-1-2-3-4-5
graphs = [
    [(0, 1), (2, 3), (4, 5)],  # Kekule
    [(0, 5), (1, 2), (3, 4)],  # Kekule
    [(0, 1), (2, 5), (3, 4)],
    [(0, 3), (1, 2), (4, 5)],
    [(0, 5), (1, 4), (2, 3)],
]

fci = mol.compute_energy("fci")
for iterations in (0, 1):  # read-out only, then one coordinate-descent sweep
    variables, energy, coeffs, circuits = sun.multi_spa_readout(
        mol, graphs, iterations=iterations, silent=True
    )
    print(
        f"iterations={iterations}: E = {energy:+.6f}, error = {(energy - fci) * 1e3:.3f} mEh"
    )
    print("coefficients:", coeffs.round(4))

# the same structures as pi double bonds between atoms: each graph gets its own CLPOs
atom_graphs = [[bond for bond in graph for _ in range(2)] for graph in graphs]
variables, energy, coeffs, circuits = sun.multi_spa_readout(
    mol, atom_graphs=atom_graphs, iterations=0, silent=True
)
print(f"atom graphs: E = {energy:+.6f}, error = {(energy - fci) * 1e3:.3f} mEh")
