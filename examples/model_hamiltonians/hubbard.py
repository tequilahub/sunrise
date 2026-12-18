"""Fermi-Hubbard chain, built from creation and annihilation operators.

H = -t sum_<ij>,s (a+_is a_js + h.c.) + U sum_i n_i,up n_i,down, 6 sites at half filling.
The repulsion U lowers the double occupancy of the sites from 1/4 (uncorrelated) towards 0.
"""

import sunrise as sun
from sunrise.fermionic_operations.gates import UC, UR
from sunrise.fermionic_operations.operators import exact_energy

L, t, U = 6, 1.0, 4.0
# spin orbital 2i: site i up, 2i+1: down
a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op

H = sum(
    -t * (c(2 * i + s) * a(2 * i + 2 + s) + c(2 * i + 2 + s) * a(2 * i + s))
    for i in range(L - 1)
    for s in (0, 1)
)
H += sum(U * n(2 * i) * n(2 * i + 1) for i in range(L))
double_occupancy = sum(n(2 * i) * n(2 * i + 1) for i in range(L)) * (1 / L)

# start: electron pairs on the first three sites (initial states list spin up first, then spin down)
circuit = sun.FCircuit(initial_state="1*|111000111000>")
for layer in range(3):  # move electrons (UR) and pairs (UC) between neighbouring sites
    for i in range(L - 1):
        circuit += UC(i, i + 1, ("c", layer, i)) + UR(i, i + 1, ("r", layer, i))

result = sun.minimize(sun.ExpectationValue(U=circuit, H=H), initial_values=0.1)
docc = sun.simulate(
    sun.ExpectationValue(U=circuit, H=double_occupancy), result.variables
)

exact = exact_energy(H, n_particles=L)

print(f"energy            circuit {result.energy:.5f}   exact {exact:.5f}")
print(f"double occupancy  circuit {docc:.3f}   uncorrelated 0.250")
