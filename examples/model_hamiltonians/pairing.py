"""Reduced BCS (Richardson) pairing model, built from creation and annihilation operators.

H = sum_p eps_p n_p - g sum_pq P+_p P_q with P+_p = a+_p,up a+_p,down, 8 levels, 4 pairs.
The pairing interaction spreads the pairs over the levels around the Fermi level.
"""

import sunrise as sun
from sunrise.fermionic_operations.gates import UC
from sunrise.fermionic_operations.operators import exact_energy

M, d, g = 8, 1.0, 0.5
# spin orbital 2p: level p up, 2p+1: down
a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op

H = sum(d * p * (n(2 * p) + n(2 * p + 1)) for p in range(M))
H += sum(
    -g * c(2 * p) * c(2 * p + 1) * a(2 * q + 1) * a(2 * q)
    for p in range(M)
    for q in range(M)
)

# start: pairs in the four lowest levels, then move pairs between all levels (UpCCGD)
circuit = sun.FCircuit(initial_state="1*|1111000011110000>")
for p in range(M):
    for q in range(p + 1, M):
        circuit += UC(p, q, (p, q))

result = sun.minimize(sun.ExpectationValue(U=circuit, H=H))
pairs = [
    sun.simulate(sun.ExpectationValue(U=circuit, H=n(2 * p)), result.variables)
    for p in range(M)
]

print(
    f"energy  circuit {result.energy:.6f}   exact {exact_energy(H, n_particles=M):.6f}"
)
print("pairs per level  " + " ".join(f"{x:.3f}" for x in pairs))
