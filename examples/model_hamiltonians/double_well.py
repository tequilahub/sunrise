"""One electron in a double well, built from creation and annihilation operators."""

import sunrise as sun
from sunrise.fermionic_operations.gates import UR
from sunrise.fermionic_operations.operators import exact_energy

t, e0, e1 = 1.0, 0.0, 0.5  # hopping and the energies of the two sites
# spin orbital 2i: site i up, 2i+1: down
a, c, n = sun.annihilation_op, sun.creation_op, sun.number_op

H = sum(
    -t * (c(0 + s) * a(2 + s) + c(2 + s) * a(0 + s)) + e0 * n(0 + s) + e1 * n(2 + s)
    for s in (0, 1)
)

# the electron starts on site 0; the hopping gate UR moves it to site 1
U = sun.FCircuit(initial_state="1*|1000>") + UR(0, 1, "a")
result = sun.minimize(sun.ExpectationValue(U=U, H=H))

print(
    f"energy  circuit {result.energy:.6f}   exact {exact_energy(H, n_particles=1):.6f}"
)
