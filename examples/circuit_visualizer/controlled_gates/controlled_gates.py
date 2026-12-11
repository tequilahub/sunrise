"""Draw controlled fermionic gates in the orbital view and in the spin view.

``control=`` (occupied) and ``anti_control=`` (empty) take the indices of the gate: spatial
orbitals for gates on spatial orbitals (``UR``, ``UC``, ``PairFSwap``, ``Givens``), which must be
doubly occupied (or empty), spin orbitals for the others (interleaved: ``2s`` is orbital ``s`` up,
``2s + 1`` down).
"""

import sunrise as sun
from sunrise import gates

U = sun.FCircuit()
# rotate orbitals 1 and 2 if orbital 0 is doubly occupied: a full dot
U += gates.UR(1, 2, "a", control=0)
# pair excitation 1 -> 2 if orbital 3 is empty: an open circle
U += gates.UC(1, 2, "b", anti_control=3)
# phase on 1 up if 3 down is occupied and 2 up empty: half dots, top for up, bottom for down
U += gates.Phase(2, "c", control=7, anti_control=4)
# excitation 0 up -> 2 up if 0 down is occupied: the half dot hangs on the target
U += gates.UX([(0, 4)], "d", control=1)
# swap orbitals 1 and 2 if orbital 0 is doubly occupied
U += gates.PairFSwap(1, 2, control=0)

U.export_to("controlled_orbital_view.pdf", show_spatial_orbitals=True)
U.export_to("controlled_spin_view.pdf", show_spatial_orbitals=False)
