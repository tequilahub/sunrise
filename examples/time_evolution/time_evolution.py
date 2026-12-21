"""Ground-state energy of H4 from the real-time evolution of the Hartree-Fock state.

GenericFermionicOperation(G, theta) is the gate exp(-i * theta / 2 * G), so G = H and
theta = 2 t give e^{-iHt} (atomic units). The terms of H do not commute, which is fine:
the fermionic simulators exponentiate the whole H.

Physics: Hartree-Fock is a superposition of the eigenstates of H, |HF> = sum_k c_k |k>.
Each eigenstate only picks up a phase in time, so the overlap with the initial state is

    Re <HF| e^{-iHt} |HF> = sum_k |c_k|^2 cos(E_k t).

The energies E_k are the frequencies of this signal: its Fourier transform has a peak at
each eigenstate that Hartree-Fock overlaps with, the highest one at the ground state. This
is how spectroscopy and quantum phase estimation measure energies. A longer time window
gives sharper peaks (resolution about 2 pi / t_max).
"""

import numpy as np

import sunrise as sun

mol = sun.Molecule(
    geometry="H 0 0 0\nH 0 0 1.5\nH 0 0 3\nH 0 0 4.5",
    basis_set="sto-3g",
    nature="f",
    units="a",
)
H = mol.make_hamiltonian()

# <HF| e^{-iHt} |HF>, with theta = 2t
reference = mol.prepare_reference()
U = reference + sun.gates.GenericFermionicOperation(H, "theta")
overlap = sun.Braket(bra=reference, ket=U, mol=mol, operator="I")

times = np.arange(0, 300, 0.5)
signal = [sun.simulate(overlap, {"theta": 2 * t}, backend="spex") for t in times]

# Fourier transform (with a window against ripples) on a grid of energies
energies = np.linspace(-3, 0, 3001)
spectrum = abs((signal * np.hanning(len(times))) @ np.cos(np.outer(times, energies)))

print(f"energy from the time evolution: {energies[spectrum.argmax()]:.4f}")
print(f"FCI energy:                     {mol.compute_energy('fci'):.4f}")
