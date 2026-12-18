"""
MRA-PNOs and FCI orbital refinement with a frozen core, as examples/pno.py of FrayedEnds, with the sunrise interface.

sun.Molecule(backend="frayedends", n_pno=n) computes the occupied HF orbitals and n PNOs as MRA functions
(frayedends MadPNO, in a worker process). The frozen core is the one of the parameters (frozen_core=True by default).
refine_orbitals alternates FCI (here) and the refinement of the active orbitals, the core stays frozen
(restrict_to_active_space=False refines it too).

Numerical parameters:
    integral_kwargs: frayedends Integrals (truncation_tol, coulomb_lo, coulomb_eps)
    refinement_kwargs: frayedends OrbitalRefinement (same ones, BSH_lo, BSH_eps, opt_thresh, occ_thresh, ...)

Run: python pno.py (needs pyscf and frayedends; MgH2 takes a while)
"""

import time

import sunrise as sun


def solve(geometry, n_pno, name, tt=1e-6, clo=0.001, ceps=1e-6, Blo=0.001, Beps=1e-6):
    start = time.time()
    numerics = {"truncation_tol": tt, "coulomb_lo": clo, "coulomb_eps": ceps}
    mol = sun.Molecule(
        geometry=geometry,
        backend="frayedends",
        n_pno=n_pno,
        name=name,
        integral_kwargs=numerics,
    )
    print(mol)
    print(
        f"{name}: PNO FCI energy {mol.compute_energy('fci'):+2.10f}, {time.time() - start:.2f} s"
    )

    refined = mol.refine_orbitals(
        solver="fci",
        maxiter=5,
        refinement_kwargs={
            **numerics,
            "BSH_lo": Blo,
            "BSH_eps": Beps,
            "opt_thresh": 0.001,
            "occ_thresh": 0.001,
        },
    )
    print(
        f"{name}: refined FCI energy {refined.compute_energy('fci'):+2.10f}, total {time.time() - start:.2f} s"
    )
    # the MRA functions of all orbitals (core and active) as frayedends SavedFct files
    refined.save_mra_orbitals(prefix=f"{name}_orb")
    return refined


# n_pno: PNOs on top of the occupied orbitals (FrayedEnds: n_orbitals = occupied + n_pno)
test_list = [
    {"geometry": "H 0.0 0.0 0.0\nH 0.0 0.0 1.5", "n_pno": 1, "name": "H2"},
    {
        "geometry": "H 0.0 0.0 -1.5\nBe 0.0 0.0 0.0\nH 0.0 0.0 1.5",
        "n_pno": 2,
        "name": "BeH2",
        "tt": 1e-7,
        "clo": 0.0001,
        "ceps": 1e-7,
        "Blo": 0.0001,
        "Beps": 1e-7,
    },
    {
        "geometry": "Li 0.0 0.0 -1.5\nB 0.0 0.0 1.5",
        "n_pno": 2,
        "name": "LiB",
        "tt": 1e-5,
        "clo": 0.003,
        "ceps": 2e-6,
    },
    {
        "geometry": "H 0.0 1.0 -1.5\nMg 1.0 0.0 0.0\nH 0.0 1.0 1.5",
        "n_pno": 2,
        "name": "MgH2",
        "Blo": 0.005,
        "Beps": 3e-6,
    },
]

if __name__ == "__main__":
    for test in test_list:
        solve(**test)
