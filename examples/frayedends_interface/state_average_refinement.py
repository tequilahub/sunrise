"""
Example: state average orbital refinement with VQD (ground + excited state) on frayedends (MADNESS) orbitals.

refine_orbitals(solver="vqd") alternates
    1. VQD finds the n_roots states one after the other in this process. After that, the energies and rdms are averaged.
    2. refinement of the MRA orbitals with these rdms (in the frayedends worker)
The circuits are either a predefined ansatz of the molecule (one per root, different variable labels)
or a user defined list of circuits / functions f(mol) -> circuit (rebuilt with the orbitals of every iteration).

Run: python state_average_refinement.py (needs pyscf and frayedends, a few minutes)
"""

import tequila as tq

import sunrise as sun
from sunrise.molecules.qubit_base.frayed_solvers import vqd

GEOMETRY = "H 0.0 0.0 0.0\nH 0.0 0.0 1.5\nH 0.0 0.0 3.0\nH 0.0 0.0 4.5"

# user defined circuits: SPA with a different graph per root, in active orbital indices (HF order: 0, 1 occupied).
# The first orbital of each edge holds the electron pair, so every graph starts from another reference:
GRAPHS = [
    [(0, 2), (1, 3)],  # root 0: HF reference
    [(0, 2), (3, 1)],  # root 1: pair 1 -> 3 excited reference
]


def spa_circuit(edges, label):
    # a function of the molecule, so the circuit is built for the orbitals of every refinement iteration
    return lambda mol: mol.make_ansatz(name="SPA", edges=edges, label=label)


def excited_initial_values(circuits):
    # the excited roots do not start at angle 0 (stationary point of the overlap penalty for the same reference)
    return {
        v: (0.0 if k == 0 else 0.1)
        for k, U in enumerate(circuits)
        for v in U.extract_variables()
    }


# HF orbitals of pyscf projected on the MRA (madness) AOs
gaussian = sun.Molecule(geometry=GEOMETRY, basis_set="sto-3g", backend="pyscf")
mol = sun.Molecule(
    geometry=GEOMETRY, basis_set="sto-3g", backend="frayedends"
).transform_orbitals(source=gaussian)

# 1. predefined circuits: mol.make_ansatz(name="UpCCGSD", label=k) for every root k
solver_kwargs = {
    "n_roots": 2,
    "ansatz": "UpCCGSD",
    # "ansatz_kwargs": [{...}, {...}],  # optional, keywords of make_ansatz per root
    "beta": 2.0,  # overlap penalty, larger than the gap to the excited state
    "initial_values": excited_initial_values(
        [mol.make_ansatz(name="UpCCGSD", label=k) for k in range(2)]
    ),
}
refined = mol.refine_orbitals(
    solver="vqd",
    solver_kwargs=solver_kwargs,
    maxiter=3,
    save_chkfile="h4_upccgsd",  # h4_upccgsd.h5 (molecule + variables), h4_upccgsd_circuit.dill
)
print("UpCCGSD VQD mean energy, projected", vqd(mol, **solver_kwargs)[0])
print("UpCCGSD VQD mean energy, refined  ", vqd(refined, **solver_kwargs)[0])

# 2. any circuit as the solver: a circuit -> VQE, a list of circuits -> state average VQD (a root per circuit)
#    the active space does not change in the refinement, so the same circuits are valid in every iteration
U = mol.make_ansatz(name="UpCCGSD")
ground = mol.refine_orbitals(solver=U, maxiter=3)

circuits = [
    mol.make_ansatz(name="SPA", edges=edges, label=k) for k, edges in enumerate(GRAPHS)
]
solver_kwargs = {"beta": 2.0, "initial_values": excited_initial_values(circuits)}
refined = mol.refine_orbitals(solver=circuits, solver_kwargs=solver_kwargs, maxiter=3)
print(
    "SPA VQD mean energy, projected",
    vqd(mol, n_roots=2, U=circuits, **solver_kwargs)[0],
)
print(
    "SPA VQD mean energy, refined  ",
    vqd(refined, n_roots=2, U=circuits, **solver_kwargs)[0],
)

# 3. circuits that depend on the orbitals: functions f(mol) -> circuit in solver_kwargs (vqe: "U", vqd: list "U")
functions = [spa_circuit(edges, label=k) for k, edges in enumerate(GRAPHS)]
mol.refine_orbitals(
    solver="vqd",
    solver_kwargs={"n_roots": 2, "U": functions, **solver_kwargs},
    maxiter=3,
)

# restart from the checkpoint of 1., the saved variables are the initial values
restart = sun.load_molecule("h4_upccgsd.h5")
# TODO: use tequila.load_variables once merged, no duplicate in sunrise
variables = sun.load_variables("h4_upccgsd.h5")
U = restart.make_ansatz(name="UpCCGSD", label=0)
E = tq.ExpectationValue(H=restart.make_hamiltonian(), U=U)
print("ground state of the checkpoint", tq.simulate(E, variables))
