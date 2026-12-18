# expval – expectation values and optimization

Everything needed to evaluate $\langle\psi|H|\psi\rangle$ (and overlaps $\langle\phi|\psi\rangle$) for fermionic circuits, and to optimize them.

- `Braket` / `ExpectationValue` – build an objective from a molecule/Hamiltonian and one or two circuits. Simulation is delegated to a **fermionic backend**:

  | backend | notes |
  |---|---|
  | `spex` | [spex](https://github.com/tequilahub/spex) sparse simulator, installed with sunrise (default) |
  | `tcc` | [TenCirChem](https://github.com/tencent-quantum-lab/TenCirChem) |
  | `fqe` | [OpenFermion-FQE](https://github.com/quantumlib/OpenFermion-FQE) |
  | `ffsim` | [ffsim](https://github.com/qiskit-community/ffsim) dense CI vectors, gates must conserve N and S_z (operator terms changing S_z count as zero) |
  | any [tequila](https://github.com/tequilahub/tequila) simulator (`qulacs`, `qiskit`, ...) | maps to qubits and runs on that simulator; `tequila` picks tequila's default; the qubit spex is `tequila-spex` |

  spex is installed with sunrise; `pip install fqe` and `pip install ffsim` add FQE and ffsim. For TenCirChem-NG
  use our fork, `pip install git+https://github.com/davibinco/TenCirChem-NG.git`: the official installation command
  currently deploys the previous TenCirChem version, and the fork fixes [the parameter convention](https://github.com/tensorcircuit/TenCirChem-NG/pull/4)
  for consistency with the other backends, supports excitations of more than 2 electrons and the phase gates needed
  for the [sunrise/tequila gradients](https://doi.org/10.1039/D0SC06627C).
  TenCirChem only runs excitation gates: circuits with `Phase` (also inside `FSwap` and `Givens`) or `GenericFermionicOperation` gates need another backend.

- `minimize` – optimize the circuit parameters; `save_to="run"` writes the history and the final variables (load them back with `sun.Variables.load("run_variables.json")`, needs tequilahub/tequila#482).
- `optimize_orbitals` – orbital optimization around a fixed circuit, a cheap way to boost compact ansätze such as SPA ([Mizukami et al., PRR 2020](https://doi.org/10.1103/PhysRevResearch.2.033421)).
- `spa_breathing_orbitals` – SPA energy of one structure (e.g. CLPO edges) with read-out angles and optimized ("breathing") orbitals.
  No circuit is simulated: angles and orbital rotations follow from the integrals, so molecules with hundreds of orbitals
  are feasible ([example](../../../examples/spa_breathing_orbitals/cyclohexane.py), cyclohexane in cc-pVTZ). `res.molecule` and `res.variables` give the SPA circuit of the result.
- noise and devices (optional) – `noise` and `device` (with `samples`) run on a tequila
  qubit simulator. Install `pip install qiskit-aer` (recommended, picked first); `cirq` (`cirq-core cirq-google`),
  `pyquil` (with Rigetti's qvm and quilc) or `qibo` also work, picked in this order or chosen with `backend=`.
  `device=` needs `backend=` too: e.g. `device="fake_manila"` (any fake IBM device, `pip install qiskit-ibm-runtime`)
  with `backend="qiskit"`, or `device="Sycamore"` with `backend="cirq"`; `noise=FakeManilaV2()` (a device object) uses
  its noise model alone. The fake IBM devices need tequilahub/tequila#486 in a tequila release.

```python
import sunrise as sun
from openfermion import FermionOperator
from tequila.circuit.noise import BitFlip

geometry = "H 0 0 0\nH 0 0 1.5\nH 0 0 3.0\nH 0 0 4.5"
mol = sun.Molecule(geometry=geometry, basis_set="sto-3g", nature="f")
U = mol.make_ansatz("SPA", edges=[(0, 2), (1, 3)])  # starts from Hartree-Fock
HF = mol.prepare_reference()

E = sun.Braket(ket=U, mol=mol)  # <U|H|U>: the Hamiltonian is the default operator
result = sun.minimize(
    E, silent=True, backend="fqe"
)  # or "spex", "tcc", "ffsim", "qulacs"
wfn = sun.simulate(U, variables=result.variables, backend="spex")  # final wavefunction

S = sun.Braket(ket=U, bra=HF, operator="I", mol=mol)  # overlap <HF|U>
op = FermionOperator(
    "0^ 1^ 1 0", 0.5
)  # interleaved spin orbitals: 0 = orbital 0 up, 1 = orbital 0 down
T = sun.Braket(ket=U, bra=HF, operator=op, mol=mol)  # transition element <HF|op|U>
print(sun.simulate(S, variables=result.variables))  # 0.978

opt = sun.optimize_orbitals(molecule=mol, circuit=U, silent=True)
print(result.energy, opt.energy)  # -1.8637 -1.8659 (Hartree)

# the same SPA with optimized orbitals, without simulating a circuit
res = sun.spa_breathing_orbitals(mol, edges=[(0, 2), (1, 3)])
print(res.energy_start, res.energy)  # -1.8637 -1.8659

# noisy energy, needs pip install qiskit-aer
noisy = sun.simulate(E, result.variables, samples=1000, noise=BitFlip(0.01, 1))
```

**See also:** [tests](../../../tests/test_fermionic_expval.py) · [mixed qubit/fermionic tests](../../../tests/test_mixed_expval.py) · [breathing orbitals tests](../../../tests/test_spa_breathing_orbitals.py) and [example](../../../examples/spa_breathing_orbitals/cyclohexane.py)
