"""Simulation of FCircuits with the fermionic or tequila backends."""

from __future__ import annotations

from copy import deepcopy

from numpy import array, ceil, zeros
from numpy.random import multinomial
from tequila import SUPPORTED_BACKENDS, QCircuit, QubitWaveFunction, TequilaException
from tequila import simulate as tq_simulate
from tequila.objective import format_variable_dictionary
from tequila.objective.objective import Variables

from sunrise.expval import pick_backend
from sunrise.fermionic_operations import FCircuit, FermionicWaveFunction
from sunrise.molecules.qubit_base import Molecule

SUPPORTED_FERMIONIC_CIRCUIT_SIMULATOR = ["fqe", "tcc", "spex", "ffsim"]
INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR = {}

try:
    from .tcc.simulate import tcc_circuit_simulator

    INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR["tcc"] = tcc_circuit_simulator
except ImportError:
    pass

try:
    from sunrise.expval.fqe.fqe_circuit_sim import fqe_circuit_simulatorU

    INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR["fqe"] = fqe_circuit_simulatorU
except ImportError:
    pass
try:
    from .spex.spex_expval import spex_circuit_simulator

    INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR["spex"] = spex_circuit_simulator
except (ImportError, AttributeError):
    pass
try:
    from .ffsim.ffsim_expval import ffsim_circuit_simulator

    INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR["ffsim"] = ffsim_circuit_simulator
except ImportError:
    pass


def simulate_fcircuit(
    U: FCircuit,
    variables: Variables | dict | None,
    backend: str | None = None,
    **kwargs,
) -> FermionicWaveFunction | QubitWaveFunction:
    """Simulate an FCircuit and return the final wavefunction.

    Parameters
    ----------
    U : FCircuit
        Circuit to simulate.
    variables : dict, optional
        Values of the circuit variables, {variable: value}.
    backend : str, optional
        "spex", "tcc", "fqe" or "ffsim" for the fermionic simulators. A tequila qubit
        simulator is selected by its name ("qulacs", "qiskit", ...), or "tequila" for the
        default one. The qubit spex, which shares its name with the fermionic one, is
        "tequila-spex" or "t-spex". If None, ``pick_backend`` chooses.
    **kwargs
        Passed on to the simulator. For tequila backends, one of ``mol``,
        ``molecule``, ``transformation`` or ``n_orb`` is needed to map the circuit
        to qubits; if none is given, the number of orbitals is guessed.
        ``samples``, ``noise`` and ``device`` are used to pick the backend if none is given;
        noise and devices need a tequila backend.
        With ``samples`` the measured counts are returned instead of the wavefunction,
        and ``initial_state`` replaces the stored initial state of ``U`` for this call.

    Returns
    -------
    FermionicWaveFunction or QubitWaveFunction
        Final state. The fermionic backends return a ``FermionicWaveFunction``: sparse with
        ``"spex"``, the CI vector of one sector with ``"ffsim"``, ``"fqe"`` and ``"tcc"``. A
        tequila backend returns a ``QubitWaveFunction``. With ``samples`` the counts of the
        determinants are returned in the same type.

    Raises
    ------
    TequilaException
        If variables are missing, the backend is unknown or not installed, or a
        fermionic backend is given noise or a device.
    """
    if variables is None:
        variables = {}
    if isinstance(U, QCircuit):
        return tq_simulate(U, variables, backend=backend, **kwargs)
    initial_state = kwargs.pop("initial_state", None)
    if initial_state is not None:
        U = deepcopy(U)
        n_orb = kwargs.get("n_orb")
        mol = kwargs.get("mol", kwargs.get("molecule"))
        if n_orb is None and mol is not None:
            n_orb = mol.n_orbitals
        if n_orb is not None:
            U.n_qubits = max(U.n_qubits, 2 * n_orb)
        U.initial_state = deepcopy(initial_state)
    variables = format_variable_dictionary(variables)
    if variables is None and not (len(U.extract_variables()) == 0):
        raise TequilaException(
            f"You called simulate for a parametrized type but forgot to pass down the variables: {U.extract_variables()}"
        )
    if backend is None:
        backend = pick_backend(
            samples=kwargs.get("samples"),
            noise=kwargs.get("noise"),
            device=kwargs.get("device"),
        )
    backend = backend.strip().lower()
    # the fermionic simulators first: tequila also has a (qubit) backend named spex, reachable as tequila-spex
    if backend in SUPPORTED_FERMIONIC_CIRCUIT_SIMULATOR:
        if backend in INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR:
            if (
                kwargs.pop("noise", None) is not None
                or kwargs.pop("device", None) is not None
            ):
                raise TequilaException(
                    f"Fermionic backend {backend} does not support noise or devices, use the tequila backend"
                )
            simulator = INSTALLED_FERMIONIC_CIRCUIT_SIMULATOR[backend]
            samples = kwargs.pop("samples", None)
            if backend == "ffsim":
                # ffsim samples its state vector itself
                return simulator(U=U, variables=variables, samples=samples, **kwargs)
            wfn = simulator(U=U, variables=variables, **kwargs)
            if samples is None:
                return wfn
            # measured counts of the determinants, only over those with an amplitude
            keys, amplitudes = zip(*wfn.raw_items())
            probabilities = abs(array(amplitudes)) ** 2
            counts = multinomial(samples, probabilities / probabilities.sum())
            return FermionicWaveFunction(
                {k: complex(c) for k, c in zip(keys, counts) if c}, wfn.n_orb, wfn.nelec
            )
        else:
            raise TequilaException(f"Backend {backend} not installed.")
    elif (
        "tequila" in backend
        or backend == "t"
        or backend.startswith("t-")
        or backend in SUPPORTED_BACKENDS
    ):  # to use the qubit spex call backend='tequila-spex' or 't-spex'
        if backend.lower() == "tequila" or backend.lower() == "t":
            backend = None
        elif "tequila-" in backend:
            backend = backend[backend.find("tequila-") + 8 :]
        elif "t-" in backend:
            backend = backend[backend.find("t-") + 2 :]
        if "mol" in kwargs:
            mol = kwargs["mol"]
            kwargs.pop("mol")
            U = U.to_qcircuit(molecule=mol)
        elif "molecule" in kwargs:
            mol = kwargs["molecule"]
            kwargs.pop("molecule")
            U = U.to_qcircuit(molecule=mol)
        elif "transformation" in kwargs:
            transformation = kwargs["transformation"]
            kwargs.pop("transformation")
            U = U.to_qcircuit(transformation=transformation)
        elif "n_orb" in kwargs:
            n_orb = kwargs["n_orb"]
            kwargs.pop("n_orb")
            mol = _generate_dummy_mol(n_orb)
            U = U.to_qcircuit(mol)
        else:
            n_orb = int(ceil((U.max_qubit() + 1) / 2))
            U = U.to_qcircuit(molecule=_generate_dummy_mol(n_orb=n_orb))
        return tq_simulate(U, backend=backend, variables=variables, **kwargs)
    else:
        raise TequilaException(f"Not recognised backed: {backend}.")


def _generate_dummy_mol(n_orb: int):
    """Return a molecule with zero integrals, only used to map FCircuits to qubits."""
    h = zeros(shape=(n_orb, n_orb))
    g = zeros(shape=(n_orb, n_orb, n_orb, n_orb))
    geo = "".join([f"H 0. 0. {i}\n" for i in range(n_orb)])
    return Molecule(
        transformation="reordered-jordan-wigner",
        geometry=geo,
        basis_set="custom",
        n_electrons=n_orb,
        nuclear_repulsion=0,
        one_body_integrals=h,
        two_body_integrals=g,
        units="a",
    )
