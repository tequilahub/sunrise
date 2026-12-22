"""Drop-in replacements for tequila's minimize, grad, simulate and compile.

They accept sunrise Objectives (built from FCircuits) and dispatch them to the
fermionic backends, falling back to tequila for everything else.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from numbers import Number
from numbers import Real as RealNumber

from numpy.random import binomial
from tequila import SUPPORTED_BACKENDS, QCircuit, QubitWaveFunction, TequilaException
from tequila import grad as tqgrad
from tequila.circuit.noise import NoiseModel
from tequila.objective import QTensor, format_variable_dictionary
from tequila.objective.objective import Objective, Variable, Variables, assign_variable
from tequila.optimizers import minimize as tminimize
from tequila.simulators.simulator_api import (
    INSTALLED_NOISE_SAMPLERS,
    INSTALLED_SAMPLERS,
)
from tequila.simulators.simulator_api import compile as tq_compile
from tequila.simulators.simulator_base import BackendCircuit

from sunrise.expval import (
    INSTALLED_FERMIONIC_BACKENDS,
    NOISE_SIMULATORS,
    SUPPORTED_FERMIONIC_BACKENDS,
    pick_backend,
)

from ..fermionic_operations import FCircuit
from .fermionic_braket import FermBraketImpl
from .simulate_circuit import simulate_fcircuit


def minimize(
    objective,
    method: str = "bfgs",
    variables: list | None = None,
    initial_values: dict | Number | Callable = 0.0,
    maxiter: int | None = None,
    silent: bool = True,
    *args,
    save_to: str | None = None,
    **kwargs,
):
    """Minimize an objective, using fermionic backends for sunrise Objectives.

    Same as ``tequila.minimize``, but if the objective contains fermionic brakets,
    gradients and objectives are compiled with a fermionic backend first. The
    backend is selected with the keyword ``fbackend`` (or ``fermionic_backend``),
    or with ``backend`` if it names an installed fermionic backend. The name of a tequila qubit
    simulator as ``backend`` (e.g. "qulacs") maps the circuit to qubits and runs it on that
    simulator. Otherwise ``pick_backend`` is used.

    Parameters
    ----------
    objective : tq.Objective
        Objective to minimize.
    method : str
        Optimization method, any of tequila's optimizers. Default is "bfgs".
    variables : list, optional
        Variables to optimize. Default is all variables of the objective.
    initial_values : dict or float or callable
        Initial values of the variables. Default is 0.0.
    maxiter : int, optional
        Maximum number of iterations.
    silent : bool
        If True, do not print optimization progress. Default is True.
    save_to : str, optional
        If given, write the history to ``save_to + "_history.txt"`` (readable table) and the
        final variables to ``save_to + "_variables.json"`` (load them with ``sun.Variables.load``).
        Needs a tequila release with tequilahub/tequila#482.
    *args, **kwargs
        Passed on to ``tequila.minimize``. ``samples``, ``noise`` and ``device`` are compiled
        into the fermionic brakets; noise and devices need a qubit simulator that supports them
        (see ``simulate``).

    Returns
    -------
    OptimizerResults
        Tequila optimization result (energy, optimal variables, history).

    Raises
    ------
    TequilaException
        If ``save_to`` is given and the installed tequila does not support it.

    See Also
    --------
    simulate : Evaluate an Objective for fixed variable values.
    grad : Gradient of an Objective.
    sunrise.optimize_orbitals : Optimize the orbitals together with the circuit.

    Notes
    -----
    With the ``"tequila"`` fermionic backend, objectives made of expectation values are mapped to
    qubits once and tequila takes the gradient of the qubit circuits. Transition elements and the
    other backends use the fermionic gradient (see ``grad``).

    Examples
    --------
    >>> E = sun.Braket(ket=U, mol=mol)
    >>> result = sun.minimize(E, silent=True)
    >>> result.energy, result.variables
    """
    if save_to is not None:
        # TODO: remove this check once tequilahub/tequila#482 is in tequila master (or in a new tequila release)
        if not hasattr(Variables, "load"):
            raise TequilaException(
                "save_to is not available yet: wait for tequilahub/tequila#482 to be released in tequila"
            )
        kwargs["save_to"] = save_to
    if kwargs.get("noise") is not None and kwargs.get("backend") in (None, "tequila"):
        # tequila itself only falls back to cirq or pyquil
        kwargs["backend"] = next(
            (b for b in NOISE_SIMULATORS if b in INSTALLED_NOISE_SAMPLERS), None
        )
    if "fbackend" in kwargs:
        fbackend = kwargs["fbackend"]
    elif "fermionic_backend" in kwargs:
        fbackend = kwargs["fermionic_backend"]
    elif "backend" in kwargs and kwargs["backend"] in INSTALLED_FERMIONIC_BACKENDS:
        fbackend = kwargs["backend"]
        if kwargs["backend"] not in SUPPORTED_BACKENDS:
            kwargs.pop("backend")
    else:
        fbackend = pick_backend(
            backend=kwargs.get("backend"),
            noise=kwargs.get("noise"),
            device=kwargs.get("device"),
        )
    if "backend" not in kwargs:
        kwargs["backend"] = None
    if (
        # pick_backend also gives "tequila" for the names of tequila qubit simulators ("qulacs", ...)
        isinstance(fbackend, str)
        and fbackend.lower() == "tequila"
        and isinstance(objective, Objective)
        # TODO: remove this check once tequilahub/tequila#489 is in tequila
        and all(
            arg.is_diagonal for arg in objective.args if isinstance(arg, FermBraketImpl)
        )
    ):
        # map the brakets to qubits once and let tequila differentiate the qubit circuits: the fermionic
        # gradient would map and compile each of its shifted brakets anew (minutes instead of seconds for BeH2)
        objective = Objective(
            args=[
                INSTALLED_FERMIONIC_BACKENDS["tequila"](arg).args[0]
                if isinstance(arg, FermBraketImpl)
                else arg
                for arg in objective.args
            ],
            transformation=objective.transformation,
        )
    if hasattr(objective, "args") and any(
        type(arg).__name__ == "FermBraketImpl" for arg in objective.args
    ):
        # samples, noise and device are compiled in here, tequila's minimize gets the compiled objectives
        compile_kwargs = {
            k: kwargs.get(k) for k in ("backend", "samples", "noise", "device")
        }
        dE = grad(objective=objective, variable=variables, args=args, kwargs=kwargs)
        dE = {g: compile(dE[g], fbackend=fbackend, **compile_kwargs) for g in dE}
        nargs = [
            compile(Objective(args=[arg]), fbackend=fbackend, **compile_kwargs)
            for arg in objective.args
        ]
        objective = Objective(args=nargs, transformation=objective.transformation)
        if kwargs.get("noise") is None and kwargs.get("device") is None:
            kwargs["backend"] = None
        return tminimize(
            *args,
            objective=objective,
            gradient=dE,
            method=method,
            variables=variables,
            initial_values=initial_values,
            maxiter=maxiter,
            silent=silent,
            **kwargs,
        )
    else:
        return tminimize(
            *args,
            objective=objective,
            method=method,
            variables=variables,
            initial_values=initial_values,
            maxiter=maxiter,
            silent=silent,
            **kwargs,
        )


def grad(
    objective: Objective | QTensor | None,
    variable: Variable = None,
    no_compile=False,
    *args,
    **kwargs,
):
    """Compute the gradient of an objective with respect to its variables.

    For objectives with fermionic brakets the gradient is built from the
    braket's own ``grad`` and not compiled here. Otherwise see ``tequila.grad``.

    Parameters
    ----------
    objective : tq.Objective or QTensor
        Objective to differentiate.
    variable : Variable or list of Variable, optional
        Variable(s) to differentiate with respect to. A list returns a dict
        {variable: gradient}.
    no_compile : bool
        If True, do not compile the circuits before differentiating. Always True
        for fermionic brakets.
    *args, **kwargs
        Passed on to ``tequila.grad``.

    Returns
    -------
    tq.Objective or dict
        Gradient Objective, or a dict mapping variables to gradient Objectives.

    Raises
    ------
    TequilaException
        If an empty list of variables is given.

    See Also
    --------
    simulate : Evaluate the gradient Objective.
    minimize : Optimize the variables of an Objective.

    Examples
    --------
    >>> E = sun.Braket(ket=U, mol=mol)
    >>> dE = sun.grad(E, "a")  # gradient Objective w.r.t. variable "a"
    >>> sun.simulate(dE, variables={"a": 0.1})
    """
    if isinstance(variable, (list, tuple)):
        if len(variable) == 0:
            raise TequilaException("Error in gradient: Objective has no variables")
        return {
            assign_variable(k): grad(objective, k, no_compile, *args, **kwargs)
            for k in variable
        }

    if hasattr(objective, "args") and any(
        type(arg).__name__ == "FermBraketImpl" for arg in objective.args
    ):
        return tqgrad(
            *args, objective=objective, variable=variable, no_compile=True, **kwargs
        )
    else:
        return tqgrad(
            *args,
            objective=objective,
            variable=variable,
            no_compile=no_compile,
            **kwargs,
        )


def simulate(
    objective: FCircuit | Objective | QCircuit | QTensor,
    variables: dict[Variable | Hashable, RealNumber] | None = None,
    samples: int | None = None,
    backend: str | None = None,
    noise: NoiseModel | None = None,
    device: str | None = None,
    initial_state: int | QubitWaveFunction | None = None,
    *args,
    **kwargs,
) -> RealNumber | QubitWaveFunction | None:
    """Simulate an objective or circuit.

    Same as ``tequila.simulate`` but also accepts sunrise ``FCircuit`` and
    Objectives containing fermionic brakets.

    Parameters
    ----------
    objective : FCircuit or Objective or QCircuit or QTensor
        Object to simulate.
    variables : dict, optional
        Values of the variables, with tequila Variables or hashable names as keys.
    samples : int, optional
        Number of samples. If None, the exact wavefunction/expectation is computed.
        Needed with ``noise`` or ``device``.
    backend : str, optional
        Backend name: a fermionic backend ("spex", "tcc", "fqe", "ffsim") or a tequila qubit
        simulator ("qulacs", "qiskit", ...). If None, it is chosen automatically. "spex" is both:
        it selects the fermionic spex, and the qubit spex is "tequila-spex".
    noise : NoiseModel, optional
        Tequila noise model (``tequila.circuit.noise``). Simulated on a qubit simulator that
        supports noise: ``backend``, or if None the first installed of ``NOISE_SIMULATORS``
        (qiskit needs ``pip install qiskit-aer``). The fermionic backends raise an error.
    device : optional
        Device on which (or in emulation of which) to sample. Needs ``samples`` and ``backend``,
        e.g. a fake IBM device ("fake_manila", needs qiskit-ibm-runtime and tequilahub/tequila#486
        in a tequila release) with ``backend="qiskit"``, or "Sycamore" with ``backend="cirq"``.
    initial_state : int or QubitWaveFunction, optional
        Initial state of the circuit. If None, an FCircuit keeps its stored initial state
        and other circuits start from 0.
    *args, **kwargs
        Passed on to the backend. ``read_out_qubits`` (list of int) selects the
        measured qubits for sampled QCircuit simulations.

    Returns
    -------
    float or QubitWaveFunction
        Result of the simulation. A list of objectives returns a list of results. The
        wavefunction of an FCircuit is a ``FermionicWaveFunction`` with every fermionic
        backend, and a ``QubitWaveFunction`` with a tequila backend.

    Raises
    ------
    TequilaException
        If the objective is parametrized and no variables are passed.

    See Also
    --------
    minimize : Optimize the variables of an Objective.
    grad : Gradient of an Objective.

    Examples
    --------
    >>> E = sun.Braket(ket=U, mol=mol)
    >>> energy = sun.simulate(E, variables={"a": 0.1}, backend="spex")
    """

    variables = format_variable_dictionary(variables)
    if noise is not None and backend in (None, "tequila"):
        # tequila itself only falls back to cirq or pyquil
        backend = next(
            (b for b in NOISE_SIMULATORS if b in INSTALLED_NOISE_SAMPLERS), None
        )

    if isinstance(objective, list):
        return [
            simulate(
                op,
                variables,
                samples,
                backend,
                noise,
                device,
                initial_state,
                *args,
                **kwargs,
            )
            for op in objective
        ]
    if variables is None and not (len(objective.extract_variables()) == 0):
        raise TequilaException(
            f"You called simulate for a parametrized type but forgot to pass down the variables: {objective.extract_variables()}"
        )

    if isinstance(objective, FCircuit):
        return simulate_fcircuit(
            *args,
            U=objective,
            variables=variables,
            backend=backend,
            samples=samples,
            noise=noise,
            device=device,
            initial_state=initial_state,
            **kwargs,
        )

    compiled_objective = compile(
        *args,
        objective=objective,
        samples=samples,
        variables=variables,
        backend=backend,
        noise=noise,
        device=device,
        **kwargs,
    )
    return compiled_objective(
        *args,
        variables=variables,
        samples=samples,
        initial_state=0 if initial_state is None else initial_state,
        **kwargs,
    )


def compile(
    objective: Objective | QCircuit | QTensor | FCircuit,
    variables: dict[Variable | Hashable, RealNumber] | None = None,
    samples: int | None = None,
    simulate_density: bool = False,
    backend: str | None = None,
    noise: NoiseModel | None = None,
    device: str | None = None,
    *args,
    **kwargs,
) -> BackendCircuit | Objective | None:
    """Compile an objective or circuit for a backend.

    Same as ``tequila.compile``, but fermionic brakets inside Objectives are
    compiled with a fermionic backend (see ``pick_backend``). Select it with the
    keyword ``fbackend`` or by passing its name as ``backend``; the name of a tequila qubit
    simulator as ``backend`` maps the brakets to qubits and compiles them for that simulator.
    An ``FCircuit`` is returned unchanged, since fermionic backends do not compile circuits.

    Parameters
    ----------
    objective : Objective or QCircuit or QTensor or FCircuit
        Object to compile.
    variables : dict, optional
        Values of the variables.
    samples : int, optional
        Number of samples. If None, the exact wavefunction is simulated.
    simulate_density : bool
        Passed on to tequila's compile. Default is False.
    backend : str, optional
        Backend name: a fermionic backend or a tequila qubit simulator. If None, it is chosen
        automatically.
    noise : NoiseModel, optional
        Noise model to apply. Needs ``samples`` and a tequila qubit simulator.
    device : optional
        Device on which (or in emulation of which) to sample. Needs ``samples`` and a
        tequila qubit simulator.
    *args, **kwargs
        Passed on to tequila's compile.

    Returns
    -------
    BackendCircuit or Objective or FCircuit
        The compiled object.
    """

    fbackend = None
    if "fbackend" in kwargs:
        fbackend = kwargs["fbackend"]
        kwargs.pop("fbackend")
    if isinstance(fbackend, str):
        fbackend = fbackend.lower()
    if isinstance(backend, str):
        backend = backend.lower()
    if backend in SUPPORTED_FERMIONIC_BACKENDS:
        if fbackend is None:
            fbackend = backend
        if backend not in SUPPORTED_BACKENDS or (
            samples is not None and backend not in INSTALLED_SAMPLERS
        ):
            # the qubit part goes to the default of tequila (tequila's spex can't sample)
            backend = None
    fbackend = pick_backend(
        backend=fbackend or backend, samples=samples, noise=noise, device=device
    )
    if isinstance(objective, QTensor):
        # compile every element, as tequila does
        compiled = [
            compile(
                o,
                variables=variables,
                samples=samples,
                simulate_density=simulate_density,
                backend=backend,
                noise=noise,
                device=device,
                fbackend=fbackend,
                **kwargs,
            )
            for o in objective.flatten()
        ]
        return QTensor(objective_list=compiled, shape=objective.shape)
    if isinstance(objective, FCircuit):
        return objective  # Currently there is not FCircuit compilation since the fermionic backends work with lists of operations instead of actual qcircuit compilation

    if isinstance(objective, Objective):
        argsets = objective.argsets
        compiled_sets = []
        for argset in argsets:
            compiled_args = []
            # avoid double compilations
            expectationvalues = {}
            for arg in argset:
                if type(arg).__name__ == "FermBraketImpl":
                    if id(arg) not in expectationvalues:
                        if samples is not None and fbackend != "tequila":
                            compiled_expval = SampledBraket(arg, backend=fbackend)
                        else:
                            compiled_expval = compile_fexpval(
                                *args, objective=arg, backend=fbackend, **kwargs
                            )
                        if fbackend == "tequila":
                            compiled_expval = tq_compile(
                                *args,
                                objective=compiled_expval,
                                variables=variables,
                                samples=samples,
                                simulate_density=simulate_density,
                                backend=backend,
                                noise=noise,
                                device=device,
                                **kwargs,
                            ).args[0]
                        expectationvalues[id(arg)] = compiled_expval
                    else:
                        compiled_expval = expectationvalues[id(arg)]
                    compiled_args.append(compiled_expval)
                else:
                    compiled_args.append(arg)
            compiled_sets.append(compiled_args)
        objective = type(objective)(
            args=compiled_sets[0], transformation=objective.transformation
        )
    res = tq_compile(
        *args,
        objective=objective,
        variables=variables,
        samples=samples,
        simulate_density=simulate_density,
        backend=backend,
        noise=noise,
        device=device,
        **kwargs,
    )
    return res


def compile_fexpval(
    objective=None, backend: str | None = None, *args, **kwargs
):  # Variables not passed since already inside FermBraketImpl
    """Compile a fermionic braket with the chosen fermionic backend.

    Parameters
    ----------
    objective : FermBraketImpl
        Braket to compile. Variables are already stored inside it.
    backend : str
        Name of an installed fermionic backend.
    *args, **kwargs
        Passed on to the backend braket class.

    Raises
    ------
    ImportError
        If the backend is not installed.
    """
    if backend.lower() in INSTALLED_FERMIONIC_BACKENDS:
        return INSTALLED_FERMIONIC_BACKENDS[backend.lower()](objective, *args, **kwargs)
    else:
        raise ImportError(f"Fermionic backend not recognised {backend}")


class SampledBraket:
    """Braket of a fermionic backend estimated from measurements.

    Each Pauli string of the operator (Jordan-Wigner, up-then-down, as in the tequila backend) is
    measured ``samples`` times on the wavefunctions of the fermionic circuit simulator.

    Parameters
    ----------
    braket : FermBraketImpl
        Braket to estimate.
    backend : str
        Name of the fermionic circuit simulator.
    """

    def __init__(self, braket: FermBraketImpl, backend: str):
        self.braket = braket
        self.backend = backend
        # the qubit operator of the tequila backend
        operator_only = FermBraketImpl(
            ket=FCircuit(), operator=braket.operator, molecule=braket.molecule
        )
        self.H = INSTALLED_FERMIONIC_BACKENDS["tequila"](operator_only).args[0].H[0]

    def extract_variables(self) -> list:
        return self.braket.extract_variables()

    def __call__(self, variables=None, samples: int | None = None, *args, **kwargs):
        n_orb = self.braket.molecule.n_orbitals
        ket = simulate_fcircuit(
            U=self.braket.ket, variables=variables, backend=self.backend, n_orb=n_orb
        )
        bra = ket
        if self.braket.bra is not None:
            bra = simulate_fcircuit(
                U=self.braket.bra,
                variables=variables,
                backend=self.backend,
                n_orb=n_orb,
            )
        result = 0.0
        for ps in self.H.paulistrings:
            # a measurement gives +1 with probability (1 + Re<bra|P|ket>)/2
            p = (1 + bra.inner(ket.apply_paulistring(ps.naked())).real) / 2
            p = min(max(p, 0.0), 1.0)
            result += ps.coeff * (2 * binomial(samples, p) / samples - 1)
        return float(result.real)
