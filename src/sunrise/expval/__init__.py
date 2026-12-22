"""Fermionic expectation values, overlaps and brakets built from FCircuits.

Entry points are Braket, ExpectationValue, Overlap and Fidelity, which return
tequila Objectives that are evaluated by one of the fermionic backends
("spex", "tcc", "fqe", "ffsim") or by the tequila qubit simulators.
"""

from __future__ import annotations

from openfermion import count_qubits
from openfermion.ops.operators.fermion_operator import FermionOperator
from tequila import SUPPORTED_BACKENDS, Objective, QCircuit, QTensor, TequilaException
from tequila import BraKet as tq_BraKet
from tequila import ExpectationValue as tq_ExpectationValue
from tequila import Fidelity as tq_Fidelity
from tequila.objective.objective import identity
from tequila.simulators.simulator_api import INSTALLED_NOISE_SAMPLERS

from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase

from .fermionic_braket import FermBraketImpl

# in order of preference when no backend is chosen: spex is sunrise's own simulator
SUPPORTED_FERMIONIC_BACKENDS = ["spex", "tcc", "fqe", "ffsim", "tequila"]
INSTALLED_FERMIONIC_BACKENDS = {}
# tequila qubit simulators that apply noise, in order of preference (qulacs > 0.5 drops it)
NOISE_SIMULATORS = ["qiskit", "cirq", "pyquil", "qibo"]

try:
    from .tcc.tcc_expval import TCCBraket

    INSTALLED_FERMIONIC_BACKENDS["tcc"] = TCCBraket
except ImportError:
    pass

try:
    from .fqe.fqe_expval import FQEBraKet

    INSTALLED_FERMIONIC_BACKENDS["fqe"] = FQEBraKet
except ImportError:
    pass
try:
    from .spex.spex_expval import SpexExpval

    INSTALLED_FERMIONIC_BACKENDS["spex"] = SpexExpval
except (ImportError, AttributeError):
    pass
try:
    from .ffsim.ffsim_expval import FFS_EXPVAL

    INSTALLED_FERMIONIC_BACKENDS["ffsim"] = FFS_EXPVAL
except ImportError:
    pass

from .tequila_expval import TequilaBraket

INSTALLED_FERMIONIC_BACKENDS["tequila"] = TequilaBraket


def show_available_modules():
    """Print the names of the fermionic backends installed on this system."""
    print("Available Fermionic Modules:")
    for k in INSTALLED_FERMIONIC_BACKENDS:
        print(k)


def show_supported_modules():
    """Print the names of the supported fermionic backends."""
    print(SUPPORTED_FERMIONIC_BACKENDS)


def pick_backend(
    backend: str | None = None, samples: int | None = None, noise=None, device=None
) -> str:
    """Choose or verify a fermionic backend.

    Every fermionic backend supports sampling. Only the "tequila" backend, which simulates through the
    tequila qubit simulators, supports noise and devices.

    The name of a tequila qubit simulator ("qulacs", "qiskit", "cirq", ...) selects the "tequila"
    backend, so the simulator is chosen by its own name. "spex" is also a qubit simulator of tequila:
    it selects the fermionic spex.

    Parameters
    ----------
    backend : str, optional
        Backend to verify: a fermionic backend, "tequila" or the name of a tequila qubit simulator.
        If None, the first installed backend in ``SUPPORTED_FERMIONIC_BACKENDS`` is chosen,
        or "tequila" if noise or a device is given.
    samples : int, optional
        Number of measurements.
    noise : str or NoiseModel, optional
        If given, only the tequila backend is accepted.
    device : optional
        If given, only the tequila backend is accepted.

    Returns
    -------
    str
        Name of the chosen (or verified) fermionic backend, "tequila" for a tequila qubit simulator.

    Raises
    ------
    TequilaException
        If no backend is installed, the requested one is unknown, not installed,
        or cannot handle noise or devices, or if noise is given and no tequila
        simulator in ``NOISE_SIMULATORS`` is installed.

    Notes
    -----
    Noise models and devices act on qubit gates, while the fermionic backends apply
    whole fermionic excitations. Noisy and device simulations therefore map the
    FCircuit to a qubit circuit and run on a tequila simulator from ``NOISE_SIMULATORS``
    (qiskit with qiskit-aer first); tequila drops the noise for qulacs newer than 0.5.

    Examples
    --------
    >>> sun.pick_backend()  # name of the default fermionic backend
    >>> sun.pick_backend("qulacs")  # "tequila", simulated on the qulacs qubit simulator
    """

    if len(INSTALLED_FERMIONIC_BACKENDS) == 0:
        raise TequilaException("No fermionic backends installed on your system")

    # noise models and devices act on qubit gates, the fermionic backends apply whole excitations
    needs_tequila = noise is not None or device is not None
    if noise is not None and not any(
        b in INSTALLED_NOISE_SAMPLERS for b in NOISE_SIMULATORS
    ):
        raise TequilaException(
            "Noise needs a tequila simulator that supports it: pip install qiskit-aer "
            f"(or one of {NOISE_SIMULATORS}, see tq.show_available_simulators())"
        )

    if backend is None:
        if needs_tequila:
            return "tequila"
        for f in SUPPORTED_FERMIONIC_BACKENDS:
            if f in INSTALLED_FERMIONIC_BACKENDS:
                return f

    if hasattr(backend, "lower"):
        backend = backend.lower()

    if backend in SUPPORTED_BACKENDS and backend not in SUPPORTED_FERMIONIC_BACKENDS:
        backend = "tequila"

    if backend not in SUPPORTED_FERMIONIC_BACKENDS:
        raise TequilaException(f"Fermionic backend {backend} not supported")
    elif backend not in INSTALLED_FERMIONIC_BACKENDS:
        raise TequilaException(f"Fermionic backend {backend} not installed")
    elif needs_tequila and backend != "tequila":
        raise TequilaException(
            f"Fermionic backend {backend} does not support noise or devices, use the tequila backend"
        )

    return backend


def Fidelity(
    ket: FCircuit,
    bra: FCircuit,
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
) -> Objective:
    r"""Create an Objective for the fidelity :math:`|\langle bra|ket \rangle|^2`.

    The fidelity is symmetric, so it does not matter which circuit is bra and
    which is ket.

    Parameters
    ----------
    ket : FCircuit or tq.QCircuit
        Circuit preparing the first state.
    bra : FCircuit or tq.QCircuit
        Circuit preparing the second state.
    mol : QuantumChemistryBase, optional
        Molecule providing the number of orbitals and electrons if they cannot be
        inferred from the circuits.
    *args, **kwargs
        Passed on to ``Braket``.

    Returns
    -------
    tq.Objective
        Objective evaluating to the fidelity of the two states.

    See Also
    --------
    Overlap : Overlap <bra|ket> itself.
    Braket : General overlap, expectation value or transition element.

    Examples
    --------
    >>> F = sun.Fidelity(ket=U1, bra=U2)  # |<U2|U1>|^2
    >>> sun.simulate(F, variables=variables)
    """
    if isinstance(ket, QCircuit):
        # qubit circuits: the tequila fidelity (one expectation value instead of the complex braket)
        return tq_Fidelity(*args, bra=bra, ket=ket, **kwargs)
    return Objective(
        args=[
            Braket(*args, ket=ket, bra=bra, molecule=mol, operator="I", **kwargs).args[
                0
            ]
        ],
        transformation=lambda x: abs(x) ** 2,
    )


def Overlap(
    ket: FCircuit,
    bra: FCircuit,
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
) -> Objective:
    r"""Create an Objective for the overlap :math:`\langle bra|ket \rangle`.

    Parameters
    ----------
    ket : FCircuit or tq.QCircuit
        Circuit preparing the ket state.
    bra : FCircuit or tq.QCircuit
        Circuit preparing the bra state.
    mol : QuantumChemistryBase, optional
        Molecule providing the number of orbitals and electrons if they cannot be
        inferred from the circuits.
    *args, **kwargs
        Passed on to ``Braket``.

    Returns
    -------
    tq.Objective
        Objective evaluating to the overlap of the two states.

    See Also
    --------
    Braket : General overlap, expectation value or transition element.
    Fidelity : Squared overlap ``|<bra|ket>|^2``.

    Examples
    --------
    >>> S = sun.Overlap(ket=U1, bra=U2)  # <U2|U1>
    >>> sun.simulate(S, variables=variables)
    """
    return Braket(*args, ket=ket, bra=bra, operator="I", mol=mol, **kwargs)


def Braket(
    ket: FCircuit,
    bra: FCircuit | None = None,
    operator: str | list[FermionOperator] | FermionOperator | None = None,
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
) -> Objective | QTensor:
    """Create an Objective for an overlap, expectation value or transition element.

    The result depends on which arguments are given:

    - only ``ket``: overlap of the state with itself (1);
    - ``ket`` and ``bra``: overlap between the two states;
    - ``ket`` and ``operator``: expectation value of the operator;
    - ``ket``, ``bra`` and ``operator``: transition element of the operator.

    Tequila qubit circuits (``tq.QCircuit``) give the tequila objectives, with "H" the qubit
    Hamiltonian of ``mol``.

    Parameters
    ----------
    ket : FCircuit or tq.QCircuit
        Circuit preparing the ket state.
    bra : FCircuit or tq.QCircuit, optional
        Circuit preparing the bra state. If None, the ket is used as bra.
    operator : str or FermionOperator or list of FermionOperator, optional
        Operator to evaluate. A string is one of "H" (molecular Hamiltonian),
        "HCB" (hard-core boson Hamiltonian), "I" (identity) or a tequila
        Pauli string. If None, it defaults to "H" when ``mol`` is given. A list
        returns a QTensor of Objectives, one per operator.
    mol : QuantumChemistryBase, optional
        Sunrise molecule providing the integrals and number of electrons.
        May also be passed as the keyword ``molecule``. Not needed for a fermionic ``operator``
        and an ``FCircuit`` ket with an ``initial_state``: the numbers of orbitals and electrons
        then come from the operator and the circuits.
    shape : tuple, optional
        Keyword argument, shape of the QTensor for a list of operators. Default is ``(len(operator),)``.
    *args, **kwargs
        Passed on to the backend braket.

    Returns
    -------
    tq.Objective or tq.QTensor
        Objective to be compiled or simulated with ``sunrise.simulate`` or
        ``sunrise.minimize``.

    Raises
    ------
    TequilaException
        If both ``mol`` and ``molecule`` are passed, or without ``mol`` a fermionic ``operator``
        is given and the ket has no ``initial_state``.

    See Also
    --------
    ExpectationValue : Expectation value <U|H|U> of a single circuit.
    Overlap : Overlap <bra|ket> of two circuits, without an operator.
    Fidelity : Squared overlap ``|<bra|ket>|^2`` of two circuits.
    sunrise.simulate : Evaluate the returned Objective for given variable values.

    Examples
    --------
    >>> E = sun.Braket(ket=U, mol=mol)  # energy <U|H|U>
    >>> H12 = sun.Braket(ket=U1, bra=U2, mol=mol)  # transition element <U2|H|U1>
    >>> S12 = sun.Braket(ket=U1, bra=U2, mol=mol, operator="I")  # overlap <U2|U1>
    >>> energy = sun.simulate(E, variables={"a": 0.1})
    >>> E = sun.Braket(ket=U, operator=H)  # H built with sun.creation_op, no molecule
    """
    if "molecule" in kwargs:
        if mol is not None:
            raise TequilaException("Two molecules provided?")
        else:
            mol = kwargs["molecule"]
            kwargs.pop("molecule")
    if mol is not None and operator is None:
        operator = "H"
    if bra is not None and ket is None:
        ket = bra
        bra = None
    if (
        mol is None
        and isinstance(ket, FCircuit)
        and isinstance(operator, (FermionOperator, list))
    ):
        # the backends take the numbers of orbitals and electrons from a molecule: a placeholder holds them
        from sunrise.molecules import (
            placeholder_molecule,
        )  # sunrise.molecules imports expval

        if ket.n_electrons is None:
            raise TequilaException(
                "without mol the number of electrons comes from the initial_state of the ket circuit, which has none"
            )
        ops = operator if isinstance(operator, list) else [operator]
        n_modes = max(
            [ket.n_qubits, 0 if bra is None else bra.n_qubits]
            + [count_qubits(op) for op in ops]
        )
        mol = placeholder_molecule((n_modes + 1) // 2, ket.n_electrons)
    if isinstance(operator, list):
        shape = kwargs.pop("shape", None) or (len(operator),)
        return QTensor(
            objective_list=[
                Braket(*args, ket=ket, bra=bra, operator=op, mol=mol, **kwargs)
                for op in operator
            ],
            shape=shape,
        )
    if bra is None and operator is None:
        return Objective() + 1.0
    if isinstance(ket, QCircuit):
        # qubit circuits: the tequila objectives, with the qubit Hamiltonian of the molecule for "H"
        if isinstance(operator, str) and operator == "H":
            if mol is None:
                raise TequilaException("operator 'H' needs a molecule")
            operator = mol.make_hamiltonian()
        elif isinstance(operator, str) and operator == "I":
            operator = None
        if bra is None:
            return tq_ExpectationValue(*args, U=ket, H=operator, **kwargs)
        return tq_BraKet(*args, ket=ket, bra=bra, operator=operator, **kwargs)
    return Objective(
        args=[
            FermBraketImpl(
                *args, ket=ket, bra=bra, operator=operator, molecule=mol, **kwargs
            )
        ],
        transformation=identity,
    )


def ExpectationValue(
    U: FCircuit,
    H: str | list[FermionOperator] | FermionOperator | None = "H",
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
) -> Objective:
    """Create an Objective for the expectation value of an operator in a state.

    Parameters
    ----------
    U : FCircuit or tq.QCircuit
        Circuit preparing the state.
    H : str or FermionOperator or list of FermionOperator, optional
        Operator to evaluate, see ``Braket``. Default is "H", the molecular
        Hamiltonian of ``mol``.
    mol : QuantumChemistryBase, optional
        Sunrise molecule providing the integrals and number of electrons. Not needed if ``H`` is a
        fermionic operator and ``U`` has an ``initial_state``, see ``Braket``.
    *args, **kwargs
        Passed on to ``Braket``.

    Returns
    -------
    tq.Objective or list of tq.Objective
        Objective to be compiled or simulated.

    See Also
    --------
    Braket : General overlap, expectation value or transition element.
    sunrise.minimize : Minimize the returned Objective.

    Examples
    --------
    >>> E = sun.ExpectationValue(U=U, mol=mol)
    >>> energy = sun.simulate(E, variables={"a": 0.1})
    >>> E = sun.ExpectationValue(U=U, H=H)  # H built with sun.creation_op, no molecule
    """
    return Braket(*args, ket=U, operator=H, mol=mol, **kwargs)


def RealBraKet(
    ket: FCircuit,
    bra: FCircuit | None = None,
    operator: str | list[FermionOperator] | FermionOperator | None = None,
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
):
    """Create an Objective for a braket, see ``Braket``.

    Kept for consistency with tequila. Fermionic states are real, so for an ``FCircuit``
    this is the same as ``Braket``. For tequila qubit circuits with a ``bra``, the real part
    of the tequila braket is taken.

    Parameters
    ----------
    ket : FCircuit or tq.QCircuit
        Circuit preparing the ket state.
    bra : FCircuit or tq.QCircuit, optional
        Circuit preparing the bra state.
    operator : str or FermionOperator or list of FermionOperator, optional
        Operator to evaluate, see ``Braket``.
    mol : QuantumChemistryBase, optional
        Sunrise molecule providing the integrals and number of electrons.
    *args, **kwargs
        Passed on to ``Braket``.

    Returns
    -------
    tq.Objective or list of tq.Objective
        Objective to be compiled or simulated.
    """
    braket = Braket(*args, bra=bra, ket=ket, operator=operator, mol=mol, **kwargs)
    if isinstance(ket, QCircuit) and bra is not None:
        # the complex tequila braket, its real part taken like in tq.RealBraKet (differentiable)
        return braket.args[-1].compile()[0]
    return braket


def ImagBraKet(
    ket: FCircuit,
    bra: FCircuit | None = None,
    operator: str | list[FermionOperator] | FermionOperator | None = None,
    mol: QuantumChemistryBase | None = None,
    *args,
    **kwargs,
):
    """Create an Objective for the imaginary part of a braket.

    Defined for consistency with tequila. Fermionic states are real, so for an ``FCircuit``
    the result is zero. For tequila qubit circuits with a ``bra``, the imaginary part of the
    tequila braket is taken.

    Parameters
    ----------
    ket : FCircuit or tq.QCircuit
        Circuit preparing the ket state.
    bra : FCircuit or tq.QCircuit, optional
        Circuit preparing the bra state.
    operator : str or FermionOperator or list of FermionOperator, optional
        Operator to evaluate, see ``Braket``.
    mol : QuantumChemistryBase, optional
        Sunrise molecule providing the integrals and number of electrons.
    *args, **kwargs
        Passed on to ``Braket``.

    Returns
    -------
    tq.Objective
        Objective to be compiled or simulated.
    """
    if isinstance(ket, QCircuit) and bra is not None:
        # the complex tequila braket, its imaginary part taken like in tq.ImagBraKet (differentiable)
        braket = Braket(*args, bra=bra, ket=ket, operator=operator, mol=mol, **kwargs)
        return braket.args[-1].compile()[1]
    return Objective()
