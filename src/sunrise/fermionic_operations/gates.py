"""Factory functions that create single-gate ``FCircuit`` objects (excitations, orbital rotations, phases, Givens decompositions)."""

from __future__ import annotations

import numbers
import typing

from numpy import ndarray
from tequila.objective.objective import FixedVariable, Variable

from .circuit import FCircuit
from .fgateimpl import *
from .givens_rotations import get_givens_circuit


def _both_spins(orbitals):
    """Interleaved spin orbitals ``2s, 2s + 1`` of the spatial orbitals ``orbitals`` (int or list)."""
    if orbitals is None:
        return None
    if isinstance(orbitals, numbers.Integral):
        orbitals = [orbitals]
    return [p for s in orbitals for p in (2 * s, 2 * s + 1)]


def FermionicExcitation(
    indices: list | tuple | None,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    reordered: bool = False,
    control=None,
    anti_control=None,
) -> FCircuit:
    r"""Create a generic fermionic excitation gate.

    For the pairs :math:`(p_k, q_k)` of ``indices`` it applies

    .. math::
        e^{-i \frac{\theta}{2} G}, \qquad G = i \left(\prod_k a^\dagger_{q_k} a_{p_k} - \mathrm{h.c.}\right)

    Parameters
    ----------
    indices : list of tuple of int
        Pairs ``(from, to)`` of spin orbitals, e.g. ``[(0, 2), (1, 3)]`` is a double excitation.
    variables : str or float or tq.Variable, optional
        Angle of the gate: a variable name, a number or a tequila variable/objective.
    reordered : bool, optional
        True if the indices use up-then-down ordering, False (default) if they use
        interleaved up, down, up, down, ... ordering.
    control : int or list of int, optional
        Spin orbitals that must be occupied for the gate to act, in the ordering of the gate,
        see ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spin orbitals that must be empty.

    Returns
    -------
    FCircuit

    Examples
    --------
    >>> U = sun.gates.FermionicExcitation([(0, 2), (1, 3)], "a")
    >>> U = sun.gates.FermionicExcitation([(0, 4)], "b", control=1)  # if 0 down is occupied
    """
    return FCircuit.wrap_gate(
        FermionicExcitationImpl(indices, variables, reordered)
    ).add_controls(control, True, anti_control)


def UR(
    i: int,
    j: int,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    control=None,
    anti_control=None,
) -> FCircuit:
    r"""Create an orbital rotation gate between spatial orbitals ``i`` and ``j``.

    It is the pair of single excitations ``(2i, 2j)`` and ``(2i+1, 2j+1)`` (spin up and down)
    with the same angle:

    .. math::
        U_R(\theta) = e^{-i \frac{\theta}{2} (G_{2i \to 2j} + G_{2i+1 \to 2j+1})}, \qquad
        G_{p \to q} = i (a^\dagger_q a_p - a^\dagger_p a_q)

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    variables : str or float or tq.Variable, optional
        Angle of the gate.
    control : int or list of int, optional
        Spatial orbitals that must be doubly occupied for the gate to act, see
        ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spatial orbitals that must be empty.

    Returns
    -------
    FCircuit

    Examples
    --------
    >>> U = sun.gates.UR(0, 1, variables="a") + sun.gates.UR(2, 3, variables="a")
    >>> U = sun.gates.UR(1, 2, "b", control=0, anti_control=3)  # 0 doubly occupied, 3 empty
    """
    return FCircuit.wrap_gate(URImpl(i, j, variables)).add_controls(
        _both_spins(control), True, _both_spins(anti_control)
    )


def UC(
    i: int,
    j: int,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    control=None,
    anti_control=None,
) -> FCircuit:
    r"""Create an orbital correlator gate between spatial orbitals ``i`` and ``j``.

    It is the paired double excitation ``[(2i, 2j), (2i+1, 2j+1)]``, moving an electron
    pair from orbital ``i`` to ``j``:

    .. math::
        U_C(\theta) = e^{-i \frac{\theta}{2} G}, \qquad
        G = i (a^\dagger_{2j} a_{2i} a^\dagger_{2j+1} a_{2i+1} - \mathrm{h.c.})

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    variables : str or float or tq.Variable, optional
        Angle of the gate.
    control : int or list of int, optional
        Spatial orbitals that must be doubly occupied for the gate to act, see
        ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spatial orbitals that must be empty.

    Returns
    -------
    FCircuit

    Examples
    --------
    >>> U = sun.gates.UC(0, 1, "a")
    >>> U = sun.gates.UC(1, 2, "b", anti_control=3)  # if orbital 3 is empty
    """
    return FCircuit.wrap_gate(UCImpl(i, j, variables)).add_controls(
        _both_spins(control), True, _both_spins(anti_control)
    )


def UX(
    indices: list | tuple | None,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    reordered: bool = False,
    control=None,
    anti_control=None,
) -> FCircuit:
    """Create a generic fermionic excitation gate; alias of ``FermionicExcitation`` with the same parameters."""
    return FCircuit.wrap_gate(
        FermionicExcitationImpl(indices, variables, reordered)
    ).add_controls(control, True, anti_control)


def Phase(
    target: int,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    reordered: bool = False,
    control=None,
    anti_control=None,
) -> FCircuit:
    """Create a phase gate on a spin orbital.

    ``Phase(p, theta)`` applies ``exp(-i * theta / 2 * n_p)``, i.e. multiplies the states where
    spin orbital ``p`` is occupied by ``exp(-i * theta / 2)``. Note the factor -1/2 with respect to
    ``tq.gates.Phase``. Some simulators only accept real wavefunctions, so take care with the angles.

    Parameters
    ----------
    target : int
        Spin orbital index.
    variables : str or float or tq.Variable, optional
        Phase angle.
    reordered : bool, optional
        True if the index uses up-then-down ordering. Default is False.
    control : int or list of int, optional
        Spin orbitals that must be occupied for the gate to act, in the ordering of the gate,
        see ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spin orbitals that must be empty.

    Returns
    -------
    FCircuit

    Examples
    --------
    >>> U = sun.gates.Phase(0, variables="b")
    """
    return FCircuit.wrap_gate(PhaseImpl(target, variables, reordered)).add_controls(
        control, True, anti_control
    )


def Givens(
    unitary: ndarray,
    tol: float = 1e-12,
    ordering: list | tuple | str | None = "OPTIMIZED_ORDERING",
    control=None,
    anti_control=None,
) -> FCircuit:
    """Create a Givens rotation circuit that implements a real orthogonal matrix.

    The matrix (e.g. an orbital basis change) is decomposed into Givens rotations, applied as
    ``UR`` gates between pairs of orbitals, and ``Phase`` gates for the remaining signs.

    Parameters
    ----------
    unitary : numpy.ndarray
        Real unitary matrix (orbital basis change) to implement.
    tol : float, optional
        Angles below this value are dropped. Default is 1e-12.
    ordering : list of tuple of int or str or None, optional
        Order of the (row, column) eliminations, or ``"Optimized"`` for a linear-depth
        ordering (see ``get_givens_decomposition``).
    control : int or list of int, optional
        Spatial orbitals that must be doubly occupied for the gate to act, see
        ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spatial orbitals that must be empty.

    Returns
    -------
    FCircuit
    """
    return get_givens_circuit(unitary, tol, ordering).add_controls(
        _both_spins(control), True, _both_spins(anti_control)
    )


def FSwap(
    i: int,
    j: int,
    reordered: bool = False,
    control=None,
    anti_control=None,
) -> FCircuit:
    r"""Create a fermionic SWAP of the spin orbitals ``i`` and ``j``.

    It applies :math:`1 + a^\dagger_i a_j + a^\dagger_j a_i - n_i - n_j`: the occupations of
    ``i`` and ``j`` are exchanged, with a sign -1 if both are occupied. It acts as
    ``FermionicExcitation([(i, j)], pi)``, a rotation of the two orbitals by 90 degrees, followed
    by ``Phase(i, 2 * pi)``, which fixes the sign. It is drawn as a cross in the spin triangle (up or down) of both ends.

    Parameters
    ----------
    i, j : int
        Spin orbital indices. ``FSwap(i, i)`` is the identity.
    reordered : bool, optional
        True if the indices use up-then-down ordering. Default is False.
    control : int or list of int, optional
        Spin orbitals that must be occupied for the gate to act, in the ordering of the gate,
        see ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spin orbitals that must be empty.

    Returns
    -------
    FCircuit

    Notes
    -----
    Not supported by the tcc backend, which does not run ``Phase`` gates. Swapping an up with
    a down spin orbital changes the spin of the state: the fermionic backends other than
    tequila work at fixed numbers of up and down electrons and do not support it.

    See Also
    --------
    PairFSwap : Swap two spatial orbitals.

    Examples
    --------
    >>> U = sun.gates.FSwap(0, 2)  # interleaved: the up spin orbitals of orbitals 0 and 1
    """
    if i == j:
        return FCircuit()
    return FCircuit.wrap_gate(FSwapImpl(i, j, reordered)).add_controls(
        control, True, anti_control
    )


def PairFSwap(
    i: int,
    j: int,
    control=None,
    anti_control=None,
) -> FCircuit:
    """Create a fermionic SWAP of the spatial orbitals ``i`` and ``j``, both spins.

    Parameters
    ----------
    i, j : int
        Spatial orbital indices.
    control : int or list of int, optional
        Spatial orbitals that must be doubly occupied for the gate to act, see
        ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spatial orbitals that must be empty.

    Returns
    -------
    FCircuit

    See Also
    --------
    FSwap : Swap two spin orbitals.

    Examples
    --------
    >>> U = sun.gates.PairFSwap(0, 3)
    """
    if i == j:
        return FCircuit()
    return FCircuit.wrap_gate(PairFSwapImpl(i, j)).add_controls(
        _both_spins(control), True, _both_spins(anti_control)
    )


def GenericFermionicOperation(
    generator,
    variables: typing.Hashable | numbers.Real | Variable | FixedVariable | None = None,
    reordered: bool = False,
    control=None,
    anti_control=None,
    trotter_steps: int = 1,
) -> FCircuit:
    r"""Create a gate :math:`e^{-i \frac{\theta}{2} G}` from a custom fermionic generator :math:`G`.

    Parameters
    ----------
    generator : openfermion.FermionOperator or list
        Generator :math:`G`. Its modes are spin orbitals, interleaved by default: even modes
        are up, odd modes are down (mode ``2i`` is orbital ``i`` up). Without openfermion, give
        a list ``[[c, [p_1, .., p_k, q_1, .., q_k]], ...]`` for the sum of the terms
        :math:`c\, a^\dagger_{p_1} \cdots a^\dagger_{p_k} a_{q_1} \cdots a_{q_k}`. It must be Hermitian,
        conserve the number of up and of down electrons. Its terms need not commute: the gate is
        then still exact on the fermionic simulators, but cannot be compiled to qubits or
        differentiated.
    variables : str or float or tq.Variable, optional
        Angle :math:`\theta`.
    reordered : bool, optional
        True if the modes of ``generator`` are in up-then-down order (``0 .. norb-1`` up, then
        ``norb .. 2norb-1`` down). Default is False.
    control : int or list of int, optional
        Spin orbitals that must be occupied for the gate to act, in the ordering of the gate,
        see ``FCircuit.add_controls``.
    anti_control : int or list of int, optional
        Spin orbitals that must be empty.
    trotter_steps : int, optional
        Trotter steps used when the gate is compiled to qubits and the terms of ``generator``
        do not commute. Default is 1. Ignored otherwise and by the fermionic simulators.

    Returns
    -------
    FCircuit

    Raises
    ------
    TequilaException
        If ``generator`` breaks one of the restrictions above.

    Notes
    -----
    The tcc backend does not run this gate. If the terms commute, gradients take the shift rule of
    the excitations for each term with its conjugate, so they cost four evaluations per pair of
    terms. If they do not, ``sun.grad`` differentiates the qubit circuit with tequila, and compiling to qubits
    (``FCircuit.to_qcircuit``, the ``tequila`` backend) gives a Trotter product with
    ``trotter_steps`` steps instead of the exact gate, which the fermionic simulators apply.

    Examples
    --------
    Hop an up electron between spatial orbitals 0 and 1. Both terms are needed, one of them
    alone is not Hermitian:

    >>> from openfermion import FermionOperator
    >>> G = FermionOperator("2^ 0", 0.5) + FermionOperator("0^ 2", 0.5)
    >>> U = sun.gates.GenericFermionicOperation(G, "a")

    The same gate without openfermion:

    >>> U = sun.gates.GenericFermionicOperation([[0.5, [2, 0]], [0.5, [0, 2]]], "a")
    """
    return FCircuit.wrap_gate(
        GenericFermionicOperationImpl(
            generator, variables, reordered, trotter_steps=trotter_steps
        )
    ).add_controls(control, True, anti_control)
