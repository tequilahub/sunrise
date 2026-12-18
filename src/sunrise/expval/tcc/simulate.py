"""Simulation of FCircuits with the TCC (tencirchem) backend."""

from __future__ import annotations

from warnings import warn

import numpy as np
from tequila import (
    BitNumbering,
    Objective,
    QubitWaveFunction,
    TequilaWarning,
    Variable,
    simulate,
)
from tequila.objective.objective import Variables

from sunrise.fermionic_operations import FCircuit


def tcc_circuit_simulator(
    U: FCircuit, variables: Variables, n_orb: int | None = None, **backend_kwargs
) -> QubitWaveFunction:
    """Simulate an FCircuit with the TCC backend and return the final wavefunction.

    Parameters
    ----------
    U : FCircuit
        Circuit to simulate. It needs an initial state or number of electrons,
        otherwise an empty wavefunction is returned with a warning.
    variables : dict
        Values of the circuit variables.
    n_orb : int, optional
        Number of spatial orbitals. Default is inferred from the circuit.
    **backend_kwargs
        Passed on to ``TCCBraket``. Accepted keywords are ``engine``, ``backend``
        and ``dtype``.

    Returns
    -------
    QubitWaveFunction
        Final state (sparse, amplitudes below 1e-6 dropped).
    """
    from sunrise.expval.minimize import compile
    from sunrise.molecules import placeholder_molecule

    from .. import Braket

    if n_orb is None:
        n_orb = int(np.ceil((U.max_qubit() + 1) / 2))
    res = QubitWaveFunction(n_qubits=2 * n_orb, numbering=BitNumbering.LSB, dense=False)
    if U.n_electrons is None:
        warn("FCircuit with no initial_state provided.", TequilaWarning)
        return res
    U = U.to_upthendown(norb=n_orb)
    BK = Braket(
        ket=U,
        mol=placeholder_molecule(n_orb, U.n_electrons),
        backend_kwargs=backend_kwargs,
        operator="I",
    )
    tccBK = compile(BK, backend="tcc").args[0]
    variables = [map_variables(x, variables) for x in tccBK.BK.total_variables]
    state = tccBK.BK.statevector(angles=[-0.5 * i for i in variables])
    non_zero = np.argwhere(np.abs(state) > 1e-6)
    for i in non_zero:
        res._state[i[0]] = state[i[0]]
    return res


def map_variables(x: list[Variable, Objective], dvariables: dict):
    """Return the value of ``x``, evaluating it with ``dvariables`` if it is a Variable or Objective."""
    if isinstance(x, Variable):
        x = x.map_variables(dvariables)
    elif isinstance(x, Objective):
        x = simulate(x, dvariables)
    return x
