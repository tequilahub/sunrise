"""Simulation of FCircuits with the FQE (OpenFermion-FQE) backend."""

from __future__ import annotations

from warnings import warn

import numpy as np
from tequila import (
    Objective,
    QubitWaveFunction,
    TequilaWarning,
    Variable,
    simulate,
)
from tequila.objective.objective import Variables

from sunrise.fermionic_operations import FCircuit, FermionicWaveFunction
from sunrise.molecules.qubit_base import Molecule

try:
    from fqe.util import sort_configuration_keys
except ImportError:
    pass


def fqe_circuit_simulatorU(
    U: FCircuit, variables: Variables, n_orb: int | None = None, **backend_kwargs
) -> QubitWaveFunction:
    """Simulate an FCircuit with FQE and return the final wavefunction.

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
        Passed on to ``FQEBraKet``.

    Returns
    -------
    FermionicWaveFunction or QubitWaveFunction
        Final state as a FermionicWaveFunction, an empty QubitWaveFunction without initial state.
    """
    from .. import Braket
    from ..minimize import compile

    if n_orb is None:
        n_orb = int(np.ceil((U.max_qubit() + 1) / 2))
    if U.n_electrons is None:
        warn("FCircuit with no initial_state provided.", TequilaWarning)
        return QubitWaveFunction(n_qubits=2 * n_orb)

    U = U.to_upthendown(norb=n_orb)

    EV = Braket(
        ket=U,
        mol=__generate_dummy_mol(n_orb=n_orb, n_elec=U.n_electrons),
        backend_kwargs=backend_kwargs,
        operator=None,
    )
    EV = compile(EV, backend="fqe")
    EV = EV.args[0]
    _ = EV(variables)
    state = EV.ket_time_evolved

    # the FQE wavefunction has the single sector (n_electrons, S_z = 0)
    res = FermionicWaveFunction(
        n_orb=n_orb, nelec=(U.n_electrons // 2, U.n_electrons // 2)
    )
    config_in_order = sort_configuration_keys(state.sectors())
    for key in config_in_order:
        self = state._civec[key]
        for inda in range(self._core.lena()):
            alpha_str = int(self._core.string_alpha(inda))
            for indb in range(self._core.lenb()):
                beta_str = int(self._core.string_beta(indb))
                # FQE orders its strings differently, the key places them in the up-then-down qubits
                res[alpha_str | beta_str << n_orb] = self.coeff[inda, indb]

    return res


def __generate_dummy_mol(n_orb: int, n_elec: int):
    """Return a molecule with zero integrals and ``n_elec`` electrons, only used to build the braket."""
    h = np.zeros(shape=(n_orb, n_orb))
    g = np.zeros(shape=(n_orb, n_orb, n_orb, n_orb))
    geo = "".join([f"H 0. 0. {i}\n" for i in range(n_orb)])
    return Molecule(
        transformation="reordered-jordan-wigner",
        geometry=geo,
        basis_set="custom",
        n_electrons=n_elec,
        nuclear_repulsion=0,
        one_body_integrals=h,
        two_body_integrals=g,
        units="a",
    )


def map_variables(x: list[Variable, Objective], dvariables: dict):
    """Return the value of ``x``, evaluating it with ``dvariables`` if it is a Variable or Objective."""
    if isinstance(x, Variable):
        x = x.map_variables(dvariables)
    elif isinstance(x, Objective):
        x = simulate(x, dvariables)
    return x
