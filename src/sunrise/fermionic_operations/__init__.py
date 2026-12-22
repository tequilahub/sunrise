"""Fermionic circuits and gates (excitations, orbital rotations, phases, Givens decompositions)."""

from __future__ import annotations

from tequila import QCircuit

from .circuit import FCircuit
from .gates import (
    UC,
    UR,
    UX,
    FermionicExcitation,
    FSwap,
    GenericFermionicOperation,
    Givens,
    PairFSwap,
    Phase,
)
from .wavefunction import FermionicWaveFunction


def load_circuit(filename: str) -> FCircuit | QCircuit:
    """Load a circuit saved with ``QCicuit/FCircuit.save``.

    Parameters
    ----------
    filename : str
        File written by ``QCicuit/FCircuit.save``.

    Returns
    -------
    FCircuit or QCircuit
    """
    import dill

    with open(filename, "rb") as f:
        circuit = dill.load(f)
    if not isinstance(circuit, (FCircuit, QCircuit)):
        raise TypeError(f"{filename} does not contain nor a FCircuit nor a QCircuit")
    return circuit


__all__ = [
    "UC",
    "UR",
    "UX",
    "FCircuit",
    "FSwap",
    "FermionicExcitation",
    "FermionicWaveFunction",
    "GenericFermionicOperation",
    "Givens",
    "PairFSwap",
    "Phase",
    "load_circuit",
]
