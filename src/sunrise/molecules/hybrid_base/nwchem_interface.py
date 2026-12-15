"""Hybrid molecule with integrals and classical methods from NWChem."""

from sunrise.molecules.qubit_base.nwchem_interface import NWChemMixin

from .pyscf_interface import PyscfHybridBase


class QuantumChemistryNWChem(NWChemMixin, PyscfHybridBase):
    """Hybrid molecule with integrals and classical methods from NWChem, see ``NWChemMixin`` for the
    backend options.

    The "hybrid" methods of ``compute_energy`` are the ones of ``PyscfHybridBase``.
    """
