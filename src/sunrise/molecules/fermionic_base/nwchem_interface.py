"""Fermionic molecule with integrals and classical methods from NWChem."""

from sunrise.molecules.qubit_base.nwchem_interface import NWChemMixin

from .fer_base import FermionicBase


class QuantumChemistryNWChem(NWChemMixin, FermionicBase):
    """Fermionic molecule with integrals and classical methods from NWChem, see ``NWChemMixin`` for
    the backend options.
    """
