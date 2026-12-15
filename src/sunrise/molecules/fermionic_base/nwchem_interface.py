"""Fermionic molecule with integrals and classical methods from NWChem."""

from sunrise.molecules.qubit_base.nwchem_interface import NWChemMixin

from .fer_base import FermionicBase


class QuantumChemistryNWChem(NWChemMixin, FermionicBase):
    """Fermionic molecule with integrals and classical methods from NWChem, see ``NWChemMixin`` for
    the backend options.

    Examples
    --------
    >>> mol = sun.Molecule(geometry="Li 0 0 0\\nH 0 0 1.6", basis_set="sto-3g", nature="fermionic", backend="nwchem")
    """
