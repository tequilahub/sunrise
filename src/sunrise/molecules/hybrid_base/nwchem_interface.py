"""Hybrid molecule with integrals and classical methods from NWChem."""

from sunrise.molecules.qubit_base.nwchem_interface import NWChemMixin

from .pyscf_interface import PyscfHybridBase


class QuantumChemistryNWChem(NWChemMixin, PyscfHybridBase):
    """Hybrid molecule with integrals and classical methods from NWChem, see ``NWChemMixin`` for the
    backend options.

    The "hybrid" methods of ``compute_energy`` are the ones of ``PyscfHybridBase``.

    Examples
    --------
    >>> mol = sun.Molecule(geometry="Li 0 0 0\\nH 0 0 1.6", basis_set="sto-3g", nature="hybrid", select="BFFFF", backend="nwchem")
    """
