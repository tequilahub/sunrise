"""Fermionic molecule with MRA-PNO orbitals and integrals from MADNESS."""

from __future__ import annotations

import warnings

from tequila import TequilaWarning

from sunrise.molecules.qubit_base import ParametersQC
from sunrise.molecules.qubit_base.frayedends_interface import (
    FrayedEndsMixin,
)

from ...fermionic_operations import FCircuit
from .fer_base import FermionicBase


class QuantumChemistryFrayed(FrayedEndsMixin, FermionicBase):
    """
    Fermionic molecule with MRA-PNO orbitals computed by madness
    The madness calculation (or the read-in of name_htensor.npy, name_gtensor.npy and name_pnoinfo.txt with n_pno="read")
    is shared with the other natures, see FrayedEndsMixin in sunrise.molecules.qubit_base.frayedends_interface for all options
    e.g. sn.Molecule(geometry="...", n_pno=4, nature="fermionic")
    """

    # make_upccgsd_ansatz of FrayedEndsMixin builds FCircuits
    _circuit_class = FCircuit

    def __init__(self, parameters: ParametersQC, *args, **kwargs):
        super().__init__(parameters, *args, **kwargs)

    def make_hardcore_boson_pno_upccd_ansatz(
        self,
        pairs=None,
        label=None,
        include_reference=True,
        direct_compiling=False,
        ladder: bool = True,
    ):
        """Return the PNO-UpCCD circuit, with pair doubles from each reference orbital into its PNOs.

        Fermionic backends have no hard-core boson qubit reduction: a warning is raised and the electrons are treated as pairs.

        Parameters
        ----------
        pairs : list of OrbitalData, optional
            Reference orbitals of the pairs. Default is all reference orbitals.
        label : hashable, optional
            Label of the angles.
        include_reference : bool, optional
            Start from the reference state. Default is True.
        direct_compiling : bool, optional
            Not used.
        ladder : bool, optional
            Not used (same signature as the qubit and hybrid molecules).

        Returns
        -------
        FCircuit
        """
        warnings.warn(
            "No HCB operations (qubit reduction) in Fermionic Backends; treated as electron pairs",
            TequilaWarning,
        )

        if pairs is None:
            pairs = [x for x in self.reference_orbitals]
        # the reference once, the pair doubles of every pair on top
        U = self.prepare_reference() if include_reference else FCircuit()
        for x in pairs:
            for a in self.get_pair_orbitals(i=x, j=x):
                if x == a:
                    continue
                idx = self.format_excitation_indices([(x.idx, a.idx)])
                U += self.make_hardcore_boson_excitation_gate(
                    indices=idx, angle=(idx, "D", label)
                )

        return U
