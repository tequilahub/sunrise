"""Hybrid molecule with MRA-PNO orbitals and integrals from MADNESS."""

from __future__ import annotations

import typing

from tequila import QCircuit, TequilaException, gates

from sunrise.molecules.qubit_base import ParametersQC
from sunrise.molecules.qubit_base.frayedends_interface import (
    FrayedEndsMixin,
)

from .hybridbase import HybridBase


class QuantumChemistryFrayed(FrayedEndsMixin, HybridBase):
    """
    Hybrid molecule with MRA-PNO orbitals computed by madness
    The madness calculation (or the read-in of name_htensor.npy, name_gtensor.npy and name_pnoinfo.txt with n_pno="read")
    is shared with the other natures, see FrayedEndsMixin in sunrise.molecules.qubit_base.frayedends_interface for all options
    e.g. sn.Molecule(geometry="...", n_pno=4, select="BFFB", nature="hybrid")
    """

    def __init__(
        self,
        parameters: ParametersQC,
        select: str | dict | None = None,
        transformation: str | typing.Callable | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            parameters,
            *args,
            select=select,
            transformation=transformation,
            **kwargs,
        )

    def remove_orbitals(
        self,
        orbitals: list[int],
        use_active: bool = True,
        select: str | dict | list | None = None,
        **kwargs,
    ):
        """
        Remove orbitals as in the qubit molecule (unoccupied ones are deleted, occupied ones frozen) and set the
        F/B encoding of the new molecule.

        Parameters
        ----------
        orbitals : list of int
            Indices of the orbitals to remove.
        use_active : bool, optional
            True: active space indices, False: total indices (see the qubit molecule).
        select : str, dict or list, optional
            Encoding of the new molecule, in its active orbitals (see ``update_select``). Default: the letters of
            the active orbitals that stay, e.g. removing orbital 0 of "FBBF" gives "BBF".
        **kwargs
            Further arguments of the new molecule, as in the qubit molecule.

        Returns
        -------
        QuantumChemistryFrayed
            New hybrid molecule without the removed orbitals.
        """
        if select is None:
            key = "idx" if use_active else "idx_total"
            removed = {
                o.idx_total
                for o in self.integral_manager.orbitals
                if getattr(o, key) in orbitals
            }
            select = "".join(
                self.select.get(o.idx, "B")
                for o in self.integral_manager.active_orbitals
                if o.idx_total not in removed
            )
        return super().remove_orbitals(
            orbitals, use_active=use_active, select=select, **kwargs
        )

    def add_orbitals(
        self,
        orbitals: list,
        project_out: bool = True,
        name: str | None = None,
        select: str | dict | list | None = None,
        **kwargs,
    ):
        """
        Add MRA functions as new active virtual orbitals, as in the qubit molecule, and set the F/B encoding of
        the new molecule.

        Parameters
        ----------
        orbitals : list
            MRA functions, see the qubit molecule.
        project_out : bool, optional
            See the qubit molecule.
        name : str, optional
            Name of the orbitals (default: the current orbital type).
        select : str, dict or list, optional
            Encoding of the new molecule, in its active orbitals (see ``update_select``). Default: the current
            encoding with the added orbitals as "B" (only "B" if the molecule had no MRA functions, its orbitals
            are not kept then).
        **kwargs
            mra_parameters, integral options and further arguments of the new molecule, see the qubit molecule.

        Returns
        -------
        QuantumChemistryFrayed
            New hybrid molecule with the current and the given orbitals.
        """
        if select is None:
            select = (
                ""
                if self.mra_orbitals is None
                else "".join(self.select.get(i, "B") for i in range(self.n_orbitals))
            ) + "B" * len(orbitals)
        return super().add_orbitals(
            orbitals, project_out=project_out, name=name, select=select, **kwargs
        )

    def make_hardcore_boson_pno_upccd_ansatz(
        self,
        pairs=None,
        label=None,
        include_reference: bool = True,
        direct_compiling: bool = False,
        ladder: bool = True,
    ):
        """Return the hard-core boson PNO-UpCCD circuit, with pair doubles from each reference orbital into its PNOs.

        Parameters
        ----------
        pairs : list of OrbitalData, optional
            Reference orbitals of the pairs. Default is all reference orbitals.
        label : hashable, optional
            Label of the angles.
        include_reference : bool, optional
            Start from the reference state. Default is True.
        direct_compiling : bool, optional
            Compile directly into the encoding of the molecule (needs the reference).
        ladder : bool, optional
            With ``direct_compiling``, chain the CNOTs through the PNOs instead of fanning out from the
            reference orbital. Default is True.

        Returns
        -------
        QCircuit
        """
        if pairs is None:
            pairs = [x for x in self.reference_orbitals]
        U = QCircuit()
        if direct_compiling:
            if not include_reference:
                raise TequilaException(
                    "HCB_PNO_UPCCD: Direct compiling needs reference included"
                )
            for x in pairs:
                U += gates.X(x.idx)
                c = [None, x.idx]
                for a in self.get_pair_orbitals(i=x, j=x):
                    if a == x:
                        continue
                    idx = self.format_excitation_indices([(x.idx, a.idx)])
                    U += gates.Ry(angle=(idx, "D", label), target=a.idx, control=c[0])
                    U += gates.X(target=c[1], control=a.idx)
                    if ladder:
                        c = [a.idx, a.idx]
                    else:
                        c = [x.idx, x.idx]

            alpha_map = {k.idx: self.transformation.up(k.idx) for k in self.orbitals}
            U = U.map_qubits(alpha_map)
        else:
            for x in pairs:
                if include_reference:
                    U += gates.X(self.transformation.up(x.idx))
                for a in self.get_pair_orbitals(i=x, j=x):
                    if x == a:
                        continue
                    idx = self.format_excitation_indices([(x.idx, a.idx)])
                    U += self.make_hardcore_boson_excitation_gate(
                        indices=idx, angle=(idx, "D", label)
                    )

        return U

    def _verify_pair_excitation(self, idx) -> bool:
        """Return whether both electrons of the pair excitation ``idx`` (in the format of ``format_excitation_indices``, e.g. ``((p, q),)``) are allowed by ``verify_excitation``."""
        spin_orbitals = []
        for p, q in idx:
            spin_orbitals += [(2 * p, 2 * q), (2 * p + 1, 2 * q + 1)]
        return self.verify_excitation(spin_orbitals, False)
