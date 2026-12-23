"""Hybrid molecule with MRA-PNO orbitals and integrals from MADNESS."""

from __future__ import annotations

import typing
import warnings

from tequila import QCircuit, TequilaException, TequilaWarning, gates

from sunrise.molecules.qubit_base import ParametersQC
from sunrise.molecules.qubit_base.frayedends_interface import (
    FrayedEndsMixin,
    SunriseFrayedEndsException,
)

from .hybridbase import HybridBase


class QuantumChemistryFrayed(FrayedEndsMixin, HybridBase):
    """
    Hybrid molecule with MRA-PNO orbitals computed by madness
    The madness calculation (or the read-in of name_htensor.npy, name_gtensor.npy and name_pnoinfo.txt with n_pno="read")
    is shared with the other natures, see sunrise.molecules.qubit_base.madness_interface for all options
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

    def make_upccgsd_ansatz(
        self,
        name="UpCCGSD",
        label=None,
        direct_compiling=None,
        order=None,
        neglect_z=None,
        hcb_optimization=None,
        include_reference=True,
        indices: list | None = None,
        *args,
        **kwargs,
    ):
        """Return a UpCCGSD-type ansatz circuit, with names like "SPA-UpCCD" and "PNO-UpCCD".

        Overrides the base class method. The name has the form ``{order}-{HCB}-{SPA}-{excitations}``.

        Parameters
        ----------
        name : str, optional
            In general ``{HCB}-{SPA}-{excitations}``, e.g. "SPA-UpCCD" or "SPA-D", "SPA-UpCCGD" or
            "SPA-GD", "SPA-UpCCGSD" or "SPA-GSD", "UpCCGSD" or "GSD". "HCB" in the name keeps the
            hard-core boson encoding (no mapping to the qubit encoding of the molecule). "SPA" uses the
            separable pair ansatz: the excitations are restricted to the PNO structure of the surrogate
            model. The excitations are "S" (only singles), "D" (only doubles), "GSD" (generalized
            singles and doubles) or "GASD" (approximate singles, neglecting Z terms in Jordan-Wigner).
            Default is "UpCCGSD".
        label : hashable, optional
            Label of the variables, named ``(indices, X, (label, layer))`` with X = D or S.
        direct_compiling : bool, optional
            Compile the first layer directly (only for encodings with ``hcb_to_me``).
        order : int, optional
            Number of repeated layers. Can also be given as the first part of the name, e.g.
            "2-UpCCGSD" or "2-SPA-GSD".
        neglect_z : bool, optional
            Neglect all Z terms in the generators of the singles. Set automatically if the name
            contains "A" (e.g. "GASD").
        hcb_optimization : bool, optional
            Build the doubles in the hard-core boson space and map back.
        include_reference : bool, optional
            Start from the reference state. Default is True.
        indices : list, optional
            Excitation indices in the format of ``format_excitation_indices``, e.g.
            ``[((0, 3),), ((1, 4),)]`` (see ``make_pno_upccgsd_ansatz``). They replace the indices
            given by the name in every layer.
        **kwargs
            Passed to the base class, e.g. ``spin_adapt_singles`` (default True here).

        Returns
        -------
        tq.QCircuit

        Examples
        --------
        >>> U = mol.make_upccgsd_ansatz(name="HCB-PNO-UpCCD")
        """
        if (
            not any(o.pair is not None for o in self.orbitals)
            and "SPA" not in name.upper()
            and "PNO" not in name.upper()
        ):
            # no PNO structure (e.g. projected, CLPO or refined orbitals): the excitations of the base class
            return super().make_upccgsd_ansatz(
                include_reference=include_reference,
                name=name,
                indices=indices,
                label=label,
                order=order,
                hcb_optimization=hcb_optimization,
                neglect_z=bool(neglect_z),
                **kwargs,
            )
        # check if the used qubit encoding has a hcb transformation
        try:
            have_hcb_trafo = self.transformation.hcb_to_me() is not None
        except Exception:  # noqa: BLE001
            have_hcb_trafo = False
        name = name.upper()

        # Default Method
        if "SPA" in name and name.split("-")[-1] in ["SPA", "HCB"]:
            name += "-D"

        excitations = name.split("-")[-1]

        if "HCB" in name and "S" in excitations:
            raise SunriseFrayedEndsException(
                f"name={name}, HCB + Singles can't be realized"
            )

        if "HCB" in name and "D" not in excitations:
            warnings.warn(
                f"name={name}, HCB without Doubles has no result ",
                TequilaWarning,
            )

        if "S" not in excitations and "D" not in excitations:
            warnings.warn(
                f"name={name}, neither singles nor doubles requested",
                TequilaWarning,
            )

        if "T" in excitations or "Q" in excitations:
            warnings.warn(
                f"name={name}, only singles and doubles supported",
                TequilaWarning,
            )

        if (
            (have_hcb_trafo and "D" in excitations or "HCB" in name)
            and include_reference
            and hcb_optimization is None
        ):
            hcb_optimization = True

        if hcb_optimization and direct_compiling is None:
            direct_compiling = True

        if ("A" in excitations) and neglect_z is None:
            neglect_z = True
            # spin adaption does not work with z neglected
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = False
        else:
            neglect_z = False
            # switch on by default
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = True

        if direct_compiling and not have_hcb_trafo and "HCB" not in name:
            raise SunriseFrayedEndsException(
                f"direct_compiling={direct_compiling} demanded but no hcb_to_me in transformation={self.transformation}\ntry transformation='ReorderedJordanWigner' "
            )

        if order is None:
            try:
                if "-" in name:
                    order = int(name.split("-")[0])
                else:
                    order = 1
            except Exception:  # noqa: BLE001
                order = 1

        # first layer
        U = QCircuit()
        given_indices = indices
        if indices is not None:
            # raw pairs (p, q) as built by make_pno_upccgsd_ansatz, in the format of the layers ((p, q),)
            given_indices = [
                x if isinstance(x[0], tuple) else self.format_excitation_indices([x])
                for x in indices
            ]
        if hcb_optimization:
            if "D" in excitations and given_indices is None:
                U = self.make_hardcore_boson_pno_upccd_ansatz(
                    include_reference=include_reference,
                    direct_compiling=direct_compiling,
                    label=(label, 0),
                )
            elif include_reference:
                U = self.prepare_hardcore_boson_reference()

            indices0 = [k.name[0] for k in U.extract_variables()]
            if given_indices is None:
                indices1 = self.make_upccgsd_indices(
                    *args, label=label, name=name, exclude=indices0, **kwargs
                )
            else:
                indices1 = [x for x in given_indices if x not in indices0]
            if "D" in excitations:
                U += self.make_hardcore_boson_upccgd_layer(
                    *args, indices=indices1, label=(label, 0), **kwargs
                )
            indices = indices0 + indices1
            if "HCB" not in name and len(U.gates) > 0:
                U = self.hcb_to_me(U=U)
            else:
                assert "S" not in excitations
            if "S" in excitations:
                U += self.make_upccgsd_singles(
                    *args,
                    indices=indices,
                    label=(label, 0),
                    neglect_z=neglect_z,
                    **kwargs,
                )
        else:
            if given_indices is None:
                indices = self.make_upccgsd_indices(
                    *args, label=(label, 0), name=name, **kwargs
                )
            if include_reference:
                U = self.prepare_reference()
            U += self.make_upccgsd_layer(
                *args,
                indices=indices,
                include_singles="S" in excitations,
                include_doubles="D" in excitations,
                label=(label, 0),
                neglect_z=neglect_z,
                **kwargs,
            )

        if order > 1:
            for layer in range(1, order):
                indices = given_indices
                if given_indices is None:
                    indices = self.make_upccgsd_indices(
                        *args, label=(label, layer), name=name, **kwargs
                    )
                if "HCB" in name:
                    U += self.make_hardcore_boson_upccgd_layer(
                        *args, indices=indices, label=(label, layer), **kwargs
                    )
                else:
                    U += self.make_upccgsd_layer(
                        *args,
                        indices=indices,
                        include_singles="S" in excitations,
                        include_doubles="D" in excitations,
                        label=(label, layer),
                        neglect_z=neglect_z,
                        **kwargs,
                    )
        return U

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
