"""Fermionic molecule with MRA-PNO orbitals and integrals from MADNESS."""

from __future__ import annotations

import warnings

from tequila import TequilaWarning

from sunrise.molecules.qubit_base import ParametersQC
from sunrise.molecules.qubit_base.frayedends_interface import (
    FrayedEndsMixin,
    SunriseFrayedEndsException,
)

from ...fermionic_operations import FCircuit
from .fer_base import FermionicBase


class QuantumChemistryFrayed(FrayedEndsMixin, FermionicBase):
    """
    Fermionic molecule with MRA-PNO orbitals computed by madness
    The madness calculation (or the read-in of name_htensor.npy, name_gtensor.npy and name_pnoinfo.txt with n_pno="read")
    is shared with the other natures, see sunrise.molecules.qubit_base.madness_interface for all options
    e.g. sn.Molecule(geometry="...", n_pno=4, nature="fermionic")
    """

    def __init__(self, parameters: ParametersQC, *args, **kwargs):
        super().__init__(parameters, *args, **kwargs)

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
        """Return a UpCCGSD-type FCircuit, with names like "SPA-UpCCD" and "PNO-UpCCD".

        Overrides the base class method. The name has the form ``{order}-{HCB}-{SPA}-{excitations}``.

        Parameters
        ----------
        name : str, optional
            In general ``{HCB}-{SPA}-{excitations}``, e.g. "SPA-UpCCD" or "SPA-D", "SPA-UpCCGD" or
            "SPA-GD", "SPA-UpCCGSD" or "SPA-GSD", "UpCCGSD" or "GSD". "HCB" in the name builds pair
            doubles only, with the electrons treated as pairs (fermionic molecules have no hard-core
            boson qubit reduction), so it cannot be combined with singles. "SPA" uses the separable
            pair ansatz: the excitations are restricted to the PNO structure of the surrogate model.
            The excitations are "S" (only singles), "D" (only doubles), "GSD" (generalized singles
            and doubles) or "GASD" (approximate singles). Default is "UpCCGSD".
        label : hashable, optional
            Label of the variables, named ``(indices, X, (label, layer))`` with X = D or S.
        direct_compiling : bool, optional
            Not used.
        order : int, optional
            Number of repeated layers. Can also be given as the first part of the name, e.g.
            "2-UpCCGSD" or "2-SPA-GSD".
        neglect_z : bool, optional
            Not used: fermionic singles have no Z strings.
        hcb_optimization : bool, optional
            Not used.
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
        FCircuit

        Examples
        --------
        >>> U = mol.make_upccgsd_ansatz(name="HCB-PNO-UpCCD")
        """
        if (
            not any(o.pair is not None for o in self.orbitals)
            and indices is None
            and "SPA" not in name.upper()
            and "PNO" not in name.upper()
        ):
            # no PNO structure (e.g. projected, CLPO or refined orbitals): the excitations of the base class
            return super().make_upccgsd_ansatz(
                include_reference=include_reference,
                name=name,
                label=label,
                order=order,
                **kwargs,
            )
        # the checks below compare upper case letters, as in the qubit and hybrid molecules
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

        if "A" in excitations:
            # spin adaption does not work with z neglected
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = False
        else:
            # switch on by default
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = True

        if order is None:
            try:
                if "-" in name:
                    order = int(name.split("-")[0])
                else:
                    order = 1
            except Exception:  # noqa: BLE001
                order = 1

        # first layer
        U = FCircuit()

        given_indices = indices
        if indices is not None:
            # raw pairs (p, q) as built by make_pno_upccgsd_ansatz, in the format of the layers ((p, q),)
            given_indices = [
                x if isinstance(x[0], tuple) else self.format_excitation_indices([x])
                for x in indices
            ]
        indices = given_indices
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
            neglect_z=False,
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
                        neglect_z=False,
                        **kwargs,
                    )
        return U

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
