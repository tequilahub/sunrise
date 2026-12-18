"""Psi4 backend: integrals, classical methods, amplitudes and RDMs from Psi4 (``Psi4Mixin``) and the
qubit Psi4 molecule.
"""

from __future__ import annotations

import copy
import os
import typing
import warnings
from dataclasses import dataclass

import numpy
import psi4
from tequila import TequilaException, TequilaWarning
from tequila.circuit import QCircuit
from tequila.objective.objective import Variables

from .chemistry_tools import (
    ActiveSpaceData,
    Amplitudes,
    CholeskyTensor,
    ClosedShellAmplitudes,
    NBodyTensor,
    OrbitalData,
    ParametersQC,
)
from .qc_base import QuantumChemistryBase

# Psi4 sets one thread when imported, and numpy shares that OpenMP pool, so all linear algebra in
# the process runs on one core (about 3.5x slower); keep a thread count that was chosen on purpose.
# Psi4's own calculations still run with one thread, see _run_psi4.
if psi4.core.get_num_threads() == 1:
    psi4.set_num_threads(
        int(os.environ.get("OMP_NUM_THREADS", os.cpu_count())), quiet=True
    )


class TequilaPsi4Exception(TequilaException):
    """Exception for errors raised in the Psi4 interface."""


class OpenVQEEPySCFException(TequilaException):
    """Unused exception, apparently copied from the PySCF interface."""


@dataclass
class Psi4Results:
    """Results of a Psi4 run: Psi4 variables, output file, wavefunction and molecule."""

    variables: dict | None = (
        None  # psi4 variables dictionary, storing all computed values
    )
    filename: str | None = None  # psi4 output file
    wfn: (
        psi4.core.Wavefunction | psi4.core.CCWavefunction | psi4.core.CIWavefunction
    ) = None  # psi4 wavefunction
    mol: psi4.core.Molecule = None


class Psi4Mixin:
    """Integrals and classical methods from Psi4, shared by the qubit, fermionic and hybrid
    molecules.

    A restricted Hartree-Fock calculation is run with Psi4 (unless a reference wavefunction is given)
    and its orbitals and integrals are used. Psi4 can then compute energies, CC amplitudes and RDMs,
    and works with the point group symmetry of the molecule. Only closed-shell molecules
    (multiplicity 1) are supported. Put it first in the bases so that it overrides the methods of the
    backend base class (e.g. ``initialize_integral_manager``, ``compute_energy``, ``compute_rdms``), which
    it calls with ``super()``.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set, charge and other molecule parameters.
    active_orbitals : dict or list of int, optional
        Active spatial orbitals, either as list of orbital indices (e.g. ``[0, 1, 3]``)
        or as dictionary with irreps as keys and lists of orbital indices
        within the irrep as values (e.g. ``{"A1": [0, 1], "A2": [0]}``).
        By default all orbitals are active.
    reference_orbitals : dict or list of int, optional
        Orbitals forming the reference, in the same format as ``active_orbitals``.
        By default the first n_electrons/2 orbitals are used.
    frozen_orbitals : dict or list of int, optional
        Orbitals that are frozen (removed from the active space). By default the
        core orbitals if ``parameters.frozen_core`` is set.
    *args, **kwargs
        Passed to the backend base class (e.g. ``transformation``, ``select``). ``ref_wfn`` can be given in
        the kwargs: a Psi4 HF wavefunction (then HF is not recomputed), or a dictionary or filename
        in the format of ``wfn.to_file()``, from which the integrals are computed
        unless they are given as well. ``point_group`` selects the (Abelian) point group Psi4 computes in.
        ``cholesky_tolerance`` (float) stores the Cholesky vectors of the two-body integrals up to this
        tolerance (e.g. 1e-8) instead of the exact integrals, False the exact ones; by default (None) the
        Cholesky vectors with tolerance 1e-8 are stored only if the exact integrals would need more than
        2 GB. The Psi4 HF run is not changed.
    """

    def _make_psi4_active_space_data(self, active_orbitals, reference=None):
        """Convert active and reference orbitals to active space data with the Psi4 frozen orbitals.

        Parameters
        ----------
        active_orbitals : dict or list of int
            Active spatial orbitals, as list of indices or as dictionary
            ``{irrep: [indices within the irrep]}``. If None, None is returned.
            E.g. ``{"A1": [0, 1], "A2": [0]}`` means the orbitals 0A1, 1A1 and 0A2, and
            ``[0, 1, 3]`` means the spatial orbitals 0, 1 and 3.
        reference : dict or list of int, optional
            Orbitals forming the reference, in the same format. By default the first
            n_electrons/2 orbitals, which are then removed from the active orbitals.

        Returns
        -------
        ActiveSpaceDataPsi4 or None
            Active and reference indices (spatial orbitals) and the frozen_docc and
            frozen_uocc Psi4 options (None if the active space is not Psi4 representable).
        """

        if active_orbitals is None:
            return None

        @dataclass
        class ActiveSpaceDataPsi4(ActiveSpaceData):
            """Active space data with the frozen orbitals as Psi4 options."""

            frozen_docc: list = None  # frozen reference orbitals grouped by irrep (psi4 option, if None then the active space can not be represented by psi4)
            frozen_uocc: list = None  # frozen virtual orbitals grouped by irrep (psi4 option, if None then the active space can not be represented by psi4)

            def __str__(self):
                """Return the active space data with the frozen_docc and frozen_uocc options."""
                result = super().__str__()
                result += "{key:15} : {value:15} \n".format(
                    key="frozen_docc", value=str(self.frozen_docc)
                )
                result += "{key:15} : {value:15} \n".format(
                    key="frozen_uocc", value=str(self.frozen_uocc)
                )
                return result

            @property
            def psi4_representable(self):
                """bool : whether Psi4 can represent the active space with frozen_docc and frozen_uocc (needs the standard reference orbitals)."""
                standard_ref = [
                    not self.reference_orbitals or self.reference_orbitals[0] == 0
                ] + [
                    self.reference_orbitals[i] == self.reference_orbitals[i + 1] - 1
                    for i in range(len(self.reference_orbitals) - 1)
                ]
                return (
                    self.frozen_docc is not None
                    and self.frozen_uocc is not None
                    and all(standard_ref)
                )

        # transform irrep notation to absolute ints
        active_idx = active_orbitals
        ref_idx = reference
        if isinstance(active_orbitals, dict):
            active_idx = []
            for key, value in active_orbitals.items():
                active_idx += [
                    self.orbitals_by_irrep[key.upper()][i].idx_total for i in value
                ]
        elif active_orbitals is None:
            active_idx = [i for i in range(self.n_orbitals)]

        # the doubly occupied orbitals of the scf, the lowest ones in energy unless set from the wavefunction
        n_docc = len(self.integral_manager.active_space.reference_orbitals)
        standard_ref = sorted(self._scf_occupations()[0] or range(n_docc))
        if isinstance(reference, dict):
            ref_idx = []
            for key, value in reference.items():
                orbitals = [self.orbitals_by_irrep[key.upper()][i] for i in value]
                ref_idx += [x.idx_total for x in orbitals]
                ref_idx = sorted(ref_idx)
        elif reference is None:
            ref_idx = standard_ref

        # determine if the active space can be represented by psi4
        # reference needs to be the scf reference
        # all frozen orbitals need to be without gaps since we can not freeze individual orbitals
        frozen_docc = None
        if ref_idx == standard_ref:
            frozen_docc = [0] * self.nirrep
            frozen_docc_all = [
                self.orbitals[i]
                for i in standard_ref
                if self.orbitals[i].idx_total not in active_idx
            ]
            for i, irrep in enumerate(self.irreps):
                sorted_array = sorted(
                    [
                        x.idx_irrep
                        for x in frozen_docc_all
                        if x.irrep.upper() == irrep.upper()
                    ]
                )
                frozen_docc[i] = len(sorted_array)
                if len(sorted_array) > 0 and (
                    sorted_array[0] != 0 and sorted_array[-1] != len(sorted_array) - 1
                ):
                    frozen_docc = None
                    print(
                        f"active space not CAS type: frozen_docc of {irrep} ",
                        sorted_array,
                    )
                    break

        # and the same for the unoccupied ones
        frozen_uocc = None
        if frozen_docc is not None:
            frozen_uocc = [0] * self.nirrep
            frozen_uocc_all = [
                o for o in self.orbitals if o.idx_total not in active_idx + ref_idx
            ]
            for i, irrep in enumerate(self.irreps):
                if irrep not in self.orbitals_by_irrep:
                    continue
                sorted_array = sorted(
                    [
                        x.idx_irrep
                        for x in frozen_uocc_all
                        if x.irrep.upper() == irrep.upper()
                    ]
                )
                frozen_uocc[i] = len(sorted_array)
                last = self.orbitals_by_irrep[irrep][-1]
                if len(sorted_array) > 0 and (
                    sorted_array[-1] != last.idx_irrep
                    or sorted_array[-1] != sorted_array[0] + len(sorted_array) - 1
                ):
                    frozen_uocc = None
                    break

        return ActiveSpaceDataPsi4(
            active_orbitals=sorted(active_idx),
            reference_orbitals=sorted(ref_idx),
            singly_occupied_orbitals=sorted(
                self.integral_manager.active_space.singly_occupied_orbitals
            ),
            frozen_docc=frozen_docc,
            frozen_uocc=frozen_uocc,
        )

    def __init__(
        self,
        parameters: ParametersQC,
        active_orbitals=None,
        reference_orbitals=None,
        frozen_orbitals=None,
        *args,
        **kwargs,
    ):
        """See the class docstring."""
        psi4.core.clean()
        psi4.core.clean_options()
        psi4.core.clean_variables()

        ref_wfn = kwargs.pop("ref_wfn", None)
        if ref_wfn is not None and not isinstance(ref_wfn, psi4.core.Wavefunction):
            # psi4 prints the basis set it builds, to the output of the HF computation instead of stdout
            psi4.core.set_output_file(f"{parameters.filename}_hf.out", True)
            ref_wfn = psi4.core.Wavefunction.from_file(ref_wfn)

        self.psi4_mol = psi4.geometry(parameters.get_geometry_string(ghost="psi4"))
        psi4.activate(self.psi4_mol)
        # the point group psi4 computes in, psi4 only supports Abelian groups (for e.g. D4h it keeps its own choice)
        self._psi4_point_group = self.psi4_mol.point_group().symbol()
        if kwargs.get("point_group") is not None and kwargs["point_group"].lower() in (
            "c1",
            "ci",
            "c2",
            "cs",
            "d2",
            "c2v",
            "c2h",
            "d2h",
        ):
            self._psi4_point_group = kwargs["point_group"]
        if ref_wfn is not None:
            # the one the wavefunction was computed in
            self._psi4_point_group = ref_wfn.molecule().point_group().symbol()

        self.energies = {}  # history to avoid recomputation
        self.logs = {}  # store full psi4 output
        if ref_wfn is not None:
            self.energies["hf"] = ref_wfn.energy()
            self.logs["hf"] = Psi4Results(
                variables=ref_wfn.variables(), wfn=ref_wfn, mol=ref_wfn.molecule()
            )

        # psi4 active space will be formed later
        super().__init__(
            *args,
            parameters=parameters,
            active_orbitals=None,
            reference_orbitals=reference_orbitals,
            frozen_orbitals=[],
            ref_wfn=ref_wfn,
            **kwargs,
        )

        oenergies = []
        for i in self.irreps:
            oenergies += [
                (i, j, x) for j, x in enumerate(self.orbital_energies(irrep=i))
            ]

        oenergies = sorted(oenergies, key=lambda x: x[2])

        for x in self.orbitals:
            x.irrep = oenergies[x.idx_total][0]
            x.idx_irrep = oenergies[x.idx_total][1]
            x.energy = oenergies[x.idx_total][2]

        orbitals_by_irrep = {o.irrep: [] for o in self.orbitals}
        for o in self.orbitals:
            orbitals_by_irrep[o.irrep] += [o]

        self.orbitals_by_irrep = orbitals_by_irrep
        docc, socc = self._scf_occupations()
        if socc and reference_orbitals is None:
            # ROHF occupies the orbitals per irrep, not always the lowest in energy
            self.integral_manager.active_space.reference_orbitals = docc
            self.integral_manager.active_space.singly_occupied_orbitals = socc
        if reference_orbitals is None:
            reference_orbitals = [x.idx_total for x in self.reference_orbitals]

        if active_orbitals is None:
            active_orbitals = [i for i in range(self.n_orbitals)]

        if frozen_orbitals is None and self.parameters.frozen_core:
            frozen_orbitals = [
                i for i in range(self.parameters.get_number_of_core_electrons() // 2)
            ]

        def list_to_irrep_dict(orbital_list):
            """Group a list of orbitals with total indices by irrep, as dictionary ``{irrep: [indices within the irrep]}``."""
            # assume we have been given a list of orbitals with their total indices instead of a dictionary with irreps
            active_dict = {}
            if orbital_list is None:
                return active_dict
            for x in orbital_list:
                orbital = self.orbitals[x]
                if orbital.irrep not in active_dict:
                    active_dict[orbital.irrep] = [orbital.idx_irrep]
                else:
                    active_dict[orbital.irrep] += [orbital.idx_irrep]
            return active_dict

        if not hasattr(active_orbitals, "keys"):
            active_orbitals = list_to_irrep_dict(active_orbitals)

        if not hasattr(reference_orbitals, "keys"):
            reference_orbitals = list_to_irrep_dict(reference_orbitals)

        if not hasattr(frozen_orbitals, "keys"):
            frozen_orbitals = list_to_irrep_dict(frozen_orbitals)

        # remove frozen-orbitals from active orbitals
        for k, v in frozen_orbitals.items():
            for x in v:
                if k in active_orbitals and x in active_orbitals[k]:
                    active_orbitals[k].remove(x)

        self.integral_manager.active_space = self._make_psi4_active_space_data(
            active_orbitals=active_orbitals, reference=reference_orbitals
        )
        if ref_wfn is None:
            # need to recompute
            # (psi4 won't take over active space information otherwise)
            if kwargs.get("point_group") is not None:
                # the molecule took the point group, psi4 computes in its Abelian one
                kwargs["point_group"] = self._psi4_point_group
            self.compute_energy(*args, method="hf", recompute=True, **kwargs)
        self.ref_wfn = self.logs["hf"].wfn

        # the backend base class was initialized before the active space was known
        self._update_after_active_space(*args, **kwargs)

        self.kwargs = kwargs

    def _scf_occupations(self) -> tuple[list, list]:
        """Return the doubly and singly occupied orbitals (total indices) of the Psi4 scf wavefunction.

        Returns
        -------
        tuple of (list of int, list of int)
            Empty lists for a closed shell or if there is no wavefunction yet.
        """
        if "hf" not in self.logs or not hasattr(self, "orbitals_by_irrep"):
            return [], []
        wfn = self.logs["hf"].wfn
        if not wfn.soccpi().sum():
            return [], []
        docc, socc = [], []
        for h, irrep in enumerate(self.irreps):
            orbitals = self.orbitals_by_irrep.get(irrep, [])
            nd, ns = wfn.doccpi()[h], wfn.soccpi()[h]
            docc += [o.idx_total for o in orbitals[:nd]]
            socc += [o.idx_total for o in orbitals[nd : nd + ns]]
        return sorted(docc), sorted(socc)

    def _update_after_active_space(self, *args, **kwargs):
        """Hook for the backend class, called once the Psi4 active space is set (e.g. to rebuild the transformation for the number of active orbitals).

        Receives the ``*args`` and ``**kwargs`` of ``__init__``.
        """

    def __deepcopy__(self, memo):
        """Copy the molecule, sharing the Psi4 objects (C++ bindings that cannot be copied)."""
        # psi4.core objects are C++ bindings that cannot be pickled, so deepcopy fails on them.
        # They are only read after construction, so the copy shares them instead of duplicating them.
        memo[id(self.psi4_mol)] = self.psi4_mol
        # compute_energy('hf') replaces logs['hf'], the reference wavefunction can then only be here
        memo[id(self.ref_wfn)] = self.ref_wfn
        for log in self.logs.values():
            memo[id(log.wfn)] = log.wfn
            memo[id(log.mol)] = log.mol
        result = self.__class__.__new__(self.__class__)
        memo[id(self)] = result
        result.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return result

    def _backend_data(self):
        """Return the data stored by ``save`` (the serialized reference wavefunction), or None if Psi4 cannot serialize it."""
        # the reference wavefunction in the psi4 serialization (plain types and numpy arrays), given back as ref_wfn on load
        try:
            return {"ref_wfn": self.ref_wfn.to_file()}
        except psi4.ValidationError as e:
            # e.g. psi4 can not serialize custom basis sets
            warnings.warn(
                f"the psi4 wavefunction can not be saved ({e}), the molecule is loaded with the base backend",
                TequilaWarning,
            )
            return None

    @property
    def nirrep(self):
        """int : number of irreps of the point group used by Psi4."""
        return self.ref_wfn.nirrep()

    def orbital_energies(
        self, irrep: int | str | None = None, beta: bool = False, wfn=None
    ):
        """Return the orbital energies of one irrep, or of all orbitals by default.

        Parameters
        ----------
        irrep : int or str, optional
            Irrep given by its number (Psi4 uses Cotton ordering, see
            http://www.psicode.org/psi4manual/master/psithonmol.html#table-irrepordering) or by its
            name (e.g. "A1"). If None, or if the point group is C1, all energies are returned.
        beta : bool, optional
            Return the energies of the beta orbitals instead of the alpha ones.
        wfn : psi4.core.Wavefunction, optional
            Wavefunction to read the energies from. Default is the reference wavefunction.

        Returns
        -------
        list of float or numpy.ndarray
            All orbital energies as list, or the array of the energies of the given irrep.
        """
        if wfn is None:
            wfn = self.ref_wfn

        if hasattr(irrep, "upper"):
            irrep = self.irreps.index(irrep.upper())

        if beta:
            tmp = psi4.driver.p4util.numpy_helper._to_array(
                wfn.epsilon_b(), dense=False
            )
        else:
            tmp = psi4.driver.p4util.numpy_helper._to_array(
                wfn.epsilon_a(), dense=False
            )

        if irrep is None or self._psi4_point_group.lower() == "c1":
            result = []
            for x in tmp:
                result += [x]
            return result
        else:
            return tmp[irrep]

    def initialize_integral_manager(self, *args, **kwargs):
        """Run (or reuse) the Psi4 HF calculation and set up the integral manager with its orbitals and integrals."""
        # get HF wavefunction and orbital coefficients
        ref_wfn = kwargs.pop("ref_wfn", None)
        cholesky_tolerance = kwargs.pop("cholesky_tolerance", None)
        if ref_wfn is not None:
            hf_energy = ref_wfn.energy()
        else:
            hf_energy = self.compute_energy(
                method="hf",
                ignore_active_space=True,
                options={"RHF__FAIL_ON_MAXITER": False},
                point_group=self._psi4_point_group,
            )
            ref_wfn = self.logs["hf"].wfn

        if "one_body_integrals" not in kwargs:
            # the integrals in the atomic basis and the orbitals of the wavefunction, unless they are given
            # (e.g. stored by mol.save, the orbitals can differ from the HF ones)
            if ref_wfn.nirrep() != 1:
                wfn = ref_wfn.c1_deep_copy(ref_wfn.basisset())
            else:
                wfn = ref_wfn
            Ca = numpy.asarray(wfn.Ca())

            basisset = ref_wfn.basisset()
            mints = psi4.core.MintsHelper(basisset)

            # get integrals in atomic basis
            S = numpy.asarray(mints.ao_overlap())
            h = numpy.asarray(wfn.H())
            c = float(wfn.variables()["NUCLEAR REPULSION ENERGY"])
            exact_bytes = basisset.nbf() ** 4 * 8
            auto = (
                cholesky_tolerance is None and exact_bytes > CholeskyTensor.auto_bytes
            )
            if auto:
                cholesky_tolerance = CholeskyTensor.default_tolerance
            if cholesky_tolerance:
                offsets = [
                    basisset.shell_to_basis_function(i)
                    for i in range(basisset.nshell())
                ] + [basisset.nbf()]
                nsh = basisset.nshell()
                diagonal = numpy.zeros((offsets[-1], offsets[-1]))
                for i in range(nsh):
                    for j in range(nsh):
                        b = numpy.asarray(mints.ao_eri_shell(i, j, i, j))
                        diagonal[
                            offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]
                        ] = numpy.einsum("pqpq -> pq", b)

                def eri_block(i, j):
                    block = numpy.empty(
                        (
                            offsets[-1],
                            offsets[-1],
                            offsets[i + 1] - offsets[i],
                            offsets[j + 1] - offsets[j],
                        )
                    )
                    for m in range(nsh):
                        for n in range(nsh):
                            block[
                                offsets[m] : offsets[m + 1], offsets[n] : offsets[n + 1]
                            ] = numpy.asarray(mints.ao_eri_shell(m, n, i, j))
                    return block

                g = CholeskyTensor.from_blocks(
                    diagonal, offsets, eri_block, tolerance=cholesky_tolerance
                )
                if auto:
                    warnings.warn(
                        f"stored Cholesky vectors ({g.vectors.nbytes / 1e9:.2f} GB, tolerance "
                        f"{cholesky_tolerance:.0e}) instead of the exact two-body integrals "
                        f"({exact_bytes / 1e9:.2f} GB); pass cholesky_tolerance=False to keep the exact ones",
                        TequilaWarning,
                    )
            else:
                g = numpy.asarray(mints.ao_eri())
                g = NBodyTensor(elems=numpy.asarray(g), ordering="chem")

            kwargs["overlap_integrals"] = S
            kwargs["two_body_integrals"] = g
            kwargs["one_body_integrals"] = h
            kwargs["constant_term"] = c
            kwargs["orbital_coefficients"] = Ca
            kwargs["orbital_type"] = "hf"
            kwargs["basis_name"] = self.parameters.basis_set
        kwargs["basis_type"] = "GBS"
        kwargs.setdefault("basis_convention", "psi4")

        irreps = [
            self.psi4_mol.point_group().char_table().gamma(i).symbol().upper()
            for i in range(ref_wfn.nirrep())
        ]

        self.irreps = irreps

        oenergies = []
        for i in self.irreps:
            oenergies += [
                (i, j, x)
                for j, x in enumerate(self.orbital_energies(irrep=i, wfn=ref_wfn))
            ]

        oenergies = sorted(oenergies, key=lambda x: x[2])

        orbitals = kwargs.get("orbitals", None)

        if orbitals is None:
            orbitals = [
                OrbitalData(idx_total=i)
                for i in range(kwargs["one_body_integrals"].shape[0])
            ]

        for x in orbitals:
            x.irrep = oenergies[x.idx_total][0]
            x.idx_irrep = oenergies[x.idx_total][1]
            x.energy = oenergies[x.idx_total][2]

        kwargs["orbitals"] = orbitals

        # set some psi4 specific features
        self.ref_energy = hf_energy
        self.ref_wfn = ref_wfn
        self.irreps = irreps

        return super().initialize_integral_manager(*args, **kwargs)

    def compute_ccsd_amplitudes(self):
        """Compute the CCSD amplitudes with Psi4, see ``compute_amplitudes``.

        Examples
        --------
        >>> amplitudes = mol.compute_ccsd_amplitudes()
        """
        return self.compute_amplitudes(method="ccsd")

    def _run_psi4(
        self,
        options: dict,
        method=None,
        return_wfn=True,
        point_group=None,
        filename: str | None = None,
        guess_wfn=None,
        ref_wfn=None,
        ignore_active_space=False,
        *args,
        **kwargs,
    ):
        """Run a Psi4 calculation and return ``(energy, wavefunction)``; the output goes to ``filename``."""
        psi4.core.clean()
        psi4.core.clean_variables()
        psi4.core.clean_options()

        # psi4 itself keeps one thread unless asked: with several, degenerate orbitals can come out
        # rotated differently from run to run; numpy gets its threads back below
        numpy_threads = psi4.core.get_num_threads()
        psi4.set_num_threads(kwargs.get("threads", 1), quiet=True)

        if filename is None:
            filename = f"{self.parameters.filename}_{method}.out"

        psi4.core.set_output_file(filename)

        # easier guess read in
        if guess_wfn is not None:
            if isinstance(guess_wfn, Psi4Mixin):
                guess_wfn = guess_wfn.logs["hf"].wfn
            if isinstance(guess_wfn, str):
                guess_wfn = psi4.core.Wavefunction.from_file(guess_wfn)
            guess_wfn.to_file(guess_wfn.get_scratch_filename(180))  # this is necessary
            options["guess"] = "read"

        # prevent known flaws
        if "guess" in options and options["guess"].lower() == "read":
            options["basis_guess"] = False
            # additionally the outputfile needs to be the same
            # as in the previous guess
            # this can not be determined here
            # better pass down a guess_wfn

        mol = psi4.geometry(self.parameters.get_geometry_string(ghost="psi4"))
        mol.set_multiplicity(self.parameters.multiplicity)
        if self.parameters.multiplicity != 1:
            # restricted open shell, the orbitals of the high-spin reference
            options = {"reference": "rohf", **options}
        mol.set_molecular_charge(self.parameters.charge)

        if point_group is not None:
            mol.reset_point_group(point_group.lower())

        if ref_wfn is None and hasattr(self, "ref_wfn"):
            ref_wfn = self.ref_wfn

        if point_group is not None and point_group.lower() == "c1":
            ref_wfn = None  # ref_wfn.c1_deep_copy(ref_wfn.basisset())  # CC will not converge otherwise
            guess_wfn = None

        psi4.activate(mol)

        psi4.set_options(options)
        if ref_wfn is None or method.lower() == "hf":
            energy, wfn = psi4.energy(
                name=method.lower(), return_wfn=return_wfn, molecule=mol
            )
        else:
            energy, wfn = psi4.energy(
                name=method.lower(),
                ref_wfn=ref_wfn,
                return_wfn=return_wfn,
                molecule=mol,
                guess_wfn=guess_wfn,
            )
        self.energies[method.lower()] = energy
        self.logs[method.lower()] = Psi4Results(
            filename=filename,
            variables=copy.deepcopy(psi4.core.variables()),
            wfn=wfn,
            mol=mol,
        )
        psi4.set_num_threads(numpy_threads, quiet=True)
        return energy, wfn

    def _extract_active_space(self, arr):
        """Restrict CCSD amplitudes to the active space, if one is set."""
        if self.integral_manager.active_space is None or (
            len(self.integral_manager.active_space.active_orbitals)
            == self.integral_manager.one_body_integrals.shape[0]
        ):
            return arr

        if isinstance(arr, ClosedShellAmplitudes):
            result = {}
            for k, v in arr.__dict__.items():
                if v is not None:
                    result[k] = self._extract_active_space(arr=v)

            return ClosedShellAmplitudes(**result)
        asd = self.integral_manager.active_space
        aocc = [i for i in asd.active_orbitals if i in asd.reference_orbitals]
        avir = [i for i in asd.active_orbitals if i not in asd.reference_orbitals]
        assert self.n_orbitals == len(aocc) + len(avir)
        assert self.n_electrons == len(aocc) * 2

        n_orb_total = len(self.orbitals)
        n_electrons_total = self.n_electrons + 2 * len(asd.frozen_reference_orbitals)
        nocc = n_electrons_total // 2
        nvirt = n_orb_total - nocc
        avir = [x - nocc for x in avir]
        nav = len(avir)
        nao = len(aocc)

        arr_shape = arr.shape
        final_shape = []
        active_sets = []

        for i in arr_shape:
            if i == nocc:
                final_shape.append(nao)
                active_sets.append(aocc)
            elif i == nvirt:
                final_shape.append(nav)
                active_sets.append(avir)
            else:
                assert i == nocc + nvirt
                final_shape.append(nao + nav)
                active_sets.append(aocc + avir)

        final_shape = tuple(final_shape)

        def func(*args):
            """Return 1 if all indices lie in the active sets of their axes, else 0."""
            result = 1
            for i in range(len(args)):
                result *= args[i] in active_sets[i]
            return result

        c = numpy.fromfunction(
            function=numpy.vectorize(func), shape=arr_shape, dtype=int
        )

        return numpy.extract(condition=c, arr=arr).reshape(final_shape)

    # def compute_mp2_amplitudes(self, active_orbitals=None, *args, **kwargs) -> ClosedShellAmplitudes:
    #    return self._extract_active_space(super().compute_mp2_amplitudes(*args, **kwargs))

    def compute_amplitudes(
        self,
        method: str,
        options: dict | None = None,
        filename: str | None = None,
        *args,
        **kwargs,
    ) -> Amplitudes | ClosedShellAmplitudes:
        """Compute coupled-cluster amplitudes with Psi4.

        Parameters
        ----------
        method : str
            Psi4 method, e.g. "ccsd". For "mp2" the base class implementation is used.
        options : dict, optional
            Psi4 options.
        filename : str, optional
            Psi4 output file. Default is ``{parameters.filename}_{method}.out``.
        **kwargs
            Passed to the Psi4 run.

        Returns
        -------
        ClosedShellAmplitudes or Amplitudes
            Amplitudes, restricted to the active space if one is set.

        Raises
        ------
        TequilaPsi4Exception
            If Psi4 fails to compute the amplitudes.
        """
        if options is None:
            options = {}

        options["basis"] = self.parameters.basis_set

        if method.lower() == "mp2":
            return self.compute_mp2_amplitudes()
        try:
            psi4.core.clean_options()
            psi4.core.clean_variables()
            _energy, wfn = self._run_psi4(
                *args,
                method=method,
                options=options,
                point_group="c1",
                ref_wfn=self.ref_wfn.c1_deep_copy(self.ref_wfn.basisset()),
                filename=filename,
                **kwargs,
            )
            all_amplitudes = wfn.get_amplitudes()
            # not isinstance(..., psi4.core.RHF): a reference wavefunction loaded from a file is a psi4.core.Wavefunction
            reference = wfn.reference_wavefunction()
            closed_shell = reference.same_a_b_orbs() and reference.same_a_b_dens()
            if closed_shell:
                return self._extract_active_space(
                    ClosedShellAmplitudes(
                        **{k: v.to_array() for k, v in all_amplitudes.items()}
                    )
                )
            else:
                assert (
                    self.integral_manager.active_space_is_trivial()
                )  # only for closed-shell currently
                return Amplitudes(
                    **{k: v.to_array() for k, v in all_amplitudes.items()}
                )
        except Exception as e:
            raise TequilaPsi4Exception(
                f"\nFailed to compute {method} amplitudes.\n"
                "Make sure that you don't read in previous wavefunctions."
                "Active spaces might get you in trouble."
            ) from e

    def compute_energy(
        self,
        method: str = "fci",
        options=None,
        recompute: bool = True,
        ignore_active_space=False,
        *args,
        **kwargs,
    ):
        """Compute the energy of a classical method with Psi4.

        The active space of the molecule is passed to Psi4 as frozen orbitals, if
        it can be represented there.

        Parameters
        ----------
        method : str, optional
            Psi4 method, e.g. "hf", "mp2", "ccsd", "fci". Default is "fci".
        options : dict, optional
            Psi4 options.
        recompute : bool, optional
            If False, return the stored energy of a previous calculation of this
            method when available. Default is True.
        ignore_active_space : bool, optional
            Compute in the full orbital space.
        **kwargs
            Passed to the Psi4 run, e.g. ``point_group``, ``filename``, ``guess_wfn``.
            ``threads`` sets the number of Psi4 threads.

        Returns
        -------
        float
            Total energy.
        """
        if (
            not recompute
            and method.lower() in self.energies
            and "point_group" not in kwargs
        ):
            return self.energies[method.lower()]

        if options is None:
            options = {}

        options["basis"] = self.parameters.basis_set
        if (
            not ignore_active_space
            and not self.integral_manager.active_space_is_trivial()
            and self.active_space.psi4_representable
        ):
            options["frozen_docc"] = self.active_space.frozen_docc
            if sum(self.active_space.frozen_uocc) > 0 and method.lower() not in [
                "hf",
                "fci",
                "detci",
            ]:
                print(
                    f"There are known issues with some psi4 methods and frozen virtual orbitals. Proceed with fingers crossed for {method}."
                )
            options["frozen_uocc"] = self.active_space.frozen_uocc
        if (
            not ignore_active_space
            and not self.active_space.psi4_representable
            and not self.integral_manager.active_space_is_trivial()
        ):
            warnings.warn(
                "Warning: Active space is not Psi4 representable", TequilaWarning
            )
        try:
            return self._run_psi4(
                *args,
                method=method,
                options=options,
                ignore_active_space=ignore_active_space,
                **kwargs,
            )[0]
        except RuntimeError as error:
            # e.g. one active electron: the reference is the only determinant of its symmetry
            single = "at least two determinants" in str(error)
            same_space = not ignore_active_space and (
                self.integral_manager.active_space_is_trivial()
                or self.active_space.psi4_representable
            )
            if not (single and same_space):
                raise
            energy = self._reference_determinant_energy()
            self.energies[method.lower()] = energy
            return energy

    def _reference_determinant_energy(self):
        """Return the energy of the reference determinant from the integrals of the active space."""
        c, h, g = self.get_integrals(ordering="chem")
        g = g.elems
        docc = [o.idx for o in self.reference_orbitals]
        socc = [o.idx for o in self.singly_occupied_orbitals]
        alpha, beta = docc + socc, docc

        def same_spin(occ):
            return sum(g[i, i, j, j] - g[i, j, j, i] for i in occ for j in occ) / 2

        one_body = sum(h[i, i] for i in alpha) + sum(h[i, i] for i in beta)
        coulomb = sum(g[i, i, j, j] for i in alpha for j in beta)
        return float(c + one_body + same_spin(alpha) + same_spin(beta) + coulomb)

    def __str__(self):
        """Return a summary of the molecule with the Psi4 point groups and irreps."""
        result = super().__str__()
        result += "\nPsi4 Data\n"
        result += "{key:15} : {value:15} \n".format(
            key="Point Group (full)", value=self.psi4_mol.get_full_point_group().lower()
        )
        result += "{key:15} : {value:15} \n".format(
            key="Point Group (used)", value=self._psi4_point_group
        )
        result += "{key:15} : {value} \n".format(key="nirrep", value=self.nirrep)
        result += "{key:15} : {value} \n".format(key="irreps", value=self.irreps)
        result += "{key:15} : {value:15} \n".format(
            key="mos per irrep",
            value=str(
                [len(self.orbital_energies(irrep=i)) for i in range(self.nirrep)]
            ),
        )

        return result

    @property
    def rdm1(self) -> tuple:
        """numpy.ndarray or tuple : one-electron reduced density matrix, see ``QuantumChemistryBase.rdm1``."""
        return super().rdm1

    @property
    def rdm2(self) -> tuple:
        """numpy.ndarray or tuple : two-electron reduced density matrix, see ``QuantumChemistryBase.rdm2``."""
        return super().rdm2

    def compute_rdms(
        self,
        U: QCircuit = None,
        variables: Variables = None,
        spin_free: bool = True,
        get_rdm1: bool = True,
        get_rdm2: bool = True,
        psi4_method: str | None = None,
        psi4_options: dict | None = None,
        *args,
        **kwargs,
    ):
        r"""Compute the 1- and 2-RDM, from a circuit or with Psi4.

        Same as ``QuantumChemistryBase.compute_rdms``, with the additional option to use
        a Psi4 CI calculation (``psi4_method``) instead of a circuit. The matrices are stored
        and available as ``rdm1`` and ``rdm2``; nothing is returned. The Psi4 2-RDM is converted to
        the physics (Dirac) ordering, ``rdm2[p, q, r, s] = <a^p a^q a_s a_r>``.

        Parameters
        ----------
        U : tq.QCircuit, optional
            Circuit preparing the state :math:`\psi = U |0\rangle`. Not needed if
            ``psi4_method`` is given.
        variables : dict, optional
            Values of the variables of ``U``, if it is parametrized.
        spin_free : bool, optional
            Return spin-free matrices (summed over spin) instead of spin orbital ones.
        get_rdm1, get_rdm2 : bool, optional
            Whether to compute the 1-RDM and/or the 2-RDM. If both are needed, compute
            them at once. Entries ``detci__opdm`` and ``detci__tpdm`` in ``psi4_options`` have priority.
        psi4_method : str, optional
            Psi4 method to use. Only methods returning a CIWavefunction are supported
            (e.g. "detci" with ``detci__ex_level`` in the options, "fci", "cisdt", "casscf");
            "cisd" is converted to "detci" with ``ex_level=2``.
        psi4_options : dict, optional
            Psi4 options, e.g. the excitation level of "detci". Default excitation level is 2.
            If "detci__opdm" (1-RDM) or "detci__tpdm" (2-RDM) are not included, ``get_rdm1`` and
            ``get_rdm2`` decide; if both are given, ``psi4_options`` takes priority.

        Examples
        --------
        >>> mol.compute_rdms(U=None, psi4_method="detci", psi4_options={"detci__ex_level": 2})
        """
        if psi4_options is None:
            psi4_options = {}
        if not psi4_method:
            return super().compute_rdms(
                *args,
                U=U,
                variables=variables,
                spin_free=spin_free,
                get_rdm1=get_rdm1,
                get_rdm2=get_rdm2,
                **kwargs,
            )
        else:
            # Get 1- and 2-particle reduced density matrix via Psi4 CISD computation
            # If "cisd" is chosen, change to "detci" (default is excitation level 2 anyhow) to obtain a CIWavefunction
            if psi4_method.lower() == "cisd":
                print(
                    "Changed psi4_method from 'cisd' to 'detci' with ex_level=2 s.th. psi4 returns a CIWavefunction."
                )
                psi4_method = "detci"
            # Set options if not handed over
            psi4_options = {
                k.lower(): v for k, v in psi4_options.items()
            }  # set to lower-case for string comparison
            if "detci__opdm" not in psi4_options:
                psi4_options.update({"detci__opdm": get_rdm1})
            if "detci__tpdm" not in psi4_options:
                psi4_options.update({"detci__tpdm": get_rdm2})
            if psi4_method.lower() == "detci" and "detci__ex_level" not in psi4_options:
                psi4_options.update({"detci__ex_level": 2})  # use CISD as default
                print(psi4_options)

            # Compute and set matrices
            self.compute_energy(psi4_method, options=psi4_options)
            wfn = self.logs[psi4_method].wfn
            if psi4_options["detci__opdm"]:
                rdm1 = psi4.driver.p4util.numpy_helper._to_array(
                    wfn.get_opdm(-1, -1, "SUM", False), dense=True
                )
                self._rdm1 = rdm1
            if psi4_options["detci__tpdm"]:
                rdm2 = psi4.driver.p4util.numpy_helper._to_array(
                    wfn.get_tpdm("SUM", False), dense=True
                )
                rdm2 = NBodyTensor(elems=rdm2, ordering="chem")
                rdm2.reorder(
                    to="phys"
                )  # RDMs in physics ordering (cp. to NBodyTensor in qc_base.py)
                rdm2 = 2 * rdm2.elems  # Factor 2 since psi4 normalizes 2-rdm by 1/2
                self._rdm2 = rdm2

    def perturbative_f12_correction(
        self,
        rdm1: numpy.ndarray | None = None,
        rdm2: numpy.ndarray | None = None,
        gamma: float = 1.4,
        n_ri: int | None = None,
        cabs_type: str = "active",
        cabs_options: dict | None = None,
        **kwargs,
    ) -> float:
        """Compute the spin-free [2]_R12 explicitly correlated energy correction.

        Only the 1- and 2-RDM of a reference method are needed, either given directly
        or computed through ``kwargs``. The correction is added to the energy of the
        reference method.

        Parameters
        ----------
        rdm1 : numpy.ndarray, optional
            One-electron reduced density matrix.
        rdm2 : numpy.ndarray, optional
            Two-electron reduced density matrix (spin-free), in the physics (Dirac) ordering as
            returned by ``compute_rdms``.
        gamma : float, optional
            Exponent of the correlation factor f_12 = -1/gamma * exp(-gamma*r_12). Default is 1.4.
        n_ri : int, optional
            Dimension of the RI basis. By default the largest available one is used.
        cabs_type : str {"active", "cabs+"}, optional
            "active" uses the basis set as approximate CBS and an active space as OBS.
            "cabs+" uses the CABS+ approach of Valeev, Chem. Phys. Lett. 395, 190 (2004),
            doi:10.1016/j.cplett.2004.07.061, which needs ``cabs_options["cabs_name"]``.
            Default is "active".
        cabs_options : dict, optional
            Options for "cabs+": ``cabs_name`` (CABS basis set) and ``lindep_tol``.
        **kwargs
            Needed if the RDMs are not given: ``U`` and ``variables`` (to compute them from a
            circuit) or ``rdm__psi4_method`` and ``rdm__psi4_options`` (to compute them
            with Psi4, see ``compute_rdms``).

        Returns
        -------
        float
            The F12 correction to the energy.

        Examples
        --------
        >>> mol = sun.Molecule(geometry="He 0.0 0.0 0.0", basis_set="cc-pvdz",
        ...                    active_orbitals=[0, 1], point_group="c1")
        >>> dE = mol.perturbative_f12_correction(
        ...     cabs_type="cabs+", cabs_options={"cabs_name": "cc-pvqz"},
        ...     rdm__psi4_method="detci")
        """
        from .f12_corrections._f12_correction_psi4 import (
            ExplicitCorrelationCorrectionPsi4,
        )

        correction = ExplicitCorrelationCorrectionPsi4(
            mol=self,
            rdm1=rdm1,
            rdm2=rdm2,
            gamma=gamma,
            n_ri=n_ri,
            cabs_type=cabs_type,
            cabs_options=cabs_options,
            **kwargs,
        )

        return correction.compute()


class QuantumChemistryPsi4(Psi4Mixin, QuantumChemistryBase):
    """Qubit molecule with integrals and classical methods from Psi4, see ``Psi4Mixin`` for the
    backend options.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set, charge and other molecule parameters.
    transformation : str or callable, optional
        Fermion-to-qubit transformation (e.g. "jordan-wigner").
    active_orbitals, reference_orbitals, frozen_orbitals, *args, **kwargs
        See ``Psi4Mixin``.

    Examples
    --------
    >>> mol = QuantumChemistryPsi4(parameters=ParametersQC(geometry="h2.xyz", basis_set="sto-3g"), point_group="c1")
    """

    def __init__(
        self,
        parameters: ParametersQC,
        transformation: str | typing.Callable | None = None,
        active_orbitals=None,
        reference_orbitals=None,
        frozen_orbitals=None,
        *args,
        **kwargs,
    ):
        """See the class docstring."""
        super().__init__(
            parameters,
            active_orbitals,
            reference_orbitals,
            frozen_orbitals,
            *args,
            transformation=transformation,
            **kwargs,
        )

    def _update_after_active_space(self, *args, **kwargs):
        """Rebuild the transformation for the number of active orbitals."""
        # the transformation needs the number of active orbitals
        self.transformation = self._initialize_transformation(*args, **kwargs)
