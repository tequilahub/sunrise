from __future__ import annotations

import functools
import importlib.util
import json
import os
import pickle
import re
import shutil
import tempfile
import typing
import warnings

import h5py
import numpy

from .chemistry_tools import NBodyTensor, OrbitalData, ParametersQC
from .qc_base import (
    QCircuit,
    QuantumChemistryBase,
    TequilaException,
    TequilaWarning,
    gates,
)

if typing.TYPE_CHECKING:  # circular import at run time
    from ...fermionic_operations import FCircuit

# frayedends is only imported in the worker process, but the backend is only registered if it is installed
if importlib.util.find_spec("frayedends") is None:
    raise ImportError("frayedends is not installed")

# basis_set names the Molecule factories give to a molecule without basis: MRA-PNOs
_PNO_BASIS_NAMES = ("custom", "mra", "madness", "pno", "frayed", "frayedends")
_WORLD_OPTIONS = [
    "L",
    "k",
    "thresh",
    "initial_level",
    "truncate_mode",
    "refine",
    "n_threads",
]
# frayedends Integrals options (fe.Integrals.override_numerical_parameters defaults), kept in mol._integral_kwargs
_INTEGRAL_DEFAULTS = {
    "truncation_tol": 1.0e-6,
    "coulomb_lo": 1.0e-3,
    "coulomb_eps": 1.0e-6,
}

from ._frayed_worker import _SA_SOLVERS, run_frayed

# Examples how to initialize the madness backend
# sun.Molecule(geometry="...") will initialize a molecule with n_qubits=n_electrons (n_electrons//2 HF orbitals + n_electrons//2 PNOs)
# sun.Molecule(geometry="...", n_pno="read") will read in the molecule saved by a previous calculation (name is auto-generated from geometry)
# sun.Molecule(geometry="...", name="X", n_pno="read") will read in X_pno.h5
# sun.Molecule(geometry="...", name="X", datadir="asd/Y/", n_pno="read") reads in asd/Y/X_pno.h5
# control madness input sections with dictionaries, the keywords are listed in the madness headers
# dft: https://github.com/m-a-d-n-e-s-s/madness/blob/master/src/madness/chem/CalculationParameters.h
# pno: https://github.com/m-a-d-n-e-s-s/madness/blob/master/src/madness/chem/PNOParameters.h
# sun.Molecule(geometry="...", pno={"maxrank":10, "freeze":0}, dft={"econv":1e-6})
# k and L of the dft block come from the MadWorld, set them on the molecule
# sun.Molecule(geometry="...", k=9, L=25.0)
# compute more orbitals
# sun.Molecule(geometry="...", n_pno=10) # computes 10 PNOs additional to the occupied HF orbitals


class SunriseFrayedEndsException(TequilaException):
    def __str__(self):
        return "Error in FrayedEnds backend:" + self.message


class SunriseFrayedEndWarning(TequilaWarning):
    def __str__(self):
        return "Warning in FrayedEnds backend:" + self.message


class FrayedEndsMixin:
    """
    MRA-PNO functionality shared by the qubit, fermionic and hybrid madness molecules
    Only needs self.orbitals and self.integral_manager (with the pair information of the PNOs)
    Put it first in the bases so that it overrides the methods of the backend base class

    MadWorld keyword arguments (_WORLD_OPTIONS, given to the molecule, stored in mol.mra_parameters, frayedends defaults):

    - L: half the box length in bohr, the box is [-L, L]^3 (50.0)
    - k: wavelet order, polynomial degree of the functions in every box (7)
    - thresh: truncation threshold, precision of the function representation (1e-5)
    - initial_level: initial refinement level of the projections (3)
    - truncate_mode: 0 truncates with thresh, 1-3 scale thresh down with the box level (1)
    - refine: adaptive refinement when new functions are projected (True)
    - n_threads: number of threads, -1 for all available (-1)

    MRA orbitals are only valid in a world with the same L and k

    The dictionaries ``dft={...}`` and ``pno={...}`` go to the madness HF and PNO calculations, their keywords are listed in
    https://github.com/m-a-d-n-e-s-s/madness/blob/master/src/madness/chem/CalculationParameters.h and
    https://github.com/m-a-d-n-e-s-s/madness/blob/master/src/madness/chem/PNOParameters.h

    Integrals keyword arguments (_INTEGRAL_DEFAULTS, given to the molecule, stored in mol._integral_kwargs): truncation_tol,
    coulomb_lo, coulomb_eps of the frayedends integrals, used for every integral of the molecule and of the molecules made from it
    (transform_orbitals, project_orbitals, refinements), which can override them
    """

    # circuits of make_upccgsd_ansatz, fermionic molecules set FCircuit (no hard-core boson qubits)
    _circuit_class = QCircuit

    def __init__(
        self,
        parameters: ParametersQC,
        *args,
        mra_orbitals: list[bytes] | None = None,
        mra_parameters: dict | None = None,
        n_pno: int | str | None = None,
        datadir: str | None = None,
        **kwargs,
    ):
        orbitals = kwargs.pop("orbitals", None)
        # integral options given flat (truncation_tol=...) or as integral_kwargs={...}, the flat ones win
        given_integrals = {
            **(kwargs.pop("integral_kwargs", None) or {}),
            **{k: kwargs.pop(k) for k in _INTEGRAL_DEFAULTS if k in kwargs},
        }
        pno_file = None
        if "one_body_integrals" not in kwargs:
            # the base class needs an even number of electrons (closed shell), check it before madness runs
            n_electrons = kwargs.get("n_electrons", parameters.total_n_electrons)
            if n_electrons % 2 and kwargs.get("reference_orbitals") is None:
                raise SunriseFrayedEndsException(
                    f"molecules need an even number of electrons, this one has {n_electrons} (charge "
                    f"{parameters.charge}). Only closed-shell molecules are supported, change the charge or the geometry"
                )
            world_kwargs = {k: kwargs.pop(k) for k in _WORLD_OPTIONS if k in kwargs}
            # sun.Molecule turns a missing basis_set into "custom"
            if (
                parameters.basis_set is None
                or parameters.basis_set.lower() in _PNO_BASIS_NAMES
            ):
                orbitals, mra_orbitals, mra_parameters, pno_file = self._pno_data(
                    parameters,
                    n_pno,
                    datadir,
                    world_kwargs,
                    kwargs,
                    {**_INTEGRAL_DEFAULTS, **given_integrals},
                )
            else:
                # the PNO options are not used by the AO projection of a basis set
                ignored = [
                    k for k in ("dft", "pno", "nemo", "plot") if kwargs.pop(k, None)
                ]
                ignored += [
                    k
                    for k, v in (("n_pno", n_pno), ("datadir", datadir))
                    if v is not None
                ]
                if ignored:
                    warnings.warn(
                        f"{', '.join(ignored)} only for MRA-PNOs (no basis set), ignored with basis_set="
                        f"{parameters.basis_set}: the AOs of the basis set are projected",
                        SunriseFrayedEndWarning,
                    )
                # the madness part runs in the frayedends worker, no madness object is created in this process
                try:
                    result = run_frayed(
                        {
                            "task": "project",
                            "world": world_kwargs,
                            "integrals": {**_INTEGRAL_DEFAULTS, **given_integrals},
                            # the projector takes the geometry as string (or file), not as MolecularGeometry
                            "geometry": parameters.get_geometry_string(),
                            # ghost atoms: their AOs are projected (in the geometry as plain elements), no nuclear charge
                            "nuclear_geometry": _geometry_without_ghosts(parameters),
                            # the projector counts the ghost atoms as real ones: their electrons as charge
                            "charge": parameters.charge
                            + sum(
                                parameters.get_atom_number(a[len("ghost:") :])
                                for a in parameters.get_atoms(ghost="pyscf")
                                if a.startswith("ghost:")
                            ),
                            "basis": parameters.basis_set,
                            "silent": kwargs.get("silent", True),
                        }
                    )
                except RuntimeError as e:
                    if "Failed loading basis set" not in str(e):
                        raise
                    raise SunriseFrayedEndsException(
                        f"madness could not load the AO basis '{parameters.basis_set}' (the file name, case sensitive).\n"
                        "madness reads it from $MRA_CHEMDATA_DIR if set, otherwise from madness_source/src/madness/chem of its build.\n"
                        "Installed by default: sto-3g, sto-6g, 6-31g. Others from madness_source/src/madness/chem "
                        "(e.g. 3-21g, 6-31gss, aug-cc-pvdz) have to be copied into $MRA_CHEMDATA_DIR.\n"
                        "Each basis file only covers some elements, e.g. aug-cc-pvdz up to Ar."
                    ) from e
                # integrals in the projected (MRA) AO basis, like the gaussian AO integrals of the pyscf backend
                S, h_ao, g_ao = result["S"], result["h"], result["g"]
                if "nuclear_repulsion" not in kwargs:
                    kwargs["nuclear_repulsion"] = float(result["nuclear_repulsion"])
                # the SavedFct files of the AOs are the bytes kept in the molecule
                try:
                    mra_orbitals = _read_orbitals(result["workdir"], S.shape[0])
                    with open(
                        os.path.join(result["workdir"], "mra_parameters.json")
                    ) as f:
                        mra_parameters = json.load(f)
                finally:
                    shutil.rmtree(result["workdir"])

                # restricted HF in the projected AO basis (close to, but not the same as the gaussian one)
                mf = _solve_rhf(
                    h_ao,
                    g_ao,
                    S,
                    kwargs.get("n_electrons", parameters.total_n_electrons),
                    kwargs["nuclear_repulsion"],
                )
                orbitals = [
                    OrbitalData(idx_total=i, energy=e)
                    for i, e in enumerate(mf.mo_energy)
                ]

                kwargs["overlap_integrals"] = S
                kwargs["two_body_integrals"] = NBodyTensor(
                    elems=g_ao, ordering="mulliken"
                )
                kwargs["one_body_integrals"] = h_ao
                kwargs["orbital_coefficients"] = mf.mo_coeff
                kwargs["orbital_type"] = "hf"
                kwargs.setdefault("cartesian", True)  # madness projects cartesian AOs
                # TODO: label the projected AOs with kwargs.setdefault("basis_convention", "frayedends");
                #  the PNOs below have no AOs (None)

        # the MRA orbitals are kept as bytes (SavedFct content): they do not need a madness world, so the molecule
        # can live in a process without madness. mra_from_bytes gives them back as functions inside a world
        # mra_parameters (L, k, ...) of the world they were made in, they are only valid in a world with the same ones
        self.mra_orbitals = mra_orbitals
        self.mra_parameters = mra_parameters
        # defaults < saved ones (n_pno="read") < given ones (also those load_molecule and new molecules pass on)
        self._integral_kwargs = {
            **_INTEGRAL_DEFAULTS,
            **(kwargs.pop("_saved_integral_kwargs", None) or {}),
            **given_integrals,
        }
        self.datadir = datadir
        super().__init__(*args, parameters=parameters, orbitals=orbitals, **kwargs)
        # new molecules get the encoding object of the old one: rebuild it by name if the sizes changed
        trafo = self.transformation
        if hasattr(trafo, "n_orbitals") and (trafo.n_orbitals, trafo.n_electrons) != (
            self.n_orbitals,
            self.n_electrons,
        ):
            try:
                self.transformation = self._initialize_transformation(trafo.name)
            except (TequilaException, ValueError):
                warnings.warn(
                    f"user defined transformation {trafo.name} was made for {trafo.n_orbitals} orbitals and "
                    f"{trafo.n_electrons} electrons, the molecule has {self.n_orbitals} and {self.n_electrons}: "
                    "pass a new transformation",
                    TequilaWarning,
                )
        if pno_file is not None:
            # as the old madness interface kept its files: the next sun.Molecule(..., n_pno="read") reads it
            if datadir is not None:
                os.makedirs(datadir, exist_ok=True)
            self.save(pno_file)

    def _pno_data(
        self,
        parameters: ParametersQC,
        n_pno,
        datadir,
        world_kwargs: dict,
        kwargs: dict,
        integral_kwargs: dict,
    ):
        """
        MRA-PNOs as the old madness interface: n_pno PNOs on top of the occupied HF orbitals (default: one per active pair)
        computed by frayedends MadPNO in the worker, n_pno="read" reads the molecule saved by a previous calculation
        ({datadir}/{name}_pno.h5). madness input sections as dictionaries: dft={...}, pno={...}, nemo={...}, plot={...}
        Fills kwargs with the integrals, returns the orbitals (with the PNO pair structure), the mra orbitals and parameters
        and the file the molecule is saved to (None if it was read)
        """
        base = (
            parameters.name
            if datadir is None
            else os.path.join(datadir, parameters.name)
        )
        path = base + "_pno.h5"

        if (
            isinstance(n_pno, str)
            and n_pno.lower() == "read"
            and not os.path.exists(path)
            and os.path.exists(base + "_htensor.npy")
        ):
            # files of the old madness interface: no MRA orbitals, so no project_orbitals, refinement or cube plots
            h, g, nuclear_repulsion, pairs, occs = _read_madness_files(base)
            kwargs["one_body_integrals"] = h
            kwargs["two_body_integrals"] = NBodyTensor(elems=g, ordering="mulliken")
            kwargs.setdefault("nuclear_repulsion", nuclear_repulsion)
            mra_orbitals, mra_parameters, path = None, None, None
        elif isinstance(n_pno, str) and n_pno.lower() == "read":
            from sunrise.molecules import load_molecule

            loaded = load_molecule(path)
            manager = loaded.integral_manager
            kwargs["one_body_integrals"] = manager.one_body_integrals
            kwargs["two_body_integrals"] = manager.two_body_integrals
            kwargs.setdefault("nuclear_repulsion", manager.constant_term)
            pairs = [o.pair for o in manager.orbitals]
            occs = [o.occ for o in manager.orbitals]
            mra_orbitals, mra_parameters, path = (
                loaded.mra_orbitals,
                loaded.mra_parameters,
                None,
            )
            # the options of the saved molecule, given ones still win (merged in __init__)
            kwargs["_saved_integral_kwargs"] = loaded._integral_kwargs
        else:
            if parameters.multiplicity != 1:
                raise SunriseFrayedEndsException(
                    f"MRA-PNOs only for closed shells, multiplicity={parameters.multiplicity}"
                )
            n_electrons = parameters.total_n_electrons
            n_active_pairs = (
                n_electrons
                - (
                    parameters.get_number_of_core_electrons()
                    if parameters.frozen_core
                    else 0
                )
            ) // 2
            if n_pno is None:
                n_pno = n_active_pairs  # minimal correlated: one PNO per active pair
            madness = {
                k: kwargs.pop(k) for k in ("dft", "pno", "nemo", "plot") if k in kwargs
            }
            madness["dft"] = {"charge": parameters.charge, **madness.get("dft", {})}
            if _geometry_without_ghosts(parameters) != parameters.get_geometry_string():
                warnings.warn(
                    "ghost atoms have no effect on MRA-PNOs (no basis set), they are left out",
                    SunriseFrayedEndWarning,
                )
            result = run_frayed(
                {
                    "task": "pno",
                    "world": world_kwargs,
                    "integrals": integral_kwargs,
                    "geometry": _geometry_without_ghosts(parameters),
                    "n_orbitals": n_electrons // 2 + n_pno,
                    "frozen_core": parameters.frozen_core,
                    "silent": kwargs.get("silent", True),
                    "madness": madness,
                }
            )
            kwargs["one_body_integrals"] = result["h"]
            kwargs["two_body_integrals"] = NBodyTensor(
                elems=result["g"], ordering="mulliken"
            )
            kwargs.setdefault("nuclear_repulsion", float(result["nuclear_repulsion"]))
            # HF orbitals first (occ=2, pair (k, k)), then the PNOs of the pairs (i, j) of HF orbitals
            pairs = [tuple(int(x) for x in p) for p in result["pair"]]
            occs = [float(x) for x in result["occ"]]
            try:
                mra_orbitals = _read_orbitals(result["workdir"], len(pairs))
                with open(os.path.join(result["workdir"], "mra_parameters.json")) as f:
                    mra_parameters = json.load(f)
            finally:
                shutil.rmtree(result["workdir"])

        orbitals = [
            OrbitalData(idx_total=i, pair=p, occ=o)
            for i, (p, o) in enumerate(zip(pairs, occs))
        ]
        kwargs["orbital_type"] = "pno"
        if kwargs.get("active_orbitals") is None:
            # as the old madness interface ("auto"): reference orbitals without PNOs (the frozen core) are not active
            kwargs["active_orbitals"] = [
                o.idx_total
                for o in orbitals
                if o.occ != 2.0 or sum(o.idx_total in x.pair for x in orbitals) > 1
            ]
            kwargs["frozen_orbitals"] = []
        return orbitals, mra_orbitals, mra_parameters, path

    def save_mra_orbitals(self, prefix: str = "orbital", datadir: str = "."):
        """
        Write the orbitals as frayedends files {datadir}/{prefix}{i}.data (e.g. to use them in a frayedends script)
        read them back with fe.SavedFct3D(filename), only valid in a MadWorld with the same mra_parameters (L, k)
        If the MRA functions are not the orbitals yet (e.g. AOs with coefficients), they are projected first (project_orbitals)
        """
        if self.mra_orbitals is None:
            raise SunriseFrayedEndsException("molecule has no MRA orbitals to save")
        os.makedirs(datadir, exist_ok=True)
        _write_orbitals(
            datadir,
            (
                self if self._mra_orbitals_are_orbitals() else self.project_orbitals()
            ).mra_orbitals,
            pattern=prefix + "{}.data",
        )

    def plot_MO(
        self,
        filename: str | None = None,
        orbital: list[int] | None = None,
        use_active: bool = True,
        print_orbital: bool = True,
        density: bool = False,
        rdm1: numpy.ndarray | None = None,
        outdir: str = ".",
        **kwargs,
    ):
        """
        Same input as sunrise.plot_MO, but the MOs are built from the MRA orbitals instead of the gaussian AOs
        The plotting runs in a frayedends worker process (see _frayed_worker), this process does not need a madness world

        Parameters
        ----------
        filename : str, optional
            Cube file will be saved as orb_index+filename
        orbital : list of int, optional
            index of the orbitals to save
        use_active : bool, optional
            Wether to plot only the active orbitals, if orbital list passed and true, its assumed that the indices are w.r.t. active orbitals (mol.integral_manager.active_orbitals[x].idx instead of ...[x].idx_total).
        print_orbital : bool, optional
            whether to print the MOs
        density : bool, optional
            whether to print the electron density (frozen reference orbitals doubly occupied + active rdm1)
        rdm1 : numpy.ndarray, optional
            active space rdm1 for the density (default: reference occupation)
        outdir : str, optional
            folder for the cube files
        **kwargs
            further arguments for MadWorld.cube_plot:

            - zoom: the cube is the box [-L, L]^3 divided by zoom (default 1.0)
            - datapoints: grid points per axis (default 81)
            - origin: center of the cube in bohr (default [0.0, 0.0, 0.0])

            silent=False also prints the madness output of the worker (when it finished)
        """
        if self.mra_orbitals is None:
            raise SunriseFrayedEndsException("molecule has no MRA orbitals to plot")
        if filename is None:
            filename = (
                self.parameters.name
                + "-"
                + self.integral_manager._basis_name
                + "-"
                + self.integral_manager._orbital_type
            )

        if orbital is None and use_active:
            orbital = [i.idx_total for i in self.integral_manager.active_orbitals]
            label = [i.idx for i in self.integral_manager.active_orbitals]
        elif orbital is None and not use_active:
            orbital = [i.idx_total for i in self.integral_manager.orbitals]
            label = orbital
        elif orbital is not None and use_active:
            d = {i.idx: i.idx_total for i in self.integral_manager.orbitals}
            label = orbital.copy()
            orbital = [d[i] for i in orbital]
        else:
            label = orbital
        if density and rdm1 is None:
            reference = self.integral_manager.active_space.reference_orbitals
            rdm1 = numpy.diag(
                [
                    2.0 if i in reference else 0.0
                    for i in self.integral_manager.active_space.active_orbitals
                ]
            )

        # the worker gets the molecule as file, the cube files are written straight into outdir
        # not for cube_plot: silent=False prints the madness output of the worker (when it finished)
        silent = kwargs.pop("silent", True)
        os.makedirs(outdir, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            self.save(os.path.join(tmp, "mol.h5"))
            result = run_frayed(
                {
                    "task": "cube_plot",
                    "silent": silent,
                    "molecule": os.path.join(tmp, "mol.h5"),
                    "outdir": os.path.abspath(outdir),
                    "filename": filename,
                    "orbital": [int(i) for i in orbital] if print_orbital else [],
                    "label": [str(i) for i in label],
                    "rdm1": numpy.asarray(rdm1).tolist() if density else None,
                    "plot_kwargs": kwargs,
                }
            )
        shutil.rmtree(result["workdir"])

    def transform_orbitals(
        self,
        orbital_coefficients: numpy.ndarray | None = None,
        ignore_active_space: bool = False,
        name: str | None = None,
        source: QuantumChemistryBase | None = None,
        *args,
        **kwargs,
    ):
        """
        Same as QuantumChemistryBase.transform_orbitals: only the orbital coefficients change, the MRA functions and
        their integrals stay (no madness call). project_orbitals builds the orbitals as MRA functions when needed

        Parameters
        ----------
        orbital_coefficients : numpy.ndarray, optional
            second index is new orbital index, first is old orbital index (summed over), indices are assumed to be defined on the active space (default: no transformation)
        ignore_active_space : bool, optional
            if true orbital_coefficients are not assumed to be given in the active space
        name : str, optional
            name the new orbitals (default: the orbital type of the source)
        source : QuantumChemistryBase, optional
            molecule (same geometry and basis) the orbitals come from, default is this molecule
            pyscf like molecules use mo_coeff_from_pyscf_base, psi4 molecules mo_coeff_from_psi4_base
            its active space is used for orbital_coefficients and kept in the new molecule
            Only for the AO molecule (basis_set given, MRA functions = projected AOs), unless the source has the same
            overlap as this molecule (its coefficients are then taken as they are)

        Returns
        -------
        New frayedends molecule with the same MRA functions and the new orbital coefficients
        """
        S = self.integral_manager.overlap_integrals
        if source is None:
            source = self
            C = self.integral_manager.orbital_coefficients
        elif (
            source.integral_manager.overlap_integrals.shape == S.shape
            and numpy.allclose(source.integral_manager.overlap_integrals, S)
        ):
            # same basis functions (e.g. the use_*_orbitals of the base class on this molecule): coefficients as they are
            C = source.integral_manager.orbital_coefficients
        else:
            if numpy.allclose(S, numpy.eye(S.shape[0])):
                # coefficients of the source are on the AOs, these MRA functions are already orbitals (projected, refined, PNOs)
                raise SunriseFrayedEndsException(
                    "transform_orbitals(source=...) needs the AO molecule (sun.Molecule(..., basis_set=..., backend='frayedends')), "
                    "the MRA functions of this molecule are already orbitals"
                )
            if (
                hasattr(source, "ref_wfn")
                or source.integral_manager._basis_convention == "psi4"
            ):
                C = mo_coeff_from_psi4_base(source)
            else:
                if source.integral_manager._basis_convention != "pyscf":
                    warnings.warn(
                        f"basis convention {source.integral_manager._basis_convention} of the source, "
                        "its orbital coefficients are taken in the pyscf AO order",
                        SunriseFrayedEndWarning,
                    )
                C = mo_coeff_from_pyscf_base(source)
            if C.shape[0] != S.shape[0]:
                raise SunriseFrayedEndsException(
                    f"orbital coefficients of the source have {C.shape[0]} AOs, the MRA basis has {S.shape[0]}"
                )
            # orthonormal in the gaussian overlap, not exactly in the one of the projected AOs: symmetric orthonormalization
            M = C.T @ S @ C
            if numpy.abs(M - numpy.eye(M.shape[0])).max() > 1.0e-4:
                warnings.warn(
                    f"orbitals of the source far from orthonormal on the projected AOs (max|C^T S C - 1| = "
                    f"{numpy.abs(M - numpy.eye(M.shape[0])).max():.1e}), check the AO order/normalization",
                    SunriseFrayedEndWarning,
                )
            w, v = numpy.linalg.eigh(M)
            C = C @ (v / numpy.sqrt(w)) @ v.T

        # same as QuantumChemistryBase.transform_orbitals: U acts on the active space of the source
        U = numpy.eye(C.shape[1])
        if orbital_coefficients is not None:
            if ignore_active_space:
                U = orbital_coefficients
            else:
                active_indices = [
                    o.idx_total for o in source.integral_manager.active_orbitals
                ]
                U[numpy.ix_(active_indices, active_indices)] = orbital_coefficients
        integral_kwargs = self._pop_integral_kwargs(kwargs)
        active_orbitals = [o.idx_total for o in source.integral_manager.active_orbitals]
        reference_orbitals = source.integral_manager.active_space.reference_orbitals
        orbital_type = source.integral_manager._orbital_type if name is None else name
        return type(
            self
        )(
            parameters=self.parameters,
            transformation=self.transformation,
            one_body_integrals=self.integral_manager.one_body_integrals,
            two_body_integrals=self.integral_manager.two_body_integrals,
            overlap_integrals=S,
            orbital_coefficients=C @ U,
            cartesian=self.integral_manager._cartesian,
            nuclear_repulsion=self.integral_manager.constant_term,
            active_orbitals=active_orbitals,
            reference_orbitals=reference_orbitals,
            frozen_orbitals=[],  # the active space is given, no core is frozen on top of it
            orbital_type=orbital_type,
            mra_orbitals=self.mra_orbitals,
            mra_parameters=self.mra_parameters,
            **{**self._nature_settings(), "integral_kwargs": integral_kwargs, **kwargs},
        )

    def remove_orbitals(self, orbitals: list[int], use_active: bool = True, **kwargs):
        """
        Remove orbitals: unoccupied ones are deleted (integrals and MRA functions), occupied ones are frozen.
        The MRA functions are projected first if the coefficients are not the identity (madness call), afterwards they are
        the orbitals (coefficients the identity) and the orbital labels (PNO pairs) are kept

        Parameters
        ----------
        orbitals : list of int
            indices of the orbitals to remove
        use_active : bool, optional
            True: active space indices (mol.integral_manager.orbitals[i].idx, as in the Hamiltonian),
            False: total indices (.idx_total, e.g. the orbitals given to add_orbitals are the last ones)
        **kwargs
            further arguments of the new molecule
        """
        key = "idx" if use_active else "idx_total"
        reference = self.integral_manager.active_space.reference_orbitals
        old = self.integral_manager.orbitals
        removed = [o.idx_total for o in old if getattr(o, key) in orbitals]
        active = [
            o.idx_total
            for o in self.integral_manager.active_orbitals
            if o.idx_total not in removed
        ]
        keep = [
            o.idx_total
            for o in old
            if o.idx_total not in removed or o.idx_total in reference
        ]
        new = {j: i for i, j in enumerate(keep)}
        mol = (
            self
            if self.mra_orbitals is None or self._mra_orbitals_are_orbitals()
            else self.project_orbitals()
        )
        C = mol.integral_manager.orbital_coefficients[:, keep]
        c, h, g = mol.integral_manager.get_integrals(
            orbital_coefficients=C, ordering="mulliken", ignore_active_space=True
        )
        if any(o.pair is not None for o in old):
            kwargs.setdefault(
                "orbitals",
                [
                    OrbitalData(idx_total=new[o.idx_total], pair=o.pair, occ=o.occ)
                    for o in old
                    if o.idx_total in new
                ],
            )
        kwargs = {
            **self._nature_settings(),
            "integral_kwargs": self._integral_kwargs,
            **kwargs,
        }
        return type(
            self
        )(
            parameters=self.parameters,
            transformation=self.transformation,
            one_body_integrals=h,
            two_body_integrals=g,
            nuclear_repulsion=c,
            active_orbitals=[new[i] for i in active],
            reference_orbitals=[new[i] for i in reference if i in new],
            frozen_orbitals=[],  # the active space is given, no core is frozen on top of it
            orbital_type=self.integral_manager._orbital_type,
            mra_orbitals=None
            if mol.mra_orbitals is None
            else [mol.mra_orbitals[i] for i in keep],
            mra_parameters=self.mra_parameters,
            **kwargs,
        )

    def project_orbitals(self, name: str | None = None, **kwargs):
        """
        Build the orbitals as MRA functions, MO[i] = sum_j f[j] C[j, i] (symmetric orthonormalized), and compute their
        integrals with frayedends: afterwards the MRA functions are the orbitals and the coefficients the identity
        Same energies as before (up to the MRA precision). Needed by the orbital refinement (done there automatically),
        to write the orbitals (save_mra_orbitals) and worth doing once before refining the same molecule several times
        The madness part runs in the frayedends worker (see _frayed_worker), as in ``examples/VB_embedding/embedding.py::orbital_refinement``

        Parameters
        ----------
        name : str, optional
            name the orbitals (default: the current orbital type)
        **kwargs
            integral options (truncation_tol, coulomb_lo, coulomb_eps) and further arguments of the new molecule

        Returns
        -------
        New frayedends molecule with the orbitals as its MRA functions (always recomputed)
        """
        if self.mra_orbitals is None:
            raise SunriseFrayedEndsException("molecule has no MRA orbitals to project")
        C = self.integral_manager.orbital_coefficients
        integral_kwargs = self._pop_integral_kwargs(kwargs)
        return self._project(
            C,
            [o.idx_total for o in self.integral_manager.active_orbitals],
            self.integral_manager.active_space.reference_orbitals,
            self.integral_manager._orbital_type if name is None else name,
            integral_kwargs,
            **kwargs,
        )

    def add_orbitals(
        self,
        orbitals: list,
        project_out: bool = True,
        name: str | None = None,
        **kwargs,
    ):
        """
        Add MRA functions to the molecule as new active virtual orbitals.

        The current orbitals are built as MRA functions (as in ``project_orbitals``) and the given functions are
        appended after them as active, unoccupied orbitals, e.g. CIS functions from frayedends
        ``MadPNO.compute_cis`` (see frayedends ``examples/excited_states/cispd_pnos``). The integrals of all orbitals
        are computed in the frayedends worker. To use fewer orbitals no new functions are needed: leave them out of
        ``active_orbitals``.

        A molecule without MRA functions (``mra_orbitals`` is None, e.g. built from integrals) starts from no
        orbitals: the given functions are then all the orbitals of the new molecule, and the reference is the first
        ``n_electrons // 2`` of them.

        Parameters
        ----------
        orbitals : list
            MRA functions, as bytes (like ``mol.mra_orbitals``) or frayedends functions (written with
            ``save_to_file``), made in a world with the parameters ``mol.mra_parameters``. The current orbitals as
            frayedends functions: ``mra_from_bytes(mol.mra_orbitals)``.
        project_out : bool, optional
            True (default): the current orbitals are projected out of the given functions, which are then
            orthonormalized; the current orbitals stay as they are. False: all orbitals are symmetrically
            orthonormalized together (same space, but the current orbitals change).
        name : str, optional
            Name of the orbitals (default: the current orbital type).
        **kwargs
            mra_parameters : dict, optional
                World parameters (``L``, ``k``, ...) the given functions were made in. Default: those of the
                molecule; required if the molecule has none.

            Integral options (``truncation_tol``, ``coulomb_lo``, ``coulomb_eps``) and further arguments of the new
            molecule.

        Returns
        -------
        QuantumChemistryFrayed
            New molecule whose MRA functions are the current orbitals followed by the given ones (the given ones
            only, if the molecule had no MRA functions).

        Raises
        ------
        SunriseFrayedEndsException
            If neither the molecule nor ``kwargs`` provide ``mra_parameters``.

        Warns
        -----
        SunriseFrayedEndWarning
            If the molecule has orbitals without MRA functions: they are not kept in the new molecule.
        """
        mra_parameters = kwargs.pop("mra_parameters", None) or self.mra_parameters
        if mra_parameters is None:
            raise SunriseFrayedEndsException(
                "the molecule has no mra_parameters: give the ones of the world the orbitals were made in "
                "(add_orbitals(..., mra_parameters=...))"
            )
        extra = []
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "f")
            for f in orbitals:
                if not isinstance(f, bytes):
                    f.save_to_file(path)
                    with open(path, "rb") as fh:
                        f = fh.read()
                extra.append(f)
        if self.mra_orbitals is None:
            # no MRA functions (e.g. integrals only): the given orbitals are the only ones of the new molecule
            if self.n_orbitals > 0:
                warnings.warn(
                    f"the molecule has {self.n_orbitals} orbitals without MRA functions, they are not kept: "
                    "the new molecule has only the given orbitals",
                    SunriseFrayedEndWarning,
                )
            integral_kwargs = self._pop_integral_kwargs(kwargs)
            return self._project(
                numpy.zeros((0, 0)),
                list(range(len(extra))),
                None,  # reference: the first n_electrons // 2 orbitals
                self.integral_manager._orbital_type if name is None else name,
                integral_kwargs,
                extra=extra,
                project_out=project_out,
                mra_orbitals=[],
                mra_parameters=mra_parameters,
                **kwargs,
            )
        C = self.integral_manager.orbital_coefficients
        n = C.shape[1]
        if any(o.pair is not None for o in self.integral_manager.orbitals):
            # PNO pair structure: the given orbitals in no pair (not in the SPA edges), virtuals of the UpCCGSD excitations
            kwargs.setdefault(
                "orbitals",
                self._orbital_labels()
                + [
                    OrbitalData(idx_total=n + i, pair=(-1, -1), occ=0.0)
                    for i in range(len(extra))
                ],
            )
        integral_kwargs = self._pop_integral_kwargs(kwargs)
        return self._project(
            C,
            [o.idx_total for o in self.integral_manager.active_orbitals]
            + list(range(n, n + len(extra))),
            self.integral_manager.active_space.reference_orbitals,
            self.integral_manager._orbital_type if name is None else name,
            integral_kwargs,
            extra=extra,
            project_out=project_out,
            mra_parameters=mra_parameters,
            **kwargs,
        )

    def _pop_integral_kwargs(self, kwargs: dict) -> dict:
        # integral options of the molecule, the ones in kwargs (taken out of them) override them
        return {
            **self._integral_kwargs,
            **{k: kwargs.pop(k) for k in _INTEGRAL_DEFAULTS if k in kwargs},
        }

    def _orbital_labels(self) -> list[OrbitalData]:
        # PNO pair structure (occ only marks reference (2.0) vs PNO) for a new molecule with the same orbital order
        return [
            OrbitalData(idx_total=o.idx_total, pair=o.pair, occ=o.occ)
            for o in self.integral_manager.orbitals
        ]

    def _mra_orbitals_are_orbitals(self):
        # MRA functions = orbitals (coefficients the identity): no projection needed
        C = self.integral_manager.orbital_coefficients
        return C.shape == (len(self.mra_orbitals),) * 2 and numpy.allclose(
            C, numpy.eye(C.shape[0])
        )

    def _project(
        self,
        C,
        active_orbitals,
        reference_orbitals,
        orbital_type,
        integral_kwargs,
        extra: list[bytes] = (),
        project_out: bool = True,
        mra_orbitals: list[bytes] | None = None,
        mra_parameters: dict | None = None,
        **kwargs,
    ):
        # orbitals sum_j f[j] C[j, i] of the MRA functions f as new MRA functions, in the worker, the extra ones appended (see add_orbitals)
        # mra_orbitals, mra_parameters: default the ones of the molecule
        mra_orbitals = self.mra_orbitals if mra_orbitals is None else mra_orbitals
        mra_parameters = (
            self.mra_parameters if mra_parameters is None else mra_parameters
        )
        with tempfile.TemporaryDirectory() as tmp:
            _write_orbitals(tmp, mra_orbitals)
            _write_orbitals(tmp, extra, pattern="extra_{}")
            result = run_frayed(
                {
                    "task": "transform_orbitals",
                    "silent": kwargs.get("silent", True),
                    "input_dir": tmp,
                    "n_orbitals": len(mra_orbitals),
                    "C": C.tolist(),
                    "geometry": _geometry_without_ghosts(self.parameters),
                    "mra_parameters": mra_parameters,
                    "integrals": integral_kwargs,
                    "n_extra": len(extra),
                    "project_out": project_out,
                }
            )
        return self._from_worker_orbitals(
            result,
            n_orbitals=C.shape[1] + len(extra),
            active_orbitals=active_orbitals,
            reference_orbitals=reference_orbitals,
            orbital_type=orbital_type,
            integral_kwargs=integral_kwargs,
            mra_parameters=mra_parameters,
            **kwargs,
        )

    def _from_worker_orbitals(
        self,
        result: dict,
        n_orbitals: int,
        active_orbitals,
        reference_orbitals,
        orbital_type,
        mra_parameters: dict | None = None,
        **kwargs,
    ):
        # new molecule from the orbital_{i} files and the integrals (h, mulliken g) of a frayedends worker task
        try:
            mra_orbitals = _read_orbitals(result["workdir"], n_orbitals)
        finally:
            shutil.rmtree(result["workdir"])
        # keep the settings of the nature (e.g. select, two_qubit of hybrid molecules), the active space is the same
        kwargs = {
            **self._nature_settings(),
            "integral_kwargs": self._integral_kwargs,
            **kwargs,
        }

        # the new orbitals are the basis now: orthonormal, no coefficients
        return type(
            self
        )(
            parameters=self.parameters,
            transformation=self.transformation,
            one_body_integrals=result["h"],
            two_body_integrals=NBodyTensor(elems=result["g"], ordering="mulliken"),
            nuclear_repulsion=self.integral_manager.constant_term,
            active_orbitals=active_orbitals,
            reference_orbitals=reference_orbitals,
            frozen_orbitals=[],  # the active space is given, no core is frozen on top of it
            orbital_type=orbital_type,
            mra_orbitals=mra_orbitals,
            mra_parameters=self.mra_parameters
            if mra_parameters is None
            else mra_parameters,
            **kwargs,
        )

    def refine_orbitals(
        self,
        circuit: FCircuit | QCircuit | list | None = None,
        use_hcb: bool | None = None,
        solver: str | typing.Callable | FCircuit | QCircuit | list | None = None,
        solver_kwargs: dict | None = None,
        refinement_kwargs: dict | None = None,
        maxiter: int = 10,
        econv: float = 1.0e-6,
        silent: bool = True,
        restrict_to_active_space: bool | None = None,
        read_chkfile: str | None = None,
        save_chkfile: str | None = None,
    ):
        """
        Orbital refinement as in ``examples/VB_embedding/embedding.py::orbital_refinement``, alternates until the energy changes less than econv:

        1. solver on the molecule -> energy, rdm1, rdm2 (in this process)
        2. refinement of the active MRA orbitals with these rdms -> new molecule (in the frayedends worker)

        circuit, restrict_to_active_space, save_chkfile, read_chkfile and use_hcb as in sun.optimize_orbitals,
        so the same call works for both

        Parameters
        ----------
        solver : str, callable, FCircuit, QCircuit or list, optional
            name in frayed_solvers.SOLVERS (spa, vqe, vqd, upccgsd, upccd, fci), a callable ``f(mol, **solver_kwargs) -> (energy, rdm1, rdm2)``
            or ``(energy, rdm1, rdm2, U, variables)``, or "path/to/file.py:function" with such a function. rdms spin summed in dirac
            ordering, as mol.compute_rdms. Returned variables are the initial_values of the next iteration (warm start)
            Or directly a circuit (VQE with it) or a list of circuits (state average VQD, a root per circuit with own variables)
        solver_kwargs : dict, optional
            keyword arguments of the solver, e.g. {"edges": [(0, 1), (2, 3)]} for spa,
            {"U": circuit or f(mol), "H": f(mol)} for custom circuits and hamiltonians in vqe (a list of circuits in vqd).
            solver and solver_kwargs are similar to vqe_solver and vqe_solver_arguments of sun.optimize_orbitals, but the
            solver gets the molecule (its integrals change with the refined orbitals) and returns the rdms itself
        refinement_kwargs : dict, optional
            for frayedends OrbitalRefinement: opt_thresh, occ_thresh, maxiter, refine_core, use_nonlinear_solver,
            orthonormalization_method, degeneracy_tol, truncation_tol, coulomb_lo, coulomb_eps, BSH_lo, BSH_eps
        maxiter : int, optional
            maximum number of refinements
        econv : float, optional
            energy convergence
        silent : bool, optional
            print the energy of every iteration and the madness output of the worker (printed when it finished)
        circuit : FCircuit, QCircuit or list, optional
            without solver: VQE with it (a list of circuits: state average VQD, as solver=circuit).
            With solver="vqe" or "vqd" its circuit U
        restrict_to_active_space : bool, optional
            True: only the active orbitals are refined, False: also the frozen core
            (frayedends refine_core, refinement_kwargs["refine_core"] has precedence). Default True (on restart the saved one)
        save_chkfile : str, optional
            after every solver call the molecule is saved in this file (.h5 added if missing) with the
            solver variables (mol.save(..., variables=...)), the circuit(s) in {name}_circuit.dill and the solver
            settings in {name}_solver.dill: the solver if given by name, solver_kwargs (without initial_values)
            and refinement_kwargs (with use_hcb and refine_core, from restrict_to_active_space)
        read_chkfile : str, optional
            restart from such a file: its molecule is refined (not this one) and its variables are the
            initial_values of the solver. The saved refinement_kwargs, use_hcb and restrict_to_active_space are used
            unless given. If neither circuit nor solver are given, the run continues with the saved solver (or the
            saved circuit(s)) and its saved solver_kwargs (the given ones override them)
        use_hcb : bool, optional
            hardcore boson formulation of the frayedends refinement, with the pair rdms (n x n instead of n**4).
            Only for seniority zero states (SPA, pair UpCCD, HCB circuits). spa gives them directly (spa_rdms_bosonic),
            the full rdms of other solvers are converted (frayed_solvers.hcb_rdms). For spa, and for vqe or vqd
            with an own circuit (circuit, a circuit as solver or U in solver_kwargs), it sets hcb=True in
            solver_kwargs: the own circuit must then be an HCB circuit, it is solved with the HCB Hamiltonian.
            Pair-only ansatz names of vqe, vqd and upccd are built as their HCB version (e.g. "UpCCD" as
            "HCB-UpCCD", single layer only), names with singles stay as they are (their rdms are converted).
            Default False (on restart the saved one)

        Returns
        -------
        Molecule with the refined orbitals
        """
        from .frayed_solvers import get_solver, hcb_rdms, spa

        solver_kwargs = dict(solver_kwargs or {})
        refinement_kwargs = dict(refinement_kwargs or {})
        # given settings, refinement_kwargs have precedence. Not given ones: the saved ones on restart, else the defaults
        if restrict_to_active_space is not None:
            refinement_kwargs.setdefault("refine_core", not restrict_to_active_space)
        if use_hcb is not None:
            refinement_kwargs.setdefault("use_hcb", bool(use_hcb))
        mol = self
        if read_chkfile is not None:
            from sunrise.molecules import load_molecule, load_variables

            path = _chkfile_name(read_chkfile)
            mol = load_molecule(path)
            with h5py.File(path, "r") as f:
                saved_variables = "variables" in f
            if saved_variables:
                solver_kwargs.setdefault("initial_values", load_variables(path))
            saved_solver, saved_kwargs, saved_refinement = _chkfile_solver(path)
            refinement_kwargs = {**saved_refinement, **refinement_kwargs}
            if circuit is None and solver is None:
                # continue with the saved solver, the given solver_kwargs override its saved ones
                solver = saved_solver
                solver_kwargs = {**saved_kwargs, **solver_kwargs}
                if solver is None:
                    circuit = _chkfile_circuit(path)
        refinement_kwargs.setdefault("refine_core", False)
        refinement_kwargs.setdefault("use_hcb", False)
        if circuit is not None:
            if solver is None:
                solver = circuit
            elif isinstance(solver, str) and solver.lower() in ("vqe", "vqd"):
                solver_kwargs.setdefault("U", circuit)
                if solver.lower() == "vqd" and isinstance(circuit, list):
                    solver_kwargs.setdefault("n_roots", len(circuit))
            else:
                raise SunriseFrayedEndsException(
                    f"circuit with solver={solver}: only for vqe and vqd (or no solver: VQE with it)"
                )
        if solver is None:
            raise SunriseFrayedEndsException(
                "Refine Orbitals passed without solver / anything to refine w.r.t (solver or circuit)"
            )
        if mol.mra_orbitals is None:
            raise SunriseFrayedEndsException("molecule has no MRA orbitals to refine")

        # saved with the checkpoint: names can be restored, other callables not (the circuit is saved instead).
        # state_average_refinement gives its name with its wrapper
        solver_name = (
            solver
            if isinstance(solver, str)
            else getattr(solver, "_chkfile_name", None)
        )
        solver = get_solver(solver)
        # the MRA functions have to be the orbitals (e.g. not the AOs of the projector)
        mol = mol if mol._mra_orbitals_are_orbitals() else mol.project_orbitals()
        if (
            solver is spa
            and "edges" not in solver_kwargs
            and any(o.pair is not None for o in mol.orbitals)
        ):
            # fixed for the whole refinement: the active space does not change, so the edges keep their meaning
            solver_kwargs["edges"] = mol.get_spa_edges()
        if refinement_kwargs["use_hcb"]:
            solver = _set_hcb_solver(solver, solver_kwargs)

        energy, step_converged = None, None
        for iteration in range(maxiter + 1):
            new_energy, rdm1, rdm2, *state = solver(mol, **solver_kwargs)
            if refinement_kwargs["use_hcb"] and numpy.ndim(rdm2) == 4:
                rdm1, rdm2 = hcb_rdms(rdm1, rdm2)
            U, variables = state if state else (None, None)
            if variables is not None:
                # warm start: the orbitals change little, and the roots of vqd keep their state
                solver_kwargs["initial_values"] = variables
            if save_chkfile is not None:
                path = _chkfile_name(save_chkfile)
                # write to a temporary file and swap it in (atomic): a crash while writing keeps the last checkpoint
                mol.save(f"{path}.tmp", variables=variables)
                os.replace(f"{path}.tmp", path)
                if U is not None:
                    # shortcut: plain dill, switch to the binary circuit save of tequila/sunrise once it is merged
                    import dill

                    with open(f"{path[:-3]}_circuit.tmp.dill", "wb") as f:
                        dill.dump(U, f)
                    os.replace(
                        f"{path[:-3]}_circuit.tmp.dill", f"{path[:-3]}_circuit.dill"
                    )
                elif os.path.exists(f"{path[:-3]}_circuit.dill"):
                    # the circuit of an earlier run with this file would be read back on restart
                    os.remove(f"{path[:-3]}_circuit.dill")
                _save_chkfile_solver(
                    path, solver_name, solver_kwargs, refinement_kwargs
                )
            if not silent:
                info = f"orbital refinement iteration {iteration} energy {new_energy}"
                if energy is not None:
                    # step_converged: the frayedends OrbitalRefinement that made these orbitals (not converged is usually fine)
                    info += f" change {new_energy - energy:+.2e} refinement step converged {step_converged}"
                print(info)
            if energy is not None and abs(new_energy - energy) < econv:
                return mol
            energy = new_energy
            if iteration < maxiter:
                mol, step_converged = mol._refine_step(
                    rdm1, rdm2, refinement_kwargs, silent=silent
                )
        warnings.warn(
            f"orbital refinement not converged in {maxiter} iterations",
            SunriseFrayedEndWarning,
        )
        return mol

    def _refine_step(self, rdm1, rdm2, refinement_kwargs: dict, silent: bool = True):
        # one frayedends OrbitalRefinement of the active orbitals with the rdms, the frozen core is kept (unless refine_core)
        # returns the new molecule and whether the OrbitalRefinement converged
        space = self.integral_manager.active_space
        # integral options of the molecule, the refinement_kwargs override them (for the refinement and the new molecule)
        integral_kwargs = {
            **self._integral_kwargs,
            **{k: v for k, v in refinement_kwargs.items() if k in _INTEGRAL_DEFAULTS},
        }
        with tempfile.TemporaryDirectory() as tmp:
            _write_orbitals(tmp, self.mra_orbitals)
            numpy.save(os.path.join(tmp, "rdm1.npy"), numpy.asarray(rdm1))
            numpy.save(os.path.join(tmp, "rdm2.npy"), numpy.asarray(rdm2))
            result = run_frayed(
                {
                    "task": "refine_orbitals",
                    "silent": silent,
                    "input_dir": tmp,
                    "n_orbitals": len(self.mra_orbitals),
                    "core": list(space.frozen_reference_orbitals),
                    "active": list(space.active_orbitals),
                    "nuclear_repulsion": self.integral_manager.constant_term,
                    "geometry": _geometry_without_ghosts(self.parameters),
                    "mra_parameters": self.mra_parameters,
                    "integrals": integral_kwargs,
                    "refinement": {**integral_kwargs, **refinement_kwargs},
                }
            )
        converged = bool(result["converged"])
        return self._from_worker_orbitals(
            result,
            n_orbitals=len(self.mra_orbitals),
            active_orbitals=list(space.active_orbitals),
            reference_orbitals=space.reference_orbitals,
            orbital_type="refined",
            # the refinement keeps the order of the orbitals, so the PNO pair structure stays (occ only marks reference (2.0) vs PNO)
            orbitals=self._orbital_labels(),
            integral_kwargs=integral_kwargs,
        ), converged

    def state_average_refinement(
        self,
        n_roots: int,
        solver: str | typing.Callable | list | None = None,
        solver_kwargs: dict | None = None,
        refinement_kwargs: dict | None = None,
        maxiter: int = 10,
        econv: float = 1.0e-6,
        silent: bool = True,
        circuit: list | None = None,
        restrict_to_active_space: bool | None = None,
        read_chkfile: str | None = None,
        save_chkfile: str | None = None,
        use_hcb: bool | None = None,
    ):
        """
        State average orbital refinement for excited states, as FrayedEnds examples/excited_states/h4_mra_pno_{fci,dmrg}.py
        The whole loop runs in the frayedends worker (solver and refinement), until the mean energy changes less than econv
        Similar to: Yalouz, Senjean et al., Quantum Sci. Technol. 6, 024004 (2021)

        Parameters
        ----------
        n_roots : int
            number of states averaged (ground state + n_roots - 1 excited states)
        solver : str, callable or list, optional
            name in _frayed_worker._SA_SOLVERS (fci, dmrg; default fci without circuit): the whole loop runs in the worker
            otherwise circuits: "vqd", a list of circuits (one per root) or a state average callable (see refine_orbitals).
            They run in this process, so this is refine_orbitals with that solver (same algorithm: state average rdms ->
            OrbitalRefinement -> new integrals, but a worker call and the full integrals per iteration)
        solver_kwargs : dict, optional
            keyword arguments of the solver, e.g. {"bond_dim": 200} for dmrg, {"weights": [0.5, 0.25, 0.25]} for
            fci, dmrg and vqd (default equal weights). Excited VQD roots need initial_values away from 0 (the reference
            is a stationary point of the overlap penalty)
        refinement_kwargs : dict, optional
            for frayedends OrbitalRefinement, as in refine_orbitals
        silent : bool, optional
            as in refine_orbitals: print the energies and the madness output of the worker (printed when it finished)
        circuit : list, optional
            one circuit per root: without solver state average VQD with them, with solver="vqd" its circuits U
        restrict_to_active_space : bool, optional
            as in refine_orbitals (False: the frozen core is refined too)
        read_chkfile, save_chkfile, use_hcb
            only for circuit solvers, as in refine_orbitals (fci and dmrg run the
            whole loop in the worker and give the full rdms)

        Returns
        -------
        tuple
            Molecule with the refined orbitals, energies of the roots in every iteration (n_iterations, n_roots)
            (circuit solvers: the averaged energy, (n_iterations, 1))
        """
        if self.mra_orbitals is None and read_chkfile is None:
            raise SunriseFrayedEndsException("molecule has no MRA orbitals to refine")
        solver_kwargs = dict(solver_kwargs or {})
        refinement_kwargs = dict(refinement_kwargs or {})
        if read_chkfile is not None and circuit is None and solver is None:
            # continue with the saved solver (see refine_orbitals, which also restores the refinement settings)
            solver, saved_kwargs, saved_refinement = _chkfile_solver(read_chkfile)
            solver_kwargs = {**saved_kwargs, **solver_kwargs}
            if use_hcb is None:
                use_hcb = saved_refinement.get("use_hcb")
            if solver is None:
                circuit = _chkfile_circuit(read_chkfile)
            saved_roots = solver_kwargs.get("n_roots", len(circuit or []) or None)
            if saved_roots is not None and saved_roots != n_roots:
                warnings.warn(
                    f"the checkpoint {read_chkfile} has {saved_roots} roots, n_roots={n_roots} is used "
                    "(ansatz roots without saved variables start new, saved circuits need one per root)",
                    SunriseFrayedEndWarning,
                )
        if circuit is not None:
            if solver is None:
                solver = circuit
            elif isinstance(solver, str) and solver.lower() == "vqd":
                solver_kwargs.setdefault("U", circuit)
            else:
                raise SunriseFrayedEndsException(
                    f"circuit with solver={solver}: only for vqd (or no solver: state average VQD with them)"
                )
        if solver is None:
            solver = "fci"
        if isinstance(solver, str) and solver.lower() in _SA_SOLVERS:
            solver = solver.lower()
        if not (isinstance(solver, str) and solver in _SA_SOLVERS):
            from .frayed_solvers import get_solver

            if isinstance(solver, str) and solver.lower() == "vqd":
                # the n_roots given win over saved ones
                solver_kwargs["n_roots"] = n_roots
            elif isinstance(solver, list) and len(solver) != n_roots:
                raise SunriseFrayedEndsException(
                    f"{len(solver)} circuits for n_roots={n_roots}, one circuit per root"
                )
            solve, history = get_solver(solver), []
            if use_hcb:
                # refine_orbitals only sees the recorded wrapper
                solve = _set_hcb_solver(solve, solver_kwargs)

            def recorded(m, **kwargs):
                out = solve(m, **kwargs)
                history.append([out[0]])
                return out

            # saved with the checkpoint (names and "file.py:function"), so that a restart finds the solver again
            recorded._chkfile_name = solver if isinstance(solver, str) else None

            refined = self.refine_orbitals(
                solver=recorded,
                solver_kwargs=solver_kwargs,
                refinement_kwargs=refinement_kwargs,
                maxiter=maxiter,
                econv=econv,
                silent=silent,
                read_chkfile=read_chkfile,
                save_chkfile=save_chkfile,
                use_hcb=use_hcb,
                restrict_to_active_space=restrict_to_active_space,
            )
            return refined, numpy.array(history)
        if save_chkfile is not None or read_chkfile is not None or use_hcb:
            raise SunriseFrayedEndsException(
                f"read_chkfile, save_chkfile and use_hcb only for circuit solvers, solver={solver} runs the whole loop in the worker"
            )
        refinement_kwargs.setdefault(
            "refine_core", restrict_to_active_space is False
        )  # default: only the active orbitals
        # the MRA functions have to be the orbitals (e.g. not the AOs of the projector)
        mol = self if self._mra_orbitals_are_orbitals() else self.project_orbitals()

        space = mol.integral_manager.active_space
        # integral options of the molecule, the refinement_kwargs override them (for the refinement and the new molecule)
        integral_kwargs = {
            **mol._integral_kwargs,
            **{k: v for k, v in refinement_kwargs.items() if k in _INTEGRAL_DEFAULTS},
        }
        c, h, g = mol.get_integrals(
            ordering="chem"
        )  # active space, with the frozen core folded in
        with tempfile.TemporaryDirectory() as tmp:
            _write_orbitals(tmp, mol.mra_orbitals)
            result = run_frayed(
                {
                    "task": "state_average_exct_state_refinement",
                    "silent": silent,
                    "input_dir": tmp,
                    "n_orbitals": len(mol.mra_orbitals),
                    "core": list(space.frozen_reference_orbitals),
                    "active": list(space.active_orbitals),
                    "nuclear_repulsion": mol.integral_manager.constant_term,
                    "geometry": _geometry_without_ghosts(mol.parameters),
                    "mra_parameters": mol.mra_parameters,
                    "c": float(c),
                    "h": h.tolist(),
                    "g": g.elems.tolist(),
                    "n_electrons": mol.n_electrons,
                    "n_roots": n_roots,
                    "solver": solver,
                    "solver_kwargs": solver_kwargs,
                    "integrals": integral_kwargs,
                    "refinement": {**integral_kwargs, **refinement_kwargs},
                    "maxiter": maxiter,
                    "econv": econv,
                }
            )
        energies = result["energies"]
        if not silent:
            for iteration, e in enumerate(energies):
                print(f"state average refinement iteration {iteration} energies {e}")
        if not result["converged"]:
            warnings.warn(
                f"state average refinement not converged in {maxiter} iterations",
                SunriseFrayedEndWarning,
            )
        new = mol._from_worker_orbitals(
            result,
            n_orbitals=len(mol.mra_orbitals),
            active_orbitals=list(space.active_orbitals),
            reference_orbitals=space.reference_orbitals,
            orbital_type="refined",
            # the refinement keeps the order of the orbitals, so the PNO pair structure stays (occ only marks reference (2.0) vs PNO)
            orbitals=mol._orbital_labels(),
            integral_kwargs=integral_kwargs,
        )
        return new, energies

    def get_pair_orbitals(
        self, i: OrbitalData, j: OrbitalData, exclude: list[OrbitalData] | None = None
    ):
        if isinstance(i, int):
            i = self.orbitals[i]
        if isinstance(j, int):
            j = self.orbitals[j]
        if isinstance(exclude, int):
            exclude = [self.orbitals[exclude]]
        if exclude is None or isinstance(exclude, OrbitalData):
            exclude = [exclude]
        return [
            x
            for x in self.orbitals
            if (i.idx_total, j.idx_total) == x.pair and x not in exclude
        ]

    def get_virtual_orbitals(self):
        return [
            x
            for x in self.orbitals
            if x.pair is not None and len(x.pair) == 1 and x.pair[0] < 0
        ]

    def local_qubit_map(self, hcb=False, up_then_down=False):
        """Return a qubit map that orders the orbitals pair by pair.

        It does not make the circuit more local, but shows the locality better in pictures.
        Apply it with ``H = H.map_qubits(qubit_map)`` and ``U = U.map_qubits(qubit_map)``.

        Parameters
        ----------
        hcb : bool, optional
            Map for the hard-core boson representation. Default is False.
        up_then_down : bool, optional
            Order the spin orbitals as all up then all down. Default is False.

        Returns
        -------
        dict
            Maps qubit indices to the new indices.

        Examples
        --------
        >>> qubit_map = mol.local_qubit_map()
        """
        ordered_qubits = []
        for i in self.reference_orbitals:
            pnos = [i.idx] + [
                a.idx for a in self.get_pair_orbitals(i=i, j=i, exclude=i)
            ]
            if hcb:
                ordered_qubits += pnos
                continue
            up = [self.transformation.up(p) for p in pnos]
            # hybrid molecules: bosonic orbitals have no down qubit
            down = [self.transformation.down(p) for p in pnos]
            if up_then_down:
                ordered_qubits += up + [d for d in down if d is not None]
            else:
                for u, d in zip(up, down):
                    ordered_qubits += [u] if d is None else [u, d]
        return {x: i for i, x in enumerate(ordered_qubits)}

    def _verify_pair_excitation(self, idx) -> bool:
        # every pair excitation is allowed, hybrid molecules restrict them to their bosonic orbitals
        return True

    def make_upccgsd_indices(
        self, name="UpCCGD", exclude: list | None = None, *args, **kwargs
    ):
        """Return the excitation indices missing between PNO-UpCCD and UpCC(G)D.

        Parameters
        ----------
        name : str, optional
            Excitation type. "G" in the name also adds the generalized excitations (otherwise
            UpCCD), "PNO" or "SPA" returns only the PNO-pair excitations. Default is "UpCCGD".
        exclude : list, optional
            Indices to leave out.

        Returns
        -------
        list
            Formatted excitation indices, see ``format_excitation_indices``.
        """
        if not any(o.pair is not None for o in self.orbitals):
            # no PNO structure: the indices of the base class (it calls this method with key=name)
            return super().make_upccgsd_indices(kwargs.pop("key", name), **kwargs)
        if exclude is None:
            exclude = []
        name = name.upper()
        indices = []

        def add(p, q):
            idx = self.format_excitation_indices([(p, q)])
            if (
                idx not in exclude
                and idx not in indices
                and self._verify_pair_excitation(idx)
            ):
                indices.append(idx)

        # HF-X -- PNO-XX indices
        for i in self.reference_orbitals:
            for a in self.get_pair_orbitals(i=i, j=i, exclude=i):
                add(i.idx, a.idx)
        if "G" in name:
            for i in self.reference_orbitals:
                for a in self.get_pair_orbitals(i=i, j=i, exclude=i):
                    for b in self.get_pair_orbitals(i=i, j=i, exclude=i):
                        if a.idx > b.idx:
                            add(a.idx, b.idx)
        if "PNO" in name or "SPA" in name:
            return indices

        virtuals = [i for i in self.orbitals if len(i.pair) == 2 and i.occ != 2.0]
        virtuals += self.get_virtual_orbitals()  # this is usually empty
        # HF-X -- PNO-XY/PNO-YY indices
        for i in self.reference_orbitals:
            for a in virtuals:
                add(i.idx, a.idx)
        # HF-HF and PNO-PNO indices
        if "G" in name:
            for i in self.reference_orbitals:
                for j in self.reference_orbitals:
                    if i.idx > j.idx:
                        add(i.idx, j.idx)
            for a in virtuals:
                for b in virtuals:
                    if a.idx_total > b.idx_total:
                        add(a.idx, b.idx)
        return indices

    def make_pno_upccgsd_ansatz(
        self, generalized=False, include_offdiagonals=False, **kwargs
    ):
        """Return a UpCCGSD-type ansatz restricted to the PNO excitations.

        Parameters
        ----------
        generalized : bool, optional
            Also add excitations between the PNOs of a pair. Default is False.
        include_offdiagonals : bool, optional
            Also add excitations of off-diagonal pairs. Default is False.
        **kwargs
            Passed on to ``make_upccgsd_ansatz``.

        Examples
        --------
        >>> U = mol.make_pno_upccgsd_ansatz(name="UpCCD")
        """
        if not any(o.pair is not None for o in self.orbitals):
            raise SunriseFrayedEndsException(
                "make_pno_upccgsd_ansatz needs PNOs (orbitals with pair labels), use make_upccgsd_ansatz"
            )
        indices = []
        for i in self.reference_orbitals:
            for a in self.get_pair_orbitals(i=i, j=i, exclude=i):
                indices.append((i.idx, a.idx))
            if generalized:
                for a in self.get_pair_orbitals(i=i, j=i, exclude=i):
                    for b in self.get_pair_orbitals(i=i, j=i, exclude=i):
                        if b.idx_total <= a.idx_total:
                            continue
                        indices.append((a.idx, b.idx))

        if include_offdiagonals:
            for i in self.reference_orbitals:
                for j in self.reference_orbitals:
                    pairs_ij = self.get_pair_orbitals(i=i, j=j, exclude=[i, j])
                    if i.idx <= j.idx:
                        continue
                    for a in pairs_ij:
                        indices.append((j.idx, a.idx))

                    if generalized:
                        for a in pairs_ij:
                            for b in pairs_ij:
                                if a.idx <= b.idx:
                                    continue
                                indices.append((a.idx, b.idx))

        return self.make_upccgsd_ansatz(indices=indices, **kwargs)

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
        """Return a UpCCGSD-type circuit, with names like "SPA-UpCCD" and "PNO-UpCCD".

        Overrides the base class method, shared by the qubit, hybrid and fermionic molecules. The name has the form
        ``{order}-{HCB}-{SPA}-{excitations}``. Hybrid molecules only take the pair excitations their encoding allows
        (``_verify_pair_excitation``).

        Parameters
        ----------
        name : str, optional
            In general ``{HCB}-{SPA}-{excitations}``, e.g. "SPA-UpCCD" or "SPA-D", "SPA-UpCCGD" or
            "SPA-GD", "SPA-UpCCGSD" or "SPA-GSD", "UpCCGSD" or "GSD". "HCB" in the name keeps the
            hard-core boson encoding (no mapping to the qubit encoding of the molecule; fermionic molecules
            have none and build pair doubles), so it cannot be combined with singles. "SPA" uses the separable
            pair ansatz: the excitations are restricted to the PNO structure of the surrogate model. The
            excitations are "S" (only singles), "D" (only doubles), "GSD" (generalized singles and doubles) or
            "GASD" (approximate singles, neglecting Z terms in Jordan-Wigner). Default is "UpCCGSD".
        label : hashable, optional
            Label of the variables, named ``(indices, X, (label, layer))`` with X = D or S.
        direct_compiling : bool, optional
            Compile the first layer directly (only for encodings with ``hcb_to_me``, not used by fermionic
            molecules).
        order : int, optional
            Number of repeated layers. Can also be given as the first part of the name, e.g.
            "2-UpCCGSD" or "2-SPA-GSD".
        neglect_z : bool, optional
            Neglect all Z terms in the generators of the singles. Set automatically if the name
            contains "A" (e.g. "GASD"). Not used by fermionic molecules (their singles have no Z strings).
        hcb_optimization : bool, optional
            Build the doubles in the hard-core boson space and map back (not used by fermionic molecules).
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
        QCircuit or FCircuit
            FCircuit for fermionic molecules.

        Examples
        --------
        >>> U = mol.make_upccgsd_ansatz(name="HCB-PNO-UpCCD")
        """
        # fermionic molecules build FCircuits and have no hard-core boson qubits
        qubits = self._circuit_class is QCircuit
        if (
            not any(o.pair is not None for o in self.orbitals)
            and "SPA" not in name.upper()
            and "PNO" not in name.upper()
            and (qubits or indices is None)
        ):
            # no PNO structure (e.g. projected, CLPO or refined orbitals): the excitations of the base class
            qubit_options = (
                {
                    "indices": indices,
                    "hcb_optimization": hcb_optimization,
                    "neglect_z": bool(neglect_z),
                }
                if qubits
                else {}
            )
            return super().make_upccgsd_ansatz(
                include_reference=include_reference,
                name=name,
                label=label,
                order=order,
                **qubit_options,
                **kwargs,
            )
        # check if the used qubit encoding has a hcb transformation
        have_hcb_trafo = False
        if qubits:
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

        if not qubits:
            hcb_optimization = False
        elif (
            (have_hcb_trafo and "D" in excitations or "HCB" in name)
            and include_reference
            and hcb_optimization is None
        ):
            hcb_optimization = True

        if hcb_optimization and direct_compiling is None:
            direct_compiling = True

        if ("A" in excitations) and neglect_z is None:
            neglect_z = qubits
            # spin adaption does not work with z neglected
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = False
        else:
            neglect_z = False
            # switch on by default
            if "spin_adapt_singles" not in kwargs:
                kwargs["spin_adapt_singles"] = True

        if qubits and direct_compiling and not have_hcb_trafo and "HCB" not in name:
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
        U = self._circuit_class()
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
            # given indices in the format of the layers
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

    def get_spa_edges(self, *args, **kwargs):
        """SPA edges from the PNO structure: each reference orbital with its PNOs (active indices), without PNOs as the base class"""
        if not any(o.pair is not None for o in self.orbitals):
            # the CLPO edges of the base class index pyscf CLPOs, not the orbitals of this molecule
            raise SunriseFrayedEndsException(
                "SPA without PNOs needs edges: give them with the keyword edges, or use MRA-PNOs (no basis_set)."
            )
        return [
            tuple(
                [i.idx] + [a.idx for a in self.get_pair_orbitals(i=i, j=i, exclude=i)]
            )
            for i in self.reference_orbitals
        ]

    # mol.save stores the PNO pair structure, sun.load_molecule gives it back to the qubit madness interface
    def _backend_data(self):
        # the mra orbitals themselves are too large for the json, save writes them as raw bytes
        return {
            "mra_parameters": self.mra_parameters,
            "integral_kwargs": self._integral_kwargs,
        }

    def save(self, filename: str, variables: dict | None = None):
        super().save(filename, variables=variables)
        if self.mra_orbitals is not None:
            with h5py.File(filename, "a") as f:
                for i, b in enumerate(self.mra_orbitals):
                    f[f"mra_orbitals/{i}"] = numpy.frombuffer(b, dtype=numpy.uint8)

    def _use_base_orbitals(self, method: str, inplace: bool, **kwargs):
        call = getattr(super(), method)
        if method != "use_native_orbitals":
            from sunrise.molecules import MoleculeToPyscf

            if (
                MoleculeToPyscf(self, cart=False).nao
                != self.integral_manager.overlap_integrals.shape[0]
            ):
                # shortcut: cartesian d shells of madness give more AOs than the gaussian basis the base methods work on,
                # so they run on a pyscf copy with the default active space of the parameters (not the one of this molecule)
                from .pyscf_interface import QuantumChemistryPySCF

                call = getattr(
                    QuantumChemistryPySCF(
                        parameters=self.parameters, transformation=self.transformation
                    ),
                    method,
                )
        result = call(inplace=False, **kwargs)
        mol, edges = result if isinstance(result, tuple) else (result, None)
        new = self.transform_orbitals(source=mol)
        if inplace:
            # same MRA functions, only the coefficients (and with them the number of orbitals) change
            self.integral_manager = new.integral_manager
            new = self
        return new if edges is None else (new, edges)

    def use_native_orbitals(
        self, inplace=False, core: list | None = None, *args, **kwargs
    ):
        """Löwdin (native) orbitals of the MRA functions, see QuantumChemistryBase.use_native_orbitals"""
        return self._use_base_orbitals(
            "use_native_orbitals", inplace, core=core, **kwargs
        )

    def use_CLPO_orbitals_and_edges(
        self,
        use_active: bool = True,
        inplace=False,
        atom_edges: list | None = None,
        *args,
        **kwargs,
    ):
        """CLPOs (JANPA on the gaussian basis of the AO molecule) and their SPA edges, see QuantumChemistryBase.use_CLPO_orbitals_and_edges"""
        return self._use_base_orbitals(
            "use_CLPO_orbitals_and_edges",
            inplace,
            use_active=use_active,
            atom_edges=atom_edges,
            **kwargs,
        )

    def use_HAO_orbitals(
        self, use_active: bool = True, inplace: bool = False, *args, **kwargs
    ):
        """HAOs (JANPA on the gaussian basis of the AO molecule), see QuantumChemistryBase.use_HAO_orbitals"""
        return self._use_base_orbitals(
            "use_HAO_orbitals", inplace, use_active=use_active, **kwargs
        )

    def use_HAO_orbitals_and_edges(
        self, use_active: bool = True, inplace: bool = False, *args, **kwargs
    ):
        """HAOs and their SPA edges, see QuantumChemistryBase.use_HAO_orbitals_and_edges"""
        return self._use_base_orbitals(
            "use_HAO_orbitals_and_edges", inplace, use_active=use_active, **kwargs
        )

    def use_MEAO_orbitals(
        self, use_active: bool = True, inplace: bool = False, *args, **kwargs
    ):
        """MEAOs (on the gaussian basis of the AO molecule), see QuantumChemistryBase.use_MEAO_orbitals"""
        return self._use_base_orbitals(
            "use_MEAO_orbitals", inplace, use_active=use_active, **kwargs
        )

    def mo_representation(self):
        raise NotImplementedError

    def compute_orbital_irreps(self):
        raise NotImplementedError

    def make_spa_ansatz(self, label=None, hcb=False, edges=None, **kwargs):
        """
        Shortcut for convenience

        Parameters
        ----------
        label :
           label for the angles
        hcb :
           if True the circuit will not map from HCB to JW (or other encodings supported)
        edges, **kwargs :
           if given, the SPA of the backend base class is used (e.g. edges=mol.get_spa_edges())

        Returns
        -------
        Default SPA ansatz (equivalent to PNO-UpCCD with madness PNOs)

        """
        if edges is not None or kwargs:
            # the fermionic SPA has no hcb option
            if hcb:
                kwargs["hcb"] = hcb
            return super().make_spa_ansatz(edges=edges, label=label, **kwargs)
        if not any(o.pair is not None for o in self.orbitals):
            raise SunriseFrayedEndsException(
                "SPA without PNOs needs edges: give them with the keyword edges, or use MRA-PNOs (no basis_set)."
            )
        name = "SPA-UpCCD"  # NOTE: This is due to PNOs, will change
        if hcb and "HCB" not in name.upper():
            name = "HCB-" + name
        return self.make_upccgsd_ansatz(name=name, label=label)

    def perturbative_f12_correction(
        self,
        rdm1: numpy.ndarray | None = None,
        rdm2: numpy.ndarray | None = None,
        n_ri: int | None = None,
        f12_filename: str = "molecule_f12tensor.bin",
        **kwargs,
    ) -> float:
        """
        Computes the spin-free [2]_R12 correction, needing only the 1- and 2-RDM of a reference method
        Requires either 1-RDM, 2-RDM or information to compute them in kwargs

        Parameters
        ----------
        rdm1 :
            1-electron reduced density matrix
        rdm2 :
            2-electron reduced density matrix
        gamma :
            f12-exponent, for a correlation factor f_12 = -1/gamma * exp[-gamma*r_12]
        n_ri :
            dimensionality of RI-basis; if None, then the maximum available via tensors / basis-set is used
        f12_filename :
            with the frayedends backend, <q|h|p> and <rs|1/r_12|pq> already available;
            need to provide f12-tensor <rs|f_12|pq> as ".bin" from madness or ".npy", assuming Mulliken ordering
        kwargs :
            e.g. RDM-information via {"U": QCircuit, "variables": optimal angles}, needs to be passed if rdm1,rdm2 not
            yet computed

        Returns
        -------
            the f12 correction for the energy
        """
        from .f12_corrections._f12_correction_frayed_ends import (
            ExplicitCorrelationCorrectionFrayedends,
        )

        correction = ExplicitCorrelationCorrectionFrayedends(
            mol=self,
            rdm1=rdm1,
            rdm2=rdm2,
            n_ri=n_ri,
            f12_filename=f12_filename,
            **kwargs,
        )

        return correction.compute()

    def __str__(self):
        info = super().__str__()
        info += "\nMRA\n"
        info += f"{'orbital type':15} : {self.integral_manager._orbital_type}\n"
        if self.mra_orbitals is not None:
            size = sum(len(b) for b in self.mra_orbitals) / 1.0e6
            info += f"{'mra orbitals':15} : {len(self.mra_orbitals)} ({size:.1f} MB)\n"
        for k in ("L", "k", "thresh"):
            if self.mra_parameters is not None and k in self.mra_parameters:
                info += f"{k:15} : {self.mra_parameters[k]}\n"
        if self.integral_manager._orbital_type == "pno":
            path = self.parameters.name + "_pno.h5"
            if self.datadir is not None:
                path = os.path.join(self.datadir, path)
            info += f"{'pno file':15} : {path}\n"

        return info

    def __repr__(self):
        return self.__str__()

    def compute_energy(self, method, *args, **kwargs):
        """
        Call classical methods over PySCF (needs to be installed) or
        use as a shortcut to calculate quantum energies (see make_upccgsd_ansatz)

        Parameters
        ----------
        method: method name
                classical: HF, MP2, CCSD, CCSD(T), FCI
                quantum: SPA-GASD (SPA can be dropped as well as letters in GASD)
                examples: GSD is the same as UpCCGSD, SPA alone is equivalent to SPA-D
                see make_upccgsd_ansatz of the this class for more information
        args
        kwargs

        Returns
        -------

        """

        # "hybrid-..." names are the restricted energies of the hybrid base
        if "HYBRID" not in method.upper() and any(
            x in method.upper() for x in ["U", "SPA", "PNO", "HCB"]
        ):
            # simulate entirely in HCB representation if no singles are involved
            # (not for hybrid molecules with fermionic orbitals: the HCB Hamiltonian needs all bosonic)
            if (
                "S" not in method.upper().split("-")[-1]
                and "HCB" not in method.upper()
                and not getattr(self, "FER_MO", None)
            ):
                method = "HCB-" + method
            U = self.make_upccgsd_ansatz(name=method)
            if "hcb" in method.lower():
                H = self.make_hardcore_boson_hamiltonian()
            else:
                H = self.make_hamiltonian()
            from sunrise import ExpectationValue, minimize

            E = ExpectationValue(H=H, U=U, mol=self)
            return minimize(*args, objective=E, **kwargs).energy
        else:
            return super().compute_energy(*args, method=method, **kwargs)

    @classmethod
    def from_sunrise(
        cls, other: QuantumChemistryBase, name: str | None = None, **kwargs
    ):
        """
        Frayedends molecule with the orbitals of another sunrise molecule (pyscf or psi4, gaussian basis)
        The AOs of the same basis are projected on MRA (AtomicBasisProjector), the coefficients of other are reordered
        to the madness AO order and its active space is kept, see transform_orbitals(source=other)
        The basis has to be in the madness AO library (e.g. sto-3g, sto-6g, 6-31g)
        kwargs: for the projector molecule, e.g. the MadWorld options (L, k, thresh) or transformation (default: the one of other)
        """
        if hasattr(other, "transformation"):
            kwargs.setdefault("transformation", other.transformation)
        projector = cls(parameters=other.parameters, **kwargs)
        return projector.transform_orbitals(source=other, name=name)

    from_tequila = from_sunrise  # same method, kept for code written against tequila


class QuantumChemistryFrayed(FrayedEndsMixin, QuantumChemistryBase):
    def __init__(
        self,
        parameters: ParametersQC,
        transformation: str | typing.Callable | None = None,
        active_orbitals: list | None = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            parameters,
            *args,
            transformation=transformation,
            active_orbitals=active_orbitals,
            **kwargs,
        )

    def make_hardcore_boson_pno_upccd_ansatz(
        self,
        pairs=None,
        label=None,
        include_reference: bool = True,
        direct_compiling: bool = False,
        ladder: bool = True,
    ):
        if pairs is None:
            pairs = [x for x in self.reference_orbitals]
        U = QCircuit()
        if direct_compiling:
            if not include_reference:
                raise TequilaException(
                    "HCB_PNO_UPCCD: Direct compiling needs reference included"
                )
            up = self.transformation.up
            for x in pairs:
                U += gates.X(up(x.idx))
                c = [None, x.idx]
                for a in self.get_pair_orbitals(i=x, j=x):
                    if a == x:
                        continue
                    idx = self.format_excitation_indices([(x.idx, a.idx)])
                    if (
                        "TAPEREDBINARY" in self.transformation.name.upper()
                        and a.idx == self.n_orbitals - 1
                    ):
                        # the tapered orbital is implicit: move the pair from c[1] into it with the
                        # HCB excitation gate, which is what Ry + CNOT do in the other encodings
                        U += self.make_hardcore_boson_excitation_gate(
                            indices=self.format_excitation_indices([(c[1], a.idx)]),
                            angle=(idx, "D", label),
                        )
                    else:
                        U += gates.Ry(
                            angle=(idx, "D", label),
                            target=up(a.idx),
                            control=None if c[0] is None else up(c[0]),
                        )
                        U += gates.X(target=up(c[1]), control=up(a.idx))
                    if ladder:
                        c = [a.idx, a.idx]
                    else:
                        c = [x.idx, x.idx]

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


def get_madness_sort_key(item):
    # shortcut: madness orders the shells of an atom as in its basis file (L = s then p), not by n. This key fits
    # sto-3g and the first row in 6-31g(ss), but not 6-31gss from Na on, transition metals or aug-cc-pvdz (checked
    # with AO overlaps). Fix when bigger basis sets are needed: match the MRA AO overlap shell by shell
    # (pyscf_order._find_order). Also used by mo_coeff_from_psi4_base
    _original_idx, label_str = item
    parts = label_str.split()
    atom_idx = int(parts[0])
    orbital_part = parts[2]

    match = re.match(r"(\d+)([spdfgh])(.*)", orbital_part)
    n = int(match.group(1))
    l_str = match.group(2)
    comp = match.group(3)

    l_map = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
    l = l_map[l_str]

    comp_order = {
        "x": 0,
        "y": 1,
        "z": 2,
        "xx": 0,
        "xy": 1,
        "xz": 2,
        "yy": 3,
        "yz": 4,
        "zz": 5,
        "": 0,
    }
    c_idx = comp_order.get(comp, 0)

    return (atom_idx, n, l, c_idx)


# TODO Check the f-shell component order (pyscf + psi4)
def _solve_rhf(h, g, S, n_electrons, nuclear_repulsion):
    # pyscf RHF with custom AO integrals (h, mulliken g, S), as PySCFMixin._get_hf but in a non orthogonal basis
    import pyscf

    n = h.shape[0]
    mol = pyscf.gto.M(verbose=0, parse_arg=False)
    mol.nelectron = n_electrons
    mol.incore_anyway = True  # ensure that custom integrals are used
    mol.energy_nuc = lambda *args: nuclear_repulsion
    mf = pyscf.scf.RHF(mol)
    mf.get_hcore = lambda *args: h
    mf.get_ovlp = lambda *args: S
    mf._eri = pyscf.ao2mo.restore(8, g, n)
    mf.chkfile = None  # the dummy mol can not be dumped
    mf.kernel()
    if not mf.converged:
        warnings.warn(
            "RHF in the projected AO basis did not converge", SunriseFrayedEndWarning
        )
    return mf


def _geometry_without_ghosts(parameters) -> str:
    # madness has no ghost atoms (its bq has no basis functions): the nuclear potential is the one of the real atoms
    return "".join(
        f"{name} {x} {y} {z}\n"
        for name, (x, y, z) in parameters.get_geometry(ghost="pyscf")
        if not name.startswith("ghost:")
    )


def _hcb_ansatz_name(name: str) -> str:
    # use_hcb: pair-only ansatz names become their HCB version (UpCCD -> HCB-UpCCD, SPA-GD -> HCB-SPA-GD).
    # Unchanged: names with singles (no HCB version), with HCB already, and with several layers ("2-UpCCD", only the
    # first layer would be HCB)
    # TODO: rename multi-layer names too once the layers k >= 1 of HCB names are HCB (QuantumChemistryBase.make_upccgsd_ansatz)
    parts = name.split("-")
    excitations = parts[-1].upper().replace("SPA", "")
    if "HCB" in name.upper() or "S" in excitations or parts[0].isdigit():
        return name
    return "HCB-" + name


def _set_hcb_solver(solver, solver_kwargs: dict):
    """
    use_hcb: the solver gives an HCB state, returns the solver to use (solver_kwargs are changed in place).
    spa and own circuits of vqe and vqd (circuit, a circuit as solver, U in solver_kwargs) are HCB, they need the HCB
    Hamiltonian (vqe and vqd default to the full one for own circuits). Pair-only ansatz names of vqe, vqd and upccd
    are built as their HCB version (_hcb_ansatz_name), names with singles stay (their rdms are converted)
    """
    from .frayed_solvers import spa, upccd, vqd, vqe

    if solver is upccd:
        solver = functools.partial(vqe, ansatz="UpCCD")
    func = getattr(solver, "func", solver)
    own_circuit = "U" in solver_kwargs or "U" in getattr(solver, "keywords", {})
    if solver is spa or (func in (vqe, vqd) and own_circuit):
        solver_kwargs.setdefault("hcb", True)
        return solver
    if func not in (vqe, vqd):
        return solver
    ansatz_kwargs = solver_kwargs.get("ansatz_kwargs") or {}
    if isinstance(ansatz_kwargs, dict) and ansatz_kwargs.get("order", 1) != 1:
        return solver  # several layers, see _hcb_ansatz_name
    # the name given to the call wins over the one of the partial (upccd)
    name = solver_kwargs.get("ansatz", getattr(solver, "keywords", {}).get("ansatz"))
    if name is not None:
        solver_kwargs["ansatz"] = _hcb_ansatz_name(name)
        if func is vqe and name.upper() in ("SPA", "HCB-SPA"):
            # vqe runs the spa solver for these names, hcb=True gives its pair rdms directly
            solver_kwargs.setdefault("hcb", True)
    if func is vqd and isinstance(solver_kwargs.get("ansatz_kwargs"), list):
        # a name per root
        solver_kwargs["ansatz_kwargs"] = [
            {**kw, "name": _hcb_ansatz_name(kw["name"])} if "name" in kw else kw
            for kw in solver_kwargs["ansatz_kwargs"]
        ]
    return solver


def _chkfile_name(name: str) -> str:
    # checkpoint file of refine_orbitals, the circuits and the solver settings go next to it as
    # {name without .h5}_circuit.dill and {name without .h5}_solver.dill
    return name if name.endswith(".h5") else f"{name}.h5"


def _save_chkfile_solver(
    path: str, solver_name: str | None, solver_kwargs: dict, refinement_kwargs: dict
):
    # the solver settings of a checkpoint of refine_orbitals as {name without .h5}_solver.dill, see _chkfile_solver
    # initial_values are the variables of the checkpoint (mol.save), not stored twice. refinement_kwargs hold
    # use_hcb and refine_core (restrict_to_active_space)
    import dill

    data = {
        "solver": solver_name,
        "solver_kwargs": {
            k: v for k, v in solver_kwargs.items() if k != "initial_values"
        },
        "refinement_kwargs": refinement_kwargs,
    }
    try:
        content = dill.dumps(data)
    except (
        pickle.PicklingError,
        TypeError,
        AttributeError,
    ) as e:  # an entry dill can not serialize
        warnings.warn(
            f"solver settings not saved with the checkpoint ({e!r}): give them again on restart",
            SunriseFrayedEndWarning,
        )
        content = dill.dumps(
            {
                "solver": solver_name,
                "solver_kwargs": {},
                "refinement_kwargs": refinement_kwargs,
            }
        )
    with open(f"{path[:-3]}_solver.tmp.dill", "wb") as f:
        f.write(content)
    os.replace(f"{path[:-3]}_solver.tmp.dill", f"{path[:-3]}_solver.dill")


def _chkfile_solver(name: str) -> tuple:
    # (solver name or None, solver_kwargs, refinement_kwargs) saved with a checkpoint of refine_orbitals,
    # nothing for older ones
    path = f"{_chkfile_name(name)[:-3]}_solver.dill"
    if not os.path.exists(path):
        return None, {}, {}
    import dill

    with open(path, "rb") as f:
        data = dill.load(f)
    # checkpoints of the first version kept only use_hcb
    refinement = data.get("refinement_kwargs", {"use_hcb": data.get("use_hcb")})
    return (
        data["solver"],
        data["solver_kwargs"],
        {k: v for k, v in refinement.items() if v is not None},
    )


def _chkfile_circuit(name: str):
    # the circuit(s) saved with a checkpoint of refine_orbitals, None if there are none
    path = f"{_chkfile_name(name)[:-3]}_circuit.dill"
    if not os.path.exists(path):
        return None
    import dill

    with open(path, "rb") as f:
        return dill.load(f)


def _write_orbitals(
    directory: str, mra_orbitals: list[bytes], pattern: str = "orbital_{}"
):
    # the SavedFct files orbital_{i} the frayedends worker reads
    for i, b in enumerate(mra_orbitals):
        with open(os.path.join(directory, pattern.format(i)), "wb") as f:
            f.write(b)


def _read_madness_files(base: str):
    # {base}_htensor.npy, {base}_gtensor.npy (mulliken) and {base}_pnoinfo.txt of the old madness interface
    # pnoinfo: nuclear_repulsion=..., pairinfo=i.j,... (a single index for the reference orbitals), occinfo=...
    h = numpy.load(base + "_htensor.npy")
    g = numpy.load(base + "_gtensor.npy")
    nuclear_repulsion, pairs, occs = 0.0, None, None
    with open(base + "_pnoinfo.txt") as f:
        for line in f:
            if "nuclear_repulsion" in line:
                nuclear_repulsion = float(line.split("=")[1])
            elif "pairinfo" in line:
                pairs = [
                    tuple(int(i) for i in x.split("."))
                    for x in line.split("=")[1].split(",")
                ]
            elif "occinfo" in line:
                occs = [float(x) for x in line.split("=")[1].split(",")]
    if pairs is None:
        raise SunriseFrayedEndsException(f"no pairinfo in {base}_pnoinfo.txt")
    return h, g, nuclear_repulsion, pairs, occs


def _read_orbitals(directory: str, n_orbitals: int) -> list[bytes]:
    # the SavedFct files orbital_{i} the frayedends worker writes
    data = []
    for i in range(n_orbitals):
        with open(os.path.join(directory, f"orbital_{i}"), "rb") as f:
            data.append(f.read())
    return data


def mra_from_bytes(data: list[bytes]) -> list:
    # only valid in a world with the same parameters (L, k) as the one the functions were made in
    # worker side only: it imports frayedends
    import frayedends as fe

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "f")
        functions = []
        for b in data:
            with open(path, "wb") as fh:
                fh.write(b)
            functions.append(fe.SavedFct3D(path))
    return functions


def mo_coeff_from_pyscf_base(mol: QuantumChemistryBase):
    from sunrise.molecules import (
        MoleculeToPyscf,
    )  # circular on module level, sunrise.molecules imports this file

    ##Pyscf uses spherical coordinates meanwhile madness does on cartesians, important for d shells and further
    if mol.integral_manager._cartesian:
        c2s = numpy.eye(mol.integral_manager.orbital_coefficients.shape[0])
    else:
        c2s = MoleculeToPyscf(mol, cart=False).cart2sph_coeff(normalized="sp")
    mo_coeff_cart_pyscf_order = numpy.dot(
        c2s, mol.integral_manager.orbital_coefficients
    )
    ## madness normalizes every cartesian AO to 1 (xx and xy separately, checked with H2O 6-31g** HF):
    ## coefficient * sqrt(<chi|chi>) of the pyscf "sp" normalized cartesian functions
    mol_cart = MoleculeToPyscf(mol, cart=True)
    mo_coeff_cart_pyscf_order *= numpy.sqrt(
        numpy.diag(mol_cart.intor("int1e_ovlp_cart"))
    )[:, None]
    ## A further issue is the shell ordering, pyscf orders by angular momentum (l) (first all s orbs, then all p...)
    ## meanwhile madness does following natural filling: (...  3s 3p 3d (if populated) 4s 4p)
    pyscf_labels = mol_cart.ao_labels()
    indexed_labels = list(enumerate(pyscf_labels))
    sorted_labels = sorted(indexed_labels, key=get_madness_sort_key)
    madness_row_order = [idx for idx, label in sorted_labels]
    return mo_coeff_cart_pyscf_order[madness_row_order, :]


def mo_coeff_from_psi4_base(mol: QuantumChemistryBase):
    try:
        import psi4

        ## Madness works on cartesians, the coefficients are projected onto the cartesian version of the same basis:
        ## C_cart = S_cc^-1 S_cs C (exact, the spherical functions are linear combinations of the cartesian ones)
        wfn = getattr(mol, "ref_wfn", None)
        if wfn is None:
            # e.g. a psi4 molecule loaded with the base backend: only the AO basis is needed, no HF
            # built from the geometry with the default puream of the basis set (as the psi4 backend, unless set by hand)
            psi4_mol = psi4.geometry(mol.parameters.get_geometry_string(ghost="psi4"))
            cartesian = mol.integral_manager._cartesian
            bs = psi4.core.BasisSet.build(
                psi4_mol,
                "ORBITAL",
                mol.parameters.basis_set,
                puream=-1 if cartesian is None else int(not cartesian),
                quiet=True,
            )
            if bs.nbf() != mol.integral_manager.orbital_coefficients.shape[0]:
                raise SunriseFrayedEndsException(
                    f"psi4 basis {mol.parameters.basis_set} rebuilt with {bs.nbf()} AOs, the orbital coefficients "
                    f"have {mol.integral_manager.orbital_coefficients.shape[0]} (other puream?), "
                    "rebuild the molecule with the psi4 backend"
                )
        else:
            psi4_mol, bs = wfn.molecule(), wfn.basisset()
        bs_cart = psi4.core.BasisSet.build(
            psi4_mol, "ORBITAL", mol.parameters.basis_set, puream=0, quiet=True
        )
        mints = psi4.core.MintsHelper(bs_cart)
        s_cc = numpy.asarray(mints.ao_overlap())
        s_cs = numpy.asarray(mints.ao_overlap(bs_cart, bs))
        mo_coeff_cart = numpy.linalg.solve(
            s_cc, s_cs @ mol.integral_manager.orbital_coefficients
        )
        ## shortcut: same (wrong for bigger basis sets) row order as get_madness_sort_key, see the comment there
        ## Same row order as mo_coeff_from_pyscf_base: (atom, n, l, component), n counts the shells of each l on an atom
        ## starting at l+1. Psi4 cartesian components are already ordered as madness (x, y, z / xx, xy, xz, yy, yz, zz, ...)
        keys, count = [], {}
        for sh in range(bs_cart.nshell()):
            shell = bs_cart.shell(sh)
            atom, l = shell.ncenter, shell.am
            k = count[(atom, l)] = count.get((atom, l), -1) + 1
            keys += [(atom, l + 1 + k, l, j) for j in range(shell.nfunction)]
        madness_row_order = sorted(range(len(keys)), key=keys.__getitem__)
        ## madness normalizes every cartesian AO to 1: coefficient * sqrt(<chi|chi>) of the psi4 cartesian functions
        return (numpy.sqrt(numpy.diag(s_cc))[:, None] * mo_coeff_cart)[
            madness_row_order, :
        ]
    except ImportError as e:
        raise SunriseFrayedEndsException(
            "orbital coefficients in the psi4 AO convention (e.g. a psi4 molecule loaded without psi4), "
            "psi4 is needed to reorder them to the madness AOs"
        ) from e
