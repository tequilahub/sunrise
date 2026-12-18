"""NWChem backend: integrals and classical methods from NWChem (``NWChemMixin``) and the qubit NWChem
molecule.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import typing
import warnings
from io import StringIO
from pathlib import Path

import numpy
from janpa.io.molden import MoldenFile
from tequila import TequilaException, TequilaWarning

from .chemistry_tools import NBodyTensor, OrbitalData, ParametersQC
from .qc_base import QuantumChemistryBase

# methods of the NWChem tensor contraction engine (TCE): name in the input and in the output
TCE_METHODS = {
    "mp2": ("mbpt2", "MBPT(2)"),
    "mp3": ("mbpt3", "MBPT(3)"),
    "mp4": ("mbpt4", "MBPT(4)"),
    "cisd": ("cisd", "CISD"),
    "cisdt": ("cisdt", "CISDT"),
    "cisdtq": ("cisdtq", "CISDTQ"),
    "ccsd": ("ccsd", "CCSD"),
    "ccsd(t)": ("ccsd(t)", "CCSD(T)"),
    "ccsdt": ("ccsdt", "CCSDT"),
    "ccsdtq": ("ccsdtq", "CCSDTQ"),
}


class TequilaNWChemException(TequilaException):
    """Exception for errors raised in the NWChem interface."""


class NWChemMixin:
    """Integrals and classical methods from NWChem, shared by the qubit, fermionic and hybrid
    molecules.

    Unless integrals are passed explicitly, a restricted Hartree-Fock (RHF) calculation is run with the
    ``nwchem`` executable and its molecular orbitals and integrals are used. Also provides HF, MP2, MP3,
    MP4, CISD, CISDT, CISDTQ, CCSD, CCSD(T), CCSDT and CCSDTQ energies through ``compute_energy``, all
    other methods (e.g. FCI) are the ones of the backend base class, which uses the NWChem integrals. Only
    closed-shell molecules (multiplicity 1) are supported. Put it first in the bases so that it overrides
    the methods of the backend base class.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set and charge of the molecule.
    *args, **kwargs
        Passed to the backend base class (e.g. ``transformation``, ``select``). If ``one_body_integrals``
        is not given, NWChem computes all integrals. ``cholesky_tolerance`` (float) stores the Cholesky
        vectors of the two-body integrals up to this tolerance (e.g. 1e-8) instead of the exact integrals;
        NWChem writes the exact ones in any case, so this is never switched on automatically.

    Notes
    -----
    NWChem runs without symmetry, in a temporary directory, and its outputs are kept in ``logs``. It writes
    the integrals in the molecular orbitals, they are transformed back to the atomic orbitals here. These are
    in the order of the MOLDEN file of NWChem, which is kept in ``molden`` for JANPA.
    """

    def __init__(self, parameters: ParametersQC, *args, **kwargs):
        """See the class docstring."""
        self.logs = {}  # full NWChem outputs
        self.molden = kwargs.pop("molden", None)  # MOLDEN file of the HF orbitals
        if "one_body_integrals" not in kwargs:
            with tempfile.TemporaryDirectory() as directory:
                self.logs["hf"] = self._run_nwchem(
                    parameters,
                    "property\n moldenfile\n molden_norm none\nend\ntask dft property\n"
                    "fcidump\nend\ntask dft fcidump\n",
                    directory,
                )
                molden = Path(f"{directory}/molecule.molden")
                self.molden = molden.read_text()
                orbitals = MoldenFile.load(molden)
                _, _, integrals = (
                    Path(f"{directory}/molecule.fcidump")
                    .read_text()
                    .partition("&END\n")
                )
            data = numpy.loadtxt(StringIO(integrals), ndmin=2)
            values, (i, j, k, l) = data[:, 0], data[:, 1:].astype(int).T - 1

            mo_coeff = orbitals.get_mo_coef_matrix().T
            energies = [mo.energy for mo in orbitals.mos]
            occupations = numpy.array([mo.occupancy for mo in orbitals.mos])
            if parameters.multiplicity != 1:
                # ROHF orbitals with two and one (spin-up) electrons, not always the lowest ones
                kwargs.setdefault(
                    "reference_orbitals", numpy.flatnonzero(occupations == 2).tolist()
                )
                kwargs.setdefault(
                    "singly_occupied_orbitals",
                    numpy.flatnonzero(occupations == 1).tolist(),
                )

            # (ij|kl), h_ij with k = l = 0 and the nuclear repulsion with only zeros; unique elements only
            n = mo_coeff.shape[1]
            two, one, constant = k >= 0, (k < 0) & (i >= 0), i < 0
            h = numpy.zeros((n, n))
            h[i[one], j[one]] = h[j[one], i[one]] = values[one]
            g = numpy.zeros((n, n, n, n))
            for p, q in ((i, j), (j, i)):
                for r, s in ((k, l), (l, k)):
                    g[p[two], q[two], r[two], s[two]] = values[two]
                    g[r[two], s[two], p[two], q[two]] = values[two]

            # TODO: ask for the integrals in the atomic orbitals ("orbitals atomic" of the fcidump input) once NWChem
            # implements it, it is documented but not available yet
            # back to the atomic orbitals: C^T S C = 1 gives S, and h_mo = C^T h_ao C gives h_ao
            inverse = numpy.linalg.inv(mo_coeff)
            kwargs["overlap_integrals"] = inverse.T @ inverse
            kwargs["one_body_integrals"] = inverse.T @ h @ inverse
            kwargs["two_body_integrals"] = NBodyTensor(
                elems=numpy.einsum(
                    "ijkl, ip, jq, kr, ls -> pqrs", g, *[inverse] * 4, optimize=True
                ),
                ordering="mulliken",
            )
            kwargs["orbital_coefficients"] = mo_coeff
            kwargs["orbitals"] = [
                OrbitalData(idx_total=idx, energy=energy)
                for idx, energy in enumerate(energies)
            ]
            # keep "native": the base class transforms the hf orbitals to it after init
            if str(kwargs.get("orbital_type")).lower() != "native":
                kwargs["orbital_type"] = "hf"
            kwargs.setdefault("basis_convention", "nwchem")
            kwargs.setdefault("nuclear_repulsion", float(values[constant][0]))

        super().__init__(parameters, *args, **kwargs)

    @staticmethod
    def find_executable():
        """Return the path of the ``nwchem`` executable, or None if not found.

        It is searched in the ``PATH`` and in the environment of the running Python, which is not in the
        ``PATH`` if the environment is not activated (e.g. in Jupyter kernels and IDEs).
        """
        return shutil.which("nwchem") or shutil.which(
            "nwchem", path=os.path.join(sys.prefix, "bin")
        )

    @classmethod
    def _run_nwchem(cls, parameters, tasks: str, directory: str) -> str:
        """Run RHF and the given tasks with NWChem in ``directory`` and return the output."""
        executable = cls.find_executable()
        if executable is None:
            raise TequilaNWChemException("nwchem executable not found")
        # restricted open shell (high spin) for multiplicity > 1
        open_shell = (
            f" mult {parameters.multiplicity}\n rodft\n"
            if parameters.multiplicity != 1
            else ""
        )

        geometry = parameters.get_geometry_string(ghost="nwchem")
        # the library entry "*" does not include the ghost atoms
        ghosts = {
            line.split()[0]
            for line in geometry.splitlines()
            if line.lower().startswith("bq")
        }
        basis = "".join(
            f' {tag} library {tag[2:]} "{parameters.basis_set}"\n'
            for tag in sorted(ghosts)
        )
        # HF is run by the DFT module, the only one that writes the integrals; lindep keeps all orbitals,
        # so that the orbital coefficients can be inverted
        Path(directory, "molecule.nw").write_text(
            "start molecule\n"
            f"charge {parameters.charge}\n"
            f"geometry units angstrom noautosym nocenter noautoz\n{geometry}\nend\n"
            f'basis "ao basis" spherical\n * library "{parameters.basis_set}"\n{basis}end\n'
            "set lindep:n_dep 0\n"
            f"dft\n xc hfexch\n{open_shell} direct\n iterations 200\n tolerances tight\n"
            " convergence energy 1e-10 density 1e-8 gradient 1e-7\nend\n"
            f"task dft\n{tasks}"
        )

        env = dict(os.environ)
        # the conda builds look for the basis sets where they were compiled
        library = Path(executable).resolve().parents[1] / "share/nwchem/libraries"
        if library.is_dir():
            env.setdefault("NWCHEM_BASIS_LIBRARY", f"{library}/")
        result = subprocess.run(
            [executable, "molecule.nw"],
            cwd=directory,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            raise TequilaNWChemException(
                f"NWChem failed with exit code {result.returncode}, end of its output:\n"
                f"{result.stdout[-3000:]}\n{result.stderr[-5000:]}"
            )
        return result.stdout

    def _backend_data(self):
        """Return the MOLDEN file, the rest of the molecule is rebuilt from the integrals."""
        return {"molden": self.molden}

    def compute_energy(self, method: str, *args, **kwargs) -> float:
        """Compute the energy of a classical method with NWChem.

        The frozen orbitals of the molecule are passed to NWChem. If NWChem can not represent the molecule (the
        orbitals are not the HF ones, or the active orbitals are not contiguous) the base class computes the
        energy from the stored integrals instead, with a warning.

        Parameters
        ----------
        method : str {"hf", "mp2", "mp3", "mp4", "cisd", "cisdt", "cisdtq", "ccsd", "ccsd(t)", "ccsdt", "ccsdtq", "fci"}
            Method name (case-insensitive). "fci" is computed by the base class. "cisdtq" and "ccsdtq" are not
            compiled in every NWChem, e.g. not in the one of conda-forge.
        **kwargs
            Passed to the base class, if it computes the energy.

        Returns
        -------
        float
            Total energy.

        Raises
        ------
        ValueError
            If the method is unknown.
        TequilaNWChemException
            If NWChem fails.

        Examples
        --------
        >>> energy = mol.compute_energy("ccsd(t)")
        >>> print(mol.logs["ccsd(t)"])  # full NWChem output
        """
        method = method.lower()
        if method != "hf" and method not in TCE_METHODS:
            return super().compute_energy(method, *args, **kwargs)

        manager = self.integral_manager
        n_orbitals = len(manager.orbitals)
        active = manager.active_space.active_orbitals
        n_core = active[0]
        n_virtual = n_orbitals - 1 - active[-1]
        n_docc = len(manager.active_space.reference_orbitals)
        n_socc = len(manager.active_space.singly_occupied_orbitals)
        if (
            str(manager._orbital_type).lower() != "hf"
            or active != list(range(n_core, n_orbitals - n_virtual))
            or manager.active_space.reference_orbitals != list(range(n_docc))
            or manager.active_space.singly_occupied_orbitals
            != list(range(n_docc, n_docc + n_socc))
            or self.n_electrons != 2 * (n_docc - n_core) + n_socc
        ):
            warnings.warn(
                f"NWChem can not represent the orbitals of this molecule, {method} is computed from its integrals",
                TequilaWarning,
            )
            return super().compute_energy(method, *args, **kwargs)

        tasks, name = "", "Total DFT energy"
        if method != "hf":
            keyword, name = TCE_METHODS[method]
            name += " total energy / hartree"
            reference = "dft"
            if n_socc:
                # TCE does not read open-shell DFT orbitals, it takes those of the ROHF scf module
                reference = "scf"
                tasks = f"scf\n rohf\n nopen {n_socc}\n thresh 1e-10\n maxiter 200\nend\ntask scf\n"
            tasks += (
                f"tce\n {reference}\n {keyword}\n freeze core {n_core} virtual {n_virtual}\n"
                " thresh 1e-8\n maxiter 200\nend\ntask tce energy\n"
            )
        with tempfile.TemporaryDirectory() as directory:
            output = self._run_nwchem(self.parameters, tasks, directory)
        self.logs[method] = output
        energies = [
            line.split("=")[1]
            for line in output.splitlines()
            if line.strip().startswith(name)
        ]
        if not energies:
            raise TequilaNWChemException(
                f"no {method} energy in the NWChem output:\n{output[-3000:]}"
            )
        return float(energies[-1])


class QuantumChemistryNWChem(NWChemMixin, QuantumChemistryBase):
    """Qubit molecule with integrals and classical methods from NWChem, see ``NWChemMixin`` for the
    backend options.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set and charge of the molecule.
    transformation : str or callable, optional
        Fermion-to-qubit transformation (e.g. "jordan-wigner").
    *args, **kwargs
        See ``NWChemMixin``.

    Examples
    --------
    >>> mol = sun.Molecule(geometry="Li 0 0 0\\nH 0 0 1.6", basis_set="sto-3g", backend="nwchem")
    >>> energy = mol.compute_energy("mp2")
    """

    def __init__(
        self,
        parameters: ParametersQC,
        transformation: str | typing.Callable | None = None,
        *args,
        **kwargs,
    ):
        """See the class docstring."""
        super().__init__(parameters, *args, transformation=transformation, **kwargs)
