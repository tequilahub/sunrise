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
import pyscf
from pyscf.tools import molden
from tequila import TequilaException, TequilaWarning

from .chemistry_tools import NBodyTensor, OrbitalData, ParametersQC
from .pyscf_interface import PySCFMixin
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


class NWChemMixin(PySCFMixin):
    """Integrals and classical methods from NWChem, shared by the qubit, fermionic and hybrid
    molecules.

    Unless integrals are passed explicitly, a restricted Hartree-Fock (RHF) calculation is run with the
    ``nwchem`` executable and its molecular orbitals and integrals are used. Also provides HF, MP2, MP3,
    MP4, CISD, CISDT, CISDTQ, CCSD, CCSD(T), CCSDT and CCSDTQ energies through ``compute_energy``. NWChem
    has FCI only through its MCSCF module, for few orbitals, so ``compute_fci`` is the one of
    ``PySCFMixin`` with the NWChem integrals. Only closed-shell molecules (multiplicity 1) are supported.
    Put it first in the bases so that it overrides the methods of the backend base class.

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
    in the PySCF order, as the orbital transformations and plots expect it.
    """

    def __init__(self, parameters: ParametersQC, *args, **kwargs):
        """See the class docstring."""
        self.logs = {}  # full NWChem outputs
        self.hf_orbitals = None  # coefficients in the PySCF AOs and energies, for JANPA
        if "one_body_integrals" not in kwargs:
            with tempfile.TemporaryDirectory() as directory:
                self.logs["hf"] = self._run_nwchem(
                    parameters,
                    "property\n moldenfile\n molden_norm none\nend\ntask dft property\n"
                    "fcidump\nend\ntask dft fcidump\n",
                    directory,
                )
                mol, energies, mo_coeff, *_ = molden.load(
                    f"{directory}/molecule.molden"
                )
                _, _, integrals = (
                    Path(f"{directory}/molecule.fcidump")
                    .read_text()
                    .partition("&END\n")
                )
            data = numpy.loadtxt(StringIO(integrals), ndmin=2)
            values, (i, j, k, l) = data[:, 0], data[:, 1:].astype(int).T - 1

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

            mo_coeff, basis_convention = self._to_pyscf_order(parameters, mol, mo_coeff)

            if basis_convention == "pyscf":
                self.hf_orbitals = (mo_coeff, numpy.asarray(energies))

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
            kwargs.setdefault("basis_convention", basis_convention)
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
        if parameters.multiplicity != 1:
            raise TequilaNWChemException("Multiplicity != 1 not yet supported")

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
            "dft\n xc hfexch\n direct\n iterations 200\n tolerances tight\n"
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

    @staticmethod
    def _to_pyscf_order(parameters, mol, mo_coeff):
        """Return the orbital coefficients with the atomic orbitals in the order of PySCF, and the basis convention.

        ``mol`` is the PySCF molecule of the NWChem basis. Pople basis sets have their shells in another order there.
        If PySCF has no or another basis set of this name the order is kept, with a warning.
        """
        try:
            reference = pyscf.gto.M(
                atom=parameters.get_geometry(ghost="pyscf"),
                basis=parameters.basis_set,
                charge=parameters.charge,
                verbose=0,
            )
            order = numpy.argmax(
                pyscf.gto.intor_cross("int1e_ovlp", mol, reference), axis=0
            )
            S = mol.intor("int1e_ovlp")[numpy.ix_(order, order)]
            if sorted(order) == list(range(mol.nao)) and numpy.allclose(
                S, reference.intor("int1e_ovlp"), atol=1e-5
            ):
                return mo_coeff[order], "pyscf"
        except (KeyError, pyscf.lib.exceptions.BasisNotFoundError):
            pass
        warnings.warn(
            f"the basis set {parameters.basis_set} of NWChem is not the one of PySCF, "
            "orbital transformations and plots that use PySCF will be wrong",
            TequilaWarning,
        )
        return mo_coeff, None

    def _backend_data(self):
        """Return no data, but not None: the molecule can be rebuilt from the integrals alone."""
        return {}

    def compute_energy(self, method: str, *args, **kwargs) -> float:
        """Compute the energy of a classical method with NWChem.

        The frozen orbitals of the molecule are passed to NWChem. If NWChem can not represent the molecule (the
        orbitals are not the HF ones, or the active orbitals are not contiguous) PySCF is used with the stored
        integrals instead, with a warning.

        Parameters
        ----------
        method : str {"hf", "mp2", "mp3", "mp4", "cisd", "cisdt", "cisdtq", "ccsd", "ccsd(t)", "ccsdt", "ccsdtq", "fci"}
            Method name (case-insensitive). "fci" is computed with PySCF. "cisdtq" and "ccsdtq" are not
            compiled in every NWChem, e.g. not in the one of conda-forge.
        **kwargs
            Passed to the PySCF calculation, if PySCF is used.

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
        n_occupied = self.parameters.total_n_electrons // 2
        if (
            str(manager._orbital_type).lower() != "hf"
            or active != list(range(n_core, n_orbitals - n_virtual))
            or manager.active_space.reference_orbitals != list(range(n_occupied))
            or self.n_electrons != 2 * (n_occupied - n_core)
        ):
            warnings.warn(
                f"NWChem can not represent the orbitals of this molecule, {method} is computed with PySCF",
                TequilaWarning,
            )
            return super().compute_energy(method, *args, **kwargs)

        tasks, name = "", "Total DFT energy"
        if method != "hf":
            keyword, name = TCE_METHODS[method]
            name += " total energy / hartree"
            tasks = (
                f"tce\n dft\n {keyword}\n freeze core {n_core} virtual {n_virtual}\n"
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
