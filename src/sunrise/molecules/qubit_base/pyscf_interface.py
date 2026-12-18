"""PySCF backend: integrals and classical methods from PySCF (``PySCFMixin``) and the qubit PySCF
molecule.
"""

from __future__ import annotations

import typing
import warnings

import numpy
import pyscf
from pyscf import fci
from tequila import BitNumbering, QubitWaveFunction, TequilaException, TequilaWarning

from .chemistry_tools import (
    CholeskyTensor,
    NBodyTensor,
    OrbitalData,
    ParametersQC,
)
from .qc_base import QuantumChemistryBase


def _merge_alpha_beta_strs(alpha_str, beta_str, norb):
    r"""Merge alpha and beta bitstrings into a single interleaved bitstring and compute its phase.

    The phase comes from the fermionic antisymmetry when the beta electrons are moved past the
    alpha electrons of lower orbitals:

    .. math::
        \text{phase} = (-1)^{\sum_{i \in \beta} N_\alpha(<i)},

    where the sum runs over the occupied beta orbitals ``i`` and :math:`N_\alpha(<i)` is the
    number of occupied alpha orbitals below ``i`` (bit ``k`` is orbital ``k``).

    Parameters
    ----------
    alpha_str : int
        Bitstring of the alpha electrons.
    beta_str : int
        Bitstring of the beta electrons.
    norb : int
        Number of orbitals.

    Returns
    -------
    merged_str : int
        Interleaved bitstring (alpha, beta) per orbital.
    phase : int
        Phase factor (+1 or -1) from the fermionic antisymmetry.
    """
    # Interleave the alpha and beta strings
    alpha_str_b = bin(alpha_str)[2:].zfill(norb)
    beta_str_b = bin(beta_str)[2:].zfill(norb)
    merged_str = "".join([alpha_str_b[i] + beta_str_b[i] for i in range(norb)])

    # Position of filled orbitals
    set_bits_beta = [i for i in range(norb) if (beta_str >> i) & 1]
    phase = (-1) ** sum((alpha_str & 2**i - 1).bit_count() for i in set_bits_beta)
    return int(merged_str, 2), phase


class OpenVQEEPySCFException(TequilaException):
    """Exception for errors raised in the PySCF interface."""


class PySCFMixin:
    """Integrals and classical methods from PySCF, shared by the qubit, fermionic and hybrid
    molecules.

    Unless integrals are passed explicitly, a restricted Hartree-Fock (RHF) calculation is run with
    PySCF and its molecular orbitals, integrals and orbital irreps are used. Also provides HF, MP2,
    CISD, CCSD, CCSD(T) and FCI energies through ``compute_energy``. Put it first in the bases so that
    it overrides the methods of the backend base class.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set and charge of the molecule.
    *args, **kwargs
        Passed to the backend base class (e.g. ``transformation``, ``select``). If ``one_body_integrals``
        is not given, PySCF computes all integrals. Additional keywords used here: ``point_group``
        (str, "c1" disables symmetry; default is to detect it), ``verbose`` (PySCF verbosity of the HF run)
        and ``cholesky_tolerance`` (float: store the Cholesky vectors of the two-body integrals up to this
        tolerance, e.g. 1e-8, and use them in the HF run too; False: store the exact integrals; default
        None: Cholesky vectors with tolerance 1e-8 only if the exact integrals would need more than 2 GB).
    """

    def __init__(self, parameters: ParametersQC, *args, **kwargs):
        """See the class docstring."""
        orbitals = kwargs.pop("orbitals", None)
        if "one_body_integrals" not in kwargs:
            geometry = parameters.get_geometry(ghost="pyscf")
            pyscf_geomstring = ""
            for atom in geometry:
                pyscf_geomstring += f"{atom[0]} {atom[1][0]} {atom[1][1]} {atom[1][2]};"

            point_group = kwargs.get("point_group", None)

            mol = pyscf.gto.Mole()
            mol.atom = pyscf_geomstring
            mol.basis = parameters.basis_set
            mol.charge = parameters.charge
            mol.spin = parameters.multiplicity - 1

            if point_group is not None:
                if point_group.lower() != "c1":
                    mol.symmetry = True
                    # PySCF only computes in Abelian groups, for the others (e.g. D4h) it takes the largest Abelian subgroup
                    if (
                        pyscf.symm.std_symb(point_group)
                        in pyscf.symm.param.CHARACTER_TABLE
                    ):
                        mol.symmetry_subgroup = point_group
                else:
                    mol.symmetry = False
            else:
                mol.symmetry = True

            mol.build(parse_arg=False)

            # solve restricted HF (restricted open-shell if mol.spin > 0)
            mf = pyscf.scf.RHF(mol)
            cholesky_tolerance = kwargs.pop("cholesky_tolerance", None)
            exact_bytes = mol.nao_nr() ** 4 * 8
            auto = (
                cholesky_tolerance is None and exact_bytes > CholeskyTensor.auto_bytes
            )
            if auto:
                cholesky_tolerance = CholeskyTensor.default_tolerance
            if cholesky_tolerance:
                ao = mol.ao_loc_nr()
                nbas = mol.nbas
                diagonal = numpy.zeros((ao[-1], ao[-1]))
                for i in range(nbas):
                    for j in range(nbas):
                        b = mol.intor("int2e", shls_slice=(i, i + 1, j, j + 1) * 2)
                        diagonal[ao[i] : ao[i + 1], ao[j] : ao[j + 1]] = numpy.einsum(
                            "pqpq -> pq", b
                        )
                g_ao = CholeskyTensor.from_blocks(
                    diagonal,
                    ao,
                    lambda i, j: mol.intor(
                        "int2e", shls_slice=(0, nbas, 0, nbas, i, i + 1, j, j + 1)
                    ),
                    tolerance=cholesky_tolerance,
                )
                if auto:
                    warnings.warn(
                        f"stored Cholesky vectors ({g_ao.vectors.nbytes / 1e9:.2f} GB, tolerance "
                        f"{cholesky_tolerance:.0e}) instead of the exact two-body integrals "
                        f"({exact_bytes / 1e9:.2f} GB); pass cholesky_tolerance=False to keep the exact ones",
                        TequilaWarning,
                    )
                # HF with the same vectors, so it never builds the n**4 integrals either
                mf = mf.density_fit()
                mf.with_df._cderi = pyscf.lib.pack_tril(g_ao.vectors)
            mf.verbose = False
            if "verbose" in kwargs:
                mf.verbose = kwargs["verbose"]

            mf.kernel()
            if mol.spin:
                # ROHF orbitals with two and one (spin-up) electrons, not always the lowest ones
                kwargs.setdefault(
                    "reference_orbitals", numpy.flatnonzero(mf.mo_occ == 2).tolist()
                )
                kwargs.setdefault(
                    "singly_occupied_orbitals",
                    numpy.flatnonzero(mf.mo_occ == 1).tolist(),
                )

            if mol.symmetry:
                self.irreps = pyscf.symm.label_orb_symm(
                    mol, mol.irrep_name, mol.symm_orb, mf.mo_coeff
                ).tolist()
            else:
                self.irreps = ["A"] * mf.mo_coeff.shape[1]

            orbital_energies = mf.mo_energy

            orbitals = [
                OrbitalData(idx_total=idx, irrep=irr, energy=energy)
                for idx, (irr, energy) in enumerate(zip(self.irreps, orbital_energies))
            ]

            for irr in {o.irrep for o in orbitals}:
                for i, o in enumerate([o for o in orbitals if o.irrep == irr]):
                    o.idx_irrep = i

            # compute mo integrals
            mo_coeff = mf.mo_coeff
            h_ao = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
            S = mol.intor_symmetric("int1e_ovlp")
            if not cholesky_tolerance:
                g_ao = mol.intor("int2e", aosym="s1")
                g_ao = NBodyTensor(elems=g_ao, ordering="mulliken")

            self.pyscf_molecule = mol

            kwargs["overlap_integrals"] = S
            kwargs["two_body_integrals"] = g_ao
            kwargs["one_body_integrals"] = h_ao
            kwargs["orbital_coefficients"] = mo_coeff
            # keep "native": the base class transforms the hf orbitals to it after init
            if str(kwargs.get("orbital_type")).lower() != "native":
                kwargs["orbital_type"] = "hf"
            kwargs.setdefault("basis_convention", "pyscf")

            if "nuclear_repulsion" not in kwargs:
                kwargs["nuclear_repulsion"] = mol.energy_nuc()

        super().__init__(*args, parameters=parameters, orbitals=orbitals, **kwargs)

    @property
    def _up_then_down(self) -> bool:
        """bool : whether the wavefunctions are ordered up then down (always True for fermionic molecules, which have no qubit encoding)."""
        # the fermionic molecules have no qubit encoding, their wavefunctions are ordered up then down
        if self.transformation is None:
            return True
        return self.transformation.up_then_down

    def compute_fci(self, get_wfn=False, ci0=None, use_hcb=False, **kwargs):
        """Compute the FCI energy with PySCF (``fci.direct_spin1``).

        Integrals with (pq|rs) != (qp|rs), e.g. of model Hamiltonians, are solved with the
        slower ``fci.direct_nosym``, which needs only (pq|rs) = (rs|pq).

        Parameters
        ----------
        get_wfn : bool, optional
            If True, also return the FCI wavefunction(s) as sparse ``QubitWaveFunction``,
            holding only the CI amplitudes.
        ci0 : numpy.ndarray or tq.QubitWaveFunction, optional
            Initial guess (full Fock space vector, Jordan-Wigner encoding),
            converted with ``create_ci_vector``.
        use_hcb : bool, optional
            Use the hard-core boson (paired) representation on ``n_orbitals`` qubits
            instead of the full space on ``2 * n_orbitals`` qubits.
        **kwargs
            Passed to the PySCF FCI kernel, e.g. ``nroots``.

        Returns
        -------
        float or tuple
            The total energy (including nuclear repulsion); with ``get_wfn=True``
            the tuple ``(energy, wavefunction)``. If ``nroots > 1``, energies and
            wavefunctions are lists.

        Examples
        --------
        >>> energy, wfn = mol.compute_fci(get_wfn=True)
        >>> civec = mol.create_ci_vector(wfn)
        """
        c, h1, h2 = self.get_integrals(ordering="chem")
        norb = self.n_orbitals
        nelec = (self.n_alpha, self.n_beta)
        if use_hcb:
            self.is_closed_shell(verify=True)

        if ci0 is not None:
            ci0 = self.create_ci_vector(ci0, use_hcb=use_hcb)

        # direct_spin1 packs the integrals to 4-fold symmetry and gives wrong energies if
        # (pq|rs) != (qp|rs), e.g. for pairing models with only (pq|pq); direct_nosym is slower
        if numpy.allclose(h2.elems, h2.elems.transpose(1, 0, 2, 3)):
            kernel = fci.direct_spin1.kernel
        else:
            kernel = fci.direct_nosym.FCI().kernel
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="direct_nosym.kernel")
            e, fcivecs = kernel(
                h1,
                h2.elems,
                norb,
                nelec,
                max_cycle=2000,
                max_space=100,
                ci0=ci0,
                **kwargs,
            )

        if get_wfn:
            if not ("nroots" in kwargs and kwargs["nroots"] > 1):
                fcivecs = [fcivecs]
                e = [e]
            wfns = []
            energies = [x + c for x in e]
            alpha_strs = fci.cistring.make_strings(range(norb), self.n_alpha)
            beta_strs = fci.cistring.make_strings(range(norb), self.n_beta)
            for fcivec in fcivecs:
                # direct_nosym returns flat CI vectors
                fcivec = fcivec.reshape(len(alpha_strs), len(beta_strs))
                if use_hcb:
                    # sparse: a dense 2**n array runs out of memory for larger active spaces
                    wfn = QubitWaveFunction(norb, numbering=BitNumbering.LSB)
                    for i, alpha_str in enumerate(alpha_strs):
                        alpha_str_b = bin(alpha_str)[2:].zfill(norb)
                        merged_str = int(alpha_str_b, 2)
                        wfn[merged_str] = fcivec[i, i]
                else:
                    wfn = QubitWaveFunction(2 * norb, numbering=BitNumbering.LSB)
                    for i, alpha_str in enumerate(alpha_strs):
                        for j, beta_str in enumerate(beta_strs):
                            if not self._up_then_down:
                                merged_str, phase = _merge_alpha_beta_strs(
                                    alpha_str, beta_str, norb
                                )
                                wfn[merged_str] = phase * fcivec[i, j]
                            else:
                                alpha_str_b = bin(alpha_str)[2:].zfill(norb)
                                beta_str_b = bin(beta_str)[2:].zfill(norb)
                                merged_str_b = alpha_str_b + beta_str_b
                                merged_str = int(merged_str_b, 2)
                                wfn[merged_str] = fcivec[i, j]
                wfns.append(wfn)
            if not ("nroots" in kwargs and kwargs["nroots"] > 1):
                return energies[0], wfns[0]
            return energies, wfns

        return e + c

    def create_ci_vector(self, wfn, use_hcb=False):
        """Reduce a full Fock space vector to the (na, nb) CI matrix used by ``fci.direct_spin1``.

        Only components with the correct numbers of alpha and beta electrons are kept.

        Parameters
        ----------
        wfn : numpy.ndarray or tq.QubitWaveFunction
            Vector of length 2**(2*n_orbitals), or 2**n_orbitals if ``use_hcb``.
            Should use the Jordan-Wigner encoding.
        use_hcb : bool, optional
            Interpret ``wfn`` in the hard-core boson (paired) representation.

        Returns
        -------
        numpy.ndarray
            CI matrix of shape (na, nb), the numbers of alpha and beta strings.

        Raises
        ------
        ValueError
            If the length of ``wfn`` does not match the number of orbitals.

        Examples
        --------
        >>> energy, wfn = mol.compute_fci(get_wfn=True)
        >>> civec = mol.create_ci_vector(wfn)
        """
        if not isinstance(wfn, numpy.ndarray):
            if hasattr(wfn, "to_array"):
                wfn = wfn.to_array(out_numbering=BitNumbering.LSB)
            else:
                raise TequilaException(
                    f"create_ci_vector received wfn object of type {type(wfn)} but needs numpy.ndarray or tq.QubitWaveFunction\nwfn={wfn}"
                )

        wfn = numpy.real_if_close(wfn).astype(numpy.float64)

        if (
            self.transformation is not None
            and type(self.transformation).__name__ != "JordanWigner"
        ):
            warnings.warn(
                "!!!guess wavefunctions for pyscf need to be in JordanWigner encoding!!!"
            )

        norb = self.n_orbitals
        neleca = self.n_alpha
        nelecb = self.n_beta
        if use_hcb:
            self.is_closed_shell(verify=True)

        expected_len = 2 ** (2 * norb) if not use_hcb else 2**norb
        if wfn.size != expected_len:
            raise ValueError(
                f"Input vector has length {wfn.size}, "
                f"but expected full Fock space length {expected_len} (for {norb} orbitals)."
            )

        na = fci.cistring.num_strings(norb, neleca)
        nb = fci.cistring.num_strings(norb, nelecb)
        ci_vector = numpy.zeros((na, nb), dtype=wfn.dtype)

        for i in range(expected_len):
            if use_hcb:
                alpha_str = bin(i)[2:].zfill(norb)
                beta_str = alpha_str
            else:
                state_binary_str = bin(i)[2:].zfill(2 * norb)
                if not self._up_then_down:
                    alpha_str = state_binary_str[0::2]
                    beta_str = state_binary_str[1::2]
                else:
                    alpha_str = state_binary_str[0 : len(state_binary_str) // 2]
                    beta_str = state_binary_str[
                        len(state_binary_str) // 2 : len(state_binary_str)
                    ]

            # Only keep states that are particle-number conserving
            if alpha_str.count("1") == neleca and beta_str.count("1") == nelecb:
                alpha_int = int(alpha_str, 2)
                beta_int = int(beta_str, 2)

                # Compute the phase as in _merge_alpha_beta_strs(alpha_str, beta_str, norb)
                set_bits_beta = [i for i in range(norb) if (beta_int >> i) & 1]
                try:
                    phase = (-1) ** sum(
                        [(alpha_int & 2**i - 1).bit_count() for i in set_bits_beta]
                    )
                except AttributeError:
                    phase = (-1) ** sum(
                        [bin(alpha_int & 2**i - 1).count("1") for i in set_bits_beta]  # noqa: FURB161 (fallback for numpy ints without bit_count)
                    )

                coeff = wfn[i]
                row_idx = fci.cistring.str2addr(norb, neleca, alpha_int)
                col_idx = fci.cistring.str2addr(norb, nelecb, beta_int)
                ci_vector[row_idx, col_idx] = phase * coeff

        return ci_vector

    def compute_energy(self, method: str, *args, **kwargs) -> float:
        """Compute the energy of a classical method with PySCF.

        Parameters
        ----------
        method : str {"hf", "mp2", "cisd", "ccsd", "ccsd(t)", "fci"}
            Method name (case-insensitive).
        **kwargs
            Passed to the underlying PySCF calculation.

        Returns
        -------
        float
            Total energy.

        Raises
        ------
        TequilaException
            If the method is unknown.
        """
        method = method.lower()

        if method == "hf":
            return self._get_hf(do_not_solve=False, **kwargs).e_tot
        elif method == "mp2":
            return self._run_mp2(**kwargs).e_tot
        elif method == "cisd":
            hf = self._get_hf(do_not_solve=False, **kwargs)
            return self._run_cisd(hf=hf, **kwargs).e_tot
        elif method == "ccsd":
            return self._run_ccsd(**kwargs).e_tot
        elif method == "ccsd(t)":
            ccsd = self._run_ccsd(**kwargs)
            return ccsd.e_tot + self._compute_perturbative_triples_correction(
                ccsd=ccsd, **kwargs
            )
        elif method == "fci":
            return self.compute_fci(**kwargs)
        else:
            raise ValueError(f"unknown method: {method}")

    def _get_hf(self, do_not_solve=True, **kwargs):
        """Return a PySCF RHF object built from the stored integrals; the SCF is only run if ``do_not_solve`` is False.

        With Cholesky vectors (``cholesky_tolerance``) it is a density-fitted RHF object that uses them.
        """
        cholesky = isinstance(self.integral_manager.two_body_integrals, CholeskyTensor)
        if cholesky:
            c, h1, L = self.integral_manager.get_cholesky_integrals()
        else:
            c, h1, h2 = self.get_integrals(ordering="mulliken")
        norb = self.n_orbitals

        mo_coeff = numpy.eye(norb)
        mo_occ = numpy.zeros(norb)
        mo_occ[[o.idx for o in self.reference_orbitals]] = 2
        mo_occ[[o.idx for o in self.singly_occupied_orbitals]] = 1

        pyscf_mol = pyscf.gto.M(verbose=0, parse_arg=False)
        pyscf_mol.nelectron = self.n_electrons
        pyscf_mol.spin = self.n_alpha - self.n_beta
        pyscf_mol.incore_anyway = True  # ensure that custom integrals are used
        pyscf_mol.energy_nuc = lambda *args: c

        hf = pyscf.scf.RHF(pyscf_mol)
        hf.get_hcore = lambda *args: h1
        hf.get_ovlp = lambda *args: numpy.eye(norb)
        if cholesky:
            # the vectors go in as density-fitting tensor, no n**4 integrals
            hf = hf.density_fit()
            hf.with_df._cderi = pyscf.lib.pack_tril(L.vectors)
        else:
            g = h2.elems
            if not all(
                numpy.allclose(g, g.transpose(perm))
                for perm in [(1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)]
            ):
                warnings.warn(
                    "the two-body integrals have no 8-fold symmetry, which PySCF's HF, MP2, CISD and "
                    "CCSD assume: their energies are wrong. Only FCI supports such integrals.",
                    TequilaWarning,
                )
            hf._eri = pyscf.ao2mo.restore(8, g, norb)

        if do_not_solve:
            hf.mo_coeff = mo_coeff
            hf.mo_occ = mo_occ
            if self.n_alpha != self.n_beta:
                # UCCSD and UCISD convert ROHF to UHF, which needs the orbital energies
                hf.mo_energy = numpy.diag(hf.get_fock(dm=hf.make_rdm1()))
                hf.e_tot = hf.energy_tot()
        else:
            dm0 = numpy.diag(mo_occ)
            if self.n_alpha != self.n_beta:
                # ROHF takes the spin-up and spin-down densities
                dm0 = (
                    numpy.array([numpy.diag(mo_occ > 0), numpy.diag(mo_occ == 2)]) * 1.0
                )
            hf.kernel(dm0)

        return hf

    def _run_ccsd(self, hf=None, **kwargs):
        """Run and return a PySCF CCSD calculation (RCCSD, or UCCSD for open shells)."""
        from pyscf import cc

        if hf is None:
            hf = self._get_hf()
        ccsd = cc.CCSD(hf)
        ccsd.kernel()
        return ccsd

    def _compute_perturbative_triples_correction(self, ccsd=None, **kwargs) -> float:
        """Return the perturbative (T) correction on top of a CCSD calculation."""
        if ccsd is None:
            ccsd = self._run_ccsd(**kwargs)
        ecorr = ccsd.ccsd_t()
        return ecorr

    def _run_cisd(self, hf=None, **kwargs):
        """Run and return a PySCF CISD calculation (RCISD, or UCISD for open shells)."""
        from pyscf import ci

        if hf is None:
            hf = self._get_hf(**kwargs)
        if getattr(hf, "with_df", None) is not None:
            # no density-fitted CISD in PySCF, it needs the integrals (n**4 / 4)
            hf._eri = hf.with_df._cderi.T @ hf.with_df._cderi
        cisd = ci.CISD(hf)
        cisd.kernel()
        return cisd

    def _run_mp2(self, hf=None, **kwargs):
        """Run and return a PySCF MP2 calculation."""
        from pyscf import mp

        if hf is None:
            hf = self._get_hf(**kwargs)
        mp2 = mp.MP2(hf)
        if getattr(hf, "with_df", None) is not None and not hf.converged:
            # DF-MP2 needs canonical orbitals; the iterative MP2 needs the integrals (n**4 / 4)
            cderi = hf.with_df._cderi
            hf._eri = cderi.T @ cderi
            mp2 = mp.mp2.RMP2(hf)
        mp2.kernel()
        return mp2

    def __str__(self):
        """Return a summary of the molecule with the point group and the orbital irreps."""
        base = super().__str__()
        try:
            if hasattr(self, "pyscf_molecule"):
                base += "{:15} : {} ({})\n".format(
                    "point_group",
                    self.pyscf_molecule.groupname,
                    self.pyscf_molecule.topgroup,
                )
            if hasattr(self, "irreps"):
                base += "{:15} : {}\n".format("irreps", self.irreps)
        except Exception:  # noqa: BLE001
            return base
        return base


class QuantumChemistryPySCF(PySCFMixin, QuantumChemistryBase):
    """Qubit molecule with integrals and classical methods from PySCF, see ``PySCFMixin`` for the
    backend options.

    Parameters
    ----------
    parameters : ParametersQC
        Geometry, basis set and charge of the molecule.
    transformation : str or callable, optional
        Fermion-to-qubit transformation (e.g. "jordan-wigner").
    *args, **kwargs
        See ``PySCFMixin``.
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
