"""F12 correction using integrals computed by Psi4 (active-space or CABS+ approach)."""

from __future__ import annotations

import numpy
import psi4
from tequila import TequilaException

from ..chemistry_tools import NBodyTensor
from ._f12_correction_base import ExplicitCorrelationCorrection


# since this needs psi4, put in external file! maybe own folder for corrections
class ExplicitCorrelationCorrectionPsi4(ExplicitCorrelationCorrection):
    """Explicitly correlated correction using integrals from Psi4.

    Psi4 represents the correlation factor f_12 as a linear combination of Gaussians.

    Parameters
    ----------
    mol : QuantumChemistryPsi4
        The molecule.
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
        "active" uses the full basis set as approximate CBS and an active space as OBS.
        "cabs+" uses the CABS+ approach of Valeev (requires C1 symmetry and the CABS
        basis name in ``cabs_options``). Default is "active".
    cabs_options : dict, optional
        Options for "cabs+": ``cabs_name`` (required, name of the CABS basis set) and
        ``lindep_tol`` (linear dependency tolerance, default 1e-5).
    **kwargs
        Needed if ``rdm1`` and ``rdm2`` are not given: ``U`` and optionally ``variables``
        to compute the RDMs from a circuit, or ``rdm__psi4_method`` and optionally
        ``rdm__psi4_options`` (dict) to compute them with Psi4, see ``compute_rdms``.

    Raises
    ------
    TequilaException
        If ``cabs_type="cabs+"`` is used with a point group other than C1, or if the
        RDMs cannot be obtained.
    """

    def __init__(
        self,
        mol=None,
        rdm1: numpy.ndarray | None = None,
        rdm2: numpy.ndarray | None = None,
        gamma: float = 1.4,
        n_ri: int | None = None,
        cabs_type: str = "active",
        cabs_options: dict | None = None,
        **kwargs,
    ):
        """See the class docstring for the parameters."""
        super().__init__(
            mol=mol, rdm1=rdm1, rdm2=rdm2, n_ri=n_ri, gamma=gamma, **kwargs
        )

        self.cabs_type = cabs_type.lower()
        self.cabs_options = cabs_options
        # n_obs and active are set in setup_tensor-function for cabs+

        # If cabs_type == "cabs+", need C1-symmetry
        if self.cabs_type == "cabs+" and not self.mol._psi4_point_group.lower() == "c1":
            raise TequilaException("CABS+ approach currently requires C1 symmetry!")

        if (self.rdm1 is None) or (self.rdm2 is None):
            if "rdm__psi4_method" in kwargs:
                if "rdm__psi4_options" in kwargs:
                    self.mol.compute_rdms(
                        psi4_method=kwargs["rdm__psi4_method"],
                        psi4_options=kwargs["rdm__psi4_options"],
                    )
                else:
                    self.mol.compute_rdms(psi4_method=kwargs["rdm__psi4_method"])
                self.rdm1, self.rdm2 = self.mol.rdm1, self.mol.rdm2
            # This exception would already have been caught in base class
            else:
                raise TequilaException(
                    "Need to either specify rdm's or provide a way how to compute them."
                )

    # "Active-space" approach, requires psi4
    def setup_tensors_active(self):
        """Set up the tensors with the active-space approach.

        The simplest but least effective way to get a correction: the active space of the
        molecule is the OBS and the remaining orbitals of the HF basis are the CABS.
        This is not equivalent to CABS+, but CABS and OBS are still orthogonal (via the MOs).
        Needs only the active space of the molecule; ``cabs_options`` can be empty.

        Returns
        -------
        tuple of NBodyTensor
            One-body tensor ``h``, Coulomb tensor ``g`` and f12 tensor ``r``.
        """

        # HF - ref_wfn
        ref_wfn = self.mol.logs["hf"].wfn
        if ref_wfn.nirrep() != 1:
            wfn = ref_wfn.c1_deep_copy(ref_wfn.basisset())
        else:
            wfn = ref_wfn

        # The active space is the OBS (as in the VQE), all HF orbitals span the RI space
        C_RI = wfn.Ca()  # == C_OBS
        n_ri_max = C_RI.shape[0]
        if self.n_ri is None:
            self.n_ri = n_ri_max
        self.size_check(n_ri_max=n_ri_max)

        # Calculate r-intermediates using a fitted slater-type correlation factor -1*exp(-gamma*r)
        mints = psi4.core.MintsHelper(wfn.basisset())
        correlationFactor = mints.f12_cgtg(self.gamma)
        r_elems = numpy.asarray(mints.mo_f12(correlationFactor, C_RI, C_RI, C_RI, C_RI))
        r = NBodyTensor(
            elems=r_elems,
            ordering="chem",
            active_indices=self.active,
            size_full=self.n_ri,
        )
        r.reorder(to="phys")
        r.elems /= self.gamma  # ensure that f_12 = -1/gamma * exp(-gamma*r)

        # Load Coulomb matrix elements
        _c, h, g = self.mol.integral_manager.get_integrals(ignore_active_space=True)
        g = NBodyTensor(
            elems=g.elems,
            ordering=g.ordering,
            active_indices=self.active,
            size_full=self.n_ri,
        )
        g.reorder(to="phys")

        h = NBodyTensor(
            elems=h,
            active_indices=self.active,
            size_full=self.n_ri,
        )

        return h, g, r

    def setup_tensors_psi4_cabsplus(self):
        """Set up the tensors with the CABS+ approach (C1 symmetry only).

        Follows Valeev, Chem. Phys. Lett. 395, 190 (2004), doi:10.1016/j.cplett.2004.07.061. Requires a Psi4 version with
        CABS support and ``cabs_options["cabs_name"]`` (the CABS basis set).

        Returns
        -------
        tuple of NBodyTensor
            One-body tensor ``h``, Coulomb tensor ``g`` and f12 tensor ``r``.

        Raises
        ------
        TequilaException
            If no CABS basis set name is given.
        """
        if "lindep_tol" in self.cabs_options:
            lindep_tol = self.cabs_options["lindep_tol"]
        else:
            lindep_tol = 0.00001

        if "cabs_name" in self.cabs_options:
            cabs_name = self.cabs_options["cabs_name"]
        else:
            raise TequilaException("Need to specify a CABS basis set!")

        # Set up bases
        ref_wfn = self.mol.logs["hf"].wfn
        ref_mol = self.mol.logs["hf"].mol
        obs_basis = ref_wfn.basisset()
        obs_space = psi4.core.OrbitalSpace("p", "AO", ref_wfn)

        # Set RI-basis (RI = OBS + (1-P_OBS)*CABS) -> CABS+ - approach
        ri_mol = ref_mol  # ok, psi4.core.Molecule does not have a member BasisSet; way to inherit geometry information
        obs_key = ref_wfn.basisset().name()
        aux_key = cabs_name
        # Passing the geometry as a string makes psi4 return the basis-set dict instead of a qcdb.BasisSet
        ri_basis_dict = psi4.driver.qcdb.BasisSet.pyconstruct_combined(
            ri_mol.save_string_xyz(),
            [obs_key, aux_key],
            [obs_key, aux_key],
            ["ORBITAL", "F12"],
            [obs_key, aux_key],
        )
        ri_basis = psi4.core.BasisSet.construct_from_pydict(ri_mol, ri_basis_dict, 0)
        ri_space = psi4.core.OrbitalSpace.build_ri_space(
            ri_basis, lindep_tol=lindep_tol
        )
        # Re-overwrite ri_basis, to play safe
        ri_basis = ri_space.basisset()

        # Build CABS via CABS = (1-P_OBS)RI (orthogonal complement of OBS in RI/CBS)
        cabs_space = psi4.core.OrbitalSpace.build_cabs_space(
            obs_space, ri_space, linear_tol=lindep_tol
        )

        # Get coefficient matrices
        if ref_wfn.nirrep() != 1:
            raise TequilaException(
                "CABS+ approach works only with C1 symmetry currently!"
            )
        else:
            wfn = ref_wfn
        C_OBS = wfn.Ca()
        # Project C_OBS onto ri_basis (noccpi = number of relevant eigenvectors in old_basis here, not occ orbitals)
        C_OBS = ref_wfn.basis_projection(
            C_OBS, psi4.core.Dimension([C_OBS.shape[0]]), obs_basis, ri_basis
        )

        # psi4_cabsplus needs customary treatment of active, a specification from outside is not necessary
        # active corresponds to size of "OBS"-summands in correction ~ dim(rdm1)
        if self.active is None:
            if (
                self.rdm1.shape[0] < C_OBS.shape[1]
            ):  # this case distinction is semantically pointless, but there to
                self.active = list(
                    range(self.rdm1.shape[0])
                )  # emphasize the meaning of active here
            else:
                self.active = list(range(C_OBS.shape[1]))
        # n_obs != len(active) here (active space is a "real" active space)
        self.n_obs = C_OBS.shape[1]

        C_RI = ri_space.C()
        C_CABS = cabs_space.C()
        n_ri_max = C_RI.shape[0]
        if self.n_ri is None:
            self.n_ri = n_ri_max
        self.size_check(n_ri_max=n_ri_max)

        # Print size of individual spaces (needs to sum up)
        # print("OBS-size", C_OBS.shape)
        # print("RI-size", C_RI.shape)
        # print("CABS-size", C_CABS.shape)

        # From now on, we DO NOT use C_RI, but C_OBS with C_CABS, and divide up summations over CBS
        # into summations over OBS and CABS
        # This is necessary here, since using C_RI ~> C_RI is orthogonal within itself, but we generally want
        # CABS = orthogonal_complement(OBS, RI), and OBS basis needs to be same as for generation of RDM's

        # Set up mints
        mints = psi4.core.MintsHelper(ri_basis)
        correlationFactor = mints.f12_cgtg(self.gamma)

        # CBS = OBS + CABS: stack the coefficients, truncated to n_ri orbitals
        C_CBS = numpy.hstack((C_OBS.np, C_CABS.np))[:, : self.n_ri]
        C = psi4.core.Matrix.from_array(C_CBS)
        # One MO transformation over the whole CBS (Mulliken ordering): identical to the 16 OBS/CABS
        # blocks, ~10x faster than transforming each block, slightly faster than AO integrals + numpy
        g_elems = numpy.asarray(mints.mo_eri(C, C, C, C))
        r_elems = numpy.asarray(mints.mo_f12(correlationFactor, C, C, C, C))

        r = NBodyTensor(
            elems=r_elems,
            ordering="chem",
            active_indices=self.active,
            size_full=self.n_ri,
        )
        r.reorder(to="phys")
        r.elems /= self.gamma  # ensure that f_12 = -1/gamma * exp(-gamma*r)

        g = NBodyTensor(
            elems=g_elems,
            ordering="chem",
            active_indices=self.active,
            size_full=self.n_ri,
        )
        g.reorder(to="phys")

        # h = T + V, mints in RI-basisset
        h_ao = numpy.asarray(mints.ao_kinetic()) + numpy.asarray(mints.ao_potential())
        h_elems = C_CBS.T @ h_ao @ C_CBS
        h = NBodyTensor(elems=h_elems, active_indices=self.active, size_full=self.n_ri)

        return h, g, r

    def compute(self) -> float:
        """Compute the correction, building the tensors for the chosen ``cabs_type``.

        Returns
        -------
        float
            The explicitly correlated correction.

        Raises
        ------
        TequilaException
            If ``cabs_type`` is unknown or the CABS+ setup fails.
        """
        # Prepare tensors
        if self.cabs_type.lower() == "active":
            print(
                "Set up universal f12-correction using a HF-RI-basis, with an active space as OBS."
            )
            h, g, r = self.setup_tensors_active()
        elif self.cabs_type.lower() == "cabs+":
            print("Set up universal f12-correction using the CABS+ approach.")
            try:
                h, g, r = self.setup_tensors_psi4_cabsplus()
            except Exception as e:
                raise TequilaException(
                    "Something went wrong. Probably the psi4 version you have installed\
                                        does not support the CABS-functionality.\
                                        See preamble to setup_tensors_psi4_cabsplus."
                ) from e
        else:
            raise TequilaException("No cabs_method to specify integrals provided.")
        fock = super().build_fock_operator(h=h, g=g)

        # Compute correction using base class method
        correction = super().compute_correction(g=g, r=r, fock=fock)

        return correction
