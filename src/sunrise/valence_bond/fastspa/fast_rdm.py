"""Computation of the 1- and 2-RDM of separable circuits from small local simulations."""

import math

import numpy
import tequila as tq

from sunrise.molecules.qubit_base import Molecule as QubitMolecule
from sunrise.molecules.qubit_base import NBodyTensor

from ._compute_rdms import _assemble_rdm1, _assemble_rdm2, compute_rdms
from .decompose import make_decomposed_circuits


# TODO: support FCircuit: with a fixed electron number per cluster, cross-cluster RDM elements are a reordering sign
# times products of the cluster RDMs (no Jordan-Wigner strings)
def fast_rdm(
    U, mol, clusters, variables=None, test=False, backend="qulacs", evaluate=True
):
    r"""Compute the spin-free 1- and 2-RDM of a hard-core boson circuit by exploiting its separability.

    Each RDM element is the expectation value of an operator O, decomposed into Pauli strings,
    ``<O>_U = sum_k c_k <P_k>_U``. If the circuit is a tensor product over qubit clusters,
    ``U = U_0 * U_1 * ...``, every global Pauli string is a tensor product of local ones,
    ``P_k = P_k,0 * P_k,1 * ...``, and the element factorizes::

        <O>_U = sum_k c_k <P_k,0>_U0 * <P_k,1>_U1 * ...

    So only the small local circuits of each cluster are simulated, once per cluster for all its
    local Pauli strings, and their expectation values are reassembled into the full RDM element.

    Parameters
    ----------
    U : tq.QCircuit
        Circuit preparing the state. Must not couple different clusters.
    mol : QuantumChemistryBase
        Molecule providing the RDM operators (needs ``compute_rdms`` with
        ``evaluate=False`` returning the raw operators).
    clusters : list of list of int
        Qubits of each cluster. Gates spanning several clusters are dropped.
    variables : dict, optional
        Values of the circuit variables. Needed only if ``evaluate`` is True.
    test : bool, optional
        If True, compare each element with a full simulation and print mismatches.
        Default is False.
    backend : str, optional
        Simulation backend. Default is ``"qulacs"``.
    evaluate : bool, optional
        If True, return the RDMs for ``variables``. If False, build the RDM operators and
        compile the cluster expectation values only, and return a function of the variables
        that gives the RDMs; reuse it while the circuit, the clusters and the number of
        orbitals stay the same. Default is True.

    Returns
    -------
    tuple of numpy.ndarray or callable
        ``(rdm1, rdm2)``, the latter in Dirac (physics) ordering. With ``evaluate=False``,
        a function ``rdms(variables)`` returning ``(rdm1, rdm2)``.

    Examples
    --------
    >>> clusters = sun.SPAFP.make_decomposed_clusters(U, 12)
    >>> rdm1, rdm2 = sun.SPAFP.fast_rdm(mol=mol, U=U, clusters=clusters, variables=variables)
    >>> rdms = sun.SPAFP.fast_rdm(mol=mol, U=U, clusters=clusters, evaluate=False)
    >>> rdm1, rdm2 = rdms(variables)
    """
    assert clusters is not None

    n_MOs = mol.n_orbitals
    circuits = make_decomposed_circuits(U, clusters=clusters)

    qops, _asd = compute_rdms(self=mol, U=U, use_hcb=True, evaluate=False)

    circuit_qubits = [set(u.qubits) for u in circuits]
    # local Pauli strings of each cluster: str -> (position, PauliString)
    local = [{} for _ in circuits]
    # each global ps is a product of local strings: ps_key -> [(cluster, position), ...]
    all_ps_factors = {}
    # each RDM operator as [(coeff, ps_key), ...]
    all_op_terms = []
    for op in qops:
        op_terms = []
        for ps in op.paulistrings:
            assert numpy.isclose(ps.coeff.imag, 0.0)
            # all ps are evaluated and stored with ps.coeff=1.0 to ensure:
            # - dictionary key consistency
            # - identical ps with different ps.coeff are only simulated once
            ps_key = str(tq.PauliString(ps._data, coeff=1.0))
            op_terms.append((float(ps.coeff.real), ps_key))
            if ps_key in all_ps_factors:
                continue

            factors = []
            for i, u_qubits in enumerate(circuit_qubits):
                psi = tq.PauliString(
                    {k: v for k, v in ps.items() if k in u_qubits}, coeff=1.0
                )
                if len(psi) == 0:
                    continue

                psi_key = str(psi)
                if psi_key not in local[i]:
                    local[i][psi_key] = (len(local[i]), psi)
                factors.append((i, local[i][psi_key][0]))
            all_ps_factors[ps_key] = factors
        all_op_terms.append(op_terms)

    # one compiled expectation value per cluster for all its local strings,
    # instead of one simulation per string
    cluster_expvals = []
    for i, u in enumerate(circuits):
        Hi = [tq.QubitHamiltonian.from_paulistrings(p) for _, p in local[i].values()]
        E = None
        if Hi:
            E = tq.ExpectationValue(H=Hi, U=u, shape=[len(Hi)])
            E = tq.compile(E, backend=backend)
        cluster_expvals.append(E)

    def rdms(variables):
        all_psi_evaluated = [
            numpy.atleast_1d(E(variables)) if E is not None else []
            for E in cluster_expvals
        ]
        all_ps_evaluated = {
            ps_key: float(math.prod((all_psi_evaluated[i][j] for i, j in f), start=1.0))
            for ps_key, f in all_ps_factors.items()
        }

        if test:
            testus = tq.simulate(
                tq.ExpectationValue(H=qops, U=U, shape=[len(qops)]),
                variables=variables,
                backend=backend,
            )

        evals = []
        for x, op_terms in enumerate(all_op_terms):
            tmp = sum(c * all_ps_evaluated[ps_key] for c, ps_key in op_terms)
            evals.append(tmp)

            if test and not numpy.isclose(tmp, testus[x]):
                print(x, " ", qops[x])
                print(f"{tmp} vs {testus[x]}")
                print({ps_key: all_ps_evaluated[ps_key] for _, ps_key in op_terms})

        len_1 = n_MOs * (n_MOs + 1) // 2
        evals_1, evals_2 = evals[:len_1], evals[len_1:]
        rdm1 = _assemble_rdm1(evals_1, n_MOs)
        rdm2 = _assemble_rdm2(evals_2, n_MOs)
        rdm2 = NBodyTensor(elems=rdm2, ordering="dirac", verify=False)
        rdm2 = rdm2.reorder(to="dirac").elems

        return rdm1, rdm2

    if not evaluate:
        return rdms
    return rdms(variables)


if __name__ == "__main__":
    for n_atoms in [8, 12, 16, 20]:
        edges = [(2 * i, 2 * i + 1) for i in range(n_atoms // 2)]
        geometry = ""
        for i in range(n_atoms):
            geometry += f"H 0. 0. {i}.\n"

        mol = QubitMolecule(
            geometry=geometry,
            basis_set="sto-3g",
            backend="pyscf",
            transformation="ReorderedJordanWigner",
        ).use_native_orbitals()
        clusters = [
            [i for i in range(n_atoms // 2)],
            [i for i in range(n_atoms // 2, n_atoms)],
        ]
        if n_atoms == 16:
            clusters = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]

        U = mol.make_ansatz(name="HCB-SPA", edges=edges)
        variables = {k: 1.0 for k in U.extract_variables()}
        rdm1, rdm2 = mol.compute_rdms(U=U, use_hcb=True, variables=variables)
        xrdm1, xrdm2 = fast_rdm(U=U, clusters=clusters, mol=mol, variables=variables)
        print(numpy.linalg.norm(rdm1 - xrdm1))
        print(numpy.linalg.norm(rdm2 - xrdm2))
