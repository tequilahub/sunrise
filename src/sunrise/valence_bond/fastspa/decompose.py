"""Splitting circuits into independent qubit clusters and factorizing expectation values over them."""

from __future__ import annotations

import sys
from copy import deepcopy

import networkx as nx
import tequila as tq

sys.setrecursionlimit(10000)


def make_decomposed_clusters(
    circuit: tq.QCircuit, grouping: int | list | None = None
) -> list:
    """Find groups of qubits that are not connected by any gate of the circuit.

    Parameters
    ----------
    circuit : tq.QCircuit
        Circuit to analyze.
    grouping : int or list, optional
        How qubits are clustered:

        - int: target cluster size; smaller clusters are merged to reach this size +-1.
        - list: user-defined clusters (e.g. ``[{0, 1}, {2, 3}]``), returned as-is.
        - None: connected components of the circuit.

    Returns
    -------
    list of set of int
        Qubit clusters, e.g. ``[{0, 1}, {2, 3}, {4, 5}]``.

    Examples
    --------
    >>> clusters = sun.SPAFP.make_decomposed_clusters(U, 12)
    """
    if isinstance(grouping, list):
        return grouping

    connections = circuit.to_networkx()
    clusters = list(nx.connected_components(connections))

    if isinstance(grouping, int):
        assert grouping >= 0
        temp = []
        lo = [len(c) for c in clusters]
        for i in range(len(clusters)):
            if lo[i] < grouping and lo[i]:
                t = deepcopy(set(clusters[i]))
                j = i + 1
                while (len(t) <= grouping + 1) and j < len(clusters):
                    if lo[j] and (len(t) + lo[j]) <= grouping + 1:
                        t = t.union(deepcopy(clusters[j]))
                        clusters[j] = {}
                        lo[i] += lo[j]
                        lo[j] = 0
                    j += 1
                clusters[i] = {}
                temp.append(t)
            else:
                temp.append(clusters[i])
        clusters = [c for c in temp if len(c)]

    return clusters


def make_decomposed_circuits(
    U: tq.QCircuit,
    grouping: int | list | None = None,
    clusters: list | None = None,
) -> list:
    """Split a circuit into one sub-circuit per qubit cluster.

    Gates acting on qubits of more than one cluster are not added to any sub-circuit.

    Parameters
    ----------
    U : tq.QCircuit
        Global circuit.
    grouping : int or list, optional
        Clustering rule, see ``make_decomposed_clusters``. Used only if ``clusters`` is None.
    clusters : list, optional
        Explicit qubit clusters.

    Returns
    -------
    list of tq.QCircuit
        Local circuits, in the order of the clusters.
    """
    if clusters is None:
        clusters = make_decomposed_clusters(U, grouping)
    circuits = []
    for c in clusters:
        UX = [gate for gate in U.gates if all(q in c for q in gate.qubits)]
        UX = tq.QCircuit(gates=UX)
        circuits.append(UX)

    return circuits


def decompose(
    H: tq.QubitHamiltonian,
    U: tq.QCircuit,
    nolist=True,
    grouping: int | list | None = None,
):
    r"""Build expectation values of a Hamiltonian that factorize over independent circuit clusters.

    If ``U = U_0 * U_1 * ...`` is a tensor product and ``H = c_0 + sum_k c_k P_k``
    with ``P_k = P_k,0 * P_k,1 * ...``, then
    ``<H>_U = c_0 + sum_k c_k <P_k,0>_U0 * <P_k,1>_U1 * ...``.
    Pauli strings acting outside the clusters on anything but Z vanish and are skipped.

    Parameters
    ----------
    H : tq.QubitHamiltonian or list of tq.QubitHamiltonian
        Hamiltonian, or a list of them if ``nolist`` is False.
    U : tq.QCircuit
        Circuit preparing the state.
    nolist : bool, optional
        If True, ``H`` is a single Hamiltonian. If False, it is a list.
        Default is True.
    grouping : int or list, optional
        Clustering rule, see ``make_decomposed_clusters``.

    Returns
    -------
    tq.QTensor
        One-dimensional tensor with one factorized objective per Hamiltonian.

    Examples
    --------
    >>> from sunrise.valence_bond.fastspa import decompose
    >>> E = decompose(H=H, U=U, grouping=6)
    """

    all_expvals = {}

    # stupid thing used to try something
    if nolist:
        HH = [H]
    else:
        HH = H

    # if nolist, this is just a stupid wrapper and we have a one-dimensional object
    X = tq.QTensor(shape=[len(HH)])

    clusters = make_decomposed_clusters(U, grouping)
    circuits = make_decomposed_circuits(U, clusters=clusters)
    qubits_in_clusters = set()
    for c in clusters:
        for q in c:
            qubits_in_clusters.add(q)
    for k, Ha in enumerate(HH):
        paulis = Ha.paulistrings
        total_expval = 0.0
        if not len(paulis):
            continue

        for ps in paulis:
            # constant part of Ha
            if len(ps.qubits) == 0:
                total_expval += float(ps.coeff.real)
                continue

            # check if any ps.qubits are not inside clusters
            # skip if any unused qubit is not 'Z' -->  <0|X|0> = <0|Y|0> = 0
            unused_qubits = set()
            for q in ps.qubits:
                if q not in qubits_in_clusters:
                    unused_qubits.add(q)
            if any(ps[q] != "Z" for q in unused_qubits):
                continue

            Pk_expval = float(ps.coeff.real)

            # split ps across circuit clusters and multiply local expectation values
            #    <P_k>_U --> c_k <P_k,0>_U0 * <P_k,1>_U1 * <P_k,2>_U2 ...
            for i, u in enumerate(circuits):
                Pki = {q: ps[q] for q in ps.qubits if q in u.qubits}

                if len(Pki) == 0:
                    continue

                # create a specific key for this local ps on this sub-circuit
                # and use it to avoid double evaluations
                Pki = tq.PauliString(Pki)
                key = (str(Pki), i)

                if key in all_expvals:
                    Pki_expval = all_expvals[key]
                else:
                    Hi = tq.QubitHamiltonian.from_paulistrings(Pki)
                    Pki_expval = tq.ExpectationValue(H=Hi, U=u)
                    all_expvals[key] = Pki_expval

                Pk_expval *= Pki_expval

            # <H>_U --> c_0 + \sum_k <P_k>_U
            total_expval += Pk_expval
        X[k] = total_expval
    return X
