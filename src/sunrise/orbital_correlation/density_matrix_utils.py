"""Reduced density matrices of one or two orbitals (and of one spin orbital) from a circuit or wavefunction,
plus utilities to build and classify bipartite density matrices.
"""

import numpy as np
import tequila as tq
from openfermion import FermionOperator, hermitian_conjugated
from tequila import QCircuit, QubitWaveFunction, TequilaException
from tequila.objective.objective import Variables

from sunrise.expval import ExpectationValue
from sunrise.expval.minimize import simulate
from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.molecules.qubit_base.qc_base import QuantumChemistryBase as tqMolecule


class Input_State:
    """Hold the state to measure, given either as a circuit or as a wavefunction.

    Parameters
    ----------
    circuit : tequila.QCircuit or FCircuit, optional
    variables : tequila.objective.objective.Variables, optional
    wavefunction : tequila.QubitWaveFunction, optional

    Raises
    ------
    ValueError
        If neither or both of circuit and wavefunction are given.
    """

    circuit = None
    variables = None
    wavefunction = None

    def __init__(self, circuit=None, variables=None, wavefunction=None):
        if circuit is None and wavefunction is None:
            raise ValueError("Either a circuit or a wavefunction must be provided")
        if circuit is not None and wavefunction is not None and wavefunction != 0:
            raise ValueError("Only one of circuit or wavefunction must be provided")

        self.circuit = circuit
        self.variables = variables
        self.wavefunction = wavefunction

    def get_circuit(self):
        """Return the circuit, or an empty placeholder circuit if only a wavefunction was given."""
        if self.wavefunction is not None and self.circuit is None:
            self.circuit = tq.gates.Rz(
                angle=0, target=range(self.wavefunction.n_qubits)
            )  # dummy empty circuit
        return self.circuit

    def get_wavefunction(self, variables=None):
        """Return the wavefunction, simulating the circuit (with ``variables``, or the stored ones) if needed."""
        if self.circuit is not None and self.wavefunction is None:
            if variables is None:
                variables = self.variables
            self.wavefunction = tq.compile(self.circuit)(variables)
        return self.wavefunction


def compute_one_orb_rdm(
    mol: tqMolecule,
    circuit: QCircuit = None,
    variables: Variables = None,
    initial_state: QubitWaveFunction = None,
    one_orb: int = 0,
) -> np.ndarray:
    """Compute the one-orbital reduced density matrix (4x4) of a spatial orbital.

    The basis is the occupation of the orbital: empty, spin-down, spin-up, doubly occupied
    (Eq. 27 of https://doi.org/10.1088/2058-9565/aca4ee). Elements are measured as expectation
    values of fermionic operators.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Qubit, fermionic or hybrid molecule defining the orbitals. Its fermion-to-qubit encoding is used
        with a ``tequila.QCircuit``, its ``fermionic_backend`` with an ``FCircuit``.
    circuit : tequila.QCircuit or FCircuit, optional
        Circuit preparing the state. Provide it or ``initial_state``.
    variables : tequila.objective.objective.Variables, optional
        Values of the circuit variables.
    initial_state : tequila.QubitWaveFunction, optional
        Wavefunction to measure when no circuit is given (or to start the circuit from).
    one_orb : int
        Index of the spatial orbital.

    Returns
    -------
    numpy.ndarray
        Diagonal-block density matrix of shape (4, 4).

    Raises
    ------
    ValueError
        If neither a circuit nor a wavefunction is given.
    TequilaException
        If an orbital is a hard-core boson orbital (``select`` 'B') of a hybrid molecule and
        ``circuit`` is not an ``FCircuit``.

    Notes
    -----
    With an ``FCircuit`` the fermionic operators are measured directly on ``mol.fermionic_backend``
    (the default fermionic backend if it is not set). A wavefunction without a circuit is measured
    through the qubit encoding, so it does not work with fermionic molecules.

    Examples
    --------
    >>> from sunrise.orbital_correlation.density_matrix_utils import compute_one_orb_rdm
    >>> rho = compute_one_orb_rdm(mol, U, one_orb=0)
    """

    # Initialize the input state in a wrapper class
    state = Input_State(
        circuit=circuit, variables=variables, wavefunction=initial_state
    )
    if initial_state is not None and circuit is None:
        circuit = state.get_circuit()
        initial_state = state.get_wavefunction()
    elif circuit is None and initial_state is None:
        raise ValueError("Either a circuit or a wavefunction must be provided")
    # the hybrid encoding drops the spin-down operators of hard-core boson orbitals, single fermions are not encoded
    if not isinstance(circuit, FCircuit) and any(
        getattr(mol, "select", {}).get(o) == "B" for o in [one_orb]
    ):
        raise TequilaException(
            "Orbital RDMs of hard-core boson orbitals (select 'B') need an FCircuit"
        )
    # spin-orbitals are ordered (up, down, up, down, ...) for every molecule nature
    up = 2 * one_orb
    down = 2 * one_orb + 1
    ops = {
        "vacuum": FermionOperator(""),
        "a_pu_dag": FermionOperator(f"{up}^"),
        "a_pu": FermionOperator(f"{up}"),
        "n_pu": FermionOperator(f"{up}^ {up}"),
        "a_pd_dag": FermionOperator(f"{down}^"),
        "a_pd": FermionOperator(f"{down}"),
        "n_pd": FermionOperator(f"{down}^ {down}"),
    }

    row = [
        ["vacuum"],  # |00>
        ["a_pd_dag"],  # |0down>
        ["a_pu_dag"],  # |up0>
        ["a_pu_dag", "a_pd_dag"],  # |updown>
    ]

    # Create column as the daggered row
    column = []
    for tmp_ops in row:
        col_ops = []
        for op in tmp_ops:
            if op.endswith("_dag"):
                col_ops.append(op[:-4])  # removes the last 4 characters "_dag"
            else:
                col_ops.append(op)
        # reverse as we are daggering
        col_ops.reverse()
        column.append(col_ops)

    rho = np.zeros((4, 4))
    for i, state_i in enumerate(row):
        for j, state_j in enumerate(column):
            if (
                i == j
            ):  # Select only specific terms as in https://iopscience.iop.org/article/10.1088/2058-9565/aca4ee/meta Eq.(27)
                # but the order is spin-down first and then spin-up

                # for convenience we multiply individual operators before
                op_i = FermionOperator("")
                for v in state_i:
                    op_i *= ops[v]
                op_j = FermionOperator("")
                for v in state_j:
                    op_j *= ops[v]

                P = op_i * (1 - ops["n_pu"]) * (1 - ops["n_pd"]) * op_j

                if isinstance(circuit, FCircuit):
                    # the fermionic backends measure the Hermitian part, as FermionicBase.compute_rdms
                    rho[i][j] = simulate(
                        ExpectationValue(
                            circuit, 0.5 * (P + hermitian_conjugated(P)), mol=mol
                        ),
                        variables=variables,
                        backend=getattr(mol, "fermionic_backend", None),
                    )
                    continue
                P = mol.transformation(P)
                if P.is_hermitian():
                    rho[i][j] = tq.simulate(
                        tq.ExpectationValue(circuit, P),
                        variables=variables,
                        initial_state=initial_state,
                    )
                else:
                    P_herm, P_non_herm = P.split()
                    rho[i][j] = tq.simulate(
                        tq.ExpectationValue(circuit, P_herm),
                        variables=variables,
                        initial_state=initial_state,
                    ) + tq.simulate(
                        tq.ExpectationValue(circuit, -1j * P_non_herm),
                        variables=variables,
                        initial_state=initial_state,
                    )

    return rho


def compute_two_orb_rdm(
    mol: tqMolecule,
    circuit: QCircuit = None,
    variables: Variables = None,
    initial_state: QubitWaveFunction = None,
    p_orb: int = 0,
    q_orb: int = 1,
    PSSR: bool = False,
    NSSR: bool = False,
) -> np.ndarray:
    """Compute the two-orbital reduced density matrix (16x16) of spatial orbitals p and q.

    The basis is ordered by particle number (the "molecular basis"), see Figure 4 of
    https://doi.org/10.1021/acs.jctc.0c00559. Only the elements allowed by particle-number
    conservation are measured, the others are zero. Use ``change_basis`` to go to the
    tensor-product basis of the two orbitals.

    Parameters
    ----------
    mol : QuantumChemistryBase
        Qubit, fermionic or hybrid molecule defining the orbitals. Its fermion-to-qubit encoding is used
        with a ``tequila.QCircuit``, its ``fermionic_backend`` with an ``FCircuit``.
    circuit : tequila.QCircuit or FCircuit, optional
        Circuit preparing the state. Provide it or ``initial_state``.
    variables : tequila.objective.objective.Variables, optional
        Values of the circuit variables.
    initial_state : tequila.QubitWaveFunction, optional
        Wavefunction to measure when no circuit is given (or to start the circuit from).
    p_orb : int
        Index of the first spatial orbital.
    q_orb : int
        Index of the second spatial orbital.
    PSSR : bool
        If True, apply the parity superselection rule (drop RDM elements between states of different particle-number parity).
    NSSR : bool
        If True, apply the particle-number superselection rule (drop RDM elements between states with different particle numbers).

    Returns
    -------
    numpy.ndarray
        Density matrix of shape (16, 16).

    Raises
    ------
    ValueError
        If neither a circuit nor a wavefunction is given.
    TequilaException
        If an orbital is a hard-core boson orbital (``select`` 'B') of a hybrid molecule and
        ``circuit`` is not an ``FCircuit``.

    Notes
    -----
    With an ``FCircuit`` the fermionic operators are measured directly on ``mol.fermionic_backend``
    (the default fermionic backend if it is not set). A wavefunction without a circuit is measured
    through the qubit encoding, so it does not work with fermionic molecules.

    Examples
    --------
    >>> from sunrise.orbital_correlation.density_matrix_utils import compute_two_orb_rdm
    >>> rho = compute_two_orb_rdm(mol, U, p_orb=0, q_orb=1)
    """

    # Initialize the input state in a wrapper class
    state = Input_State(
        circuit=circuit, variables=variables, wavefunction=initial_state
    )
    if initial_state is not None and circuit is None:
        circuit = state.get_circuit()
        initial_state = state.get_wavefunction()
    elif circuit is None and initial_state is None:
        raise ValueError("Either a circuit or a wavefunction must be provided")

    # the hybrid encoding drops the spin-down operators of hard-core boson orbitals, single fermions are not encoded
    if not isinstance(circuit, FCircuit) and any(
        getattr(mol, "select", {}).get(o) == "B" for o in [p_orb, q_orb]
    ):
        raise TequilaException(
            "Orbital RDMs of hard-core boson orbitals (select 'B') need an FCircuit"
        )
    # spin-orbitals are ordered (up, down, up, down, ...) for every molecule nature
    pup = 2 * p_orb
    pdown = 2 * p_orb + 1
    qup = 2 * q_orb
    qdown = 2 * q_orb + 1

    ops = {
        "vacuum": FermionOperator(""),
        "a_pu_dag": FermionOperator(f"{pup}^"),
        "a_pu": FermionOperator(f"{pup}"),
        "n_pu": FermionOperator(f"{pup}^ {pup}"),
        "a_pd_dag": FermionOperator(f"{pdown}^"),
        "a_pd": FermionOperator(f"{pdown}"),
        "n_pd": FermionOperator(f"{pdown}^ {pdown}"),
        "a_qu_dag": FermionOperator(f"{qup}^"),
        "a_qu": FermionOperator(f"{qup}"),
        "n_qu": FermionOperator(f"{qup}^ {qup}"),
        "a_qd_dag": FermionOperator(f"{qdown}^"),
        "a_qd": FermionOperator(f"{qdown}"),
        "n_qd": FermionOperator(f"{qdown}^ {qdown}"),
    }

    # For row and column order refer to https://pubs.acs.org/doi/10.1021/acs.jctc.0c00559 Figure 4
    row = [
        ["vacuum"],  # |0000>
        ["a_qd_dag"],
        ["a_pd_dag"],  # |000down>, |0down00>
        ["a_qu_dag"],
        ["a_pu_dag"],  # |00up0>, |up000>
        ["a_pd_dag", "a_qd_dag"],  # |0down0down>
        ["a_qu_dag", "a_qd_dag"],
        ["a_pd_dag", "a_qu_dag"],
        ["a_pu_dag", "a_qd_dag"],
        ["a_pu_dag", "a_pd_dag"],  # |00updown>, |0downup0>, |up00down>, |updown00>
        ["a_pu_dag", "a_qu_dag"],  # |up0up0>
        ["a_pd_dag", "a_qu_dag", "a_qd_dag"],
        ["a_pu_dag", "a_pd_dag", "a_qd_dag"],  # |0downupdown>, |updown0down>
        ["a_pu_dag", "a_qu_dag", "a_qd_dag"],
        ["a_pu_dag", "a_pd_dag", "a_qu_dag"],  # |up0updown>, |updownup0>
        ["a_pu_dag", "a_pd_dag", "a_qu_dag", "a_qd_dag"],  # |updownupdown>
    ]
    # Create column as the daggered row
    column = []
    for tmp_ops in row:
        col_ops = []
        for op in tmp_ops:
            if op.endswith("_dag"):
                col_ops.append(op[:-4])  # removes the last 4 characters "_dag"
            else:
                col_ops.append(op)
        # reverse as we are daggering
        col_ops.reverse()
        column.append(col_ops)

    rho = np.zeros((16, 16))  # 16x16 matrix
    for i, state_i in enumerate(row):
        for j, state_j in enumerate(column):
            if (
                i == j
                or (i in {1, 2} and j in {1, 2})
                or (i in {3, 4} and j in {3, 4})
                or (i in {6, 7, 8, 9} and j in {6, 7, 8, 9})
                or (i in {11, 12} and j in {11, 12})
                or (i in {13, 14} and j in {13, 14})
            ):  # Select only specific terms as in https://pubs.acs.org/doi/10.1021/acs.jctc.0c00559 Figure 4
                # In order to evaluate SSR we make a local number counter for p and q on state i and state j
                N_p_i = N_q_i = N_p_j = N_q_j = 0
                for v, w in zip(state_i, state_j):
                    if v.startswith("a_p"):
                        N_p_i += 1
                    elif v.startswith("a_q"):
                        N_q_i += 1
                    if w.startswith("a_p"):
                        N_p_j += 1
                    elif w.startswith("a_q"):
                        N_q_j += 1
                # P-SSR (odd or even number of particles on local orbitals)
                if PSSR and (N_p_i % 2 != N_p_j % 2 or N_q_i % 2 != N_q_j % 2):
                    continue
                # N-SSR (same number of particles on local orbitals)
                if NSSR and (N_p_i != N_p_j or N_q_i != N_q_j):
                    continue

                # for convenience we multiply individual operators before
                op_i = FermionOperator("")
                for v in state_i:
                    op_i *= ops[v]
                op_j = FermionOperator("")
                for v in state_j:
                    op_j *= ops[v]

                P = (
                    op_i
                    * (1 - ops["n_pu"])
                    * (1 - ops["n_pd"])
                    * (1 - ops["n_qu"])
                    * (1 - ops["n_qd"])
                    * op_j
                )
                if isinstance(circuit, FCircuit):
                    # the fermionic backends measure the Hermitian part, as FermionicBase.compute_rdms
                    rho[i][j] = simulate(
                        ExpectationValue(
                            circuit, 0.5 * (P + hermitian_conjugated(P)), mol=mol
                        ),
                        variables=variables,
                        backend=getattr(mol, "fermionic_backend", None),
                    )
                    continue
                P = mol.transformation(P)
                if P.is_hermitian():
                    rho[i][j] = tq.simulate(
                        tq.ExpectationValue(circuit, P),
                        variables=variables,
                        initial_state=initial_state,
                    )
                else:
                    P_herm, P_non_herm = P.split()
                    rho[i][j] = tq.simulate(
                        tq.ExpectationValue(circuit, P_herm),
                        variables=variables,
                        initial_state=initial_state,
                    ) + tq.simulate(
                        tq.ExpectationValue(circuit, -1j * P_non_herm),
                        variables=variables,
                        initial_state=initial_state,
                    )

    return rho


def compute_one_spin_rdm(
    mol: tqMolecule,
    circuit: QCircuit = None,
    variables: Variables = None,
    initial_state: QubitWaveFunction = None,
    one_orb: int = 0,
    spin: str = "up",
) -> np.ndarray:
    """Compute the 2x2 reduced density matrix of a single spin orbital (empty, occupied).

    Parameters
    ----------
    mol : QuantumChemistryBase
        Qubit, fermionic or hybrid molecule defining the orbitals. Its fermion-to-qubit encoding is used
        with a ``tequila.QCircuit``, its ``fermionic_backend`` with an ``FCircuit``.
    circuit : tequila.QCircuit or FCircuit, optional
        Circuit preparing the state. Provide it or ``initial_state``.
    variables : tequila.objective.objective.Variables, optional
        Values of the circuit variables.
    initial_state : tequila.QubitWaveFunction, optional
        Wavefunction to measure when no circuit is given (or to start the circuit from).
    one_orb : int
        Index of the spatial orbital.
    spin : str {"up", "down"}
        Spin of the orbital.

    Returns
    -------
    numpy.ndarray
        Density matrix of shape (2, 2).

    Raises
    ------
    ValueError
        If ``spin`` is not "up" or "down", or if neither a circuit nor a wavefunction is given.
    TequilaException
        If an orbital is a hard-core boson orbital (``select`` 'B') of a hybrid molecule and
        ``circuit`` is not an ``FCircuit``.

    Notes
    -----
    With an ``FCircuit`` the fermionic operators are measured directly on ``mol.fermionic_backend``
    (the default fermionic backend if it is not set). A wavefunction without a circuit is measured
    through the qubit encoding, so it does not work with fermionic molecules.
    """

    # Initialize the input state in a wrapper class
    state = Input_State(
        circuit=circuit, variables=variables, wavefunction=initial_state
    )
    if initial_state is not None and circuit is None:
        circuit = state.get_circuit()
        initial_state = state.get_wavefunction()
    elif circuit is None and initial_state is None:
        raise ValueError("Either a circuit or a wavefunction must be provided")

    # the hybrid encoding drops the spin-down operators of hard-core boson orbitals, single fermions are not encoded
    if not isinstance(circuit, FCircuit) and any(
        getattr(mol, "select", {}).get(o) == "B" for o in [one_orb]
    ):
        raise TequilaException(
            "Orbital RDMs of hard-core boson orbitals (select 'B') need an FCircuit"
        )
    if spin == "up":
        target_qubit = 2 * one_orb
    elif spin == "down":
        target_qubit = 2 * one_orb + 1
    else:
        raise ValueError("Spin must be 'up' or 'down'")

    ops = {
        "vacuum": FermionOperator(""),
        "a": FermionOperator(f"{target_qubit}"),
        "a_dag": FermionOperator(f"{target_qubit}^"),
        "n": FermionOperator(f"{target_qubit}^ {target_qubit}"),
    }

    row = [
        ["vacuum"],  # empty
        ["a_dag"],  # occupied
    ]

    # Create column as the daggered row
    column = []
    for tmp_ops in row:
        col_ops = []
        for op in tmp_ops:
            if op.endswith("_dag"):
                col_ops.append(op[:-4])  # removes the last 4 characters "_dag"
            else:
                col_ops.append(op)
        # reverse as we are daggering
        col_ops.reverse()
        column.append(col_ops)

    rho = np.zeros((2, 2))
    for i, state_i in enumerate(row):
        for j, state_j in enumerate(column):
            # for convenience we multiply individual operators before
            op_i = FermionOperator("")
            for v in state_i:
                op_i *= ops[v]
            op_j = FermionOperator("")
            for v in state_j:
                op_j *= ops[v]

            P = op_i * (1 - ops["n"]) * op_j
            if isinstance(circuit, FCircuit):
                # FCircuits keep the particle number, the odd terms (i != j) vanish and fqe/ffsim reject them
                if i != j:
                    continue
                # the fermionic backends measure the Hermitian part, as FermionicBase.compute_rdms
                rho[i][j] = simulate(
                    ExpectationValue(
                        circuit, 0.5 * (P + hermitian_conjugated(P)), mol=mol
                    ),
                    variables=variables,
                    backend=getattr(mol, "fermionic_backend", None),
                )
                continue
            P = mol.transformation(P)
            if P.is_hermitian():
                rho[i][j] = tq.simulate(
                    tq.ExpectationValue(circuit, P),
                    variables=variables,
                    initial_state=initial_state,
                )
            else:
                P_herm, P_non_herm = P.split()
                rho[i][j] = tq.simulate(
                    tq.ExpectationValue(circuit, P_herm),
                    variables=variables,
                    initial_state=initial_state,
                ) + tq.simulate(
                    tq.ExpectationValue(circuit, -1j * P_non_herm),
                    variables=variables,
                    initial_state=initial_state,
                )

    return rho


def outer(psi):
    r"""Return the projector :math:`|\psi\rangle\langle\psi|`."""
    return np.outer(psi, psi.conj())


def normalize_vector(psi):
    """Return ``psi`` normalized to 1 (unchanged if already normalized or about zero)."""
    norm = np.linalg.norm(psi)
    if norm > 1e-9 and not np.isclose(norm, 1.0):
        return psi / norm
    return psi


def create_product_state(psi_A, psi_B):
    r"""Return the density matrix of the pure product state :math:`|\psi_A\rangle\langle\psi_A| \otimes |\psi_B\rangle\langle\psi_B|`."""
    # Normalize inputs
    psi_A = normalize_vector(psi_A)
    psi_B = normalize_vector(psi_B)

    rho_A = outer(psi_A)
    rho_B = outer(psi_B)
    return np.kron(rho_A, rho_B)


def create_separable_mixed_state(components, reorder_indices=None):
    r"""Return a separable mixed state, the convex sum of product states.

    :math:`\rho = \sum_i p_i |\psi^A_i\rangle\langle\psi^A_i| \otimes |\psi^B_i\rangle\langle\psi^B_i|`. Probabilities and vectors are normalized.

    Parameters
    ----------
    components : list of tuple
        Tuples ``(p_i, psi_A_i, psi_B_i)`` with the probability and the vectors of the two subsystems.
    reorder_indices : list of int, optional
        Permutation applied to the rows and columns of the result.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        If components is empty, the probabilities do not sum to a positive number, or
        ``reorder_indices`` has the wrong length.
    """
    if not components:
        raise ValueError("Components list is empty.")

    # 1. Normalize Probabilities
    probs = [c[0] for c in components]
    total_prob = sum(probs)

    if total_prob <= 0:
        raise ValueError("Sum of probabilities must be positive.")

    if not np.isclose(total_prob, 1.0):
        # Create a new list with normalized probabilities to avoid modifying input in place
        components = [(p / total_prob, psi_A, psi_B) for p, psi_A, psi_B in components]

    # Infer dimension from first element to initialize matrix
    _, pA_0, pB_0 = components[0]
    dim_A = len(pA_0)
    dim_B = len(pB_0)
    total_dim = dim_A * dim_B

    rho_total = np.zeros((total_dim, total_dim))

    for p, psi_A, psi_B in components:
        # 2. Normalize State Vectors
        psi_A = normalize_vector(psi_A)
        psi_B = normalize_vector(psi_B)

        # Create local density matrices
        rho_A = outer(psi_A)
        rho_B = outer(psi_B)

        # Tensor them together
        product_rho = np.kron(rho_A, rho_B)

        # Add weighted term (not in place, complex vectors make the sum complex)
        rho_total = rho_total + p * product_rho

    # Apply permutation if requested
    if reorder_indices is not None:
        if len(reorder_indices) != total_dim:
            raise ValueError(
                f"Permutation order length ({len(reorder_indices)}) "
                f"must match matrix dimension ({total_dim})."
            )
        # Apply np.ix_ to reorder rows and columns simultaneously
        rho_total = rho_total[np.ix_(reorder_indices, reorder_indices)]

    return rho_total


def create_general_mixed_state(components, reorder_indices=None):
    r"""Return a general mixed state, the sum of pure states on the whole space (which may be entangled).

    :math:`\rho = \sum_i p_i |\psi_i\rangle\langle\psi_i|`. Probabilities and vectors are normalized.

    Parameters
    ----------
    components : list of tuple
        Tuples ``(p_i, psi_i)`` with the probability and the vector in the full Hilbert space.
    reorder_indices : list of int, optional
        Permutation applied to the rows and columns of the result, e.g. to change to the
        particle-number basis.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        If components is empty, the probabilities do not sum to a positive number, or
        ``reorder_indices`` has the wrong length.

    Examples
    --------
    >>> from sunrise.orbital_correlation.density_matrix_utils import create_general_mixed_state
    >>> sigma = create_general_mixed_state([(0.5, numpy.kron(up, down)), (0.5, numpy.kron(down, up))])
    """
    if not components:
        raise ValueError("Components list is empty.")

    # 1. Normalize Probabilities
    probs = [c[0] for c in components]
    total_prob = sum(probs)

    if total_prob <= 0:
        raise ValueError("Sum of probabilities must be positive.")

    if not np.isclose(total_prob, 1.0):
        components = [(p / total_prob, psi_AB) for p, psi_AB in components]

    # Infer dimension
    _, psi_0 = components[0]
    dim_total = len(psi_0)

    rho_total = np.zeros((dim_total, dim_total))

    for p, psi_AB in components:
        # 2. Normalize State Vector
        psi_AB = normalize_vector(psi_AB)

        # Create global density matrix term
        rho_term = outer(psi_AB)

        # Not in place, complex vectors make the sum complex
        rho_total = rho_total + p * rho_term

    # Apply permutation if requested
    if reorder_indices is not None:
        if len(reorder_indices) != dim_total:
            raise ValueError(
                f"Permutation order length ({len(reorder_indices)}) "
                f"must match matrix dimension ({dim_total})."
            )
        # Apply np.ix_ to reorder rows and columns simultaneously
        rho_total = rho_total[np.ix_(reorder_indices, reorder_indices)]

    return rho_total


def change_basis(rho, direction="to_molecular"):
    """Convert a 16x16 two-orbital density matrix between the tensor-product (computational) basis and the particle-number (molecular) basis.

    Parameters
    ----------
    rho : numpy.ndarray
        Density matrix of shape (16, 16).
    direction : str {"to_molecular", "to_computational"}
        Target basis.

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        If ``direction`` is not valid.

    Examples
    --------
    >>> from sunrise.orbital_correlation.density_matrix_utils import change_basis
    >>> sigma = change_basis(sigma, "to_molecular")
    """
    MOLECULAR_PERM_ORDER = [0, 1, 4, 2, 8, 5, 3, 6, 9, 12, 10, 7, 13, 11, 14, 15]
    if direction == "to_molecular":
        idx = MOLECULAR_PERM_ORDER
    elif direction == "to_computational":
        idx = np.argsort(MOLECULAR_PERM_ORDER).tolist()
    else:
        raise ValueError("Direction must be 'to_molecular' or 'to_computational'")

    # Apply permutation to both rows and columns
    return rho[np.ix_(idx, idx)]


def get_reduced_states(rho, d_A, d_B):
    """Return the reduced density matrices (rho_A, rho_B) of a bipartite state.

    Parameters
    ----------
    rho : numpy.ndarray
        Density matrix of dimension :math:`d_A d_B`.
    d_A, d_B : int
        Dimensions of the two subsystems.
    """
    # Reshape to (dim_A, dim_B, dim_A, dim_B)
    rho_tensor = rho.reshape(d_A, d_B, d_A, d_B)
    rho_A = np.trace(rho_tensor, axis1=1, axis2=3)
    rho_B = np.trace(rho_tensor, axis1=0, axis2=2)
    return rho_A, rho_B


def is_entangled_ppt(rho, d_A, d_B, tol=1e-9):
    """Return True if the state is entangled according to the Peres-Horodecki (partial transpose) criterion.

    The state is flagged when the partially transposed matrix has an eigenvalue below ``-tol``.

    Parameters
    ----------
    rho : numpy.ndarray
        Density matrix of the bipartite system, shape ``(d_A * d_B, d_A * d_B)``.
    d_A, d_B : int
        Dimensions of the two subsystems.
    tol : float, optional
        Tolerance for negative eigenvalues. Default is 1e-9.
    """
    # Transpose B indices (1 and 3)
    rho_tensor = rho.reshape(d_A, d_B, d_A, d_B)
    rho_pt = rho_tensor.transpose(0, 3, 2, 1).reshape(d_A * d_B, d_A * d_B)
    min_eig = np.linalg.eigvalsh(rho_pt).min()
    return min_eig < -tol


def classify_7_categories(rho, tol=1e-7):
    """Classify a bipartite state, split in two equal halves, into one of seven categories.

    The categories are pure product, pure entangled, mixed entangled, mixed product,
    classically correlated, classical-quantum and discordant (separable but quantum).

    Parameters
    ----------
    rho : array_like
        Density matrix of dimension :math:`d^2`.
    tol : float
        Tolerance of the purity, product and commutation tests.

    Returns
    -------
    str
        Name of the category.
    """
    rho = np.array(rho)
    dim = rho.shape[0]
    # Assume equal partition for molecular orbitals (e.g., 4x4 -> 2x2, 16x16 -> 4x4)
    d = int(np.sqrt(dim))

    # 1. Purity Check
    purity = np.trace(rho @ rho).real
    is_pure = np.abs(purity - 1.0) < tol

    rho_A, rho_B = get_reduced_states(rho, d, d)

    # --- BRANCH: PURE STATES ---
    if is_pure:
        # Check if subsystem is pure (Trace(rho_A^2) == 1)
        purity_A = np.trace(rho_A @ rho_A).real
        if np.abs(purity_A - 1.0) < tol:
            return "Pure Product State (Uncorrelated)"
        else:
            return "Pure Entangled State"

    # --- BRANCH: MIXED STATES ---
    else:
        # Check Entanglement
        if is_entangled_ppt(rho, d, d, tol):
            return "Mixed Entangled State"

        # If Separable:
        # Check for Product State (Uncorrelated)
        rho_product = np.kron(rho_A, rho_B)
        if np.linalg.norm(rho - rho_product) < tol:
            return "Mixed Product State (Uncorrelated Noise)"

        # Check Commutativity for Classical/Quantum correlations
        # [rho, rho_A x I]
        term_A = np.kron(rho_A, np.eye(d))
        comm_A = np.linalg.norm(rho @ term_A - term_A @ rho) < tol

        # [rho, I x rho_B]
        term_B = np.kron(np.eye(d), rho_B)
        comm_B = np.linalg.norm(rho @ term_B - term_B @ rho) < tol

        if comm_A and comm_B:
            return "Classically Correlated Separable State (CC)"
        elif comm_A or comm_B:
            return "Classical-Quantum State (CQ)"
        else:
            return "Discordant State (Separable but Quantum)"


def classify_hierarchy(rho, tol=1e-7):
    """Classify a bipartite state, split in two equal halves, in the nested sets entangled > D_sep > D_cl > D_0.

    D_0 are product states, D_cl classically correlated states, D_sep separable states.

    Parameters
    ----------
    rho : array_like
        Density matrix of dimension :math:`d^2`.
    tol : float
        Tolerance of the product and commutation tests.

    Returns
    -------
    str
        Name of the smallest set containing the state, or "Entangled (Outside D_sep)".
    """
    rho = np.array(rho)
    d = int(np.sqrt(rho.shape[0]))

    rho_A, rho_B = get_reduced_states(rho, d, d)

    # 1. Check Entanglement (Outside D_sep)
    # The Gray Zone
    if is_entangled_ppt(rho, d, d, tol):
        return "Entangled (Outside D_sep)"

    # 2. Check Uncorrelated (D_0) - The Core
    # The Black Line
    rho_product = np.kron(rho_A, rho_B)
    if np.linalg.norm(rho - rho_product) < tol:
        return "D_0 (Uncorrelated / Product)"

    # 3. Check Classically Correlated (D_cl) - The Red Zone
    # Definition: Diagonal in the product basis of its marginals.
    # Mathematical test: Commutes with local reduced states.
    term_A = np.kron(rho_A, np.eye(d))
    term_B = np.kron(np.eye(d), rho_B)

    comm_A = np.linalg.norm(rho @ term_A - term_A @ rho) < tol
    comm_B = np.linalg.norm(rho @ term_B - term_B @ rho) < tol

    if comm_A and comm_B:
        return "D_cl (Classically Correlated - Red Zone)"

    # 4. Separable but Quantum (D_sep \ D_cl) - The Blue Zone
    return "D_sep (Separable with Quantum Discord - Blue Zone)"
