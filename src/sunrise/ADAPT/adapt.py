# Generalized Adaptive Solvers
# as described in Kottmann, Anand, Aspuru-Guzik: https://doi.org/10.1039/D0SC06627C
"""Adaptive (ADAPT) variational solver for all sunrise molecules (qubit, fermionic and hybrid), with operator pools and objective factories. Based on Kottmann, Anand, Aspuru-Guzik, https://doi.org/10.1039/D0SC06627C."""

from __future__ import annotations

import dataclasses
import warnings
from itertools import combinations

import numpy
from openfermion.ops.operators.fermion_operator import FermionOperator
from tequila import (
    ExpectationValue,
    QCircuit,
    TequilaException,
    TequilaWarning,
    paulis,
)
from tequila.apps.adapt import AdaptPoolBase
from tequila.apps.adapt.adapt import AdaptParameters

from sunrise import (
    FCircuit,
    grad,
    minimize,
    simulate,
)
from sunrise.expval import Braket, Fidelity
from sunrise.molecules import MoleculeFromSunrise
from sunrise.molecules.fermionic_base import FermionicBase


class ObjectiveFactoryBase:
    """Create the energy objective <H> of the circuit ``Upre + U + Upost`` for the Adapt solver.

    ``U`` is the circuit that is built adaptively.

    Parameters
    ----------
    H : FermionOperator or QubitHamiltonian or str, optional
        Hamiltonian: a FermionOperator for fermionic molecules, a QubitHamiltonian for qubit and
        hybrid molecules. For fermionic molecules the strings ``"H"`` (molecular Hamiltonian)
        and ``"HCB"`` (hard-core boson Hamiltonian) are accepted.
    Upre : QCircuit or FCircuit, optional
        Circuit applied before ``U`` (typically the reference state). Default is empty.
    Upost : QCircuit or FCircuit, optional
        Circuit applied after ``U``. Default is empty. Must be of the same type as ``Upre``.
    molecule : QuantumChemistryBase or FermionicBase or HybridBase, optional
        Molecule used to evaluate fermionic objectives.
    """

    H: FermionOperator = None

    def __init__(self, H=None, Upre=None, Upost=None, molecule=None, *args, **kwargs):
        if Upre is not None and Upost is not None:
            assert type(Upre) == type(Upost), TypeError(
                f"Circuits of type {type(Upre)} can't be mixed with {type(Upost)}"
            )
        if (
            molecule is not None
            and isinstance(molecule, FermionicBase)
            and (isinstance(Upre, QCircuit) or isinstance(Upost, QCircuit))
        ):
            molecule = MoleculeFromSunrise(
                mol=molecule, transformation="reordered-jordan-wigner"
            )
            if H == "H":
                H = molecule.make_hamiltonian()
            elif H == "HCB":
                H = molecule.make_hardcore_boson_hamiltonian()
            elif isinstance(H, FermionOperator):
                H = molecule.transformation(H)
        self.ferm = (
            isinstance(molecule, FermionicBase)
            or isinstance(Upre, FCircuit)
            or isinstance(Upost, FCircuit)
        )
        if Upre is None:
            Upre = FCircuit() if self.ferm else QCircuit()
        if Upost is None:
            Upost = FCircuit() if self.ferm else QCircuit()
        self.H = H
        if Upre is not None:
            self.Upre = Upre
        else:
            self.Upre = molecule.prepare_reference()
        if Upost is not None:
            self.Upost = Upost
        self.molecule = molecule

    def __call__(self, U, screening=False, *args, **kwargs):
        """Return the objective for the adaptive circuit ``U``.

        Parameters
        ----------
        U : QCircuit or FCircuit
            Adaptive part of the circuit; must be an ``FCircuit`` in the fermionic case.
        screening : bool, optional
            True when called during gradient screening. Not used here.

        Returns
        -------
        tq.Objective
        """
        if self.ferm:
            assert isinstance(U, FCircuit), (
                f"FCircuit expected due to the solver initialization but {type(U)} received."
            )
            return Braket(
                ket=self.Upre + U + self.Upost, operator=self.H, mol=self.molecule
            )
        else:
            return ExpectationValue(
                *args, H=self.H, U=self.Upre + U + self.Upost, **kwargs
            )

    def grad_objective(self, *args, **kwargs):
        """Return the objective used for gradients; identical to calling the factory."""
        return self(*args, **kwargs)

    def __str__(self):
        return f"{type(self).__name__}"


class Adapt:
    """Adaptive solver: grows a circuit by repeatedly adding the pool operator with the largest energy gradient.

    At each iteration all pool operators are screened (gradient at zero angle), the best
    ``batch_size`` ones are appended to the circuit and all variables are optimized.
    The loop stops at the convergence thresholds of ``AdaptParameters`` or at ``maxiter``.

    Parameters
    ----------
    operator_pool : AdaptPoolBase
        Pool of generators, e.g. ``MolecularPool``.
    H : FermionOperator or QubitHamiltonian or str, optional
        Hamiltonian, passed to ``ObjectiveFactoryBase`` (not needed with a custom ``objective_factory``).
    objective_factory : callable, optional
        Custom objective factory, e.g. ``ObjectiveFactorySequentialExcitedState`` for excited
        states (see ``tests/test_adapt.py``). Default is ``ObjectiveFactoryBase``.
    backend : str, optional
        Backend for simulation, e.g. ``"spex"`` or a tequila backend.
    molecule : QuantumChemistryBase or FermionicBase or HybridBase, optional
        Molecule; taken from the objective factory or the pool if not given.
    **kwargs
        ``Upre`` and ``Upost`` for the default objective factory, plus any field of
        ``tequila.apps.adapt.AdaptParameters`` (e.g. ``maxiter``, ``batch_size``,
        ``optimizer_args``, ``silent``). See tequila's Adapt and the online tutorials
        (https://github.com/tequilahub/tequila-tutorials) for details.

    References
    ----------
    H. R. Grimsley, S. E. Economou, E. Barnes and N. J. Mayhall, Nat. Commun. 10, 3007 (2019),
    doi:10.1038/s41467-019-10988-2 (ADAPT-VQE).
    J. S. Kottmann, A. Anand and A. Aspuru-Guzik, Chem. Sci. 12, 3497 (2021),
    doi:10.1039/D0SC06627C (generalized adaptive solvers implemented here).

    Examples
    --------
    >>> pool = sun.ADAPT.MolecularPool(molecule=mol, indices="UpCCSD")
    >>> solver = sun.ADAPT.Adapt(operator_pool=pool, backend="spex", molecule=mol)
    >>> result = solver()
    >>> result.energy, result.U
    """

    operator_pool: AdaptPoolBase = None
    objective_factory = None
    parameters: AdaptParameters = AdaptParameters()

    def make_objective(self, U, variables=None, *args, **kwargs):
        """Create the objective for the circuit ``U`` using the objective factory.

        Parameters
        ----------
        U : tq.QCircuit or FCircuit
            Circuit built so far.
        variables : dict, optional
            Values of the variables of ``U``.
        """
        return self.objective_factory(
            *args,
            U=U,
            variables=variables,
            molecule=self.molecule,
            **{**self.parameters.compile_args, **kwargs},
        )

    def __init__(
        self,
        operator_pool,
        H=None,
        objective_factory=None,
        backend=None,
        molecule=None,
        *args,
        **kwargs,
    ):
        self.operator_pool = operator_pool
        self.backend = backend
        self.molecule = molecule
        if molecule is None:
            if objective_factory is not None and hasattr(objective_factory, "molecule"):
                self.molecule = getattr(objective_factory, "molecule", None)
            elif operator_pool is not None and hasattr(operator_pool, "molecule"):
                self.molecule = getattr(operator_pool, "molecule", None)
        if objective_factory is None:
            self.objective_factory = ObjectiveFactoryBase(
                H, *args, molecule=self.molecule, **kwargs
            )
        else:
            self.objective_factory = objective_factory
        filtered = {k: v for k, v in kwargs.items() if k in self.parameters.__dict__}
        self.parameters = AdaptParameters(*args, **filtered)
        if (
            self.parameters.silent
            and self.parameters.optimizer_args is not None
            and "silent" not in self.parameters.optimizer_args
        ):
            self.parameters.optimizer_args["silent"] = True

    def _has_upre(self):
        """Return True if the objective factory's ``Upre`` already prepares a reference state."""
        Upre = getattr(self.objective_factory, "Upre", None)
        if Upre is None:
            return False
        return len(Upre.gates) > 0 or getattr(Upre, "initial_state", None) is not None

    def __call__(
        self,
        static_variables=None,
        mp_pool=None,
        label=None,
        variables=None,
        *args,
        **kwargs,
    ):
        """Run the adaptive procedure.

        Parameters
        ----------
        static_variables : dict, optional
            Variables kept fixed and not optimized.
        mp_pool : multiprocessing.Pool, optional
            Pool used to screen the operator pool in parallel.
        label : optional
            Label added to the variable names of each added operator, as ``(iteration, label)``.
        variables : dict, optional
            Initial values of variables.
        **kwargs
            ``U`` (starting circuit) or ``initial_state`` can be given. By default the
            reference of ``Upre`` (or of the pool) is used.

        Returns
        -------
        AdaptReturn
            Dataclass with fields ``U`` (final circuit), ``variables`` (optimized values),
            ``energy``, ``histories`` (one optimizer history per iteration), ``objective_factory``,
            ``screening_cycles``, ``objective_expval_evaluations`` and ``gradient_expval_evaluations``.
        """
        if not self.parameters.silent:
            print("Starting Adaptive Solver")
            print(self)

        # count resources
        screening_cycles = 0
        objective_expval_evaluations = 0
        gradient_expval_evaluations = 0
        histories = []

        if static_variables is None:
            static_variables = {}

        if variables is None:
            variables = {**static_variables}
        else:
            variables = {**variables, **static_variables}

        U = FCircuit()  # NOTE if U QCircuit this inizialization will be overriden
        if "U" in kwargs:
            U = kwargs["U"]
            kwargs.pop("U")
        elif "initial_state" in kwargs:
            U.initial_state = kwargs["initial_state"]
            kwargs.pop("initial_state")
        elif self._has_upre():
            # Upre already prepares the reference, starting from it again would apply it twice
            U = type(self.objective_factory.Upre)()
        elif hasattr(self.operator_pool, "initialize_circuit"):
            U = self.operator_pool.initialize_circuit()
        initial_objective = self.make_objective(U, variables=variables)
        for k in initial_objective.extract_variables():
            if k not in variables:
                warnings.warn(
                    f"variable {k} of initial objective not given, setting to 0.0 and activate optimization",
                    TequilaWarning,
                )
                variables[k] = 0.0

        if len(initial_objective.extract_variables()) > 0:
            active_variables = [k for k in variables if k not in static_variables]
            if len(active_variables) > 0:
                if not self.parameters.silent:
                    print("initial optimization")
                margs = {"initial_values": variables}
                margs = {
                    **margs,
                    **self.parameters.compile_args,
                    **self.parameters.optimizer_args,
                }
                result = minimize(
                    objective=initial_objective,
                    variables=active_variables,
                    backend=self.backend,
                    **margs,
                )

                variables = result.variables
        energy = simulate(initial_objective, variables=variables, backend=self.backend)
        for iter in range(self.parameters.maxiter):
            current_label = (iter, 0)
            if label is not None:
                current_label = (iter, label)

            gradients = self.screen_gradients(U=U, variables=variables, mp_pool=mp_pool)
            grad_values = numpy.asarray(list(gradients.values()))
            max_grad = max(grad_values)
            grad_norm = numpy.linalg.norm(grad_values)

            if grad_norm < self.parameters.gradient_convergence:
                if not self.parameters.silent:
                    print(
                        f"pool gradient norm is {grad_norm:+2.8f}, convergence criterion met"
                    )
                break
            if numpy.abs(max_grad) < self.parameters.max_gradient_convergence:
                if not self.parameters.silent:
                    print(
                        f"max pool gradient is {max_grad:+2.8f}, convergence criterion |max(grad)|<{self.parameters.max_gradient_convergence} met"
                    )
                break

            batch_size = self.parameters.batch_size

            # detect degeneracies
            degeneracies = [
                k
                for k in range(batch_size, len(grad_values))
                if numpy.isclose(
                    grad_values[batch_size - 1],
                    grad_values[k],
                    rtol=self.parameters.degeneracy_threshold,
                )
            ]

            if len(degeneracies) > 0:
                batch_size += len(degeneracies)
                if not self.parameters.silent:
                    print(
                        f"detected degeneracies: increasing batch size temporarily from {self.parameters.batch_size} to {batch_size}"
                    )

            op_names = []
            for count, k in enumerate(gradients, start=1):
                Ux = self.operator_pool.make_unitary(k, label=current_label)
                U += Ux
                op_names.append(Ux.extract_variables())
                if count >= batch_size:
                    break
            variables = {
                **variables,
                **{k: 0.0 for k in U.extract_variables() if k not in variables},
            }
            active_variables = [k for k in variables if k not in static_variables]

            objective = self.make_objective(U, variables=variables)
            margs = {"initial_values": variables}
            margs = {
                **margs,
                **self.parameters.compile_args,
                **self.parameters.optimizer_args,
            }
            result = minimize(
                objective=objective,
                variables=active_variables,
                backend=self.backend,
                **margs,
            )

            niter = len(result.history.energies)
            diff = energy - result.energy
            energy = result.energy
            variables = result.variables

            if not self.parameters.silent:
                print("-------------------------------------")
                print(f"Finished iteration {iter}")
                print("added ", op_names)
                print(f"current energy : {energy:+2.8f}")
                print(f"difference     : {diff:+2.8f}")
                print(f"grad_norm      : {grad_norm:+2.8f}")
                print(f"max_grad       : {max_grad:+2.8f}")
                print(f"ops in circuis : {len(U.gates)}")
                print(f"optimizer      : {self.parameters.optimizer_args['method']}")
                print(f"opt-iterations : {niter}")

            screening_cycles += 1
            mini_iter = len(result.history.extract_energies())
            gradient_expval = sum(
                [v.count_expectationvalues() for k, v in grad(objective).items()]
            )
            # objective_expval_evaluations += mini_iter * objective.count_expectationvalues()
            gradient_expval_evaluations += mini_iter * gradient_expval
            histories.append(result.history)

            if (
                self.parameters.energy_convergence is not None
                and numpy.abs(diff) < self.parameters.energy_convergence
            ):
                if not self.parameters.silent:
                    print(
                        f"energy difference is {diff:+2.8f}, convergence criterion met"
                    )
                break

            if iter == self.parameters.maxiter - 1:
                if not self.parameters.silent:
                    print("reached maximum number of iterations")
                break

        @dataclasses.dataclass
        class AdaptReturn:
            """Result of ``Adapt.__call__``."""

            U: QCircuit | FCircuit = None
            objective_factory: ObjectiveFactoryBase = None
            variables: dict = None
            energy: float = None
            histories: list = None
            screening_cycles: int = None
            objective_expval_evaluations: int = None
            gradient_expval_evaluations: int = None

        return AdaptReturn(
            U=U,
            variables=variables,
            objective_factory=self.objective_factory,
            energy=energy,
            histories=histories,
            screening_cycles=screening_cycles,
            objective_expval_evaluations=objective_expval_evaluations,
            gradient_expval_evaluations=gradient_expval_evaluations,
        )

    def screen_gradients(self, U, variables, mp_pool=None):
        """Compute the gradient of every pool operator at zero angle.

        Parameters
        ----------
        U : QCircuit or FCircuit
            Current circuit.
        variables : dict
            Current variable values.
        mp_pool : multiprocessing.Pool, optional
            Pool for parallel evaluation.

        Returns
        -------
        dict
            ``{pool index: abs gradient}`` sorted by decreasing gradient.
        """
        args = []
        for k in self.operator_pool:
            arg = {}
            arg["k"] = k
            arg["variables"] = variables
            arg["U"] = U
            args.append(arg)

        if mp_pool is None:
            dEs = [self.do_screening(arg) for arg in args]
        else:
            if not self.parameters.silent:
                print(f"screen with {mp_pool._processes} workers")
            dEs = mp_pool.map(self.do_screening, args)
        dEs = dict(sorted(dEs, reverse=True, key=lambda x: numpy.fabs(x[1])))
        return dEs

    def do_screening(self, arg):
        """Return ``(pool index, summed absolute gradient)`` for the operator ``arg['k']`` appended to ``arg['U']``."""
        Ux = self.operator_pool.make_unitary(k=arg["k"], label="tmp")
        Utmp = arg["U"] + Ux
        variables = {**arg["variables"]}
        objective = self.make_objective(Utmp, screening=True, variables=variables)

        dEs = []
        for k in Ux.extract_variables():
            variables[k] = 0.0
            dEs.append(grad(objective, k))
        gradients = [
            numpy.abs(
                simulate(
                    objective=dE,
                    variables=variables,
                    **self.parameters.compile_args,
                    backend=self.backend,
                )
            )
            for dE in dEs
        ]
        return arg["k"], sum(gradients)

    def __str__(self):
        result = str(self.parameters)
        result += str("{:30} : {}\n".format("operator pool: ", self.operator_pool))
        result += str(
            "{:30} : {}\n".format("objective factory : ", self.objective_factory)
        )
        return result


class MolecularPool(AdaptPoolBase):
    """Operator pool of UCC-type excitations for a molecule.

    Parameters
    ----------
    molecule : QuantumChemistryBase or FermionicBase or HybridBase
        Sunrise molecule. For hybrid molecules only excitations allowed by the encoding are used:
        singles (and the unpaired doubles built from them) only between orbitals marked ``"F"``,
        paired doubles between all orbitals.
    indices : str or list
        Either a list of excitations in spin orbital indices, e.g.
        ``[[(0, 2), (1, 3)], [(0, 2)], [(1, 3)]]``, or the name of a predefined pool built from
        the letters ``U``, ``p`` (paired doubles), ``CC``, ``G`` (generalized), ``S``, ``D``
        (e.g. ``"UpCCSD"``, ``"UpCCD"``, ``"UCCGSD"``, ``"UpCCGSD"``).

    Raises
    ------
    TequilaException
        If ``indices`` is a string that is not a UCC pool name.

    Examples
    --------
    >>> pool = sun.ADAPT.MolecularPool(molecule=mol, indices="UpCCSD")
    >>> solver = sun.ADAPT.Adapt(operator_pool=pool, backend="spex", molecule=mol)
    """

    def __init__(self, molecule, indices: str):
        self.molecule = molecule
        self.is_hybrid = hasattr(molecule, "select")

        if isinstance(indices, str):
            if "CC" not in indices.upper():
                raise TequilaException(
                    f"Pool of type {indices} not yet supported.\nCreate your own by passing the initialized indices"
                )

            generalized = "G" in indices.upper()
            paired = "P" in indices.upper()
            singles = "S" in indices.upper()
            doubles = "D" in indices.upper()

            indices = []
            if doubles:
                indices += self.make_indices_doubles(
                    generalized=generalized, paired=paired
                )
            if singles:
                indices += self.make_indices_singles(generalized=generalized)

        indices = [tuple(k) for k in indices]
        super().__init__(generators=indices)

    def make_indices_singles(self, generalized=False):
        """Return the single excitations (spin orbital pairs, one per spin).

        Parameters
        ----------
        generalized : bool, optional
            Include all orbital pairs instead of only occupied to virtual. Default is False.

        Returns
        -------
        list
        """
        indices = []
        for p in range(self.molecule.n_electrons // 2):
            for q in range(self.molecule.n_electrons // 2, self.molecule.n_orbitals):
                if self.is_hybrid:
                    if (
                        self.molecule.select[p] == "F"
                        and self.molecule.select[q] == "F"
                    ):
                        indices.append([(2 * p, 2 * q)])
                        indices.append([(2 * p + 1, 2 * q + 1)])
                else:
                    indices.append([(2 * p, 2 * q)])
                    indices.append([(2 * p + 1, 2 * q + 1)])
        if not generalized:
            return indices

        for p in range(self.molecule.n_orbitals):
            for q in range(p + 1, self.molecule.n_orbitals):
                if self.is_hybrid:
                    if (
                        self.molecule.select[p] == "F"
                        and self.molecule.select[q] == "F"
                    ):
                        if [(2 * p, 2 * q)] in indices:
                            continue
                        indices.append([(2 * p, 2 * q)])
                        indices.append([(2 * p + 1, 2 * q + 1)])
                else:
                    if [(2 * p, 2 * q)] in indices:
                        continue
                    indices.append([(2 * p, 2 * q)])
                    indices.append([(2 * p + 1, 2 * q + 1)])
        return self.sort_and_filter_unique_indices(indices)

    def make_indices_doubles(self, generalized=False, paired=True):
        """Return the double excitations.

        Parameters
        ----------
        generalized : bool, optional
            Include all orbital pairs instead of only occupied to virtual. Default is False.
        paired : bool, optional
            Only paired doubles ``[(2p, 2q), (2p+1, 2q+1)]``. If False, all combinations of
            two singles are added. Default is True.

        Returns
        -------
        list
        """
        indices = []
        for p in range(self.molecule.n_electrons // 2):
            for q in range(self.molecule.n_electrons // 2, self.molecule.n_orbitals):
                indices.append([(2 * p, 2 * q), (2 * p + 1, 2 * q + 1)])

        if paired and not generalized:
            return indices

        if generalized:
            for p in range(self.molecule.n_orbitals):
                for q in range(p + 1, self.molecule.n_orbitals):
                    idx = [(2 * p, 2 * q), (2 * p + 1, 2 * q + 1)]
                    if idx in indices:
                        continue
                    indices.append(idx)

        if not paired:
            indices += self.make_indices_doubles_all(generalized=generalized)

        return self.sort_and_filter_unique_indices(indices)

    def make_indices_doubles_all(self, generalized=False):
        """Return all double excitations built from combinations of two single excitations.

        Parameters
        ----------
        generalized : bool, optional
            Use generalized singles (all orbital pairs, not only occupied to virtual), combined in
            both relative directions. Default is False.

        Returns
        -------
        list
        """
        singles = self.make_indices_singles(generalized=generalized)
        unwrapped = [x[0] for x in singles]
        # now make all combinations of singles
        indices = [x for x in combinations(unwrapped, 2)]
        if generalized:
            # the singles are stored as (p, q) with p<q, (q, p) gives other doubles
            indices += [(x, y[::-1]) for x, y in indices]
        if self.is_hybrid:
            indices = [x for x in indices if self.molecule.verify_excitation(x)]
        return self.sort_and_filter_unique_indices(indices)

    def sort_and_filter_unique_indices(self, indices):
        """Return the excitations in a canonical order, without repetitions or orbitals appearing twice.

        Excitations that connect the same two sets of orbitals ``{p, ...}`` and ``{q, ...}`` have the
        same generator up to the sign, only one of them is kept.

        Parameters
        ----------
        indices : list
            Excitations, each a tuple of ``(p, q)`` pairs.

        Returns
        -------
        list
        """
        sorted_indices = []
        for idx in indices:
            # avoid having orbitals show up multiple times in excitatin strings
            idx = tuple(
                [
                    pair
                    for pair in idx
                    if sum([1 for pair2 in idx if pair[0] in pair2 or pair[1] in pair2])
                    == 1
                ]
            )
            if len(idx) == 0:
                continue
            # sort both sets (by spin first, so the pairs conserve it), smaller set first
            idx = zip(*sorted(sorted(x, key=lambda i: (i % 2, i)) for x in zip(*idx)))
            idx = tuple(
                sorted(idx, key=lambda x: x[0])
            )  # sort pairs by first entry (a<c)
            sorted_indices.append(idx)
        return list(set(sorted_indices))

    def make_unitary(self, k, label):
        """Return the excitation gate of pool element ``k`` with variable ``(generator, label)``.

        Parameters
        ----------
        k : int
            Index of the pool element.
        label : optional
            Label for the variable name.
        """
        return self.molecule.make_excitation_gate(
            indices=self.generators[k],
            angle=(self.generators[k], label),
        )

    def initialize_circuit(self):
        """Return the reference-state circuit of the molecule."""
        return self.molecule.prepare_reference()


class PseudoSingletMolecularPool(MolecularPool):
    """Pool where alpha and beta single excitations share one angle.

    Each element is the spin-adapted pair of single excitations ``(2p, 2q)`` and ``(2p+1, 2q+1)``
    (or a double excitation). Parameters are the same as for ``MolecularPool``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        indices = []
        for idx in self.generators:
            if len(idx) == 1:
                if self.is_hybrid and not (
                    self.molecule.select[idx[0][0] // 2] == "F"
                    and self.molecule.select[idx[0][1] // 2] == "F"
                ):
                    continue
                combined = (
                    ((idx[0][0] // 2 * 2, idx[0][1] // 2 * 2)),
                    ((idx[0][0] // 2 * 2 + 1, idx[0][1] // 2 * 2 + 1)),
                )
                if combined not in indices:
                    indices.append(combined)
            else:
                indices.append((idx,))

        self.generators = list(set(indices))

    def make_unitary(self, k, label):
        """Return the circuit of pool element ``k``, all its excitations sharing one variable.

        Parameters
        ----------
        k : int
            Index of the pool element.
        label : hashable
            Label added to the variable name.
        """
        if isinstance(self.molecule, FermionicBase):
            U = FCircuit()
        else:
            U = QCircuit()
        for idx in self.generators[k]:
            combined_variable = self.generators[k][0]
            U += self.molecule.make_excitation_gate(
                indices=idx, angle=(combined_variable, label)
            )
        return U


class ObjectiveFactorySequentialExcitedState(ObjectiveFactoryBase):
    """Objective for excited states: energy plus weighted overlaps with previously found states.

    The objective is ``<H> + sum_i |factors[i]| * |<circuits[i]|U>|^2``, which pushes the state
    away from the earlier ones.

    Parameters
    ----------
    H : FermionOperator or QubitHamiltonian or str
        Hamiltonian: a FermionOperator for fermionic molecules, a QubitHamiltonian for qubit and
        hybrid molecules.
    circuits : list
        Adaptive circuits of the previously optimized states (without ``Upre``/``Upost``).
    factors : list of float
        Penalty weight of each previous state.
    **kwargs
        Passed to ``ObjectiveFactoryBase`` (``Upre``, ``Upost``, ``molecule``).

    References
    ----------
    J. S. Kottmann, A. Anand and A. Aspuru-Guzik, Chem. Sci. 12, 3497 (2021), doi:10.1039/D0SC06627C.

    Examples
    --------
    >>> factory = sun.ADAPT.ObjectiveFactorySequentialExcitedState(Upre=Upre, H=H, circuits=circuits, factors=[100.0] * len(circuits))
    """

    def __init__(self, H, circuits: list, factors: list, *args, **kwargs):
        self.circuits = circuits
        self.factors = factors
        super().__init__(*args, H=H, **kwargs)

    def __call__(self, U, *args, **kwargs):
        circuit = self.Upre + U + self.Upost
        ferm = isinstance(circuit, FCircuit)
        if ferm:
            objective = Braket(ket=circuit, operator=self.H, mol=self.molecule)
        else:
            objective = ExpectationValue(H=self.H, U=circuit)
        Qp = paulis.Qp(U.qubits)
        # get all overlaps
        for i, Ux in enumerate(self.circuits):
            # previous states share Upre/Upost, the stored circuits only hold the adaptive part
            Ux = self.Upre + Ux + self.Upost
            if ferm:
                S2 = Fidelity(ket=circuit, bra=Ux, mol=self.molecule)
            else:
                S2 = ExpectationValue(H=Qp, U=circuit + Ux.dagger())
            objective += numpy.abs(self.factors[i]) * S2
        return objective


def run_molecular_adapt(
    molecule,
    operator_pool: str | None = None,
    Upre=None,
    Upost=None,
    backend=None,
    *args,
    **kwargs,
):
    """Run the Adapt solver on a molecule with a predefined pool.

    Parameters
    ----------
    molecule : QuantumChemistryBase or FermionicBase or HybridBase
        Sunrise molecule.
    operator_pool : str or AdaptPoolBase, optional
        Pool name such as ``"UpCCSD"`` (see ``MolecularPool``) or a pool object. Default is ``"UCCGSD"``.
    Upre : QCircuit or FCircuit, optional
        Circuit applied before the adaptive part. Default is the molecule's reference state.
    Upost : QCircuit or FCircuit, optional
        Circuit applied after the adaptive part.
    backend : str, optional
        Simulation backend.
    **kwargs
        Passed to ``Adapt``.

    Returns
    -------
    AdaptReturn
        See ``Adapt.__call__``.
    """
    if operator_pool is None:
        operator_pool = "UCCGSD"

    # auto-detect if we have an molecular pool
    # initialized by keyword
    # e.g. U(p)CC(G)(S)(D)
    ucc_signals = ["u", "cc", "s", "d", "g"]
    if hasattr(operator_pool, "lower") and any(
        s in operator_pool.lower() for s in ucc_signals
    ):
        operator_pool = MolecularPool(molecule=molecule, indices=operator_pool)

    if Upre is None:
        Upre = molecule.prepare_reference()

    if isinstance(molecule, FermionicBase):
        H = "H"
    else:
        H = molecule.make_hamiltonian()

    solver = Adapt(
        *args,
        operator_pool=operator_pool,
        Upre=Upre,
        Upost=Upost,
        H=H,
        backend=backend,
        **kwargs,
    )

    result = solver()

    return result
