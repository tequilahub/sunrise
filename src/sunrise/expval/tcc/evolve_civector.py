"""Civector-based energy and gradient routines, extending tencirchem's evolve_civector to handle a bra different from the ket."""

from __future__ import annotations

import tensorcircuit as tc
from tencirchem.static.evolve_civector import *
from tencirchem.static.evolve_civector import (
    _get_gradients_civector,
    _get_gradients_civector_nocache,
)
from tequila import grad, simulate
from tequila.objective.objective import FixedVariable, Objective, Variable


def get_expval_and_grad_civector(
    angles,
    hamiltonian,
    n_qubits,
    n_elec_s,
    total_variables,
    params,
    ex_ops: Tuple,
    mode: str = "fermion",
    init_state=None,
    params_bra=None,
    ex_ops_bra: Tuple | None = None,
    init_state_bra=None,
):
    # Fist check bra
    """Return the expectation value, its gradient and the bra-ket overlap using the cached civector engine.

    Parameters
    ----------
    angles : array_like
        Values of ``total_variables`` (tcc angles).
    hamiltonian : callable
        Operator applied to the states.
    n_qubits : int
        Number of spin orbitals.
    n_elec_s : int or tuple of int
        Number of electrons (per spin).
    total_variables : list of Variable
        All variables, in the order of ``angles``.
    params : list
        Gate parameters of the ket (Variables, Objectives or numbers).
    ex_ops : tuple
        Excitation operators of the ket.
    mode : str
        Fermion encoding mode of tencirchem. Default is "fermion".
    init_state : array_like, optional
        Initial ket state.
    params_bra, ex_ops_bra, init_state_bra : optional
        Same as the ket quantities, for the bra. Default is the ket ones.

    Returns
    -------
    tuple
        (<bra|H|ket>, gradient, <bra|ket>).
    """
    if ex_ops_bra is None:
        ex_ops_bra = ex_ops
    if params_bra is None:
        params_bra = params
    if init_state_bra is None:
        init_state_bra = init_state
    # We receive list [x0,x1,...] refering to the total variables
    assert len(angles) == len(total_variables)
    # Then we create {v0:x0,v1:x1,...}
    dangles = {total_variables[i].name: angles[i] for i in range(len(angles))}
    # To build the CIVector we need the already maped params
    pa = []
    for p in params:
        pa.append(map_variables(p, dangles))
    pa_bra = []
    for p in params_bra:
        pa_bra.append(map_variables(p, dangles))
    map_params = tc.backend.numpy(tc.backend.convert_to_tensor(pa).astype(tc.rdtypestr))
    map_params_bra = tc.backend.numpy(
        tc.backend.convert_to_tensor(pa_bra).astype(tc.rdtypestr)
    )
    ket = get_civector(
        map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode, init_state
    )
    bra = get_civector(
        map_params_bra,
        n_qubits,
        n_elec_s,
        ex_ops_bra,
        [*range(len(ex_ops_bra))],
        mode,
        init_state_bra,
    )

    # Compute Hvects and energy
    hbra = tc.backend.numpy(apply_op(hamiltonian, bra))
    hket = tc.backend.numpy(apply_op(hamiltonian, ket))
    energy = hbra @ ket
    # We got the gradient with respect to each ex_op, since assumed each ex_ops has different theta
    # already cached
    op_tensors = get_operator_tensors(n_qubits, n_elec_s, ex_ops, mode=mode)
    op_tensors_bra = get_operator_tensors(n_qubits, n_elec_s, ex_ops_bra, mode=mode)

    theta_tensors = get_theta_tensors(map_params, [*range(len(ex_ops))])
    theta_tensors_bra = get_theta_tensors(map_params_bra, [*range(len(ex_ops_bra))])
    op_tensors = list(op_tensors) + list(theta_tensors)
    op_tensors_bra = list(op_tensors_bra) + list(theta_tensors_bra)

    gradients_beforesum = _get_gradients_civector(hbra, ket, *op_tensors[1:])
    gradients_beforesum_bra = _get_gradients_civector(hket, bra, *op_tensors_bra[1:])

    gradients_beforesum = tc.backend.numpy(gradients_beforesum)
    gradients_beforesum_bra = tc.backend.numpy(gradients_beforesum_bra)
    # Now we have to compute the gradient of all parameters with respect to all possible variables
    ang_grad = np.zeros((len(params), len(total_variables)))
    ang_grad_bra = np.zeros((len(params_bra), len(total_variables)))
    for i, pa in enumerate(params):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad[i, j] = simulate(grad(pa, an), variables=dangles)
    for i, pa in enumerate(params_bra):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad_bra[i, j] = simulate(grad(pa, an), variables=dangles)
    gradients = np.add(
        gradients_beforesum.dot(ang_grad), gradients_beforesum_bra.dot(ang_grad_bra)
    )

    return energy, gradients, bra @ ket


def get_energy_and_grad_civector(
    angles,
    hamiltonian,
    n_qubits,
    n_elec_s,
    total_variables,
    params,
    ex_ops: Tuple,
    mode: str = "fermion",
    init_state=None,
):
    """Return the energy and its gradient using the cached civector engine.

    Parameters
    ----------
    angles : array_like
        Values of ``total_variables`` (tcc angles).
    hamiltonian : callable
        Operator applied to the states.
    n_qubits : int
        Number of spin orbitals.
    n_elec_s : int or tuple of int
        Number of electrons (per spin).
    total_variables : list of Variable
        All variables, in the order of ``angles``.
    params : list
        Gate parameters of the ket (Variables, Objectives or numbers).
    ex_ops : tuple
        Excitation operators of the ket.
    mode : str
        Fermion encoding mode of tencirchem. Default is "fermion".
    init_state : array_like, optional
        Initial ket state.

    Returns
    -------
    tuple
        (energy, gradient).
    """
    assert len(angles) == len(total_variables)
    dangles = {total_variables[i].name: angles[i] for i in range(len(angles))}
    pa = []
    for p in params:
        pa.append(map_variables(p, dangles))
    map_params = tc.backend.numpy(tc.backend.convert_to_tensor(pa).astype(tc.rdtypestr))
    ket = get_civector(
        map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode, init_state
    )
    bra = apply_op(hamiltonian, ket)
    energy = bra @ ket
    # already cached
    op_tensors = get_operator_tensors(n_qubits, n_elec_s, ex_ops, mode=mode)
    theta_tensors = get_theta_tensors(map_params, [*range(len(ex_ops))])
    op_tensors = list(op_tensors) + list(theta_tensors)
    gradients_beforesum = _get_gradients_civector(bra, ket, *op_tensors[1:])
    gradients_beforesum = tc.backend.numpy(gradients_beforesum)
    ang_grad = np.zeros((len(params), len(total_variables)))
    for i, pa in enumerate(params):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad[i, j] = simulate(grad(pa, an), variables=dangles)
    gradients = gradients_beforesum.dot(ang_grad)
    return energy, 2 * gradients


def get_expval_and_grad_civector_nocache(
    angles,
    hamiltonian,
    n_qubits,
    n_elec_s,
    total_variables,
    params,
    ex_ops: Tuple,
    mode: str = "fermion",
    init_state=None,
    params_bra=None,
    ex_ops_bra: Tuple = None,
    init_state_bra=None,
):
    """Return the expectation value, its gradient and the bra-ket overlap using the uncached civector engine (less memory, for large systems).

    Parameters
    ----------
    angles : array_like
        Values of ``total_variables`` (tcc angles).
    hamiltonian : callable
        Operator applied to the states.
    n_qubits : int
        Number of spin orbitals.
    n_elec_s : int or tuple of int
        Number of electrons (per spin).
    total_variables : list of Variable
        All variables, in the order of ``angles``.
    params : list
        Gate parameters of the ket (Variables, Objectives or numbers).
    ex_ops : tuple
        Excitation operators of the ket.
    mode : str
        Fermion encoding mode of tencirchem. Default is "fermion".
    init_state : array_like, optional
        Initial ket state.
    params_bra, ex_ops_bra, init_state_bra : optional
        Same as the ket quantities, for the bra. Default is the ket ones.

    Returns
    -------
    tuple
        (<bra|H|ket>, gradient, <bra|ket>).
    """
    if ex_ops_bra is None:
        ex_ops_bra = ex_ops
    if params_bra is None:
        params_bra = params
    if init_state_bra is None:
        init_state_bra = init_state
    assert len(angles) == len(total_variables)
    # Then we create {v0:x0,v1:x1,...}
    dangles = {total_variables[i].name: angles[i] for i in range(len(angles))}
    # To build the CIVector we need the already maped params
    pa = []
    for p in params:
        pa.append(map_variables(p, dangles))
    pa_bra = []
    for p in params_bra:
        pa_bra.append(map_variables(p, dangles))
    map_params = tc.backend.numpy(tc.backend.convert_to_tensor(pa).astype(tc.rdtypestr))
    map_params_bra = tc.backend.numpy(
        tc.backend.convert_to_tensor(pa_bra).astype(tc.rdtypestr)
    )
    ket = get_civector_nocache(
        map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode, init_state
    )
    bra = get_civector_nocache(
        map_params_bra,
        n_qubits,
        n_elec_s,
        ex_ops_bra,
        [*range(len(ex_ops_bra))],
        mode,
        init_state_bra,
    )
    hbra = apply_op(hamiltonian, bra)
    hket = apply_op(hamiltonian, ket)
    energy = hbra @ ket

    gradients_beforesum = _get_gradients_civector_nocache(
        hbra, ket, map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode
    )
    gradients_beforesum = tc.backend.numpy(gradients_beforesum)
    gradients_beforesum_bra = _get_gradients_civector_nocache(
        hket,
        bra,
        map_params_bra,
        n_qubits,
        n_elec_s,
        ex_ops_bra,
        [*range(len(ex_ops_bra))],
        mode,
    )
    gradients_beforesum_bra = tc.backend.numpy(gradients_beforesum_bra)

    ang_grad = np.zeros((len(params), len(total_variables)))
    ang_grad_bra = np.zeros((len(params_bra), len(total_variables)))
    for i, pa in enumerate(params):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad[i, j] = simulate(grad(pa, an), variables=dangles)
    for i, pa in enumerate(params_bra):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad_bra[i, j] = simulate(grad(pa, an), variables=dangles)
    gradients = np.add(
        gradients_beforesum.dot(ang_grad), gradients_beforesum_bra.dot(ang_grad_bra)
    )

    return energy, gradients, bra @ ket


def get_energy_and_grad_civector_nocache(
    angles,
    hamiltonian,
    n_qubits,
    n_elec_s,
    total_variables,
    params,
    ex_ops: Tuple,
    mode: str = "fermion",
    init_state=None,
):
    """Return the energy and its gradient using the uncached civector engine (less memory, for large systems).

    Parameters
    ----------
    angles : array_like
        Values of ``total_variables`` (tcc angles).
    hamiltonian : callable
        Operator applied to the states.
    n_qubits : int
        Number of spin orbitals.
    n_elec_s : int or tuple of int
        Number of electrons (per spin).
    total_variables : list of Variable
        All variables, in the order of ``angles``.
    params : list
        Gate parameters of the ket (Variables, Objectives or numbers).
    ex_ops : tuple
        Excitation operators of the ket.
    mode : str
        Fermion encoding mode of tencirchem. Default is "fermion".
    init_state : array_like, optional
        Initial ket state.

    Returns
    -------
    tuple
        (energy, gradient).
    """
    assert len(angles) == len(total_variables)
    dangles = {total_variables[i].name: angles[i] for i in range(len(angles))}
    pa = []
    for p in params:
        pa.append(map_variables(p, dangles))
    map_params = tc.backend.numpy(tc.backend.convert_to_tensor(pa).astype(tc.rdtypestr))

    ket = get_civector_nocache(
        map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode, init_state
    )
    bra = apply_op(hamiltonian, ket)
    energy = bra @ ket

    gradients_beforesum = _get_gradients_civector_nocache(
        bra, ket, map_params, n_qubits, n_elec_s, ex_ops, [*range(len(ex_ops))], mode
    )
    gradients_beforesum = tc.backend.numpy(gradients_beforesum)

    ang_grad = np.zeros((len(params), len(total_variables)))
    for i, pa in enumerate(params):
        if isinstance(pa, FixedVariable):
            continue
        # only the variables pa depends on have a nonzero derivative
        pa = 1 * pa
        pa_variables = pa.extract_variables()
        for j, an in enumerate(total_variables):
            if an in pa_variables:
                ang_grad[i, j] = simulate(grad(pa, an), variables=dangles)
    gradients = gradients_beforesum.dot(ang_grad)

    return energy, 2 * gradients


def map_variables(x: Variable | Objective | None, dvariables: dict):
    """Return the value of x, evaluating it with dvariables if it is a Variable or Objective."""
    if isinstance(x, Variable):
        x = x.map_variables(dvariables)
    elif isinstance(x, Objective):
        x = simulate(x, dvariables)
    return x
