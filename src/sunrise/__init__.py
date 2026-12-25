# Import order matters here (circular imports, e.g. ADAPT needs FCircuit): do not sort.
# ruff: noqa: I001
"""Sunrise: state-preparation circuits for quantum chemistry, built on tequila.

Re-exports the main user-facing classes and functions (molecules, fermionic
circuits, expectation values, orbital optimization, plotting).

References
----------
J. S. Kottmann et al., Quantum Sci. Technol. 6, 024009 (2021), arXiv:2011.03057.
"""

from sunrise import molecules
from sunrise.molecules import qubit_base
from sunrise.molecules import qubit_base as chemistry  # shortcut
from sunrise.molecules import (
    qubit_base as quantumchemistry,
)  # backward compatible shortcut
from sunrise.molecules import (
    Molecule,
    MoleculeFromOpenFermion,
    MoleculeFromSunrise,
    MoleculeFromPyscf,
    MoleculeToPyscf,
    load_molecule,
    # TODO: use tequila.load_variables once merged, no duplicate in sunrise
    load_variables,
)
from sunrise.molecules import load_molecule as open_molecule
from sunrise.molecules.qubit_base import QuantumChemistryBase, ParametersQC, NBodyTensor
from sunrise.plot_mo import plot_MO
from sunrise.graphical.qpic_visualization import qpic_to_pdf, qpic_to_png
from sunrise.graphical import draw
from sunrise import measurement
from sunrise.fermionic_operations.orb_rotation_qubit import OrbitalRotation
from sunrise.utils.giuseppe import giuseppe, giuseppe_bar
from sunrise.expval import (
    Braket,
    show_available_modules,
    show_supported_modules,
    pick_backend,
)
from sunrise.fermionic_operations import gates, load_circuit, operators
from sunrise.fermionic_operations.operators import (
    annihilation_op,
    creation_op,
    number_op,
)
from sunrise.fermionic_operations.circuit import FCircuit
from sunrise.fermionic_operations.wavefunction import FermionicWaveFunction
from sunrise.expval.minimize import grad, minimize, simulate
from tequila.objective.objective import Variables
from sunrise.expval.orbital_optimizer import optimize_orbitals
from sunrise import graphical
from sunrise.expval import (
    Fidelity,
    Overlap,
    ExpectationValue,
    RealBraKet,
    ImagBraKet,
)
from sunrise import orbital_transformations
from sunrise.orbital_transformations import CLPO, MEAO
from sunrise.orbital_transformations.CLPO import (
    generate_CLPO_molecule_edges,
    generate_HAO_molecule,
    generate_HAO_molecule_edges,
)
from sunrise.orbital_transformations.MEAO import generate_MEAO_molecule
from sunrise.valence_bond import MCVBT
from sunrise.valence_bond import fastspa as SPAFP
from sunrise.valence_bond.MCVBT.gnm import mcvbt
from sunrise import ADAPT
from sunrise import ADAPT as adapt
from sunrise import graph_selection
from sunrise import utils
from sunrise import excited_states

__all__ = [
    "ADAPT",
    "CLPO",
    "MCVBT",
    "MEAO",
    "SPAFP",
    "Braket",
    "ExpectationValue",
    "FCircuit",
    "FermionicWaveFunction",
    "Fidelity",
    "ImagBraKet",
    "Molecule",
    "MoleculeFromOpenFermion",
    "MoleculeFromPyscf",
    "MoleculeFromSunrise",
    "MoleculeToPyscf",
    "NBodyTensor",
    "OrbitalRotation",
    "Overlap",
    "ParametersQC",
    "QuantumChemistryBase",
    "RealBraKet",
    "Variables",
    "adapt",
    "annihilation_op",
    "chemistry",
    "creation_op",
    "draw",
    "excited_states",
    "gates",
    "generate_CLPO_molecule_edges",
    "generate_HAO_molecule",
    "generate_HAO_molecule_edges",
    "generate_MEAO_molecule",
    "giuseppe",
    "giuseppe_bar",
    "grad",
    "graph_selection",
    "graphical",
    "load_circuit",
    "load_molecule",
    # TODO: use tequila.load_variables once merged, no duplicate in sunrise
    "load_variables",
    "mcvbt",
    "measurement",
    "minimize",
    "molecules",
    "number_op",
    "open_molecule",
    "operators",
    "optimize_orbitals",
    "orbital_transformations",
    "pick_backend",
    "plot_MO",
    "qpic_to_pdf",
    "qpic_to_png",
    "quantumchemistry",
    "qubit_base",
    "show_available_modules",
    "show_supported_modules",
    "simulate",
    "utils",
]
