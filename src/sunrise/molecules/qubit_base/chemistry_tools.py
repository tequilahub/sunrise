"""Data containers and helpers for molecular quantum chemistry: parameters, active spaces, integrals, amplitudes and fermionic excitation gates."""

from __future__ import annotations

import os
import typing
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from numbers import Real

import numpy
from scipy.constants import physical_constants
from tequila import (
    BitString,
    QCircuit,
    TequilaException,
    TequilaWarning,
    Variable,
    compile_circuit,
)
from tequila.circuit import gates

try:
    from openfermion.ops.representations import (
        get_active_space_integrals,
    )  # needs openfermion 1.3
except ImportError as E:
    raise TequilaException(f"{E!s}\nplease update openfermion to version 1.3 or higher")


def check_multiplicity(n_electrons: int, multiplicity: int = 1) -> int:
    """Return the spin multiplicity of ``n_electrons`` electrons, the lowest one for an odd count if 1 is given.

    Parameters
    ----------
    n_electrons : int
        Number of electrons.
    multiplicity : int, optional
        Requested multiplicity :math:`2S+1`. Default is 1, which becomes 2 for an odd count.

    Returns
    -------
    int

    Raises
    ------
    TequilaException
        If the multiplicity does not fit the number of electrons.
    """
    if n_electrons % 2 and multiplicity == 1:
        multiplicity = 2
    n_unpaired = multiplicity - 1
    if n_unpaired < 0 or n_unpaired > n_electrons or (n_electrons - n_unpaired) % 2:
        raise TequilaException(
            f"multiplicity {multiplicity} does not fit {n_electrons} electrons"
        )
    return multiplicity


@dataclass
class ActiveSpaceData:
    """Orbital indices defining an active space (used internally).

    Parameters
    ----------
    active_orbitals : list of int
        Active spatial orbitals (indices in C1 ordering).
    reference_orbitals : list of int
        Spatial orbitals doubly occupied in the reference determinant.
    singly_occupied_orbitals : list of int, optional
        Spatial orbitals occupied by one spin-up electron in the (high-spin) reference
        determinant. They must be active and not in ``reference_orbitals``. Default is none.
    """

    active_orbitals: list = None  # active orbitals (spatial, c1)
    reference_orbitals: list = None  # doubly occupied reference orbitals (spatial, c1)
    singly_occupied_orbitals: list = field(
        default_factory=list
    )  # spin up only (spatial, c1)

    def __post_init__(self):
        """Check that the singly occupied orbitals are active and not doubly occupied."""
        socc = set(self.singly_occupied_orbitals)
        if socc & set(self.reference_orbitals or []):
            raise TequilaException(
                f"orbitals {sorted(socc & set(self.reference_orbitals))} are both singly and doubly occupied"
            )
        if self.active_orbitals is not None and not socc <= set(self.active_orbitals):
            raise TequilaException(
                f"singly occupied orbitals {sorted(socc - set(self.active_orbitals))} must be active, they can not be frozen"
            )

    def __str__(self):
        result = "Active Space Data:\n"
        result += "{key:15} : {value:15} \n".format(
            key="active_orbitals", value=str(self.active_orbitals)
        )
        result += "{key:15} : {value:15} \n".format(
            key="reference_orbitals", value=str(self.reference_orbitals)
        )
        result += "{key:15} : {value:15} \n".format(
            key="active_reference_orbitals", value=str(self.active_reference_orbitals)
        )
        return result

    @property
    def frozen_reference_orbitals(self):
        """list of int : reference orbitals outside the active space (frozen, doubly occupied)."""
        return [i for i in self.reference_orbitals if i not in self.active_orbitals]

    @property
    def active_reference_orbitals(self):
        """list of int : reference orbitals inside the active space."""
        return [i for i in self.reference_orbitals if i in self.active_orbitals]

    @property
    def n_electrons(self) -> int:
        """int : number of active electrons of the reference determinant."""
        return 2 * len(self.active_reference_orbitals) + len(
            self.singly_occupied_orbitals
        )


class FermionicGateImpl(gates.QubitExcitationImpl):
    """Fermionic excitation gate, compiled to a circuit when needed.

    Subclass of tequila's ``QubitExcitationImpl``; it mainly makes circuits print
    as "FermionicExcitation".

    Parameters
    ----------
    generator : tq.QubitHamiltonian
        Generator of the excitation.
    p0 : tuple
        Angle (parameter) of the gate.
    transformation : str
        Fermion-to-qubit transformation used for the generator. Excitations are compiled
        to a circuit for "jordan-wigner" and trotterized for other transformations.
    indices : list of tuple of int
        Pairs ``(p, q)`` of spin orbital indices; each pair destroys ``p`` and creates ``q``.
        A flat sequence ``(p0, q0, p1, q1, ...)`` is also accepted.
    """

    def __init__(self, generator, p0, transformation, indices=None, *args, **kwargs):
        super().__init__(
            *args, generator=generator, target=generator.qubits, p0=p0, **kwargs
        )
        self._name = "FermionicExcitation"
        self.transformation = transformation
        self.indices = indices
        if not hasattr(indices[0], "__len__"):
            self.indices = [
                (indices[2 * i], indices[2 * i + 1]) for i in range(len(indices) // 2)
            ]
        self.sign = self.format_excitation_variables(self.indices)
        self.indices = self.format_excitation_indices(self.indices)

    def compile(self, *args, **kwargs):
        """Compile the gate to a circuit: the exact fermionic excitation circuit with Jordan-Wigner, otherwise a Trotterized generator."""
        if self.is_convertible_to_qubit_excitation():
            target = []
            for x in self.indices:
                for y in x:
                    target.append(y.copy)
            return gates.QubitExcitation(
                target=target, angle=self.parameter, control=self.control
            )
        else:
            if self.transformation.lower().strip("_") == "jordanwigner":
                return self.fermionic_excitation(
                    angle=self.sign * self.parameter,
                    indices=self.indices,
                    control=self.control,
                    opt=False,
                )
            else:
                return gates.Trotterized(
                    generator=self.generator,
                    control=self.control,
                    angle=self.parameter,
                    steps=1,
                )

    def format_excitation_indices(self, idx):
        """Sort the index pairs of an excitation by their first index (each pair keeps its direction).

        For ``idx = [(p0, q0), (p1, q1), ..., (pn, qn)]`` the pairs are reordered such that
        ``p0 < p1 < ... < pn``; inside each pair the order (direction) is kept.

        Parameters
        ----------
        idx : list of tuple of int
            Pairs ``(p, q)`` describing a single fermionic excitation; ``(p, q)`` destroys p and creates q.

        Returns
        -------
        list of tuple of int
            The sorted pairs.
        """

        idx = sorted(idx, key=lambda x: x[0])
        return list(idx)

    def format_excitation_variables(self, idx):
        """Return the sign of the variable that results from sorting the index pairs.

        Parameters
        ----------
        idx : list of tuple of int
            Pairs ``(p, q)`` describing a single fermionic excitation; ``(p, q)`` destroys p and creates q.

        Returns
        -------
        int
            +1 or -1, the sign to apply to the angle of the compiled circuit with re-ordered indices.
        """
        # prod_k a^dagger_{q_k} a_{p_k} = a^dagger_{q_0} ... a^dagger_{q_n} a_{p_n} ... a_{p_0}, the compiled circuit
        # has the creators sorted: the sign changes for every two pairs whose p and q are in opposite order
        sig = 1
        for k in range(len(idx)):
            for l in range(k + 1, len(idx)):
                if (idx[k][0] > idx[l][0]) != (idx[k][1] > idx[l][1]):
                    sig *= -1
        return sig

    def cCRy(
        self,
        target: int,
        dcontrol: list | int,
        control: list | int,
        angle: Real | Variable | typing.Hashable,
        case: int = 1,
    ) -> QCircuit:
        """Compile a multi-controlled Ry rotation as in https://doi.org/10.1103/PhysRevA.102.062612.

        Parameters
        ----------
        target : int
            Target qubit.
        dcontrol : list of int or int
            Controls of the rotation that are handled by the compilation of the paper.
            If empty, a plain (controlled) Ry is returned.
        control : list of int or int
            Additional controls applied to the whole circuit.
        angle : float, tq.Variable or hashable
            Rotation angle.
        case : int, optional
            1 uses Eq. 12 of the paper, 0 uses Eq. 13. Default is 1.

        Returns
        -------
        tq.QCircuit
            The compiled circuit.
        """
        if control is not None and not len(control):
            control = None
        if isinstance(dcontrol, int):
            dcontrol = [dcontrol]
        if not len(dcontrol):
            return compile_circuit(
                gates.Ry(angle=angle, target=target, control=control)
            )
        else:
            if isinstance(angle, str):
                angle = Variable(angle)
            U = QCircuit()
            aux = dcontrol[0]
            ctr = deepcopy(dcontrol)
            ctr.pop(0)
            if case:
                U += (
                    self.cCRy(
                        target=target,
                        dcontrol=ctr,
                        angle=angle / 2,
                        case=1,
                        control=control,
                    )
                    + gates.H(aux)
                    + gates.CNOT(target, aux)
                )
                U += (
                    self.cCRy(
                        target=target,
                        dcontrol=ctr,
                        angle=-angle / 2,
                        case=0,
                        control=control,
                    )
                    + gates.CNOT(target, aux)
                    + gates.H(aux)
                )
            else:
                U += (
                    gates.H(aux)
                    + gates.CNOT(target, aux)
                    + self.cCRy(
                        target=target,
                        dcontrol=ctr,
                        angle=-angle / 2,
                        case=0,
                        control=control,
                    )
                )
                U += (
                    gates.CNOT(target, aux)
                    + gates.H(aux)
                    + self.cCRy(
                        target=target,
                        dcontrol=ctr,
                        angle=angle / 2,
                        case=1,
                        control=control,
                    )
                )
            return U

    def fermionic_excitation(
        self,
        angle: Real | Variable | typing.Hashable,
        indices: list,
        control: int | list | None = None,
        opt: bool = True,
    ) -> QCircuit:
        """Compile the excitation ``[(i, j), (k, l), ...]`` following https://doi.org/10.1103/PhysRevA.102.062612.

        Parameters
        ----------
        angle : float, tq.Variable or hashable
            Angle of the excitation.
        indices : list of tuple of int
            Pairs ``(p, q)`` of spin orbital indices, each destroying ``p`` and creating ``q``.
        control : int or list of int, optional
            Control qubits.
        opt : bool, optional
            Replace the sequence CNOT H CNOT by Rz Rz CNOT Rz, which is cheaper. Default is True.

        Returns
        -------
        tq.QCircuit
            The compiled circuit.
        """
        lto = []
        lfrom = []
        if isinstance(indices, tuple) and not hasattr(indices[0], "__len__"):
            indices = [
                (indices[2 * i], indices[2 * i + 1]) for i in range(len(indices) // 2)
            ]
        for pair in indices:
            lfrom.append(pair[0])
            lto.append(pair[1])
        Upair = QCircuit()
        if isinstance(angle, (str, tuple)):
            angle = Variable(angle)
        for i in range(len(lfrom) - 1):
            Upair += gates.CNOT(lfrom[i + 1], lfrom[i])
            Upair += gates.CNOT(lto[i + 1], lto[i])
            Upair += gates.X(lto[i]) + gates.X(lfrom[i])
        Upair += gates.CNOT(lto[-1], lfrom[-1])
        crt = lfrom[::-1] + lto
        Uladder = QCircuit()
        pairs = lfrom + lto
        pairs.sort()
        orbs = []
        for o in range(len(pairs) // 2):
            orbs += [*range(pairs[2 * o] + 1, pairs[2 * o + 1])]
        if len(orbs):
            for o in range(len(orbs) - 1):
                Uladder += gates.CNOT(orbs[o], orbs[o + 1])
            Uladder += compile_circuit(gates.CZ(orbs[-1], lto[-1]))
        crt.pop(-1)
        if control is not None and (isinstance(control, int) or len(control) == 1):
            if isinstance(control, int):
                crt.append(control)
            else:
                crt = crt + [*control]
            control = []
        Ur = self.cCRy(target=lto[-1], dcontrol=crt, angle=angle, control=control)
        Upair2 = Upair.dagger()
        if opt:
            Ur.gates.pop(-1)
            Ur.gates.pop(-1)
            Upair2.gates.pop(0)
            Ur += gates.Rz(numpy.pi / 2, target=lto[-1]) + gates.Rz(
                -numpy.pi / 2, target=lfrom[-1]
            )
            Ur += (
                gates.CNOT(lto[-1], lfrom[-1])
                + gates.Rz(numpy.pi / 2, target=lfrom[-1])
                + gates.H(lfrom[-1])
            )
        return Upair + Uladder + Ur + Uladder.dagger() + Upair2

    def __str(self):
        if self.indices is not None:
            return f"FermionicExcitation({self.indices!s})"
        return "FermionicExcitation"

    def __repr__(self):
        return self.__str__()

    def is_convertible_to_qubit_excitation(self):
        """Return whether the gate is a spin-paired double excitation, which is a 4-qubit excitation in Jordan-Wigner.

        Spin-paired means both electrons occupy the same spatial orbital and move to another
        common spatial orbital. Such excitations compile more efficiently, but this
        conversion is currently disabled and the method always returns False.
        """
        return False
        if self.transformation.lower().strip("_") != "jordanwigner":
            return False
        if len(self.indices) != 2:
            return False
        if self.indices[0][0] // 2 != self.indices[1][0] // 2:
            return False
        return self.indices[0][1] // 2 == self.indices[1][1] // 2

    def map_qubits(self, qubit_map: dict):
        """Return a copy of the gate acting on the qubits given by ``qubit_map`` (dict old qubit -> new qubit)."""
        mapped = deepcopy(self)
        mapped._target = tuple([qubit_map[i] for i in self.target])
        if self.control is not None:
            mapped._control = tuple([qubit_map[i] for i in self.control])
        if hasattr(self, "generator") and self.generator:
            mapped.generator = self.generator.map_qubits(qubit_map=qubit_map)
        if hasattr(self, "generators"):
            mapped.generators = [
                i.map_qubits(qubit_map=qubit_map) for i in self.generators
            ]
        mapped.finalize()
        if hasattr(self, "generator"):
            mapped.generator = self.generator.map_qubits(qubit_map=qubit_map)
        if hasattr(self, "indices"):
            mapped.indices = [(qubit_map[t[0]], qubit_map[t[1]]) for t in self.indices]
        return mapped


def to_json_data(data):
    """Turn nested dictionaries, lists, tuples and numpy arrays into plain JSON types.

    This allows saving without pickle. Tuples and arrays (with dtype and shape) are
    tagged so that ``from_json_data`` restores them.
    """
    if isinstance(data, dict):
        return {k: to_json_data(v) for k, v in data.items()}
    if isinstance(data, tuple):
        return {"__tuple__": [to_json_data(v) for v in data]}
    if isinstance(data, list):
        return [to_json_data(v) for v in data]
    if isinstance(data, numpy.ndarray):
        return {
            "__ndarray__": data.tolist(),
            "dtype": data.dtype.str,
            "shape": list(data.shape),
        }
    if isinstance(data, numpy.generic):
        return data.item()
    return data


def from_json_data(data):
    """Inverse of ``to_json_data``: restore tuples and numpy arrays from their tagged JSON form."""
    if isinstance(data, dict):
        if "__tuple__" in data:
            return tuple(from_json_data(v) for v in data["__tuple__"])
        if "__ndarray__" in data:
            return numpy.array(data["__ndarray__"], dtype=data["dtype"]).reshape(
                data["shape"]
            )
        return {k: from_json_data(v) for k, v in data.items()}
    if isinstance(data, list):
        return [from_json_data(v) for v in data]
    return data


def prepare_product_state(state: BitString) -> QCircuit:
    """Return the circuit that prepares a computational basis state from the all-zero state.

    Parameters
    ----------
    state : tq.BitString
        Product state, with 1 for each qubit that is flipped.

    Returns
    -------
    tq.QCircuit
        Circuit of X gates preparing the state.
    """
    result = QCircuit()
    for i, v in enumerate(state.array):
        if v == 1:
            result += gates.X(target=i)
    return result


@dataclass
class ParametersQC:
    """Parameters defining a molecule: geometry, basis set, charge and multiplicity.

    Parameters
    ----------
    basis_set : str
        Basis set name, e.g. "sto-3g", "6-31g", "cc-pvdz" or "def2-svp".
    geometry : str, optional
        Either the path to an ``.xyz`` or ``.zmat`` file or the geometry as string, one atom per line,
        e.g. ``"H 0.0 0.0 0.0\\nH 0.0 0.0 0.75"``. A Z-matrix is accepted as well, e.g.
        ``"O\\nH 1 0.96\\nH 1 0.96 2 104.5"`` (lengths in ``units``, angles in degrees), also
        from a ``.zmat`` file holding only these rows.
        Without ``geometry`` and ``name`` the molecule has no atoms (a model given by its
        integrals).
    units : str, optional
        Units of the geometry, "angstrom" or "bohr". Default is angstrom.
    description : str, optional
        Free text description (taken from the ``.xyz`` comment line if empty).
    multiplicity : int, optional
        Spin multiplicity. Default is 1.
    charge : int, optional
        Total charge. Default is 0.
    name : str, optional
        Name of the molecule, used for file names.
    frozen_core : bool, optional
        Whether to freeze the core orbitals. Default is True.

    Examples
    --------
    >>> p = ParametersQC(geometry="h2.xyz", units="angstrom", basis_set="sto-3g")
    """

    basis_set: str = None  # Quantum chemistry basis set
    geometry: str = None  # geometry of the underlying molecule,
    # this can be a filename leading to an .xyz file or the geometry given as a string
    units: str = (
        None  # units of the geometry, if nothing is passed it will be set to Angstrom!
    )
    description: str = ""
    multiplicity: int = 1
    charge: int = 0
    name: str | None = None
    frozen_core: bool = True

    def get_number_of_core_electrons(self):
        """Return the number of core electrons, counting the closed noble-gas shells of every atom.

        Examples
        --------
        >>> n_core = mol.parameters.get_number_of_core_electrons()
        """
        result = 0
        for atom in self.get_atoms(ghost="pyscf"):
            n = self.get_atom_number(atom)
            if n > 2:
                result += 2
            if n > 10:
                result += 10 - 2
            if n > 18:
                result += 18 - 10
            if n > 36:
                result += 36 - 18
            if n > 54:
                result += 54 - 36
            if n > 86:
                result += 86 - 54
        return result

    @property
    def total_n_electrons(self):
        """int : total number of electrons (nuclear charge minus the molecular charge)."""
        return self.get_nuc_charge() - self.charge

    def get_nuc_charge(self):
        """Return the sum of the nuclear charges of all atoms (ghost atoms included)."""
        return sum(
            self.get_atom_number(name=atom) for atom in self.get_atoms(ghost="pyscf")
        )

    def get_atom_number(self, name):
        """Return the atomic number of an element given by its name or symbol."""
        atom_numbers = {
            "h": 1,
            "he": 2,
            "li": 3,
            "be": 4,
            "b": 5,
            "c": 6,
            "n": 7,
            "o": 8,
            "f": 9,
            "ne": 10,
            "na": 11,
            "mg": 12,
            "al": 13,
            "si": 14,
            "ph": 15,
            "s": 16,
            "cl": 17,
            "ar": 18,
        }
        if any(
            g in name.lower()
            for g in [
                "ghost:",
                "ghost-",
                "ghost_",
                "ghost",
                "x:",
                "x-",
                "x_",
                "gh(",
                "@",
            ]
        ):
            return 0
        if name.lower() in atom_numbers:
            return atom_numbers[name.lower()]
        try:
            import periodictable as pt

            atom = list(name.lower())
            atom[0] = atom[0].upper()
            atom = "".join(atom)
            element = pt.elements.symbol(atom)
            return element.number
        except Exception:  # noqa: BLE001
            raise TequilaException(
                f"can not assign atomic number to element {name}\npip install periodictable will fix it"
            )

    def get_atoms(self, ghost="of"):
        """Return the list of atom names, with ghost atoms formatted for the backend ``ghost``."""
        return [x[0] for x in self.get_geometry(ghost=ghost)]

    def __post_init__(self, *args, **kwargs):
        # openfermion needs a string
        if self.description is None:
            self.description = ""
        if self.name is None and self.geometry is None:
            # no atoms, e.g. a lattice model given by its integrals
            return
        # determine units, default Angstrom
        if self.units is None:
            warnings.warn(
                "Warning: No units passed with geometry, assuming units are angstrom.",
                TequilaWarning,
            )
            self.units = "angstrom"
        else:
            self.units = self.units.lower()
            if self.units in ["angstrom", "ang", "a", "å"]:
                self.units = "angstrom"
            elif self.units in ["bohr", "atomic units", "au", "a.u."]:
                self.units = "bohr"
            else:
                warnings.warn(
                    "Warning: Units passed with geometry not recognized (available units are angstrom or bohr), assuming units are angstrom.",
                    TequilaWarning,
                )
                self.units = "angstrom"
        # auto naming
        if self.name is None:
            if ".xyz" in self.geometry or ".zmat" in self.geometry:
                self.name = self.geometry.rsplit(".", 1)[0]
            else:
                atoms = self.get_atoms()
                atom_names = sorted(
                    set(atoms),
                    key=lambda x: self.get_atom_number(x),
                    reverse=True,
                )
                if self.name is None:
                    drop_ones = lambda x: "" if x == 1 else x
                    self.name = "".join(
                        [f"{x}{drop_ones(atoms.count(x))}" for x in atom_names]
                    )
            self.name = self.name.lower()

        if self.geometry is None:
            self.geometry = self.name + ".xyz"

        if (".xyz" in self.geometry or ".zmat" in self.geometry) and not os.path.isfile(
            self.geometry
        ):
            raise TequilaException(
                f"could not find file for molecular coordinates {self.geometry}"
            )
        self.multiplicity = check_multiplicity(
            self.total_n_electrons, self.multiplicity
        )

    @property
    def filename(self):
        """str : base name for files of this molecule, ``{name}_{basis_set}``."""
        return f"{self.name}_{self.basis_set}"

    @property
    def molecular_data_param(self) -> dict:
        """dict : the parameters in the format of openfermion's ``MolecularData``."""
        return {
            "basis": self.basis_set,
            # openfermion only needs atoms for its electron count, the integrals are set separately
            "geometry": ""
            if self.geometry is None
            else self.get_geometry(desired_units="angstrom", ghost="of"),
            "description": self.description,
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "filename": self.filename,
        }

    @staticmethod
    def format_element_name(string, ghost="of"):
        """Format an element name as expected by the backends, e.g. "li" -> "Li".

        OpenFermion needs capitalized element names. Ghost atoms can be given with any of the
        (case insensitive) prefixes ``ghost:``, ``ghost-``, ``ghost_``, ``ghost``, ``x:``, ``x-``,
        ``x_``, ``gh(`` or ``@`` (e.g. "ghost:H", "@H", "Gh(H)"). They are always returned in one
        format per backend: ``ghost:H`` for pyscf, ``@H`` for psi4, ``bqH`` for nwchem and ``H`` for openfermion.

        Parameters
        ----------
        string : str
            Element name, possibly with a ghost prefix.
        ghost : str {"of", "openfermion", "pyscf", "psi4", "nwchem"}, optional
            Backend whose ghost atom syntax is used. For openfermion only the atom name is kept.

        Returns
        -------
        str
            The formatted name.

        Raises
        ------
        NotImplementedError
            If ``ghost`` is not a supported backend and the atom is a ghost atom.
        """

        def format_ghost(string: str, ghost: str = "of") -> str:
            prefixes = [
                "ghost:",
                "ghost-",
                "ghost_",
                "ghost",
                "x:",
                "x-",
                "x_",
                "gh(",
                "@",
            ]

            atom_name = string

            for p in prefixes:
                if string.lower().startswith(p):
                    atom_name = string[len(p) :]
                    break

            # Ensure the atom name is always correctly capitalized (e.g., 'h' -> 'H', 'he' -> 'He')
            atom_name = atom_name.capitalize()
            ghost_backend = ghost.lower()

            if ")" in atom_name:
                atom_name = atom_name[: atom_name.find(")")]

            # every ghost input is accepted, the output is always the format of the desired backend
            if ghost_backend in ["openfermion", "of"]:
                # OpenFermion supports the pure atom name, since we provide the integrals it doesn't matter
                return atom_name
            elif ghost_backend == "pyscf":
                return f"ghost:{atom_name}"
            elif ghost_backend == "psi4":
                return f"@{atom_name}"
            elif ghost_backend == "nwchem":
                return f"bq{atom_name}"
            else:
                raise NotImplementedError(
                    f"ghost format '{ghost}' not implemented (yet). Supported: ['openfermion', 'pyscf', 'psi4', 'nwchem']"
                )

        assert len(string) > 0
        assert isinstance(string, str)
        if any(
            g in string.lower() for g in ["ghost", "x:", "x-", "x_", "gh(", "@"]
        ):  # Care with Xe
            return format_ghost(string=string, ghost=ghost)
        fstring = string[0].upper() + string[1:].lower()
        return fstring

    @staticmethod
    def convert_to_list(geometry, initial_units, desired_units, ghost="of"):
        r"""Convert a geometry string into a list of atoms with coordinates, as used by openfermion.

        Parameters
        ----------
        geometry : str
            Molecular structure, one atom per line, e.g. ``"h 0.0 0.0 0.0\n h 0.0 0.0 1.0"``.
            A Z-matrix (rows of 1, 3, 5 and then 7 words, angles in degrees) is converted to
            Cartesian coordinates with ``pyscf.gto.mole.from_zmatrix``.
        initial_units : str
            Units of the input geometry.
        desired_units : str
            Units of the output coordinates (openfermion requires angstrom).
        ghost : str, optional
            Ghost atom format, see ``format_element_name``.

        Returns
        -------
        list of tuple
            Entries ``(name, (x, y, z))``, e.g. ``[("H", (0.0, 0.0, 0.0)), ...]``.
        """
        c_bohrtoang = physical_constants["Bohr radius"][0] * 10**10
        result = []
        # Remove blank lines
        lines = [l for l in geometry.split("\n") if l.strip()]

        # a Z-matrix has 1, 3, 5 and then 7 words per row, an xyz line has 4
        rows = [l.split() for l in lines]
        if len(rows) > 1 and all(
            len(words) == min(2 * i + 1, 7) for i, words in enumerate(rows)
        ):
            from pyscf.gto.mole import from_zmatrix

            # placeholder symbols, pyscf does not know every ghost format
            cartesian = from_zmatrix("\n".join(" ".join(["H"] + w[1:]) for w in rows))
            lines = [
                f"{w[0]} {x} {y} {z}" for w, (_, (x, y, z)) in zip(rows, cartesian)
            ]

        for line in lines:
            words = line.split()

            # Pad coordinates
            if len(words) < 4:
                words += [0.0] * (4 - len(words))

            try:
                if initial_units == desired_units:
                    tmp = (
                        ParametersQC.format_element_name(words[0], ghost),
                        (float(words[1]), float(words[2]), float(words[3])),
                    )
                elif initial_units == "angstrom":
                    tmp = (
                        ParametersQC.format_element_name(words[0], ghost),
                        (
                            float(words[1]) / c_bohrtoang,
                            float(words[2]) / c_bohrtoang,
                            float(words[3]) / c_bohrtoang,
                        ),
                    )
                elif initial_units == "bohr":
                    tmp = (
                        ParametersQC.format_element_name(words[0], ghost),
                        (
                            float(words[1]) * c_bohrtoang,
                            float(words[2]) * c_bohrtoang,
                            float(words[3]) * c_bohrtoang,
                        ),
                    )
                result.append(tmp)
            except ValueError:
                print(
                    "get_geometry list unknown line:\n ",
                    line,
                    "\n proceed with caution!",
                )
        return result

    def get_geometry_string(self, desired_units="angstrom", ghost="of") -> str:
        """Return the geometry as a string with one atom per line.

        Parameters
        ----------
        desired_units : str, optional
            "angstrom" or "bohr"; coordinates are converted if different from ``units``.
        ghost : str, optional
            Ghost atom format, see ``format_element_name``.

        Returns
        -------
        str
            Lines ``"name x y z"``.

        Examples
        --------
        >>> mol.parameters.get_geometry_string(ghost="psi4")
        """
        geom = self.get_geometry(desired_units=desired_units, ghost=ghost)
        f = ""
        for at in geom:
            f += f"{at[0]} {at[1][0]} {at[1][1]} {at[1][2]}\n"
        return f

    def get_geometry(self, desired_units="angstrom", ghost="of"):
        """Return the geometry as list of atoms with coordinates.

        The geometry is read from the file if ``geometry`` is the name of an ``.xyz`` or
        ``.zmat`` file, otherwise it is parsed from the string. A Z-matrix is converted to
        Cartesian coordinates.

        Parameters
        ----------
        desired_units : str, optional
            "angstrom" or "bohr" (openfermion requires angstrom). Unknown units fall back
            to angstrom with a warning.
        ghost : str, optional
            Ghost atom format, see ``format_element_name``.

        Returns
        -------
        list of tuple
            Entries ``(name, (x, y, z))``, e.g. ``[("H", (0.0, 0.0, 0.35)), ("H", (0.0, 0.0, -0.35))]``.

        Raises
        ------
        TequilaException
            If there is no geometry (a molecule created from integrals only).

        Examples
        --------
        >>> mol.parameters.get_geometry()  # [(name, (x, y, z)), ...]
        """
        desired_units = desired_units.lower()
        if desired_units in ["angstrom", "ang", "a", "å"]:
            desired_units = "angstrom"
        elif desired_units in ["bohr", "atomic units", "au", "a.u."]:
            desired_units = "bohr"
        else:
            warnings.warn(
                "Warning: Desired units not recognized (available units are angstrom or bohr), defaulting to angstrom.",
                TequilaWarning,
            )
            desired_units = "angstrom"

        if self.geometry is None:
            raise TequilaException(
                "this molecule has no geometry (it was created from integrals), geometry-dependent features "
                "(atoms, nuclear charges, core orbitals, plots, PySCF/Psi4 conversions) are not available"
            )
        geomstring = self.geometry
        if self.geometry.split(".")[-1] == "xyz":
            geomstring, comment = self.read_xyz_from_file(self.geometry)
            if self.description == "":
                self.description = comment
        elif self.geometry.split(".")[-1] == "zmat":
            with open(self.geometry, "r") as file:
                geomstring = file.read()
        return self.convert_to_list(
            geomstring,
            initial_units=self.units,
            desired_units=desired_units,
            ghost=ghost,
        )

    @staticmethod
    def read_xyz_from_file(filename):
        """Read a molecular structure from an XYZ file (https://en.wikipedia.org/wiki/XYZ_file_format).

        The units in the file must be equal to ``units`` (angstrom by default).

        Parameters
        ----------
        filename : str
            Path of the ``.xyz`` file.

        Returns
        -------
        tuple of str
            The coordinate lines as one string, and the comment line of the file.
        """
        with open(filename, "r") as file:
            content = file.readlines()
            natoms = int(content[0])
            comment = str(content[1]).strip("\n")
            coord = ""
            for i in range(natoms):
                coord += content[2 + i]
            return coord, comment

    def get_xyz(self, desired_units="angstrom", ghost="pyscf") -> str:
        """Return the content of an ``.xyz`` file with coordinates in ``desired_units``.

        Parameters
        ----------
        desired_units : str, optional
            "angstrom" (default) or "bohr".
        ghost : str, optional
            Ghost atom format, see ``format_element_name``. Default is "pyscf" (``ghost:H``),
            which is read back as ghost atom; "of" drops the ghost marker.
        """
        geom = self.get_geometry(desired_units=desired_units, ghost=ghost)
        f = ""
        f += f"{len(geom)}\n"
        f += f"{self.name}\n"
        for at in geom:
            f += f"{at[0]} {at[1][0]} {at[1][1]} {at[1][2]}\n"
        return f

    def get_zmatrix(self, desired_units="angstrom", ghost="pyscf") -> str:
        """Return the geometry as a Z-matrix.

        Each atom is bonded to the nearest atom before it; the angle and the dihedral refer
        to the next nearest ones, skipping a dihedral reference in line with the other two.

        Parameters
        ----------
        desired_units : str, optional
            Units of the bond lengths, "angstrom" (default) or "bohr".
        ghost : str, optional
            Ghost atom format, see ``format_element_name``. Default is "pyscf" (``ghost:H``),
            which is read back as ghost atom; "of" drops the ghost marker.

        Returns
        -------
        str
            One atom per line, e.g. ``"O\\nH 1 0.96\\nH 1 0.96 2 104.5"``; angles in degrees.

        See Also
        --------
        get_xyz : The geometry in Cartesian coordinates.

        Examples
        --------
        >>> mol = sun.Molecule(geometry="O 0 0 0\\nH 0 0 0.96\\nH 0.93 0 -0.24", basis_set="sto-3g")
        >>> mol.parameters.get_zmatrix()
        """
        geometry = self.get_geometry(desired_units=desired_units, ghost=ghost)
        r = numpy.array([c for _, c in geometry], dtype=float)

        def angle(i, j, k):
            u, v = r[i] - r[j], r[k] - r[j]
            cos = u @ v / numpy.linalg.norm(u) / numpy.linalg.norm(v)
            return numpy.degrees(numpy.arccos(numpy.clip(cos, -1.0, 1.0)))

        rows = []
        for i, (name, _) in enumerate(geometry):
            earlier = sorted(range(i), key=lambda j: numpy.linalg.norm(r[i] - r[j]))
            row = [name]
            if i > 0:
                a = earlier[0]
                row += [a + 1, numpy.linalg.norm(r[i] - r[a])]
            if i > 1:
                b = earlier[1]
                row += [b + 1, angle(i, a, b)]
            if i > 2:
                # with a, b and c in line the dihedral is undefined
                c = next(
                    (c for c in earlier[2:] if 1e-3 < angle(a, b, c) < 180 - 1e-3),
                    earlier[2],
                )
                # dihedral of i-a-b-c, the sign convention of pyscf's from_zmatrix
                axis = (r[b] - r[a]) / numpy.linalg.norm(r[b] - r[a])
                v = r[i] - r[a] - (r[i] - r[a]) @ axis * axis
                w = r[c] - r[b] - (r[c] - r[b]) @ axis * axis
                dihedral = numpy.degrees(numpy.arctan2(numpy.cross(axis, v) @ w, v @ w))
                row += [c + 1, dihedral]
            rows.append(
                " ".join(f"{x:.10g}" if isinstance(x, float) else str(x) for x in row)
            )
        return "\n".join(rows)


@dataclass
class ClosedShellAmplitudes:
    """Closed-shell coupled-cluster amplitudes (used internally).

    Parameters
    ----------
    tIjAb : numpy.ndarray
        Double amplitudes of shape (n_occ, n_occ, n_virt, n_virt).
    tIA : numpy.ndarray
        Single amplitudes of shape (n_occ, n_virt).
    """

    tIjAb: numpy.ndarray = None
    tIA: numpy.ndarray = None

    def make_parameter_dictionary(self, threshold=1.0e-8, screening=True):
        """Convert the amplitudes to a dictionary of variables.

        Parameters
        ----------
        threshold : float, optional
            Amplitudes smaller than this are dropped if ``screening`` is True. Default is 1e-8.
        screening : bool, optional
            Whether to drop small amplitudes. Default is True.

        Returns
        -------
        dict
            Maps spatial-orbital index tuples ``(a, i, b, j)`` (doubles) or ``(a, i)`` (singles) to
            the amplitude, sorted by decreasing absolute value.

        Examples
        --------
        >>> amplitudes = mol.compute_mp2_amplitudes()
        >>> variables = amplitudes.make_parameter_dictionary()
        """
        variables = {}
        if self.tIjAb is not None:
            nvirt = self.tIjAb.shape[2]
            nocc = self.tIjAb.shape[0]
            assert self.tIjAb.shape[1] == nocc and self.tIjAb.shape[3] == nvirt
            for (I, J, A, B), value in numpy.ndenumerate(self.tIjAb):
                if not numpy.isclose(value, 0.0, atol=threshold) or not screening:
                    variables[(nocc + A, I, nocc + B, J)] = value
        if self.tIA is not None:
            nocc = self.tIA.shape[0]
            for (
                (I, A),
                value,
            ) in numpy.ndenumerate(self.tIA):
                if not numpy.isclose(value, 0.0, atol=threshold) or not screening:
                    variables[(A + nocc, I)] = value
        return dict(
            sorted(variables.items(), key=lambda x: numpy.abs(x[1]), reverse=True)
        )


@dataclass
class Amplitudes:
    """Coupled-cluster amplitudes with separate spin cases (used internally).

    Follows the Psi4 notation: upper case indices I, A are alpha, lower case i, a are beta
    (occupied and virtual, respectively). Fields ``tIjAb``, ``tiJaB``, ``tijab``, ``tIJAB`` are the
    double amplitudes of the corresponding spin cases, ``tIA`` and ``tia`` the singles.
    """

    @classmethod
    def from_closed_shell(cls, cs: ClosedShellAmplitudes):
        """Create the amplitudes from closed-shell amplitudes, filling the other spin cases by symmetry.

        Parameters
        ----------
        cs : ClosedShellAmplitudes
            Closed-shell amplitudes.

        Returns
        -------
        Amplitudes
            Amplitudes of all spin cases.
        """
        tijab = cs.tIjAb - numpy.einsum("ijab -> ijba", cs.tIjAb, optimize="greedy")
        return cls(
            tIjAb=cs.tIjAb,
            tIA=cs.tIA,
            tiJaB=cs.tIjAb,
            tia=cs.tia,
            tijab=tijab,
            tIJAB=tijab,
        )

    tIjAb: numpy.ndarray = None
    tIA: numpy.ndarray = None
    tiJaB: numpy.ndarray = None
    tijab: numpy.ndarray = None
    tIJAB: numpy.ndarray = None
    tia: numpy.ndarray = None

    def make_parameter_dictionary(self, threshold=1.0e-8):
        """Convert the amplitudes to a dictionary of variables.

        Parameters
        ----------
        threshold : float, optional
            Amplitudes smaller than this are neglected. Default is 1e-8.

        Returns
        -------
        dict
            Maps spin orbital index tuples ``(a, i, b, j)`` (doubles) or ``(a, i)`` (singles) to the amplitude.

        Examples
        --------
        >>> variables = amplitudes.make_parameter_dictionary()
        """
        variables = {}
        if self.tIjAb is not None:
            nvirt = self.tIjAb.shape[2]
            nocc = self.tIjAb.shape[0]
            assert self.tIjAb.shape[1] == nocc and self.tIjAb.shape[3] == nvirt

            for (I, j, A, b), value in numpy.ndenumerate(self.tIjAb):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[(2 * (nocc + A), 2 * I, 2 * (nocc + b) + 1, j + 1)] = (
                        value
                    )
            for (i, J, a, B), value in numpy.ndenumerate(self.tiJaB):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[(2 * (nocc + a) + 1, 2 * i + 1, 2 * (nocc + B), J)] = (
                        value
                    )
            for (i, j, a, b), value in numpy.ndenumerate(self.tijab):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[
                        (2 * (nocc + a) + 1, 2 * i + 1, 2 * (nocc + b) + 1, j + 1)
                    ] = value
            for (I, J, A, B), value in numpy.ndenumerate(self.tijab):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[(2 * (nocc + A), 2 * I, 2 * (nocc + B), J)] = value

        if self.tIA is not None:
            nocc = self.tIjAb.shape[0]
            assert self.tia.shape[0] == nocc
            for (
                (I, A),
                value,
            ) in numpy.ndenumerate(self.tIA):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[(2 * (A + nocc), 2 * I)] = value
            for (
                (i, a),
                value,
            ) in numpy.ndenumerate(self.tia):
                if not numpy.isclose(value, 0.0, atol=threshold):
                    variables[(2 * (a + nocc) + 1, 2 * i + 1)] = value

        return variables


class NBodyTensor:
    """Tensor of N-body integrals (or density matrices) with active-space slicing and index reordering.

    For two-body tensors (4 indices) the index ordering convention is tracked and can be
    converted with ``reorder``. Subspaces (active, passive, full) can be sliced with ``sub_str``.

    Parameters
    ----------
    elems : numpy.ndarray
        Tensor data.
    active_indices : list of int, optional
        Active indices in the total ordering (list of orbital indices, not irreps).
    ordering : str {"mulliken", "chem", "dirac", "phys", "openfermion", "of"}, optional
        Ordering of a two-body tensor; detected automatically if None. Not allowed for other orders.

        - "dirac" or "phys", <12|g|12>: g_pqrs = int p(1) q(2) g(1,2) r(1) s(2)
        - "mulliken" or "chem", (11|g|22): g_pqrs = int p(1) q(1) g(1,2) r(2) s(2)
        - "openfermion", [12|g|21]: g_pqrs = int p(1) q(2) g(1,2) r(2) s(1)
    size_full : int, optional
        Size of the "full" space if smaller than the tensor dimension.
    verify : bool, optional
        Check that the given ordering matches the detected one and warn otherwise.
    """

    class Ordering:
        """Ordering scheme of two-body integrals, resolving aliases.

        Aliases: Mulliken/Chem/1122, Dirac/Phys/1212, openfermion/of/1221 (None means chem).
        """

        def __init__(self, scheme):
            if hasattr(scheme, "_scheme"):
                scheme = scheme._scheme
            elif hasattr(scheme, "scheme"):
                scheme = scheme.scheme
            self._scheme = self.assign_scheme(scheme)

        def assign_scheme(self, scheme):
            if scheme is None:
                return "chem"
            else:
                scheme = str(scheme)

            if scheme.lower() in ["mulliken", "chem", "c", "1122"]:
                return "chem"
            elif scheme.lower() in ["dirac", "phys", "p", "1212"]:
                return "phys"
            elif scheme.lower() in ["openfermion", "of", "o", "1221"]:
                return "of"
            else:
                raise TequilaException(
                    f"Unknown two-body tensor scheme {scheme}. Supported are dirac, mulliken, and openfermion"
                )

        def is_phys(self):
            return self._scheme == "phys"

        def is_chem(self):
            return self._scheme == "chem"

        def is_of(self):
            return self._scheme == "of"

        def __str__(self):
            return self._scheme

    def identify_ordering(self, trials=25):
        """Detect the ordering of a two-body tensor from its permutation symmetries (random checks).

        Returns None for tensors that do not have 4 indices. Raises a ``TequilaException`` if no ordering fits.
        """
        if len(self.shape) != 4:
            return None
        chem = False
        phys = False
        of = False
        if self._verify_ordering_mulliken(trials=trials):
            chem = self.Ordering(scheme="mulliken")
        if self._verify_ordering_dirac(trials=trials):
            phys = self.Ordering(scheme="dirac")
        if self._verify_ordering_of(trials=trials):
            of = self.Ordering(scheme="openfermion")

        uniqueness = (chem, phys, of)
        if uniqueness.count(False) != 2 and trials < 100:
            return self.identify_ordering(trials=trials * 2)
        if chem:
            return self.Ordering(scheme="chem")
        elif phys:
            return self.Ordering(scheme="phys")
        elif of:
            return self.Ordering(scheme="openfermion")
        else:
            raise TequilaException("NBTensor ordering could not be identified")

    def _verify_ordering_dirac(self, trials=100):
        if len(self.shape) != 4:
            return False
        # dirac ordering: ijkl = <ij|kl> i.e 1212
        # check for two_body symetries: <ij|kl> = <kj|il> , <il|kj>
        elems = self.elems
        n = self.shape[0]
        for _ in range(trials):
            idx = numpy.random.randint(0, n, 4)
            test1 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[2], idx[1], idx[0], idx[3]],
                atol=1.0e-4,
            )
            test2 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[0], idx[3], idx[2], idx[1]],
                atol=1.0e-4,
            )
            test3 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[2], idx[3], idx[0], idx[1]],
                atol=1.0e-4,
            )
            if not (test1 and test2 and test3):
                return False

        return True

    def _verify_ordering_mulliken(self, trials=100):
        if len(self.shape) != 4:
            return False
        # mulliken ordering: ijkl = (ij|kl) i.e 1122
        elems = self.elems
        n = self.shape[0]
        for _ in range(trials):
            idx = numpy.random.randint(0, n, 4)
            test1 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[1], idx[0], idx[2], idx[3]],
                atol=1.0e-4,
            )
            test2 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[0], idx[1], idx[3], idx[2]],
                atol=1.0e-4,
            )
            test3 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[1], idx[0], idx[3], idx[2]],
                atol=1.0e-4,
            )
            if not (test1 and test2 and test3):
                return False

        return True

    def _verify_ordering_of(self, trials=100):
        if len(self.shape) != 4:
            return False
        # openfermion ordering: ijkl = [ij|kl] i.e 1221
        elems = self.elems
        n = self.shape[0]
        for _ in range(trials):
            idx = numpy.random.randint(0, n, 4)
            test1 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[3], idx[1], idx[2], idx[0]],
                atol=1.0e-4,
            )
            test2 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[0], idx[2], idx[1], idx[3]],
                atol=1.0e-4,
            )
            test3 = numpy.isclose(
                elems[idx[0], idx[1], idx[2], idx[3]],
                elems[idx[3], idx[2], idx[1], idx[0]],
                atol=1.0e-4,
            )
            if not (test1 and test2 and test3):
                return False

        return True

    def __init__(
        self,
        elems: numpy.ndarray | None = None,
        active_indices: list | None = None,
        ordering: str | None = None,
        size_full: int | None = None,
        verify=False,
    ):
        """See the class docstring for the parameters."""

        # Set elements
        self.elems = elems
        # Active indices only as list of indices (e.g. spatial orbital indices), not as a dictionary of irreducible
        # representations
        if active_indices is not None:
            self.active_indices = active_indices
        self._passive_indices = None
        self._full_indices = None
        self._indices_set: bool = False

        # Determine order of tensor
        # Assume, that tensor is entered in desired shape, not as flat array.
        self.order = len(self.elems.shape)
        # Can use size_full < self.elems.shape[0] -> 'full' space is to be considered a subspace as well
        if size_full is None:
            self._size_full = self.elems.shape[0]
        else:
            self._size_full = size_full
        # 2-body tensors (<=> order 4) currently allow reordering
        if self.order == 4:
            if ordering is None:
                ordering = self.identify_ordering()
            elif verify:
                try:  # some RDMs are really sloppy (depends on backend)
                    auto_ordering = self.identify_ordering()
                    if auto_ordering is not ordering:
                        warnings.warn(
                            f"Auto identified ordering of NBTensor does not match given ordering: {auto_ordering} vs {ordering}"
                        )
                except Exception:  # noqa: BLE001
                    warnings.warn(f"could not verify odering {ordering}")
            self.ordering = self.Ordering(ordering)
        else:
            if ordering is not None:
                raise NotImplementedError(
                    "Ordering only implemented for tensors of order 4 / 2-body tensors."
                )
            self.ordering = None

    @property
    def shape(self):
        """tuple of int : shape of the tensor."""
        return self.elems.shape

    def __getitem__(self, key):
        """Return ``elems[key]``, using numpy indexing in the current ordering.

        Parameters
        ----------
        key : int, slice, tuple or numpy.ndarray
            Any index accepted by a numpy array.

        Returns
        -------
        numpy.ndarray or scalar
            The selected elements (not an ``NBodyTensor``).
        """
        return self.elems[key]

    def __setitem__(self, key, value):
        """Set ``elems[key] = value``, using numpy indexing in the current ordering.

        Writes go into ``self.elems`` in place, without a copy, so other references to that
        array see the change. The ordering is not re-detected, so a partial write can
        break the symmetries of the ordering until the update is finished.

        Parameters
        ----------
        key : int, slice, tuple or numpy.ndarray
            Any index accepted by a numpy array.
        value : float or numpy.ndarray
            The new elements, broadcast as by numpy.
        """
        self.elems[key] = value

    def sub_lists(self, idx_lists: list | None = None) -> numpy.ndarray:
        """Return the subtensor given by one list of indices per axis.

        For a matrix ``h``, ``h.sub_lists([p, q])`` is ``h[P, Q] for P in p and Q in q``
        (non-contiguous slicing with ``numpy.take``).

        Parameters
        ----------
        idx_lists : list of list of int
            One list per axis (axis 0, 1, ...); None keeps the full axis.
            The length must equal the order of the tensor.

        Returns
        -------
        numpy.ndarray
            The sliced tensor.

        Raises
        ------
        ValueError
            If the number of index lists does not match the order of the tensor.
        """
        # Check if index list has correct size
        if len(idx_lists) != self.order:
            raise ValueError(
                "Need to pass an index list for each dimension!"
                + " Length of idx_lists needs to match order of tensor."
            )

        # Perform slicing via numpy.take
        out = self.elems
        for ax in range(self.order):
            if (
                idx_lists[ax] is not None
            ):  # None means, we want the full space in this direction
                out = numpy.take(out, idx_lists[ax], axis=ax)

        return out

    def set_index_lists(self):
        """Set the passive and full index lists from the active indices and the size."""
        tmp_size = self._size_full
        if self._size_full is None:
            tmp_size = self.elems.shape[0]

        self._passive_indices = [
            i for i in range(tmp_size) if i not in self.active_indices
        ]
        self._full_indices = [i for i in range(tmp_size)]

    def sub_str(self, name: str) -> numpy.ndarray:
        """Return the subtensor given by a string of space labels, one per axis.

        The labels are "a" (active space), "f" (full space, which can be smaller than the
        tensor dimension) and "p" (passive space, full minus active). For a one-body
        tensor, ``h.sub_str("ap")`` is ``h[P, Q] for P in active and Q in passive``.

        Parameters
        ----------
        name : str
            Letters from {"a", "f", "p"}; the length must equal the order of the tensor.

        Returns
        -------
        numpy.ndarray
            The sliced tensor.

        Raises
        ------
        ValueError
            If ``name`` has the wrong length or no active indices were set.
        TequilaException
            If ``name`` contains an invalid letter.
        """
        if not self._indices_set:
            self.set_index_lists()
            self._indices_set = True

        if name is None:
            raise ValueError("No name specified.")
        if len(name) != self.order:
            raise ValueError("Name does not match order of the tensor.")
        if self.active_indices is None:
            raise ValueError(
                "Need to set an active space in order to call this function."
            )

        idx_lists = []
        # Parse name as string of space indices
        for char in name:
            if char.lower() == "a":
                idx_lists.append(self.active_indices)
            elif char.lower() == "p":
                idx_lists.append(self._passive_indices)
            elif char.lower() == "f":
                if self._size_full is None:
                    idx_lists.append(None)
                else:
                    idx_lists.append(self._full_indices)
            else:
                raise TequilaException("Need to specify a valid letter (a,p,f).")

        out = self.sub_lists(idx_lists)

        return out

    def reorder(self, to: str = "of"):
        """Reorder the indices of a two-body tensor in place to the given convention.

        Tensors that are not of order 4 are returned unchanged with a warning.

        Parameters
        ----------
        to : str {"openfermion", "of", "chem", "c", "mulliken", "phys", "p", "dirac"}, optional
            Target ordering. Default is "of".

            - "openfermion": h^pq_rs = int p(1)* q(2)* O(1,2) r(2) s(1), operators a^p a^q a_r a_s.
              Needed for the openfermion library.
            - "chem": h^pq_rs = int p(1) q(1) O(1,2) r(2) s(2). Output by Psi4 and PySCF.
            - "phys": h^pq_rs = int p(1)* q(2)* O(1,2) r(1) s(2), operators a^p a^q a_s a_r.

        Returns
        -------
        NBodyTensor
            The tensor itself (``self``) with reordered elements.
        """
        if self.order != 4:
            warnings.warn("Reordering currently only implemented for two-body tensors.")
            return self

        to = self.Ordering(scheme=to)

        tensor_type = type(self.elems)
        if self.ordering == to:
            return self
        elif self.ordering.is_chem():
            if to.is_of():
                self.elems = numpy.einsum("psqr -> pqrs", self.elems, optimize="greedy")
            elif to.is_phys():
                self.elems = numpy.einsum("prqs -> pqrs", self.elems, optimize="greedy")
        elif self.ordering.is_of():
            if to.is_chem():
                self.elems = numpy.einsum("pqrs -> psqr", self.elems, optimize="greedy")
            elif to.is_phys():
                self.elems = numpy.einsum("pqrs -> pqsr", self.elems, optimize="greedy")
        elif self.ordering.is_phys():
            if to.is_chem():
                self.elems = numpy.einsum("pqrs -> prqs", self.elems, optimize="greedy")
            elif to.is_of():
                self.elems = numpy.einsum("pqsr -> pqrs", self.elems, optimize="greedy")

        # einsum returns a plain array, keep e.g. tq.QTensor
        self.elems = self.elems.view(tensor_type)
        self.ordering = to
        return self


@dataclass
class OrbitalData:
    """Properties of a single orbital; unset properties are None.

    Parameters
    ----------
    irrep : str
        Irrep of the symmetry group, if assigned.
    idx_irrep : int
        Index within the irrep.
    idx_total : int
        Index within the full set of orbitals.
    idx : int
        Index within the active space.
    energy : float
        Orbital energy.
    occ : float
        Occupation number.
    pair : tuple
        Orbitals of the electron pair this orbital belongs to.
    """

    irrep: str = None  # irrep of symmetry group (if assigned)
    idx_irrep: int = None  # index within the irrep
    idx_total: int = None  # index within the total set of orbitals
    idx: int = None  # index within the active space
    energy: float = None  # energy assigned to orbital
    occ: float = None  # occupation number assigned to orbital
    pair: tuple = None  # potential electron pair that the orbital is assigned to

    def __post_init__(self):
        # backward compatibility
        if self.pair is not None and len(self.pair) == 1:
            self.pair = (self.pair[0], self.pair[0])
            self.occ = 2.0  # mark as reference

    def __str__(self):
        return (
            "{"
            + "{}".format(
                "".join(
                    [f"{k}:{v}, " for k, v in self.__dict__.items() if v is not None]
                )
            )
            .rstrip()
            .rstrip(",")
            + "}"
        )


class CholeskyTensor:
    """Two-body integrals stored as Cholesky vectors, (pq|rs) = sum_P L_Ppq L_Prs (chem ordering).

    Stands in for the four-index ``NBodyTensor`` of large molecules: the memory is
    n_vectors * n**2 instead of n**4. It has no ``elems``, so code that needs the full tensor
    must ask for it with ``to_dense``.

    Parameters
    ----------
    vectors : numpy.ndarray
        Cholesky vectors L[P, p, q], shape (n_vectors, n, n).
    tolerance : float, optional
        Tolerance of the decomposition, see ``from_blocks``.

    See Also
    --------
    IntegralManager.get_cholesky_integrals : Active-space integrals from the vectors.

    Examples
    --------
    >>> mol = sun.Molecule(geometry=geometry, basis_set="6-31g", cholesky_tolerance=1e-8)
    >>> L = mol.integral_manager.two_body_integrals  # CholeskyTensor
    """

    # PySCF and Psi4 store a CholeskyTensor when the exact integrals (n**4 * 8 bytes) would take
    # more than auto_bytes, unless ``cholesky_tolerance`` is given
    auto_bytes = 2.0e9
    default_tolerance = 1.0e-8

    def __init__(self, vectors, tolerance=None):
        """See the class docstring."""
        self.vectors = vectors
        self.tolerance = tolerance

    @property
    def shape(self):
        """tuple : shape of the vectors, (n_vectors, n, n)."""
        return self.vectors.shape

    @classmethod
    def from_blocks(cls, diagonal, shell_offsets, eri_block, tolerance=None):
        """Decompose the two-body integrals without building the four-index tensor.

        Pivoted (incomplete) Cholesky decomposition of the matrix (pq|rs) with rows pq and
        columns rs. Columns are requested one shell pair at a time, and it stops when the
        largest diagonal element of the residual is below ``tolerance``, which bounds the
        error of every integral.

        Parameters
        ----------
        diagonal : numpy.ndarray
            Diagonal elements (pq|pq), shape (n, n).
        shell_offsets : sequence of int
            First basis function of every shell, followed by n.
        eri_block : callable
            ``eri_block(I, J)`` returns (pq|rs) for all p, q and r in shell I, s in shell J,
            shape (n, n, n_I, n_J).
        tolerance : float, optional
            Largest diagonal element of the residual. Default is ``default_tolerance`` (1e-8).

        Returns
        -------
        CholeskyTensor
        """
        if tolerance is None:
            tolerance = cls.default_tolerance
        n = diagonal.shape[0]
        shell_offsets = numpy.asarray(shell_offsets)
        shell_of = numpy.repeat(
            numpy.arange(len(shell_offsets) - 1), numpy.diff(shell_offsets)
        )
        d = diagonal.ravel().copy()
        L = numpy.empty((n, n * n))
        k = 0
        while d.max() > tolerance:
            pq = int(d.argmax())
            I, J = shell_of[pq // n], shell_of[pq % n]
            r = numpy.arange(shell_offsets[I], shell_offsets[I + 1])
            s = numpy.arange(shell_offsets[J], shell_offsets[J + 1])
            cols = (r[:, None] * n + s[None, :]).ravel()
            # residual columns of this shell pair
            block = eri_block(I, J).reshape(n * n, len(cols)) - L[:k].T @ L[:k, cols]
            while True:
                j = int(d[cols].argmax())
                if d[cols[j]] <= tolerance:
                    break
                v = block[:, j] / numpy.sqrt(d[cols[j]])
                if k == len(L):
                    L.resize((k + n, n * n), refcheck=False)  # in place, no second copy
                L[k] = v
                k += 1
                d -= v * v
                block -= numpy.outer(v, v[cols])
        L.resize((k, n * n), refcheck=False)
        return cls(L.reshape(k, n, n), tolerance=tolerance)

    @classmethod
    def from_dense(cls, g, tolerance=None):
        """Decompose dense two-body integrals.

        Parameters
        ----------
        g : numpy.ndarray
            Integrals (pq|rs) in chem ordering, shape (n, n, n, n).
        tolerance : float, optional
            See ``from_blocks``.

        Returns
        -------
        CholeskyTensor
        """
        n = g.shape[0]
        return cls.from_blocks(
            numpy.einsum("pqpq -> pq", g),
            range(n + 1),
            lambda i, j: g[:, :, i : i + 1, j : j + 1],
            tolerance=tolerance,
        )

    def transform(self, C):
        """Return the vectors in the orbitals C[basis function, orbital], L_P -> C^T L_P C.

        Done in blocks of vectors with two large matrix products each (L_P is symmetric,
        so C^T L_P C = (L_P C)^T C), so there is no half-transformed copy of all of them.

        Returns
        -------
        CholeskyTensor
        """
        L = self.vectors
        n, m = C.shape
        La = numpy.empty((len(L), m, m))
        for b in range(0, len(L), 128):
            Y = (L[b : b + 128].reshape(-1, n) @ C).reshape(-1, n, m)
            La[b : b + 128] = (Y.transpose(0, 2, 1).reshape(-1, n) @ C).reshape(
                -1, m, m
            )
        return CholeskyTensor(La, tolerance=self.tolerance)

    def pair_integrals(self):
        """Return J[p, q] = (pp|qq) and K[p, q] = (pq|qp), the integrals pair states need.

        Returns
        -------
        tuple of numpy.ndarray
            ``(J, K)``, both of shape (n, n).
        """
        d = numpy.einsum("Ppp -> Pp", self.vectors)
        return d.T @ d, numpy.einsum("Ppq, Ppq -> pq", self.vectors, self.vectors)

    def to_dense(self):
        """Return the four-index integrals (n**4 memory) as ``NBodyTensor`` in chem ordering."""
        g = numpy.einsum(
            "Pij, Pkl -> ijkl", self.vectors, self.vectors, optimize="greedy"
        )
        return NBodyTensor(elems=g, ordering="chem")


class IntegralManager:
    """Store the integrals in the original basis and transform them to molecular orbitals on demand.

    The integrals are kept in the basis they were computed in; the orbitals are defined by
    the coefficient matrix ``orbital_coefficients``. Active spaces are applied when integrals are requested.

    Parameters
    ----------
    one_body_integrals : numpy.ndarray
        One-body integrals in the basis, shape (n, n).
    two_body_integrals : NBodyTensor or CholeskyTensor
        Two-body integrals in the basis, shape (n, n, n, n), or their Cholesky vectors,
        which take n_vectors * n**2 instead of n**4 memory.
    basis_name : str, optional
        Name of the basis.
    orbital_type : str, optional
        Kind of the orbitals, e.g. ``"hf"``, ``"pno"``, ``"native"`` or
        ``"orthonormalized-<basis>-basis"``. Default is ``"unknown"``.
    constant_term : float, optional
        Constant energy term, usually the nuclear repulsion.
    orbital_coefficients : numpy.ndarray, optional
        Coefficient matrix C[basis function, orbital]. Default is the symmetrically
        (Loewdin) orthonormalized basis.
    active_space : ActiveSpaceData
        Active and reference orbitals.
    overlap_integrals : numpy.ndarray, optional
        Overlap matrix of the basis. Default is the identity.
    orbitals : list of OrbitalData, optional
        Orbital properties. Default is one entry per orbital with only the indices set.
    basis_convention : str, optional
        AO ordering of the orbital coefficients: "pyscf", "psi4", "nwchem", "frayedends", "custom" or
        None (unknown).

    Raises
    ------
    TequilaException
        If ``two_body_integrals`` cannot be reordered to "chem" ordering, or
        ``basis_convention`` is unknown.
    """

    _overlap_integrals: numpy.ndarray | None = None
    _one_body_integrals: numpy.ndarray | None = None
    _two_body_integrals: NBodyTensor | None = None
    _constant_term: float | None = None
    _basis_name: str = "unknown"
    _orbital_type: str = "unknown"  # e.g. "hf", "pno", "native"
    # the program whose AO ordering the rows of the orbital coefficients follow, set by the backend
    # ("pyscf", "psi4", "nwchem", "frayedends"), "custom" for an own AO basis, None if unknown or without AOs
    _basis_convention: str | None = None
    _orbital_coefficients: numpy.ndarray | None = None
    _active_space: ActiveSpaceData | None = None
    _orbitals: list[OrbitalData] | None = None

    def __init__(
        self,
        one_body_integrals,
        two_body_integrals,
        basis_name="unknown",
        orbital_type="unknown",
        constant_term=0.0,
        orbital_coefficients=None,
        active_space=None,
        overlap_integrals=None,
        orbitals=None,
        basis_convention=None,
        *args,
        **kwargs,
    ):
        self._one_body_integrals = one_body_integrals
        self._two_body_integrals = two_body_integrals
        self._constant_term = constant_term
        self._basis_name = basis_name
        self._orbital_type = orbital_type
        if basis_convention not in (
            "pyscf",
            "psi4",
            "nwchem",
            "frayedends",
            "custom",
            None,
        ):
            raise TequilaException(
                f"unknown basis_convention {basis_convention}, use pyscf, psi4, nwchem, frayedends, custom or None"
            )
        self._basis_convention = basis_convention

        assert len(self._one_body_integrals.shape) == 2
        if isinstance(two_body_integrals, CholeskyTensor):
            assert two_body_integrals.shape[1:] == self._one_body_integrals.shape
        else:
            assert len(self._two_body_integrals.shape) == 4
            try:
                two_body_integrals = two_body_integrals.reorder(to="chem")
            except Exception as E:
                raise TequilaException(
                    f"{E!s}\ntwo_body_integrals given in wrong format. Needs to be a sun.chemistry.NBodyTensor in chem ordering.\n{type(two_body_integrals)!s} with ordering={two_body_integrals.ordering!s}"
                ) from E

            for i in range(4):
                assert (
                    self._one_body_integrals.shape[0]
                    == self._two_body_integrals.elems.shape[i]
                )
        assert self._one_body_integrals.shape[0] == self._one_body_integrals.shape[1]

        if overlap_integrals is None:
            overlap_integrals = numpy.eye(one_body_integrals.shape[0])
        self._overlap_integrals = overlap_integrals
        assert self._overlap_integrals.shape == self._one_body_integrals.shape

        if orbital_coefficients is None:
            # default are symmetrically orthogonalized orbitals in the given basis
            from sunrise.orbital_transformations.loewdin import (
                get_native_coefficients,
            )

            orbital_coefficients = get_native_coefficients(self)
        self._orbital_coefficients = orbital_coefficients

        if orbitals is None:
            orbitals = [
                OrbitalData(idx_total=i, idx=i)
                for i in range(one_body_integrals.shape[0])
            ]

        self._orbitals = orbitals
        self.active_space = active_space

    def __deepcopy__(self, memo):
        """Return a deep copy that shares the Cholesky vectors (never changed in place, can be GBs)."""
        if isinstance(self._two_body_integrals, CholeskyTensor):
            memo[id(self._two_body_integrals)] = self._two_body_integrals
        result = object.__new__(type(self))
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            setattr(result, key, deepcopy(value, memo))
        return result

    @property
    def active_orbitals(self):
        """list of OrbitalData : the active orbitals."""
        return [self._orbitals[i] for i in self._active_space.active_orbitals]

    @property
    def orbitals(self):
        """list of OrbitalData : all orbitals."""
        return self._orbitals

    @property
    def active_space(self):
        """ActiveSpaceData : active space data. Setting it updates the active-space index of each orbital."""
        return self._active_space

    @active_space.setter
    def active_space(self, other):
        self._active_space = other
        for x in self._orbitals:
            x.idx = None
        for ii, i in enumerate(other.active_orbitals):
            self._orbitals[i].idx = ii

    @property
    def reference_orbitals(self):
        """list of OrbitalData : the reference orbitals."""
        return [self._orbitals[i] for i in self.active_space.reference_orbitals]

    @property
    def active_reference_orbitals(self):
        """list of OrbitalData : the reference orbitals that are in the active space."""
        return [
            self._orbitals[i]
            for i in self.active_space.active_orbitals
            if i in self.active_space.reference_orbitals
        ]

    @property
    def singly_occupied_orbitals(self):
        """list of OrbitalData : orbitals occupied by one spin-up electron in the reference (always active)."""
        return [
            self._orbitals[i]
            for i in self.active_space.active_orbitals
            if i in self.active_space.singly_occupied_orbitals
        ]

    @property
    def overlap_integrals(self):
        """numpy.ndarray : overlap integrals of the basis functions (not molecular orbitals; no active space)."""
        return self._overlap_integrals

    @property
    def one_body_integrals(self):
        """numpy.ndarray : one-body integrals of the basis functions (not molecular orbitals; no active space)."""
        return self._one_body_integrals

    @property
    def two_body_integrals(self):
        """numpy.ndarray : two-body integrals of the basis functions in "chem" (Mulliken) ordering (not molecular orbitals; no active space).

        ``integrals[a, b, c, d] = (ab|cd) = <ac|g|bd>``.
        """
        return self._two_body_integrals

    @property
    def constant_term(self):
        """float : constant energy term, usually the nuclear repulsion (no active space considered)."""
        return self._constant_term

    @property
    def orbital_coefficients(self):
        """numpy.ndarray : orbital coefficient matrix ``C[basis function, orbital]``.

        Setting it checks that the orbitals are orthonormal and resets the orbital
        data (irrep, energy, ...) except for the indices.
        """
        return self._orbital_coefficients

    @orbital_coefficients.setter
    def orbital_coefficients(self, other):
        self.verify_orbital_coefficients(orbital_coefficients=other)
        self._orbital_coefficients = other
        for i, x in enumerate(self._orbitals):
            y = OrbitalData(idx=x.idx, idx_total=x.idx_total)
            self._orbitals[i] = y

    def is_unitary(self, U):
        """Return whether ``U`` is a unitary matrix."""
        if len(U.shape) != 2:
            return False
        if U.shape[0] != U.shape[1]:
            return False
        test = (U.conj().T).dot(U) - numpy.eye(U.shape[0])
        return numpy.isclose(numpy.linalg.norm(test), 0.0)

    def transform_orbitals(self, U, name=None):
        """Rotate the orbitals in place with a unitary matrix, ``C -> C U``.

        Parameters
        ----------
        U : numpy.ndarray
            Unitary matrix, first index is the old orbital (summed over), second the new orbital.
        name : str, optional
            New orbital type. By default "-transformed" is appended to the current one.
        """
        assert self.is_unitary(U)
        self.orbital_coefficients = numpy.einsum(
            "ix, xj -> ij", self.orbital_coefficients, U, optimize="greedy"
        )
        if name is None:
            self._orbital_type += "-transformed"
        else:
            self._orbital_type = name

    def get_integrals(
        self,
        orbital_coefficients=None,
        ordering="openfermion",
        ignore_active_space=False,
        *args,
        **kwargs,
    ):
        """Return the integrals in the molecular orbital basis.

        Frozen reference orbitals are folded into the constant term and the one-body integrals
        unless the active space is ignored. Only the frozen and active orbitals are transformed,
        so the memory of the two-body step grows with their number, not with the basis size.

        Parameters
        ----------
        orbital_coefficients : numpy.ndarray, optional
            Coefficients C[basis function, orbital] over the full basis. Default are the stored ones.
        ordering : str, optional
            Ordering of the two-body integrals. Default is "openfermion".
        ignore_active_space : bool, optional
            Return the integrals of all orbitals.

        Returns
        -------
        tuple
            ``(c, h, g)``: constant term (float), one-body integrals (numpy.ndarray) and two-body integrals (NBodyTensor).
        """
        if orbital_coefficients is None:
            orbital_coefficients = self.orbital_coefficients

        c = self.constant_term
        use_active_space = not ignore_active_space and self._active_space is not None
        if use_active_space:
            assert self.verify_orbital_coefficients(
                orbital_coefficients=orbital_coefficients
            )
            frozen = self._active_space.frozen_reference_orbitals
            # only frozen and active orbitals enter the result: n**4 instead of N**4 memory
            subset = frozen + list(self._active_space.active_orbitals)
            orbital_coefficients = orbital_coefficients[:, subset]
        h = self._get_transformed_one_body_integrals(
            orbital_coefficients=orbital_coefficients, verify=not use_active_space
        )
        g = self._get_transformed_two_body_integrals(
            orbital_coefficients=orbital_coefficients,
            ordering=ordering,
            verify=not use_active_space,
        )
        if use_active_space:
            g = g.reorder(to="openfermion").elems

            active_integrals = get_active_space_integrals(
                one_body_integrals=h,
                two_body_integrals=g,
                occupied_indices=list(range(len(frozen))),
                active_indices=list(range(len(frozen), len(subset))),
            )

            c = active_integrals[0] + c

            h = active_integrals[1]
            g = NBodyTensor(elems=active_integrals[2], ordering="openfermion")
        g.reorder(to=ordering)
        return c, h, g

    def get_cholesky_integrals(self, orbital_coefficients=None):
        """Return the active-space integrals with the two-body part as Cholesky vectors.

        Like ``get_integrals``, with the frozen reference orbitals folded into the constant
        term and the one-body integrals, but no four-index tensor is built: the memory is
        n_vectors * n**2.

        Parameters
        ----------
        orbital_coefficients : numpy.ndarray, optional
            Coefficients C[basis function, orbital] over the full basis. Default are the stored ones.

        Returns
        -------
        tuple
            ``(c, h, L)``: constant term (float), one-body integrals of the active orbitals
            (numpy.ndarray) and their two-body integrals (CholeskyTensor).

        Raises
        ------
        TequilaException
            If the two-body integrals are not stored as Cholesky vectors (``cholesky_tolerance``).
        """
        L = self.two_body_integrals
        if not isinstance(L, CholeskyTensor):
            raise TequilaException(
                "get_cholesky_integrals: the two-body integrals are not stored as Cholesky vectors"
            )
        if orbital_coefficients is None:
            orbital_coefficients = self.orbital_coefficients
        frozen, active = [], list(range(orbital_coefficients.shape[1]))
        if self._active_space is not None:
            frozen = self._active_space.frozen_reference_orbitals
            active = list(self._active_space.active_orbitals)
        Cf = orbital_coefficients[:, frozen]
        Ca = orbital_coefficients[:, active]
        L = L.vectors
        # Fock operator of the frozen orbitals: h + 2 J - K (matrix products, einsum would copy L)
        X = L @ Cf
        Xt = X.transpose(1, 0, 2).reshape(len(Cf), -1)
        F = self.one_body_integrals + 2.0 * numpy.tensordot(
            numpy.einsum("xc, Pxc -> P", Cf, X), L, axes=1
        )
        F -= Xt @ Xt.T
        c = self.constant_term + float(
            numpy.einsum("xc, xy, yc ->", Cf, self.one_body_integrals + F, Cf)
        )
        return c, Ca.T @ F @ Ca, self.two_body_integrals.transform(Ca)

    def _get_transformed_one_body_integrals(
        self, orbital_coefficients=None, verify=True
    ):
        if orbital_coefficients is None:
            orbital_coefficients = self.orbital_coefficients
        elif verify:
            assert self.verify_orbital_coefficients(
                orbital_coefficients=orbital_coefficients
            )
        h = self.one_body_integrals
        h = numpy.einsum("ix, xj -> ij", h, orbital_coefficients, optimize="greedy")
        h = numpy.einsum("xj, xi -> ij", h, orbital_coefficients, optimize="greedy")

        return h

    def _get_transformed_two_body_integrals(
        self, orbital_coefficients=None, ordering="openfermion", verify=True
    ):
        if orbital_coefficients is None:
            orbital_coefficients = self.orbital_coefficients
        elif verify:
            assert self.verify_orbital_coefficients(
                orbital_coefficients=orbital_coefficients
            )

        g = self.two_body_integrals
        if isinstance(g, CholeskyTensor):
            # only the tensor of the requested orbitals is four-index
            g = g.transform(orbital_coefficients).to_dense().elems
        else:
            g = g.reorder("chem").elems
            g = numpy.einsum(
                "ijkx, xl -> ijkl", g, orbital_coefficients, optimize="greedy"
            )
            g = numpy.einsum(
                "ijxl, xk -> ijkl", g, orbital_coefficients, optimize="greedy"
            )
            g = numpy.einsum(
                "ixkl, xj -> ijkl", g, orbital_coefficients, optimize="greedy"
            )
            g = numpy.einsum(
                "xjkl, xi -> ijkl", g, orbital_coefficients, optimize="greedy"
            )
        g = NBodyTensor(elems=numpy.asarray(g), ordering="chem")
        g = g.reorder(to=ordering)

        return g

    def verify_orbital_coefficients(self, orbital_coefficients, tolerance=1.0e-5):
        """Return whether orbital coefficients define an orthonormal set of orbitals.

        Parameters
        ----------
        orbital_coefficients : numpy.ndarray
            Coefficients C[basis function, orbital].
        tolerance : float, optional
            Maximal norm of the deviation of C^T S C from the identity. Default is 1e-5.

        Returns
        -------
        bool
            True if the overlap matrix of the basis is transformed to the unit matrix.
        """
        S = self.overlap_integrals
        St = numpy.einsum("ix, xj -> ij", S, orbital_coefficients, optimize="greedy")
        St = numpy.einsum("xj, xi -> ij", St, orbital_coefficients, optimize="greedy")
        return numpy.linalg.norm(St - numpy.eye(S.shape[0])) < tolerance

    def basis_is_orthogonal(self, tolerance=1.0e-5):
        """Return whether the overlap matrix of the basis is the identity within ``tolerance``."""
        S = self.overlap_integrals
        return numpy.linalg.norm(S - numpy.eye(S.shape[0])) < tolerance

    def active_space_is_trivial(self):
        """Return whether all orbitals are active."""
        return len(self.active_orbitals) == len(self.orbitals)

    def __str__(self):
        result = "\nIntegralManager:\n"
        result += "ActiveSpace:\n"
        result += str(self.active_space)
        result += "Orbitals:\n"
        for x in self.orbitals:
            result += str(x) + "\n"
        return result

    def print_basis_info(self, print_coefficients=True, *args, **kwargs) -> None:
        """Print basis, orbital type, active and reference orbitals and, optionally, the orbital coefficients.

        Prints the basis name, the orbital type, whether the basis is orthogonal, the number of
        basis functions, the active orbitals and the reference (occupied) orbitals, all as total
        indices. If ``print_coefficients``, it then prints every current orbital with its data
        (index, irrep, energy, ...) and its coefficients in the basis functions.

        Parameters
        ----------
        print_coefficients : bool, optional
            Also print every orbital with its coefficients. Default is True.
        *args, **kwargs
            Passed to ``print``, e.g. ``file``.
        """
        print("{:15} : {}".format("basis_name", self._basis_name), *args, **kwargs)
        print("{:15} : {}".format("orbital_type", self._orbital_type), *args, **kwargs)
        print(
            "{:15} : {}".format("basis convention", self._basis_convention),
            *args,
            **kwargs,
        )
        print(
            "{:15} : {}".format("orthogonal basis", self.basis_is_orthogonal()),
            *args,
            **kwargs,
        )
        print(
            "{:15} : {}".format("basis functions", self.one_body_integrals.shape[0]),
            *args,
            **kwargs,
        )
        print(
            "{:15} : {}".format(
                "active orbitals", [o.idx_total for o in self.active_orbitals]
            ),
            *args,
            **kwargs,
        )
        print(
            "{:15} : {}".format(
                "reference", [x.idx_total for x in self.reference_orbitals]
            ),
            *args,
            **kwargs,
        )

        if not print_coefficients:
            return

        print("Current Orbitals", *args, **kwargs)
        for i, x in enumerate(self.orbitals):
            print(x, *args, **kwargs)
            print("coefficients: ", self.orbital_coefficients[:, i], *args, **kwargs)
