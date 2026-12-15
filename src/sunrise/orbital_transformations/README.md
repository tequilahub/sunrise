# orbital_transformations – orbital bases of a molecule

Builds molecules in other orbital bases than the canonical Hartree-Fock ones. Each basis lives in its own subpackage and is available as a molecule method for all natures, and by name through `mol.use_orbitals`:

| Subpackage | Orbitals | Molecule method | `use_orbitals` name |
|---|---|---|---|
| `loewdin` | native (Löwdin, orthonormalized atomic) orbitals | `use_native_orbitals()` | `"loewdin"` or `"native"` |
| `CLPO` | Chemist's Localized Property-optimized Orbitals and hybrid atomic orbitals | `use_CLPO_orbitals()`, `use_HAO_orbitals()` | `"CLPO"`, `"HAO"` |
| `MEAO` | maximally entangled atomic orbitals | `use_MEAO_orbitals()` | `"MEAO"` |

`use_orbitals` passes keyword arguments on to the method:
```python
import sunrise as sun

mol = sun.Molecule(geometry="H 0 0 0\nH 0 0 0.7", basis_set="sto-3g")
mol = mol.use_orbitals("loewdin")  # same as mol.use_native_orbitals()
mol = mol.use_orbitals("CLPO", atom_edges=[(0, 1)])  # keywords go to use_CLPO_orbitals
```

## Shared functions

Orthogonalization and active-space matching of orbital coefficients, used by all the orbital bases. They live in `orbital_transformation.py` and are imported from the package, e.g. `from sunrise.orbital_transformations import transform`.

| Function | Returns |
|---|---|
| `orthogonalize(c, s)` | Löwdin-orthonormalized orbital coefficients |
| `orthogonalize_active_space(c, s, frozen_idx, active_idx)` | coefficients with the active orbitals orthonormalized against the frozen ones |
| `get_active`, `get_core` | the orbitals of a new basis that best span the active space of the old one, or the old orbitals to freeze |
| `transform(modified, original)` | molecule with the orbitals of `modified` as active space and those of `original` as core, + the map of the active orbitals |

## loewdin – native orbitals

The **native orbitals** are the atomic basis functions, symmetrically (Löwdin) orthonormalized. For standard basis sets these are the orthonormalized Gaussian basis functions, so each orbital stays centered on its atom. With a frozen core, the active native orbitals are those with the smallest overlap with the core orbitals. For hybrid molecules the F/B selection is carried over to the new orbitals, so check that it is still what you want.

<p align="center"><img src="loewdin_h4.png" width="750" alt="Canonical and native orbitals of H4"/></p>

*Canonical and native orbitals of a stretched H₄ chain: the canonical orbitals spread over the whole chain, the native ones sit on one atom each.*

| Function | Returns |
|---|---|
| `generate_loewdin_molecule(mol, core=None, frozen=None, active=None)` | molecule in native basis, of the same nature as `mol` |
| `get_native_coefficients(integral_manager)` | coefficients of the native orbitals, $S^{-1/2}$ |
| `transform_to_native_orbitals(integral_manager)` | nothing, puts the native orbitals into the integral manager (no core or active space) |

```python
mol = sun.Molecule(geometry="H 0 0 0\nHe 0 0 1.5\nH 0 0 3.0", basis_set="sto-3g")
mol = mol.use_native_orbitals(core=[0])  # active: the 1s orbitals of the two H
```

`frozen`, `core` and `active` are indices in the active space, so a frozen core needs no extra molecule: `frozen`
and `core` take active orbitals of `mol` out too (`core` ones doubly occupied, `frozen` ones occupied as in
Hartree-Fock, so virtual ones stay frozen but empty; an orbital in both is core), `active` picks orbitals of the
default `mol.use_native_orbitals()` (look at them with `print_basis_info` or a plot). `unfreeze` takes frozen
orbitals (index in the full list) back into the active space first. The same holds for `use_CLPO_orbitals` and
`use_HAO_orbitals`.

```python
mol = sun.Molecule(
    geometry="H 0 0 0\nBe 0 0 1.3\nH 0 0 2.6", basis_set="sto-3g"
)  # Be 1s frozen
mol.use_native_orbitals().print_basis_info()  # pick the active orbitals from here
# Be 1s and one more orbital frozen
mol_small = mol.use_native_orbitals(active=[0, 1, 2, 3, 4])
# all orbitals active, as with frozen_core=False
mol_all = mol.use_native_orbitals(unfreeze=[0])
```

## CLPO – localized orbitals of bonds and lone pairs

Localized orbital bases that look like the chemist's picture of bonds and lone pairs:
- **HAO** – hybrid atomic orbitals (sp, sp², sp³-like hybrids on each atom).
- **CLPO** – Chemist's Localized Property-optimized Orbitals: bonding/antibonding orbitals and lone pairs built from the HAOs.

Because each bond becomes an orbital *pair*, CLPOs also give a natural graph of **edges** to use in pair ansätze such as SPA ([Kottmann & Aspuru-Guzik, PRA 2022](https://doi.org/10.1103/PhysRevA.105.032449)). The localization is done with [JANPA](https://janpa.sourceforge.net/) ([Nikolaienko et al., Comput. Theor. Chem. 2014](https://doi.org/10.1016/j.comptc.2014.10.002)); CLPOs are introduced in [Nikolaienko & Bulavin, Int. J. Quantum Chem. 2019](https://doi.org/10.1002/qua.25798) through a PySCF or Psi4 interface; NWChem molecules pass their own Hartree-Fock orbitals to the PySCF one.

<p align="center"><img src="clpo_h4.png" width="650" alt="CLPO orbitals of H4"/></p>

*CLPOs of a stretched H₄ chain: each bond (0,1) and (2,3) gets a bonding and an antibonding orbital, giving the SPA edges `[(0, 1), (2, 3)]`.*

| Function | Returns |
|---|---|
| `generate_HAO_molecule(mol)` | molecule in HAO basis |
| `generate_HAO_molecule_edges(mol)` | molecule in HAO basis + the SPA edges on the HAOs: `(hybrid, H)` for each bond, `(hybrid,)` for each lone pair |
| `generate_CLPO_molecule(mol)` | molecule in CLPO basis |
| `generate_CLPO_molecule_edges(mol, atom_edges=None)` | molecule in CLPO basis + the orbital pairs of each bond, to use as SPA edges (`atom_edges` imposes bonds between atoms, the others come from the atom connectivity) |

The same is available as molecule methods for all natures: `mol.use_HAO_orbitals()`, `mol.use_HAO_orbitals_and_edges()`, `mol.use_CLPO_orbitals()`, `mol.use_CLPO_orbitals_and_edges()` and `mol.get_spa_edges()`.

UHF references (e.g. a broken-symmetry `scf.UHF` passed as `pyscf_object`, or the Psi4 option `reference uhf`) need `spin_average=True`: the HAOs and CLPOs are then built from the spin-averaged density. Without it they raise `NotImplementedError`, since a sunrise molecule holds a single set of orbitals.

```python
from pyscf import scf

# a sunrise molecule is closed shell: it gives the geometry and the atomic orbitals, PySCF runs the open-shell OH radical on them
mol = sun.Molecule(
    geometry="O 0 0 0\nH 0 0 0.97", basis_set="6-31g", backend="pyscf", charge=-1
)
pfmol = sun.MoleculeToPyscf(mol)
pfmol.charge, pfmol.spin = 0, 1
pfmol.build()
uhf = scf.UHF(pfmol).run()
mol, edges = generate_CLPO_molecule_edges(mol, pyscf_object=uhf, spin_average=True)
```

The singly occupied orbital sits at occupation 1 in the spin-averaged density, right at the lone pair limit, so JANPA warns about it and its edge should be taken with care.

```python
from sunrise.orbital_transformations.CLPO import generate_CLPO_molecule_edges

mol = sun.Molecule(geometry="N 0 0 0\nN 0 0 1.098", basis_set="sto-3g", backend="pyscf")
mol, edges = generate_CLPO_molecule_edges(mol)
U = mol.make_ansatz("HCB-SPA", edges=edges)
sun.plot_MO(mol, filename="N2_CLPO")  # look at the orbitals
```

## MEAO – maximally entangled atomic orbitals

**Maximally entangled atomic orbitals** (MEAO, [Ding, Matito & Schilling, arXiv 2025](https://arxiv.org/abs/2501.15699)) are atom-centered orbitals defined through orbital entanglement. They are optimized in the space of the intrinsic atomic orbitals (IAOs) of the Hartree-Fock occupied orbitals, with the original [MEAO](https://github.com/schilling-group/MEAO) code through PySCF. MEAO is not installed with sunrise:
```bash
pip install "MEAO @ git+https://github.com/schilling-group/MEAO"
```

<p align="center"><img src="meao_beh2.png" width="750" alt="MEAOs of BeH2"/></p>

*Valence MEAOs of BeH₂ (example below): two Be hybrids (1, 4), each pointing at one H, and the H 1s orbitals (5, 6). The Be 1s core (0) and the Be 2p perpendicular to the bond axis (2, 3) are not shown.*

| Function | Returns |
|---|---|
| `generate_MEAO_molecule(mol, minao=None)` | molecule in MEAO basis; for basis sets larger than `minao` the MEAOs are completed by their orthonormal complement |

The reference basis `minao` of the MEAOs does not need to be chosen: by default it is PySCF's `"minao"`, as in the examples of MEAO, with `"sto-3g"` on the elements where `"minao"` has fewer shells (e.g. no 2p on Be or Li). It can still be passed, as a basis name or a dict with one basis per element.

The same is available as molecule method for all natures: `mol.use_MEAO_orbitals()`. With a frozen core (the default) the core MEAOs are replaced by the canonical core orbitals; use `frozen_core=False` to get exactly the orbitals of the original code.

```python
mol = sun.Molecule(geometry="Be 0 0 0\nH 0 0 1.3\nH 0 0 -1.3", basis_set="sto-3g")
meao_mol = mol.use_MEAO_orbitals()  # no parameter needed: "minao", with "sto-3g" on Be
sun.plot_MO(meao_mol, filename="BeH2_MEAO")  # look at the orbitals

# minao can still be chosen, for all elements or per element
meao_mol = mol.use_MEAO_orbitals(minao="sto-3g")
meao_mol = mol.use_MEAO_orbitals(minao={"Be": "sto-3g", "H": "minao"})
```

**See also:** [CLPO example](../../../examples/CLPO_orbitals/clpo_example.py) · [UHF CLPO example](../../../examples/CLPO_orbitals/clpo_uhf_example.py) · [HAO example](../../../examples/Hybrid_Atomic_Orbitals/HAO.py) · [tests](../../../tests/test_chemistry.py)
