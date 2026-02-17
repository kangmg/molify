import logging
from typing import Union

import numpy as np
import ase
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)


def _is_3d(mol: Chem.Mol) -> bool:
    """Check for real 3D coordinates (handles unset Is3D flag)."""
    if mol.GetNumConformers() == 0:
        return False
    conf = mol.GetConformer(0)
    return conf.Is3D() or np.any(np.abs(conf.GetPositions()[:, 2]) > 1e-8)


def _needs_hydrogens(mol: Chem.Mol) -> bool:
    """Check if any heavy atom has unfilled implicit valence."""
    return any(a.GetNumImplicitHs() > 0 for a in mol.GetAtoms())


def _conformer_to_atoms(mol: Chem.Mol, conf_id: int, smiles: str) -> ase.Atoms:
    """Extract ASE Atoms from a specific conformer."""
    conf = mol.GetConformer(conf_id)
    atoms = ase.Atoms(
        positions=conf.GetPositions(),
        numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
    )
    atoms.info["smiles"] = smiles
    atoms.info["connectivity"] = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondTypeAsDouble())
        for b in mol.GetBonds()
    ]
    charges = [a.GetFormalCharge() for a in mol.GetAtoms()]
    if any(c != 0 for c in charges):
        atoms.set_initial_charges(charges)
    return atoms


def rdkit2ase(
    mol: Chem.Mol,
    seed: int = 42,
    allow_conformers: bool = False,
) -> Union[ase.Atoms, list[ase.Atoms]]:
    """Convert an RDKit molecule to ASE Atoms, preserving existing 3D info.

    Workflow
    --------
    1. Detect real 3D conformer (flag + z-coordinate fallback).
    2. Determine bonds if missing (XYZ-loaded molecules).
    3. Add hydrogens only where implicit valence remains unfilled.
    4. Validate added H positions (guard against (0,0,0) failures).
    5. Fall back to SMILES-based embedding only when no 3D info exists.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        Input molecule.
    seed : int, optional
        Random seed for fallback conformer generation.
    allow_conformers : bool, optional
        If True, always return ``list[ase.Atoms]`` (one per conformer).

    Returns
    -------
    ase.Atoms or list[ase.Atoms]
    """
    if mol.GetNumAtoms() == 0:
        return [] if allow_conformers else ase.Atoms()

    mol = Chem.RWMol(mol)
    has_3d = _is_3d(mol)

    # --- Determine bonds if missing (XYZ case) ---
    if mol.GetNumBonds() == 0 and has_3d:
        try:
            from rdkit.Chem import rdDetermineBonds
            rdDetermineBonds.DetermineBonds(mol)
        except Exception as e:
            logger.warning(f"DetermineBonds failed (connectivity will be empty): {e}")

    # --- Add hydrogens only where needed ---
    n_atoms_before = mol.GetNumAtoms()
    if _needs_hydrogens(mol):
        mol = Chem.AddHs(mol, addCoords=has_3d)

    # Validate: new H atoms should not sit at origin
    if has_3d and mol.GetNumAtoms() > n_atoms_before:
        pos = mol.GetConformer(0).GetPositions()
        new_h_pos = pos[n_atoms_before:]
        if np.all(np.abs(new_h_pos) < 1e-10):
            logger.warning(
                "AddHs produced (0,0,0) coordinates for H atoms; "
                "re-embedding with EmbedMolecule."
            )
            AllChem.EmbedMolecule(mol, randomSeed=seed)
            has_3d = _is_3d(mol)  # refresh

    # --- SMILES for metadata ---
    try:
        smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:
        smiles = Chem.MolToSmiles(mol) if mol.GetNumBonds() > 0 else ""
        logger.debug(f"RemoveHs failed; raw SMILES used: '{smiles}'")

    # --- Generate conformer only as fallback ---
    if not has_3d:
        logger.warning("No 3D conformer found; falling back to SMILES embedding.")
        if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
            if not smiles:
                raise RuntimeError("No 3D coords and no valid SMILES to embed from.")
            fresh = Chem.AddHs(Chem.MolFromSmiles(smiles))
            if fresh is None or AllChem.EmbedMolecule(fresh, randomSeed=seed) != 0:
                raise RuntimeError(f"Cannot generate 3D conformer for: {smiles}")
            mol = fresh
            logger.warning("Used fresh SMILES mol; atom indices may differ from input.")

    # --- Return (always list if allow_conformers) ---
    if allow_conformers:
        return [
            _conformer_to_atoms(mol, i, smiles)
            for i in range(mol.GetNumConformers())
        ]
    return _conformer_to_atoms(mol, 0, smiles)


def rdkit2networkx(mol: Chem.Mol) -> nx.Graph:
    """Convert an RDKit molecule to a NetworkX graph.

    Parameters
    ----------
    mol : rdkit.Chem.Mol
        RDKit molecule object to be converted

    Returns
    -------
    networkx.Graph
        Undirected graph representing the molecule where:

        Nodes contain:
            * atomic_number (int): Atomic number
            * original_index (int): RDKit atom index
            * charge (int): Formal charge
        Edges contain:
            * bond_order (float): Bond order (1.0, 1.5, 2.0, or 3.0)

    Notes
    -----
    Bond orders are converted as follows:
        * SINGLE -> 1.0
        * DOUBLE -> 2.0
        * TRIPLE -> 3.0
        * AROMATIC -> 1.5

    Examples
    --------
    >>> from rdkit import Chem
    >>> from molify import rdkit2networkx
    >>> mol = Chem.MolFromSmiles('C=O')
    >>> graph = rdkit2networkx(mol)
    >>> len(graph.nodes)
    4
    >>> len(graph.edges)
    3
    """
    mol = Chem.AddHs(mol)
    graph = nx.Graph()
    for atom in mol.GetAtoms():
        graph.add_node(
            atom.GetIdx(),
            atomic_number=atom.GetAtomicNum(),
            original_index=atom.GetIdx(),
            charge=atom.GetFormalCharge(),
        )

    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        bond_order = 0
        if bond_type == Chem.BondType.SINGLE:
            bond_order = 1
        elif bond_type == Chem.BondType.DOUBLE:
            bond_order = 2
        elif bond_type == Chem.BondType.TRIPLE:
            bond_order = 3
        elif bond_type == Chem.BondType.AROMATIC:
            bond_order = 1.5

        graph.add_edge(
            bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond_order=bond_order
        )
    return graph
