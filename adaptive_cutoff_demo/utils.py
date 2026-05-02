import ase
import numpy as np
import torch
from typing import List, Optional, Union
from metatomic.torch import systems_to_torch, NeighborListOptions
from metatrain.pet.modules.structures import concatenate_structures
from metatrain.pet.modules.adaptive_cutoff import (
    get_effective_num_neighbors,
    get_gaussian_cutoff_weights,
)
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists


MIN_PROBE_CUTOFF = 0.5


def compute_adaptive_cutoff(
    atoms: ase.Atoms,
    options: NeighborListOptions,
    num_neighbors_adaptive: float = 2.0,
    cutoff_width: float = 1.0,
    probe_spacing: float = 0.1,
    weight_width: Optional[float] = None,
    max_cutoff: Optional[float] = None,
    atom_index: int = 0,
    return_all_cutoffs: bool = False,
    return_weights: bool = False,
):
    """Compute the adaptive cutoff for a specific atom or all atoms.

    Args:
        atoms: Atomic structure
        options: Host neighbor-list options
        num_neighbors_adaptive: Target number of neighbors
        cutoff_width: Width of the smooth cutoff taper
        probe_spacing: Step size for probe cutoff grid
        weight_width: Width of the Gaussian selection weights. If None, use the
            adaptive width from metatrain.
        max_cutoff: Upper bound for the adaptive probe grid. If this is larger than
            ``options.cutoff``, edge contributions are tapered at the host cutoff.
        atom_index: Index of atom to compute cutoff for (default: 0 for central atom)
        return_all_cutoffs: If True, return cutoffs for all atoms instead of just one
        return_weights: If True, also return the cutoff weights
    """
    _, centers, edge_distances, _, num_nodes = atoms_to_tensors(atoms, options)

    adaptive_max_cutoff = options.cutoff if max_cutoff is None else max_cutoff
    probe_cutoffs = torch.arange(
        MIN_PROBE_CUTOFF,
        adaptive_max_cutoff,
        probe_spacing,
        device=edge_distances.device,
        dtype=edge_distances.dtype,
    )

    nl_cutoff = None
    if max_cutoff is not None and options.cutoff + 1e-9 < max_cutoff:
        nl_cutoff = options.cutoff

    effective_num_neighbors = get_effective_num_neighbors(
        edge_distances,
        probe_cutoffs,
        centers,
        num_nodes,
        width=cutoff_width,
        nl_cutoff=nl_cutoff,
    )

    cutoffs_weights = get_gaussian_cutoff_weights(
        effective_num_neighbors,
        num_neighbors_adaptive,
        width=weight_width,
    )

    adapted_cutoffs = probe_cutoffs @ cutoffs_weights.T

    if return_all_cutoffs:
        # Return cutoffs for all atoms plus additional data for specified atom
        result = (
            adapted_cutoffs.cpu().numpy(),
            effective_num_neighbors[atom_index].cpu().numpy(),
            probe_cutoffs.cpu().numpy(),
        )
        if return_weights:
            result = result + (cutoffs_weights[atom_index].cpu().numpy(),)
        return result
    else:
        # Get cutoff for specified atom
        atom_cutoff = adapted_cutoffs[atom_index].item()
        result = (
            atom_cutoff,
            effective_num_neighbors[atom_index].cpu().numpy(),
            probe_cutoffs.cpu().numpy(),
        )
        if return_weights:
            result = result + (cutoffs_weights[atom_index].cpu().numpy(),)
        return result


def compute_special_atom_cutoffs_vs_position(
    num_atoms: int,
    y_positions: np.ndarray,
    seed: int,
    options: NeighborListOptions,
    special_atom_idx: int = -1,
    num_neighbors_adaptive: float = 2.0,
    cutoff_width: float = 1.0,
    probe_spacing: float = 0.1,
    weight_width: Optional[float] = None,
    max_cutoff: Optional[float] = None,
):
    """Compute adaptive cutoff for special atom at different y positions."""
    return compute_atom_cutoffs_vs_position(
        num_atoms,
        y_positions,
        seed,
        options,
        atom_indices=(special_atom_idx,),
        num_neighbors_adaptive=num_neighbors_adaptive,
        cutoff_width=cutoff_width,
        probe_spacing=probe_spacing,
        weight_width=weight_width,
        max_cutoff=max_cutoff,
    )[special_atom_idx]


def compute_atom_cutoffs_vs_position(
    num_atoms: int,
    y_positions: np.ndarray,
    seed: int,
    options: NeighborListOptions,
    atom_indices=(-1,),
    num_neighbors_adaptive: float = 2.0,
    cutoff_width: float = 1.0,
    probe_spacing: float = 0.1,
    weight_width: Optional[float] = None,
    max_cutoff: Optional[float] = None,
):
    """Compute adaptive cutoffs at different y positions for several atoms.

    Returns a dict mapping each requested atom index to an array of cutoff
    values, one per y position.
    """
    cutoffs = {idx: [] for idx in atom_indices}
    for y_pos in y_positions:
        atoms = create_atom_configuration(num_atoms, y_pos, seed=seed)
        all_cutoffs, _, _ = compute_adaptive_cutoff(
            atoms,
            options,
            num_neighbors_adaptive=num_neighbors_adaptive,
            cutoff_width=cutoff_width,
            probe_spacing=probe_spacing,
            weight_width=weight_width,
            max_cutoff=max_cutoff,
            return_all_cutoffs=True,
        )
        for idx in atom_indices:
            cutoffs[idx].append(float(all_cutoffs[idx]))
    return {idx: np.array(v) for idx, v in cutoffs.items()}


def create_atom_configuration(num_atoms: int, special_atom_y: float, seed: int = 42):
    """Create atomic configuration with random positions on a plane."""
    np.random.seed(seed)

    positions = []
    # Central atom at origin
    positions.append([0.0, 0.0, 0.0])

    # Random atoms on the plane (excluding the special atom)
    for _ in range(num_atoms - 1):
        x = np.random.uniform(-5, 5)
        y = np.random.uniform(-5, 5)
        positions.append([x, y, 0.0])

    # Special atom at [0, special_atom_y, 0]
    positions.append([0.0, special_atom_y, 0.0])

    atoms = ase.Atoms("C" * (num_atoms + 1), positions=positions)
    return atoms


def atoms_to_tensors(
    atoms: Union[ase.Atoms, List[ase.Atoms]],
    options: NeighborListOptions,
):
    """Convert ASE Atoms to torch tensors with neighbor lists."""
    if isinstance(atoms, ase.Atoms):
        atoms = [atoms]
    systems = systems_to_torch(atoms)
    systems = [get_system_with_neighbor_lists(system, [options]) for system in systems]
    (
        positions,
        centers,
        neighbors,
        _species,
        cells,
        cell_shifts,
        system_indices,
        _sample_labels,
    ) = concatenate_structures(systems, options)
    if len(cells) == 1:
        cell_contributions = cell_shifts.to(cells.dtype) @ cells[0]
    else:
        cell_contributions = torch.einsum(
            "ab, abc -> ac",
            cell_shifts.to(cells.dtype),
            cells[system_indices[centers]],
        )
    edge_vectors = positions[neighbors] - positions[centers] + cell_contributions
    edge_distances = torch.norm(edge_vectors, dim=-1) + 1e-15

    num_nodes = len(positions)
    return positions, centers, edge_distances, system_indices, num_nodes
