"""Optional PyG HGB loader producing homogeneous sparse relation shifts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import torch

from .synthetic import row_normalize


def _validation_from_train(
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    *,
    fraction: float = 0.2,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Create a deterministic stratified validation split without touching test."""
    generator = torch.Generator().manual_seed(seed)
    reduced_train = train_mask.clone()
    validation = torch.zeros_like(train_mask)
    for label in torch.unique(labels[train_mask]):
        indices = torch.where(train_mask & (labels == label))[0]
        shuffled = indices[torch.randperm(indices.numel(), generator=generator)]
        count = max(1, round(fraction * indices.numel()))
        chosen = shuffled[:count]
        validation[chosen] = True
        reduced_train[chosen] = False
    return reduced_train, validation


def edge_index_to_shift(
    edge_index: torch.Tensor,
    source_offset: int,
    target_offset: int,
    total_nodes: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    # A[dst,src] makes sparse_mm(A, X) aggregate source features at destinations.
    row = edge_index[1] + target_offset
    col = edge_index[0] + source_offset
    indices = torch.stack((row, col))
    values = torch.ones(indices.size(1), dtype=dtype, device=edge_index.device)
    shift = torch.sparse_coo_tensor(indices, values, (total_nodes, total_nodes)).coalesce()
    shift = torch.sparse_coo_tensor(
        shift.indices(), torch.ones_like(shift.values()), shift.shape
    ).coalesce()
    return row_normalize(shift)


def _project_features(x: torch.Tensor, output_dim: int, seed: int) -> torch.Tensor:
    if x.layout != torch.strided:
        x = x.to_dense()
    x = x.float()
    if x.size(1) == output_dim:
        return x
    if x.size(1) < output_dim:
        padded = torch.zeros((x.size(0), output_dim), dtype=x.dtype)
        padded[:, : x.size(1)] = x
        return padded
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn(x.size(1), output_dim, generator=generator) / max(1, x.size(1)) ** 0.5
    return x @ projection


def load_hgb(
    name: str,
    root: str | Path,
    *,
    feature_dim: int = 32,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    try:
        from torch_geometric.datasets import HGBDataset
    except ImportError as error:
        raise RuntimeError(
            "HGB experiments require the optional torch-geometric dependency. "
            "Install a build compatible with your local PyTorch/CUDA first."
        ) from error

    data = HGBDataset(str(root), name=name)[0]
    node_types = list(data.node_types)
    offsets, total = {}, 0
    for node_type in node_types:
        offsets[node_type] = total
        total += data[node_type].num_nodes

    # Shared compact feature space: projected attributes plus an explicit type code.
    features = torch.zeros(total, feature_dim + len(node_types), dtype=torch.float32)
    for type_index, node_type in enumerate(node_types):
        store = data[node_type]
        start, end = offsets[node_type], offsets[node_type] + store.num_nodes
        if getattr(store, "x", None) is not None:
            features[start:end, :feature_dim] = _project_features(store.x.cpu(), feature_dim, seed + type_index)
        features[start:end, feature_dim + type_index] = 1.0

    shifts, relation_names = [], []
    for edge_type in data.edge_types:
        source, relation, target = edge_type
        shifts.append(edge_index_to_shift(
            data[edge_type].edge_index.cpu(), offsets[source], offsets[target], total
        ))
        relation_names.append("__".join(edge_type))

    labelled_types = [node_type for node_type in node_types if getattr(data[node_type], "y", None) is not None]
    if len(labelled_types) != 1:
        raise RuntimeError(f"expected one labelled node type, found {labelled_types}")
    labelled_type = labelled_types[0]
    store = data[labelled_type]
    source_labels = store.y.cpu()
    if source_labels.ndim == 1:
        labels = torch.full((total,), -1, dtype=torch.long)
    else:
        labels = torch.full((total, source_labels.size(1)), -1.0, dtype=torch.float32)
    train_mask = torch.zeros(total, dtype=torch.bool)
    val_mask = torch.zeros(total, dtype=torch.bool)
    test_mask = torch.zeros(total, dtype=torch.bool)
    start, end = offsets[labelled_type], offsets[labelled_type] + store.num_nodes
    labels[start:end] = source_labels.long() if source_labels.ndim == 1 else source_labels.float()
    for destination, key in ((train_mask, "train_mask"), (test_mask, "test_mask")):
        mask = getattr(store, key, None)
        if mask is None:
            raise RuntimeError(f"HGB dataset does not expose {key}")
        if mask.ndim > 1:
            mask = mask[:, 0]
        destination[start:end] = mask.cpu()
    validation_source = "dataset"
    source_val_mask = getattr(store, "val_mask", None)
    if source_val_mask is not None:
        if source_val_mask.ndim > 1:
            source_val_mask = source_val_mask[:, 0]
        val_mask[start:end] = source_val_mask.cpu()
    else:
        if labels.ndim == 1:
            train_mask, val_mask = _validation_from_train(labels, train_mask, seed=seed)
        else:
            # Iterative multi-label stratification is not available in the minimal
            # dependency set; use a deterministic split and record the protocol.
            indices = torch.where(train_mask)[0]
            generator = torch.Generator().manual_seed(seed)
            shuffled = indices[torch.randperm(indices.numel(), generator=generator)]
            count = max(1, round(0.2 * indices.numel()))
            val_mask[shuffled[:count]] = True
            train_mask[shuffled[:count]] = False
        validation_source = "20% stratified split from train_mask"
        if labels.ndim > 1:
            validation_source = "20% deterministic split from train_mask (multi-label)"
    metadata = {
        "dataset": name, "node_types": node_types, "relation_names": relation_names,
        "labelled_type": labelled_type, "num_nodes": total,
        "num_relations": len(shifts), "num_edges": [int(s._nnz()) for s in shifts],
        "validation_source": validation_source,
        "train_nodes": int(train_mask.sum()), "validation_nodes": int(val_mask.sum()),
        "test_nodes": int(test_mask.sum()),
        "feature_preprocessing": f"seeded Gaussian projection to {feature_dim} dimensions plus node-type one-hot",
        "shift_normalization": "row-normalized per directed relation",
        "self_loops": False,
        "inverse_relations": "only edge types explicitly provided by PyG HGBDataset",
        "label_encoding": (
            "multi-hot matrix from HGBDataset" if labels.ndim > 1
            else "integer class ids from HGBDataset"
        ),
        "task_type": "multilabel" if labels.ndim > 1 else "multiclass",
    }
    return features, shifts, labels, train_mask, val_mask, test_mask, metadata


def load_hgb_hetero(
    name: str,
    root: str | Path,
    *,
    feature_dim: int = 32,
    seed: int = 0,
    raw_features: bool = False,
):
    """Load the same features and masks as :func:`load_hgb` in PyG dictionaries.

    This adapter exists for spatial heterogeneous baselines.  It deliberately
    reuses the homogeneous experiment's feature projection and validation split,
    so architecture rather than preprocessing defines the comparison.
    """
    features, _, labels, train_mask, val_mask, test_mask, metadata = load_hgb(
        name, root, feature_dim=feature_dim, seed=seed
    )
    from torch_geometric.datasets import HGBDataset

    data = HGBDataset(str(root), name=name)[0]
    x_dict, offsets, total = {}, {}, 0
    for node_type in data.node_types:
        offsets[node_type] = total
        count = data[node_type].num_nodes
        if raw_features:
            source = getattr(data[node_type], "x", None)
            x_dict[node_type] = (
                torch.eye(count) if source is None else source.cpu().float()
            )
        else:
            x_dict[node_type] = features[total:total + count]
        total += count
    target = metadata["labelled_type"]
    start = offsets[target]
    end = start + data[target].num_nodes
    edge_index_dict = {
        edge_type: data[edge_type].edge_index.cpu()
        for edge_type in data.edge_types
    }
    hetero_metadata = metadata | {
        "feature_preprocessing": (
            "raw HGB attributes; identity features for attribute-free node types; "
            "learned type-specific projection inside HGT"
            if raw_features else metadata["feature_preprocessing"]
        ),
        "baseline_representation": (
            "raw HGB attributes with identity features for missing node types and "
            "learned type-specific projections; deterministic CSF masks"
            if raw_features else
            "PyG HeteroData with the identical projected features, type one-hot, "
            "and deterministic masks used by the CSF pipeline"
        ),
    }
    return (
        x_dict,
        edge_index_dict,
        labels[start:end],
        train_mask[start:end],
        val_mask[start:end],
        test_mask[start:end],
        target,
        (list(data.node_types), list(data.edge_types)),
        hetero_metadata,
    )
