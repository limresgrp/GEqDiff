"""Numerical covariance and chunk-equivalence tests used in the manuscript SI.

Run as pytest for regression checks or directly to write a JSON report:

    PYTHONPATH=deps/GEqTrain:. python tests/test_equivariance_and_chunking.py \
        --output paper/numerical_validation_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from e3nn import o3

from geqtrain.data import AtomicData, AtomicDataDict
from geqtrain.nn import (
    BasisEdgeRadialAttrs,
    EdgewiseReduce,
    EmbeddingAttrs,
    EmbeddingInputAttrs,
    InteractionModule,
    ReadoutModule,
    SequentialGraphNetwork,
    SO3_LayerNorm,
    SphericalHarmonicEdgeAngularAttrs,
)
from geqtrain.train.components.inference import prepare_chunked_input_data
from geqtrain.utils.torch_geometric import Batch


SHAPE_IRREPS = o3.Irreps("1x0e+1x1o+1x2e+1x3o")
DIPOLE_IRREPS = o3.Irreps("1x1o")
OUTPUT_IRREPS = {
    "velocity": o3.Irreps("1x1o"),
    "shape_features_velocity": SHAPE_IRREPS,
    "dipole_direction_velocity": DIPOLE_IRREPS,
    "shielding_tensor": o3.Irreps("1x1e+1x2e"),
}


def _build_model(seed: int = 7) -> SequentialGraphNetwork:
    torch.manual_seed(seed)
    node_input = EmbeddingInputAttrs(
        attributes={
            "node_scalar": {
                "attribute_type": "numerical",
                "embedding_dimensionality": 6,
            }
        },
        eq_attributes={
            "shape_features": {
                "attribute_type": "numerical",
                "irreps": str(SHAPE_IRREPS),
                "embedding_dimensionality": SHAPE_IRREPS.dim,
            },
            "dipole_direction": {
                "attribute_type": "numerical",
                "irreps": str(DIPOLE_IRREPS),
                "embedding_dimensionality": DIPOLE_IRREPS.dim,
            },
        },
        out_field=AtomicDataDict.NODE_INPUT_ATTRS_KEY,
        eq_out_field=AtomicDataDict.NODE_EQ_INPUT_ATTRS_KEY,
        irreps_in={},
    )
    radial = BasisEdgeRadialAttrs(
        basis_kwargs={"r_max": 1.75, "num_basis": 12},
        cutoff_kwargs={"r_max": 1.75},
        irreps_in=node_input.irreps_out,
    )
    angular = SphericalHarmonicEdgeAngularAttrs(
        irreps_edge_sh=None,
        l_max=3,
        parity="o3_full",
        irreps_in=radial.irreps_out,
    )
    attrs = EmbeddingAttrs(
        irreps_in=angular.irreps_out,
        node_out_irreps="32x0e",
        edge_out_irreps="32x0e",
    )
    interaction = InteractionModule(
        num_layers=2,
        latent_dim=48,
        eq_latent_multiplicity=4,
        use_attention=True,
        use_mace_product=False,
        output_ls=[0, 1, 2, 3],
        irreps_in=attrs.irreps_out,
    )
    pooling = EdgewiseReduce(
        field=AtomicDataDict.EDGE_FEATURES_KEY,
        out_field=AtomicDataDict.NODE_FEATURES_KEY,
        use_attention=False,
        irreps_in=interaction.irreps_out,
    )
    modules = [node_input, radial, angular, attrs, interaction, pooling]
    irreps_in = pooling.irreps_out
    for name, irreps in OUTPUT_IRREPS.items():
        head = ReadoutModule(
            field=AtomicDataDict.NODE_FEATURES_KEY,
            out_field=name,
            out_irreps=str(irreps),
            normalize_equivariant_output=False,
            readout_latent_kwargs={
                "mlp_latent_dimensions": [64],
                "mlp_nonlinearity": "silu",
            },
            irreps_in=irreps_in,
        )
        modules.append(head)
        irreps_in = head.irreps_out
    return SequentialGraphNetwork(modules).eval()


def _positions() -> torch.Tensor:
    # A finite 6 x 6 x 2 lattice has nonuniform boundary neighborhoods while
    # keeping each complete local star below the chosen chunk budget.
    return torch.tensor(
        [[x, y, z] for z in (0.0, 1.0) for y in range(6) for x in range(6)],
        dtype=torch.float32,
    )


def _make_data(seed: int = 11):
    torch.manual_seed(seed)
    pos = _positions()
    atomic = AtomicData.from_points(
        pos=pos,
        r_max=1.75,
        batch=torch.zeros(len(pos), dtype=torch.long),
    )
    data = AtomicData.to_AtomicDataDict(atomic)
    data["node_scalar"] = torch.randn(len(pos), 6)
    data["shape_features"] = SHAPE_IRREPS.randn(len(pos), -1)
    data["dipole_direction"] = DIPOLE_IRREPS.randn(len(pos), -1)
    data["global_node_index"] = torch.arange(len(pos), dtype=torch.long)
    return data


def _tensor_metrics(actual: torch.Tensor, expected: torch.Tensor):
    delta = actual - expected
    return {
        "max_abs": float(delta.abs().max()),
        "rms": float(torch.sqrt(torch.mean(delta.square()))),
        "relative_l2": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(expected).clamp_min(1e-12)),
    }


@torch.no_grad()
def measure_equivariance(trials: int = 10):
    torch.set_num_threads(1)
    model = _build_model()
    data = _make_data()
    baseline = model({key: value.clone() for key, value in data.items()})
    maxima = {
        field: {"max_abs": 0.0, "rms": 0.0, "relative_l2": 0.0}
        for field in OUTPUT_IRREPS
    }

    torch.manual_seed(23)
    for trial in range(trials):
        matrix = o3.rand_matrix(dtype=torch.float32)
        if trial % 2:
            matrix = -matrix  # improper O(3) transform, including inversion
        translation = torch.randn(3) * 3.0
        transformed = {key: value.clone() for key, value in data.items()}
        transformed[AtomicDataDict.POSITIONS_KEY] = data[AtomicDataDict.POSITIONS_KEY] @ matrix.T + translation
        transformed["shape_features"] = data["shape_features"] @ SHAPE_IRREPS.D_from_matrix(matrix).T
        transformed["dipole_direction"] = data["dipole_direction"] @ DIPOLE_IRREPS.D_from_matrix(matrix).T
        output = model(transformed)

        for field, irreps in OUTPUT_IRREPS.items():
            expected = baseline[field] @ irreps.D_from_matrix(matrix).T
            metrics = _tensor_metrics(output[field], expected)
            for metric, value in metrics.items():
                maxima[field][metric] = max(maxima[field][metric], value)

    return {
        "protocol": {
            "trials": trials,
            "dtype": "float32",
            "model_seed": 7,
            "data_seed": 11,
            "transform_seed": 23,
            "proper_rotations": (trials + 1) // 2,
            "improper_rotations": trials // 2,
            "translation_applied": True,
            "weights": "random initialization",
        },
        "outputs": maxima,
    }


def _to_batch(data) -> Batch:
    unbatched = {
        key: value
        for key, value in data.items()
        if key not in (AtomicDataDict.BATCH_KEY, "ptr")
    }
    atomic = AtomicData.from_dict(unbatched)
    return Batch.from_data_list([atomic])


@torch.no_grad()
def measure_chunk_equivalence(batch_max_atoms: int = 24):
    torch.set_num_threads(1)
    model = _build_model()
    data = _make_data()
    batch = _to_batch(data)
    full_input = {key: value for key, value in batch if isinstance(value, torch.Tensor)}
    full = model(full_input)

    all_centers = batch[AtomicDataDict.EDGE_INDEX_KEY][0].unique(sorted=True)
    already_computed = None
    stitched = {
        field: torch.empty((len(data[AtomicDataDict.POSITIONS_KEY]), irreps.dim), dtype=torch.float32)
        for field, irreps in OUTPUT_IRREPS.items()
    }
    chunk_sizes = []
    while already_computed is None or len(already_computed) < len(all_centers):
        chunk, center_nodes = prepare_chunked_input_data(
            batch=batch,
            already_computed_nodes=already_computed,
            batch_max_atoms=batch_max_atoms,
            chunk_ignore_keys=[],
        )
        if center_nodes.numel() == 0:
            break
        chunk_input = {key: value for key, value in chunk if isinstance(value, torch.Tensor)}
        chunk_output = model(chunk_input)
        global_indices = chunk["global_node_index"]
        center_mask = torch.isin(global_indices, center_nodes)
        selected_global = global_indices[center_mask]
        for field in OUTPUT_IRREPS:
            stitched[field][selected_global] = chunk_output[field][center_mask]
        chunk_sizes.append(
            {
                "centers": int(center_nodes.numel()),
                "nodes_in_subgraph": int(global_indices.numel()),
                "edges_in_subgraph": int(chunk[AtomicDataDict.EDGE_INDEX_KEY].shape[1]),
            }
        )
        already_computed = center_nodes if already_computed is None else torch.cat((already_computed, center_nodes))

    if already_computed is None or set(already_computed.tolist()) != set(all_centers.tolist()):
        raise AssertionError("Chunking did not cover every center node.")
    metrics = {
        field: _tensor_metrics(stitched[field][all_centers], full[field][all_centers])
        for field in OUTPUT_IRREPS
    }
    return {
        "protocol": {
            "nodes": int(batch.num_nodes),
            "edges": int(batch.num_edges),
            "batch_max_atoms": batch_max_atoms,
            "chunks": len(chunk_sizes),
            "chunk_sizes": chunk_sizes,
            "dtype": "float32",
            "model_seed": 7,
            "data_seed": 11,
            "weights": "random initialization",
        },
        "outputs": metrics,
    }


@torch.no_grad()
def measure_layernorm_batch_independence():
    """Check that another item in the leading dimension cannot change an output."""
    torch.manual_seed(31)
    irreps = o3.Irreps("4x0e+4x1o+4x2e+4x3o")
    layer = SO3_LayerNorm(irreps=irreps, normalization="std").eval()
    probe = irreps.randn(1, -1)
    unrelated = 100.0 * irreps.randn(7, -1)
    alone = layer(probe)
    in_batch = layer(torch.cat((probe, unrelated), dim=0))[:1]
    return _tensor_metrics(in_batch, alone)


def test_o3_equivariance_numerically():
    report = measure_equivariance(trials=10)
    for field, metrics in report["outputs"].items():
        assert metrics["max_abs"] < 5e-4, (field, metrics)
        assert metrics["relative_l2"] < 5e-5, (field, metrics)


def test_chunked_matches_full_graph():
    report = measure_chunk_equivalence(batch_max_atoms=24)
    assert report["protocol"]["chunks"] > 1
    for field, metrics in report["outputs"].items():
        assert metrics["max_abs"] < 1e-4, (field, metrics)
        assert metrics["relative_l2"] < 1e-5, (field, metrics)


def test_so3_layernorm_is_batch_independent():
    metrics = measure_layernorm_batch_independence()
    assert metrics["max_abs"] == 0.0, metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper/numerical_validation_results.json"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--chunk-size", type=int, default=24)
    args = parser.parse_args(argv)
    report = {
        "equivariance": measure_equivariance(trials=args.trials),
        "chunk_equivalence": measure_chunk_equivalence(batch_max_atoms=args.chunk_size),
        "layernorm_batch_independence": measure_layernorm_batch_independence(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
