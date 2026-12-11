"""Input-only audit of the finite connected-mask space; never reads predictions.

python -m lego.analysis.mask_space --protocol analyses/lego/in_range/protocol.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from geqdiff.scripts.build_diffusion_dataset import _build_frame_record, LIGAND_UNKNOWN_TYPE_NAME
from geqdiff.utils.feature_utils import build_type_vocab
from lego.analysis.audit import sha256, source_digest
from lego.analysis.run import write_csv, write_json
from lego.analysis.strict_test import validate_manifest
from lego.lattice import LegoProceduralEngine


def connected_masks(adjacency, minimum=2, maximum=8, cap=500000):
    """Enumerate connected node subsets uniquely, growing one frontier at a time."""
    level = {frozenset([i]) for i in range(len(adjacency))}
    for size in range(1, min(maximum, len(adjacency)-1) + 1):
        if size >= minimum:
            yield from (tuple(sorted(s)) for s in sorted(level, key=lambda s: tuple(sorted(s))))
        if size == maximum:
            break
        next_level = set()
        for selected in level:
            frontier = set().union(*(adjacency[i] for i in selected)) - selected
            for candidate in frontier:
                next_level.add(selected | {candidate})
            if len(next_level) > cap:
                raise ValueError("Connected-mask audit exceeded its cap; no exhaustive claim can be made")
        level = next_level


def audit(protocol, output, protocol_path):
    root = Path(protocol["root"])
    validate_manifest(root)
    registry = json.loads((root / "identity_registry.json").read_text())
    blocked = set().union(*(registry[k] for k in ("train_conditions", "validation_conditions", "previous_conditions", "reserved_conditions")))
    selected = list(csv.DictReader((root / "conditions.csv").open()))
    selected_hashes = {r["condition_sha256"] for r in selected}
    rng = np.random.default_rng(protocol["source_seed"])
    lo, hi = protocol["familiar_lengths"]
    sources = [LegoProceduralEngine(min_nodes=n,max_nodes=n,scaffold_family="mixed").build_sample(rng=rng) for n in range(lo,hi+1)]
    vocab = list(build_type_vocab(sources))
    if LIGAND_UNKNOWN_TYPE_NAME not in vocab:
        vocab.append(LIGAND_UNKNOWN_TYPE_NAME)
    rows, all_eligible, all_masks = [], set(), set()
    for i, sample in enumerate(sources):
        frame = _build_frame_record(sample,i,vocab,rng)
        n = int(frame["num_nodes"])
        adjacency = [set() for _ in range(n)]
        for a,b in frame["contact_pairs"]:
            adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
        source = source_digest({k:np.asarray(frame[k])[None] for k in
            ("num_nodes","pos","types","rotations","shape_features_raw","brick_dipoles_raw")},0)
        if source not in registry["train_sources"]:
            raise ValueError("Audited template not present in training")
        total, eligible = Counter(), Counter()
        for subset in connected_masks(adjacency,*protocol["designable_range"]):
            mask = np.zeros(n,dtype=bool); mask[list(subset)] = True
            h = hashlib.sha256(source.encode()); h.update(mask.tobytes()); digest = h.hexdigest()
            all_masks.add(digest); total[len(subset)] += 1
            if digest not in blocked:
                eligible[len(subset)] += 1; all_eligible.add(digest)
        rows.append(dict(num_nodes=n, maximum_contact_degree=max(map(len,adjacency)),
                         connected_masks=sum(total.values()), eligible_masks=sum(eligible.values()),
                         selected_conditions=sum(int(r["num_nodes"])==n for r in selected),
                         **{f"eligible_size_{m}":eligible[m] for m in range(2,9)}))
    if not selected_hashes <= all_eligible:
        raise ValueError("Selected condition is absent from the eligible connected-mask space")
    candidates = json.loads((root / "dataset_audit.json").read_text())["source_candidate_coverage"]
    candidate_counts = {int(r["num_nodes"]): int(r["eligible_candidate_conditions"]) for r in candidates}
    covers_space = all(candidate_counts[r["num_nodes"]] == r["eligible_masks"] for r in rows)
    write_csv(output / "mask_space.csv", rows)
    write_json(output / "mask_space_audit.json", dict(classification="Input-only exhaustive connected-mask audit; does not alter the frozen test selection",
               protocol_sha256=sha256(protocol_path),
               input_manifest_sha256=sha256(root/"manifest.json"), code_sha256=sha256(__file__),
               connected_masks=len(all_masks), eligible_masks=len(all_eligible), selected_conditions=len(selected_hashes),
               empty_eligible_sizes=[r["num_nodes"] for r in rows if not r["eligible_masks"]],
               sources=len(rows), all_selected_masks_verified=True,
               candidate_search_covers_eligible_space=covers_space))
    print(f"Exhaustive input audit: {len(all_masks)} connected masks, {len(all_eligible)} eligible, {len(selected_hashes)} selected",flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--protocol", type=Path,default=Path("analyses/lego/in_range/protocol.json"))
    parser.add_argument("--output",type=Path,default=Path("analyses/lego/in_range"))
    args=parser.parse_args()
    audit(json.loads(args.protocol.read_text()),args.output,args.protocol)


if __name__ == "__main__":
    main()
