"""Execute the frozen fresh-draw protocol without training or modifying checkpoints.

Example: python -m lego.analysis.fresh --devices cuda:1 cuda:2 cuda:3
Large data and logs go to the scratch directory declared in protocol.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

from lego.analysis.audit import sha256


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("analyses/lego/protocol.json"))
    parser.add_argument("--devices", nargs="+", default=["cuda:1"])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    root = Path(protocol["fresh_root"])
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(command, log):
        print("Running " + str(log), flush=True)
        with log.open("w") as stream:
            subprocess.run([sys.executable, "-u", *command], stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)

    if not (root / "source.npz").exists():
        run(["lego/lattice.py", "--samples", str(protocol["source_assemblies"]), "--seed", str(protocol["source_seed"]),
             "--path", str(root / "source.npz"), "--scaffold-family", protocol["motif"],
             "--min-nodes", str(protocol["nodes"][0]), "--max-nodes", str(protocol["nodes"][1])], root / "generation.log")
    if not (root / "conditions.npz").exists():
        run(["geqdiff/scripts/build_diffusion_dataset.py", "--input", str(root / "source.npz"),
             "--output", str(root / "conditions.npz"), "--splits-per-frame", str(protocol["masks_per_source"]),
             "--split-strategy", "connected", "--ligand-size-min", str(protocol["designable_nodes"][0]),
             "--ligand-size-max", str(protocol["designable_nodes"][1]), "--seed", str(protocol["mask_seed"])], root / "masking.log")
    legacy = Path(protocol["legacy_root"])
    decoder = root / "training_decoder.npz"
    if not decoder.exists():
        indices = np.loadtxt(Path(protocol["checkpoint"]).parent / "train_idcs.txt", dtype=int)
        with np.load(legacy / "dataset/train_2000_mixed.npz", allow_pickle=True) as data:
            fields = {k: data[k][indices] for k in ("num_nodes", "rotations", "shape_features_raw", "types", "ligand_mask")}
        np.savez_compressed(decoder, **fields)
    with np.load(root / "conditions.npz") as data:
        expected = protocol["source_assemblies"] * protocol["masks_per_source"]
        if len(data["num_nodes"]) != expected or len(np.unique(data["source_frame_id"])) != protocol["source_assemblies"]:
            raise ValueError("Existing conditions do not match the frozen protocol")
    artifact_paths = [args.protocol, Path(protocol["checkpoint"]), Path(protocol["checkpoint"]).parent / "trainer.pth",
                      Path(protocol["checkpoint"]).parent / "config.yaml", root / "source.npz", root / "conditions.npz", decoder,
                      Path("geqdiff/scripts/sample_lego.py"), Path("lego/lattice.py"), Path("geqdiff/scripts/build_diffusion_dataset.py")]
    manifest = {"protocol": protocol, "sha256": {str(p): sha256(p) for p in artifact_paths},
                "packages": {p: importlib.metadata.version(p) for p in ("torch", "e3nn", "numpy", "scipy", "matplotlib")},
                "environment": {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                "geqtrain_commit": subprocess.check_output(["git", "-C", "deps/GEqTrain", "rev-parse", "HEAD"], text=True).strip()}
    manifest_path = root / "sampling_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Protocol, inputs, checkpoint or environment changed; use a new output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if args.prepare_only:
        return
    regimes = ["joint", "pos", "shape", "dipole"]
    skipped = {"joint": [], "pos": ["shape", "dipole"], "shape": ["pos", "dipole"], "dipole": ["pos", "shape"]}

    def sample_on_device(device, device_regimes):
        for regime in device_regimes:
            destination = root / f"{regime}.npz"
            if destination.exists():
                print(f"Keeping completed artifact {destination}", flush=True)
                continue
            command = ["geqdiff/scripts/sample_lego.py", "--model", protocol["checkpoint"],
                       "--input", str(root / "conditions.npz"), "--shape-decode-input", str(decoder),
                       "--output", str(destination), "--num-samples", str(expected),
                       "--seed", str(protocol["sampling_seed"]), "--device", device,
                       "--steps", str(protocol["steps"]), "--sampler", protocol["sampler"],
                       "--late-refine-from-step", str(protocol["late_refine_from_step"]),
                       "--late-refine-factor", str(protocol["late_refine_factor"]),
                       "--no-clash-guidance", "--no-clash-guidance-auto-scale", "--no-save-metrics"]
            if skipped[regime]:
                command += ["--skip-diffusion-fields", *skipped[regime]]
            run(command, root / f"{regime}.log")
            print(f"Completed {regime} on {device}", flush=True)

    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        tasks = [pool.submit(sample_on_device, device, regimes[i::len(args.devices)]) for i, device in enumerate(args.devices)]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
