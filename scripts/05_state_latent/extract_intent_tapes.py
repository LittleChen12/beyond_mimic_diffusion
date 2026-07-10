#!/usr/bin/env python3
"""Extract per-motion opening intent tapes from a diffusion windows dataset.

An intent tape is the VAE latent sequence of one clean rollout segment that
starts near the motion's first reference frame. At deployment, feeding the
tape to the VAE decoder (with live proprioception) bootstraps a motion from
standing without any reference tracking — it seeds both the executed actions
and the diffusion history buffer, after which the denoiser continues the
motion on its own.

Example:
    PYTHONPATH=src python scripts/05_state_latent/extract_intent_tapes.py \
        --dataset data/state_latent/diffusion_windows.npz \
        --output data/state_latent/intent_tapes.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, help="Windows npz from build_diffusion_dataset.py.")
    parser.add_argument("--output", required=True, help="Intent tape npz path.")
    parser.add_argument("--tape-steps", type=int, default=150,
                        help="Tape length in control steps (150 = 3 s at 50 Hz).")
    parser.add_argument("--start-frame-max", type=int, default=30,
                        help="Segment must start at a reference frame <= this.")
    args = parser.parse_args()

    with np.load(args.dataset, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        latent = data["latent_mu"]
        motion = data["step_motion_idx"]
        ref = data["step_ref_frame_idx"]

    tapes: dict[str, np.ndarray] = {}
    info = {}
    for idx, name in enumerate(metadata["motion_files"]):
        sel = np.flatnonzero(motion == idx)
        ref_m = ref[sel]
        # contiguous segments = runs where the reference frame is non-decreasing;
        # a drop marks an episode boundary in the concatenated step arrays
        boundaries = np.flatnonzero(np.diff(ref_m) < 0) + 1
        starts = np.concatenate([[0], boundaries])
        ends = np.concatenate([boundaries, [ref_m.shape[0]]])
        best = None
        for s, e in zip(starts, ends):
            if ref_m[s] <= args.start_frame_max and (e - s) >= args.tape_steps:
                if best is None or ref_m[s] < ref_m[best[0]]:
                    best = (s, e)
        if best is None:
            raise SystemExit(
                f"no segment of >= {args.tape_steps} steps starting at ref frame <= "
                f"{args.start_frame_max} for motion '{name}' — relax --start-frame-max"
            )
        s = best[0]
        tape = latent[sel[s] : sel[s] + args.tape_steps]
        tapes[f"tape_{idx}"] = tape.astype(np.float32)
        info[name] = {
            "index": idx,
            "start_ref_frame": int(ref_m[s]),
            "steps": int(args.tape_steps),
        }
        print(f"[INFO] {name}: tape of {args.tape_steps} steps from ref frame {int(ref_m[s])}")

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        metadata=json.dumps({
            "motion_files": metadata["motion_files"],
            "latent_dim": metadata["latent_dim"],
            "control_dt": metadata["control_dt"],
            "tapes": info,
            "source": str(Path(args.dataset).name),
        }),
        **tapes,
    )
    print(f"[INFO] wrote {output}")


if __name__ == "__main__":
    main()
