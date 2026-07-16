"""Re-run the published Qwen2.5 robustness controls under protocol v3.

The frozen documents and non-oracle settings are loaded from the retained
legacy result payloads.  Version 3 changes the excluded output-KL oracle to a
literal raw-damage upper bound and adds the likelihood-prior comparators.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


RUNS = (
    ("layer_005", Path("results/native_layer_qwen2_5_depth_005")),
    ("layer_025", Path("results/native_layer_qwen2_5_depth_025")),
    ("layer_050", Path("results/native_layer_qwen2_5_depth_050")),
    ("layer_100", Path("results/native_layer_qwen2_5_depth_100")),
    ("window_12", Path("results/native_window_qwen2_5_w12")),
    ("window_36", Path("results/native_window_qwen2_5_w36")),
    ("position_reindex", Path("results/native_position_qwen2_5_reindex")),
    ("sample_independent", Path("results/native_atom_qwen2_5_seed2")),
    ("target_16", Path("results/native_length_qwen2_5_t16")),
    ("target_24", Path("results/native_length_qwen2_5_t24")),
    ("target_48", Path("results/native_length_qwen2_5_t48")),
    ("target_64", Path("results/native_length_qwen2_5_t64")),
    ("target_96", Path("results/native_length_qwen2_5_t96_v2")),
    ("skip_0", Path("results/native_skip_qwen2_5_s0")),
    ("skip_2", Path("results/native_skip_qwen2_5_s2")),
    ("penalty_0", Path("results/native_penalty_qwen2_5_p0")),
    ("penalty_05", Path("results/native_penalty_qwen2_5_p05")),
    ("penalty_2", Path("results/native_penalty_qwen2_5_p2")),
    ("word_boundaries", Path("results/native_word_qwen2_5")),
)


VALUE_OPTIONS = (
    "max_sources",
    "chunks_per_source",
    "max_tokens",
    "layer_depth",
    "window",
    "skip",
    "rr_position_mode",
    "min_tokens",
    "max_atom_tokens",
    "target_tokens",
    "length_penalty",
    "baseline_window",
    "batch_size",
    "bootstrap_samples",
    "seed",
    "excluded_seed",
    "edge_mode",
)


def benchmark_command(
    payload: dict[str, Any],
    *,
    output_dir: Path,
    device: str,
    dtype: str,
) -> list[str]:
    config = dict(payload["config"])
    command = [
        sys.executable,
        "-m",
        "experiments.run_native_atom_benchmark",
        "--model",
        str(payload["model"]["name"]),
        "--model-revision",
        str(payload["model"]["revision"]),
        "--device",
        str(device),
        "--dtype",
        str(dtype),
        "--local-files-only",
        "--cache-dir",
        str(config.get("cache_dir", "data/causal_atoms")),
        "--output-dir",
        str(output_dir),
    ]
    defaults = {"rr_position_mode": "preserve", "edge_mode": "all"}
    for key in VALUE_OPTIONS:
        if key in {"bootstrap_samples"}:
            value = 10000
        else:
            value = config.get(key, defaults.get(key))
        if value is None:
            continue
        command.extend(["--" + key.replace("_", "-"), str(value)])
    return command


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("results/native_v3_controls"))
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="float16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--only", nargs="*", choices=[name for name, _ in RUNS])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected = set(args.only or [name for name, _ in RUNS])
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, (name, source_dir) in enumerate(RUNS, start=1):
        if name not in selected:
            continue
        payload = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
        output_dir = args.output_root / name
        if output_dir.exists() and args.overwrite:
            shutil.rmtree(output_dir)
        command = benchmark_command(
            payload,
            output_dir=output_dir,
            device=str(args.device),
            dtype=str(args.dtype),
        )
        print(f"[{index}/{len(RUNS)}] {name}", flush=True)
        subprocess.run(command, check=True)
        manifest.append(
            {
                "name": name,
                "legacy_source": str(source_dir),
                "output_dir": str(output_dir),
                "command": command,
            }
        )
    (args.output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
