#!/usr/bin/env python
"""Run AvgFlow 64M generation for one molecule inside the AvgFlow venv.

This script is the *only* place that imports JAX/Flax.  The main workflow
environment reaches it through ``avgconf/generate.py`` (subprocess), so the rest
of the project never needs AvgFlow's dependencies.

Contract:
  * input atom order is ``Chem.AddHs(Chem.MolFromSmiles(smiles))``;
  * output: ``<out>/raw.xyz``, ``<out>/accepted.xyz``, ``<out>/stereo.jsonl``,
    ``<out>/generation_manifest.json``, ``<out>/decision.json`` and
    ``<out>/avgflow.log``;
  * the raw stereo gate runs here, with global-mirror rescue rewriting the
    mirrored *coordinates* into ``accepted.xyz``;
  * round checkpoints under ``<out>/round_XXXX/`` make a killed run resumable;
  * batch sizes fall back on OOM (``--batch`` then ``--batch-fallbacks``);
  * exit codes: 10 no GPU, 11 OOM/failure, 12 atom limit / stereo definition,
    13 checkpoint or generation config, 14 low stereo yield;
  * files are written through ``.tmp`` + ``os.replace`` (manifest last).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# ``avgconf.manifest`` is stdlib-only, so importing it here is safe in the
# AvgFlow venv (the stereo gate, which needs rdkit/numpy, is imported in main).
from avgconf.manifest import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    hash_json,
    sha256_file,
)

# AvgFlow is trained on GEOM-Drugs; the element table lives in its data loader.
# Keep this list in sync with ``avgconf.preflight.AVGFLOW_ELEMENTS``.
_ELEMENTS = {
    "H", "Li", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "K", "Ca", "V", "Cr", "Mn", "Cu", "Zn", "Ga", "Ge", "As", "Se",
    "Br", "Ag", "In", "Sb", "I", "Gd", "Pt", "Au", "Hg", "Bi",
}

# 64M DiT configuration (avgflow_64m_gen.yaml).  The architecture is fixed by
# the checkpoint; only the sampling knobs come from the command line.
_BASE_CFG = dict(
    node_raw_feat_dim=75,
    pe_dim=32,
    graph_feat_dim=5,
    cond_dim=196,
    n_edge_type=5,
    edge_type_emb_dim=126,
    node_dim=576,
    n_heads=12,
    n_layers=10,
    n_registers=10,
)

EXIT_NO_GPU = 10
EXIT_OOM = 11
EXIT_ATOM_LIMIT = 12
EXIT_CHECKPOINT = 13
EXIT_LOW_YIELD = 14


def _gpu_info() -> dict:
    """Best-effort GPU provenance; never blocks a generation run."""

    info: dict = {}
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return info
    try:
        completed = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return info
    if completed.returncode != 0:
        return info
    gpus = []
    for line in (completed.stdout or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpus.append(
                {
                    "name": parts[0],
                    "driver_version": parts[1],
                    "memory_total": parts[2],
                }
            )
    if gpus:
        info["devices"] = gpus
    return info


def _write_xyz(
    frames: list[tuple[str, list[tuple[str, float, float, float]]]], path: Path
) -> None:
    chunks: list[str] = []
    for comment, atoms in frames:
        chunks.append(str(len(atoms)))
        chunks.append(comment)
        for symbol, x, y, z in atoms:
            chunks.append(f"{symbol:<2s} {x: .8f} {y: .8f} {z: .8f}")
    atomic_write_text(path, "\n".join(chunks) + "\n")


def _build_model(
    checkpoint: Path, natoms: int, *, model_cfg: dict | None = None, use_ema: bool = True
):
    import jax
    from flax import nnx
    from nn.model import ConformerFlowTransformer
    from utils.model_utils import load_ckpt_from_pkl

    if not checkpoint.is_file():
        raise SystemExit(EXIT_CHECKPOINT)
    config = dict(_BASE_CFG)
    config.update(model_cfg or {})
    template = ConformerFlowTransformer(max_n=natoms, **config, rngs=nnx.Rngs(0))
    template = load_ckpt_from_pkl(str(checkpoint), template, use_ema=use_ema)
    _, params = nnx.split(template)
    del template
    gc.collect()
    shape_model = ConformerFlowTransformer(max_n=natoms, **config, rngs=nnx.Rngs(0))
    graph_def, _ = nnx.split(nnx.eval_shape(lambda: shape_model))
    model = nnx.merge(graph_def, params)
    del shape_model
    gc.collect()
    return model


def _load_generation_config(path: str | None) -> tuple[dict, dict, str | None]:
    """Return ``(model_overrides, sampling_overrides, sha256)`` for a YAML config."""

    if not path:
        return {}, {}, None
    config_path = Path(path).resolve()
    if not config_path.is_file():
        print(f"generation config missing: {config_path}", file=sys.stderr)
        raise SystemExit(EXIT_CHECKPOINT)
    try:
        import yaml

        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as exc:  # noqa: BLE001 - config errors are exit-13 territory
        print(f"generation config unreadable: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_CHECKPOINT) from exc
    if not isinstance(payload, dict):
        print("generation config must be a mapping", file=sys.stderr)
        raise SystemExit(EXIT_CHECKPOINT)
    model = dict(payload.get("model") or {})
    # The YAML uses the training names; map only the architecture keys the
    # transformer constructor accepts.  Sampling keys the YAML supplies
    # (n_steps/solver/t_schedule/t_p/use_ema) are honoured by main(); the CLI
    # values are the fallback when the YAML omits them.
    aliases = {
        "feat_dim": "node_raw_feat_dim",
        "pe_dim": "pe_dim",
        "graph_feat_dim": "graph_feat_dim",
        "cond_dim": "cond_dim",
        "n_edge_type": "n_edge_type",
        "edge_type_emb_dim": "edge_type_emb_dim",
        "node_dim": "node_dim",
        "n_heads": "n_heads",
        "n_layers": "n_layers",
        "n_registers": "n_registers",
    }
    overrides = {
        aliases[key]: int(value)
        for key, value in model.items()
        if key in aliases and value is not None
    }
    sampling = {
        key: payload[key]
        for key in ("t_p", "featurize_mode", "use_ema", "n_steps", "solver", "t_schedule")
        if key in payload and payload[key] is not None
    }
    return overrides, sampling, sha256_file(config_path)


def _parse_reaction_center_bonds(text: str | None) -> list[list[int]]:
    """Parse ``"1:2,3:4"`` into ``[[1, 2], [3, 4]]`` (never reorders atoms)."""

    pairs: list[list[int]] = []
    for chunk in str(text or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        separator = ":" if ":" in chunk else "-"
        try:
            left, right = chunk.split(separator, 1)
            pairs.append([int(left), int(right)])
        except ValueError as exc:
            raise SystemExit(EXIT_ATOM_LIMIT) from exc
    return pairs


def _read_round_frames(
    round_dir: Path, *, natoms: int, take: int, symbols: list[str], seed: int
) -> tuple[list[tuple[str, list[tuple[str, float, float, float]]]] | None, dict]:
    """Load a completed round checkpoint; ``(None, {})`` when absent/invalid."""

    raw_path = round_dir / "raw.xyz"
    manifest_path = round_dir / "manifest.json"
    if not raw_path.is_file() or not manifest_path.is_file():
        return None, {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, {}
    if not isinstance(manifest, dict):
        return None, {}
    if (
        not manifest.get("complete")
        or int(manifest.get("n_raw") or 0) != take
        or list(manifest.get("symbols") or ()) != symbols
        or int(manifest.get("seed") or 0) != seed
    ):
        return None, {}
    expected_hash = str(manifest.get("raw_sha256") or "")
    if expected_hash and expected_hash.split(":", 1)[-1] != sha256_file(raw_path).split(":", 1)[-1]:
        return None, {}
    try:
        lines = raw_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, {}
    frames: list[tuple[str, list[tuple[str, float, float, float]]]] = []
    cursor = 0
    while cursor < len(lines):
        stripped = lines[cursor].strip()
        if not stripped:
            cursor += 1
            continue
        try:
            count = int(stripped)
        except ValueError:
            return None, {}
        if cursor + 2 + count > len(lines) or count != natoms:
            return None, {}
        comment = lines[cursor + 1].strip()
        atoms: list[tuple[str, float, float, float]] = []
        for offset in range(count):
            parts = lines[cursor + 2 + offset].split()
            if len(parts) < 4:
                return None, {}
            try:
                atoms.append(
                    (parts[0], float(parts[1]), float(parts[2]), float(parts[3]))
                )
            except ValueError:
                return None, {}
        frames.append((comment, atoms))
        cursor += 2 + count
    if len(frames) != take:
        return None, {}
    return frames, manifest


def _write_round(
    round_dir: Path,
    *,
    round_index: int,
    seed: int,
    np_seed: int,
    symbols: list[str],
    frames: list[tuple[str, list[tuple[str, float, float, float]]]],
    batch: int,
    wall_s: float,
) -> dict:
    round_dir.mkdir(parents=True, exist_ok=True)
    raw_path = round_dir / "raw.xyz"
    _write_xyz(frames, raw_path)
    manifest = {
        "schema_version": "avgflow_round.v1",
        "round": int(round_index),
        "seed": int(seed),
        "np_seed": int(np_seed),
        "n_raw": len(frames),
        "batch": int(batch),
        "wall_s": round(float(wall_s), 1),
        "symbols": list(symbols),
        "natoms": len(symbols),
        "raw_sha256": sha256_file(raw_path),
        "complete": True,
    }
    atomic_write_json(round_dir / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AvgFlow raw conformer generation")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--smiles", required=True, help="isomeric mapped SMILES")
    parser.add_argument("--n-seeds", type=int, required=True, help="hard raw cap in adaptive mode")
    parser.add_argument("--target-accepted", type=int, default=0,
                        help="stereo-valid target; 0 keeps the fixed-budget legacy mode")
    parser.add_argument("--round-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--np-seed", type=int, required=True)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--batch-fallbacks", default="32,16")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--solver", default="euler")
    parser.add_argument("--t-schedule", default="uniform")
    parser.add_argument("--max-atoms", type=int, default=100)
    parser.add_argument("--stereo-require-explicit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stereo-exclude-nitrogen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stereo-rescue-mirror", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--generation-config", default=None)
    # Workflow identity carried into generation_manifest.json for the CPU stage.
    parser.add_argument("--molecule-id", default="mol")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--reaction-center-bonds", default="",
                        help="optional atom-map pairs 'a:b,c:d' (hit-count rule)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint).resolve()
    repo = Path(args.repo).resolve()
    reaction_center_bonds = _parse_reaction_center_bonds(args.reaction_center_bonds)
    sys.path.insert(0, str(repo / "avgflow"))
    # The stereo gate is part of this project, not of the AvgFlow checkout; the
    # AvgFlow venv has RDKit/numpy, so only the import path needs to be added.
    sys.path.insert(0, str(_PROJECT_ROOT))

    import numpy as np
    import jax
    from rdkit import Chem
    from dataloader.jnp_dataloader import SingleGenerationLoader
    from dataloader.preprocess import mol2features
    from flow_matcher.flow_matcher import _generate_ode
    from avgconf.stereo import (
        RawFrame,
        StereoError,
        extract_stereo_targets,
        filter_raw_frames,
    )

    if not checkpoint.is_file():
        print(f"checkpoint missing: {checkpoint}", file=sys.stderr)
        return EXIT_CHECKPOINT

    model_overrides, sampling, config_sha = _load_generation_config(
        args.generation_config
    )

    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None:
        print("invalid mapped SMILES", file=sys.stderr)
        return EXIT_ATOM_LIMIT
    mol = Chem.AddHs(mol)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    natoms = len(symbols)
    if natoms >= args.max_atoms:
        print(f"natoms {natoms} >= max_atoms {args.max_atoms}", file=sys.stderr)
        return EXIT_ATOM_LIMIT
    unknown = sorted(set(symbols) - _ELEMENTS)
    if unknown:
        print(f"unsupported elements: {unknown}", file=sys.stderr)
        return EXIT_ATOM_LIMIT
    try:
        targets = extract_stereo_targets(
            args.smiles,
            require_explicit=bool(args.stereo_require_explicit),
            exclude_nitrogen_centres=bool(args.stereo_exclude_nitrogen),
        )
    except StereoError as exc:
        print(f"stereo preflight failed: {exc}", file=sys.stderr)
        return EXIT_ATOM_LIMIT
    if tuple(targets.symbols) != tuple(symbols):
        print("stereo target atom order disagrees with AddHs(mapped)", file=sys.stderr)
        return EXIT_ATOM_LIMIT

    target_accepted = max(0, int(args.target_accepted))
    max_raw = max(1, int(args.n_seeds))
    if target_accepted > max_raw:
        print(f"target-accepted {target_accepted} > raw cap {max_raw}", file=sys.stderr)
        return EXIT_ATOM_LIMIT
    round_size = max(1, int(args.round_size))
    round_sizes: list[int] = []
    remaining = max_raw
    while remaining > 0:
        take = min(round_size, remaining)
        round_sizes.append(take)
        remaining -= take

    started = time.time()
    frames_by_round: dict[int, list[tuple[str, list[tuple[str, float, float, float]]]]] = {}
    round_meta_by_index: dict[int, dict] = {}
    for index, take in enumerate(round_sizes):
        cached, meta = _read_round_frames(
            out_dir / f"round_{index:04d}",
            natoms=natoms,
            take=take,
            symbols=symbols,
            seed=int(args.seed) + index * 131,
        )
        if cached is not None:
            frames_by_round[index] = cached
            round_meta_by_index[index] = meta

    def _all_frames() -> list[tuple[str, list[tuple[str, float, float, float]]]]:
        result: list[tuple[str, list[tuple[str, float, float, float]]]] = []
        for index in range(len(round_sizes)):
            result.extend(frames_by_round.get(index, ()))
        return result

    def _stereo_pass():
        raw = _all_frames()
        raw_frames = [
            RawFrame(
                index=position,
                symbols=tuple(symbol for symbol, _x, _y, _z in atoms),
                coords=np.asarray([(x, y, z) for _symbol, x, y, z in atoms], dtype=float),
                comment=comment,
            )
            for position, (comment, atoms) in enumerate(raw)
        ]
        return filter_raw_frames(
            raw_frames,
            targets,
            rescue_global_mirror=bool(args.stereo_rescue_mirror),
            accepted_path=None,
            records_path=None,
        )

    current_pass = _stereo_pass()
    target_reached = target_accepted > 0 and current_pass.n_accepted >= target_accepted
    cached_before = set(frames_by_round)
    generated_rounds: list[int] = []
    missing_rounds = [index for index in range(len(round_sizes)) if index not in frames_by_round]

    n_steps = int(sampling.get("n_steps", args.steps) or args.steps)
    solver = str(sampling.get("solver") or args.solver)
    t_schedule = str(sampling.get("t_schedule") or args.t_schedule)
    t_p = float(sampling.get("t_p", 2.0))
    featurize_mode = str(sampling.get("featurize_mode", "drugs"))

    model = None
    graph = None
    if missing_rounds and not target_reached:
        if args.device == "gpu" and jax.default_backend() != "gpu":
            print(
                f"no GPU backend (jax.default_backend()={jax.default_backend()})",
                file=sys.stderr,
            )
            return EXIT_NO_GPU
        model = _build_model(
            checkpoint,
            natoms,
            model_cfg=model_overrides,
            use_ema=bool(sampling.get("use_ema", True)),
        )
        graph = mol2features(mol, featurize_mode)
        batch_fallbacks = [
            int(item) for item in str(args.batch_fallbacks).split(",") if item
        ]
        for index in missing_rounds:
            if target_accepted > 0 and current_pass.n_accepted >= target_accepted:
                break
            take = round_sizes[index]
            round_seed = int(args.seed) + index * 131
            round_np_seed = int(args.np_seed) + index
            batch = min(int(args.batch), take)
            global_offset = sum(
                len(frames_by_round[earlier])
                for earlier in range(index)
                if earlier in frames_by_round
            )
            round_frames: list[
                tuple[str, list[tuple[str, float, float, float]]]
            ] = []
            chosen_batch = batch
            last_error = ""
            ok = False
            for candidate in [batch] + [b for b in batch_fallbacks if b < batch]:
                round_frames = []
                produced = 0
                failed = False
                while produced < take:
                    current = min(candidate, take - produced)
                    try:
                        np.random.seed(round_np_seed + produced)
                        loader = SingleGenerationLoader(
                            graph, max_n=natoms, batchsize=current
                        )
                        key = jax.random.key(round_seed + produced)
                        result = _generate_ode(
                            model=model,
                            batch=loader.get_batch(),
                            key=key,
                            num_steps=n_steps,
                            t_schedule=t_schedule,
                            t_p=t_p,
                            ODEsolver=solver,
                        )
                        result.block_until_ready()
                        coords = np.asarray(result[-1][:, :natoms, :])
                        for frame_index in range(coords.shape[0]):
                            atoms = [
                                (
                                    symbols[atom],
                                    float(coords[frame_index, atom, 0]),
                                    float(coords[frame_index, atom, 1]),
                                    float(coords[frame_index, atom, 2]),
                                )
                                for atom in range(natoms)
                            ]
                            round_frames.append(
                                (
                                    f"avgflow seed={args.seed} round={index} "
                                    f"frame={global_offset + len(round_frames)} "
                                    f"batch={candidate}",
                                    atoms,
                                )
                            )
                        produced += current
                    except Exception as exc:  # noqa: BLE001 - OOM is not portable
                        last_error = f"{type(exc).__name__}: {exc}"
                        if (
                            "RESOURCE_EXHAUSTED" in last_error
                            or "out of memory" in last_error.lower()
                        ):
                            failed = True
                            break
                        raise
                if failed:
                    continue
                if len(round_frames) != take:
                    last_error = (
                        f"round produced {len(round_frames)} frames, expected {take}"
                    )
                    continue
                chosen_batch = candidate
                ok = True
                break
            if not ok:
                print(
                    f"generation failed after batch fallbacks: {last_error}",
                    file=sys.stderr,
                )
                return EXIT_OOM
            meta = _write_round(
                out_dir / f"round_{index:04d}",
                round_index=index,
                seed=round_seed,
                np_seed=round_np_seed,
                symbols=symbols,
                frames=round_frames,
                batch=chosen_batch,
                wall_s=time.time() - started,
            )
            frames_by_round[index] = round_frames
            round_meta_by_index[index] = meta
            generated_rounds.append(index)
            current_pass = _stereo_pass()
            target_reached = (
                target_accepted > 0 and current_pass.n_accepted >= target_accepted
            )
    elif target_reached:
        # Cached rounds already satisfy the target; no model/GPU required.
        pass
    else:
        # No missing rounds and no target: fixed-budget legacy completion.
        pass

    frames = _all_frames()
    if not frames:
        print("no frames generated", file=sys.stderr)
        return EXIT_OOM
    raw_path = out_dir / "raw.xyz"
    _write_xyz(frames, raw_path)
    raw_frames = [
        RawFrame(
            index=position,
            symbols=tuple(symbol for symbol, _x, _y, _z in atoms),
            coords=np.asarray([(x, y, z) for _symbol, x, y, z in atoms], dtype=float),
            comment=comment,
        )
        for position, (comment, atoms) in enumerate(frames)
    ]
    # A resumed launcher may have left records from a previous partial pass;
    # the final pass is authoritative, so never append a second copy.
    records_path = out_dir / "stereo.jsonl"
    if records_path.exists():
        records_path.unlink()
    stereo_pass = filter_raw_frames(
        raw_frames,
        targets,
        rescue_global_mirror=bool(args.stereo_rescue_mirror),
        accepted_path=out_dir / "accepted.xyz",
        records_path=records_path,
    )
    accepted_sha = sha256_file(out_dir / "accepted.xyz")
    complete = target_accepted <= 0 or stereo_pass.n_accepted >= target_accepted
    round_metas = [round_meta_by_index[index] for index in range(len(round_sizes)) if index in round_meta_by_index]
    round_metas.sort(key=lambda item: int(item.get("round", 0)))
    manifest = {
        "schema_version": "avgflow_generation.v1",
        "molecule_id": str(args.molecule_id),
        "smiles": args.smiles,
        "charge": int(args.charge),
        "multiplicity": int(args.multiplicity),
        "reaction_center_bonds": reaction_center_bonds,
        "model": "avgflow_64m",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "generation_config": str(Path(args.generation_config).resolve())
        if args.generation_config
        else None,
        "generation_config_sha256": config_sha,
        "symbols": symbols,
        "symbols_sha256": hash_json(list(symbols)),
        "natoms": natoms,
        "n_seeds": max_raw,
        "max_raw_conformers": max_raw,
        "target_accepted": target_accepted,
        "n_frames": len(frames),
        "n_accepted": stereo_pass.n_accepted,
        "n_mirrored_rescued": stereo_pass.n_mirrored,
        "stereo_filtered": True,
        "stereo": {
            **stereo_pass.as_evidence(),
            "n_centres": len(targets.centres),
            "target_centres": [centre.atom_indices[0] for centre in targets.tetrahedral],
            "target_ez_bonds": [list(centre.atom_indices) for centre in targets.ez_bonds],
        },
        "n_steps": int(n_steps),
        "solver": str(solver),
        "t_schedule": str(t_schedule),
        "batch_size": int(
            (round_metas[-1].get("batch") if round_metas else None) or args.batch
        ),
        "device": str(args.device),
        "jax_version": str(jax.__version__),
        "jax_devices": [str(item) for item in jax.devices()],
        "gpu": _gpu_info(),
        "job_seed": int(args.seed),
        "np_seed": int(args.np_seed),
        "rounds": round_metas,
        "wall_s": round(time.time() - started, 1),
        "raw_sha256": sha256_file(raw_path),
        "accepted_sha256": accepted_sha,
        "complete": bool(complete),
    }
    atomic_write_json(out_dir / "generation_manifest.json", manifest)
    atomic_write_json(
        out_dir / "decision.json",
        {
            "schema_version": "avgflow_decision.v1",
            "requested_frames": max_raw,
            "target_accepted": target_accepted,
            "n_raw": len(frames),
            "n_accepted": stereo_pass.n_accepted,
            "round_sizes": round_sizes,
            "rounds_reused": len(cached_before),
            "rounds_generated": len(generated_rounds),
            "batch_size": int(manifest["batch_size"]),
            "stopped_reason": (
                "target_accepted"
                if target_accepted > 0 and stereo_pass.n_accepted >= target_accepted
                else ("max_raw_cap" if target_accepted > 0 else "fixed_budget")
            ),
            "complete": bool(complete),
            "wall_s": manifest["wall_s"],
        },
    )
    if not complete:
        print(
            f"low stereo yield: accepted={stereo_pass.n_accepted} "
            f"target={target_accepted} raw={len(frames)}",
            file=sys.stderr,
        )
        return EXIT_LOW_YIELD
    print(
        json.dumps(
            {
                "status": "complete",
                "n_frames": len(frames),
                "n_accepted": stereo_pass.n_accepted,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
