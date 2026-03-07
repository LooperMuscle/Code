#!/usr/bin/env python3
"""Export one motion list into both mjlab and holosoma npz formats.

This script is designed for the common case on this machine:
- Source mjlab files: joint_pos/joint_vel are 29-dof, no body_names/joint_names.
- Holosoma files: require body_names/joint_names and root-prepended joint tensors.

It supports two input modes:
1) --manifest: one source npz path per line
2) --input-dir: recursively export all *.npz under a directory
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

BASE_KEYS = (
    "fps",
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)

OPTIONAL_OBJECT_KEYS = (
    "object_pos_w",
    "object_quat_w",
    "object_lin_vel_w",
    "object_ang_vel_w",
)

ROOT_BODY_CANDIDATES = (
    "pelvis",
    "base_link",
    "torso_link",
    "torso",
    "trunk",
)


@dataclass(frozen=True)
class NameTemplate:
    path: Path
    body_names: np.ndarray
    joint_names: np.ndarray

    @property
    def body_dim(self) -> int:
        return int(self.body_names.shape[0])

    @property
    def joint_dim(self) -> int:
        return int(self.joint_names.shape[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export one source motion list to both mjlab and holosoma formats."
    )
    parser.add_argument("--manifest", type=Path, help="Text file: one npz path per line.")
    parser.add_argument("--input-dir", type=Path, help="Directory to recursively scan for *.npz.")
    parser.add_argument(
        "--pattern",
        default="*.npz",
        help="Glob pattern used with --input-dir (default: *.npz).",
    )
    parser.add_argument(
        "--mjlab-out-dir",
        type=Path,
        required=True,
        help="Output root for mjlab-formatted npz files.",
    )
    parser.add_argument(
        "--holosoma-out-dir",
        type=Path,
        required=True,
        help="Output root for holosoma-formatted npz files.",
    )
    parser.add_argument(
        "--template-npz",
        type=Path,
        action="append",
        default=[],
        help="Optional template npz containing body_names/joint_names. Can be passed multiple times.",
    )
    parser.add_argument(
        "--auto-template-root",
        type=Path,
        action="append",
        default=[],
        help="Optional root(s) to auto-discover templates with names.",
    )
    parser.add_argument(
        "--root-body-name",
        default="pelvis",
        help="Preferred root body name when prepending root state (default: pelvis).",
    )
    parser.add_argument(
        "--root-body-index",
        type=int,
        default=None,
        help="Override root body index used for root prepend.",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Do not preserve relative paths; output by filename only.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print actions without writing files.",
    )
    args = parser.parse_args()

    if bool(args.manifest) == bool(args.input_dir):
        raise SystemExit("Specify exactly one of --manifest or --input-dir.")

    return args


def read_manifest(manifest: Path) -> list[Path]:
    if not manifest.exists():
        raise FileNotFoundError(f"Manifest does not exist: {manifest}")
    out: list[Path] = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        p = Path(stripped).expanduser()
        if not p.is_absolute():
            p = (manifest.parent / p).resolve()
        else:
            p = p.resolve()
        out.append(p)
    return out


def collect_inputs(args: argparse.Namespace) -> list[Path]:
    if args.manifest:
        paths = read_manifest(args.manifest)
    else:
        input_dir: Path = args.input_dir.expanduser().resolve()
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        paths = sorted(p.resolve() for p in input_dir.rglob(args.pattern))

    if not paths:
        raise RuntimeError("No input motion files found.")

    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} input files do not exist. First: {missing[0]}")

    return paths


def load_template(path: Path) -> NameTemplate:
    p = path.expanduser().resolve()
    with np.load(p, allow_pickle=True) as data:
        if "body_names" not in data.files or "joint_names" not in data.files:
            raise ValueError(f"Template missing body_names/joint_names: {p}")
        body_names = np.asarray(data["body_names"])
        joint_names = np.asarray(data["joint_names"])
    return NameTemplate(path=p, body_names=body_names, joint_names=joint_names)


def auto_discover_templates(roots: Iterable[Path]) -> list[NameTemplate]:
    discovered: list[NameTemplate] = []
    for root in roots:
        rr = root.expanduser().resolve()
        if not rr.exists():
            continue
        for npz_path in rr.rglob("*.npz"):
            try:
                tmpl = load_template(npz_path)
            except Exception:
                continue
            discovered.append(tmpl)
    return discovered


def build_template_map(args: argparse.Namespace) -> dict[int, NameTemplate]:
    templates: list[NameTemplate] = []
    for tpath in args.template_npz:
        templates.append(load_template(tpath))

    auto_roots = list(args.auto_template_root)
    default_root = Path("/home/logan/mjlab/data/motions/holosoma_wbt")
    if not auto_roots and default_root.exists():
        auto_roots = [default_root]
    templates.extend(auto_discover_templates(auto_roots))

    template_by_body_dim: dict[int, NameTemplate] = {}
    for tmpl in templates:
        template_by_body_dim.setdefault(tmpl.body_dim, tmpl)
    return template_by_body_dim


def pick_root_index(
    body_names: np.ndarray,
    root_body_name: str,
    root_body_index: int | None,
) -> int:
    names = [str(x) for x in body_names.tolist()]

    if root_body_index is not None:
        if root_body_index < 0 or root_body_index >= len(names):
            raise ValueError(
                f"root_body_index={root_body_index} out of range for {len(names)} bodies"
            )
        return root_body_index

    if root_body_name in names:
        return names.index(root_body_name)

    for candidate in ROOT_BODY_CANDIDATES:
        if candidate in names:
            return names.index(candidate)

    if "world" in names and len(names) > 1:
        for idx, name in enumerate(names):
            if name != "world":
                return idx

    return 0


def ensure_base_keys(data: np.lib.npyio.NpzFile, path: Path) -> None:
    missing = [k for k in BASE_KEYS if k not in data.files]
    if missing:
        raise ValueError(f"{path} missing keys: {missing}")


def to_mjlab_joint_tensors(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    jp_dim = int(joint_pos.shape[1])
    jv_dim = int(joint_vel.shape[1])

    if jp_dim == jv_dim:
        return joint_pos, joint_vel
    if jp_dim == jv_dim + 1 and jp_dim >= 7 and jv_dim >= 6:
        return joint_pos[:, 7:], joint_vel[:, 6:]

    raise ValueError(f"Cannot derive mjlab joint tensors from shapes joint_pos={joint_pos.shape}, joint_vel={joint_vel.shape}")


def to_holosoma_joint_tensors(
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    body_pos_w: np.ndarray,
    body_quat_w: np.ndarray,
    body_lin_vel_w: np.ndarray,
    body_ang_vel_w: np.ndarray,
    joint_dim: int,
    root_body_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    jp_dim = int(joint_pos.shape[1])
    jv_dim = int(joint_vel.shape[1])

    if jp_dim == joint_dim + 7 and jv_dim == joint_dim + 6:
        return joint_pos, joint_vel
    if jp_dim == joint_dim and jv_dim == joint_dim:
        root_pos = body_pos_w[:, root_body_idx, :]
        root_quat = body_quat_w[:, root_body_idx, :]
        root_lin = body_lin_vel_w[:, root_body_idx, :]
        root_ang = body_ang_vel_w[:, root_body_idx, :]
        holo_joint_pos = np.concatenate([root_pos, root_quat, joint_pos], axis=1)
        holo_joint_vel = np.concatenate([root_lin, root_ang, joint_vel], axis=1)
        return holo_joint_pos, holo_joint_vel

    raise ValueError(
        "Cannot derive holosoma joint tensors from shapes "
        f"joint_pos={joint_pos.shape}, joint_vel={joint_vel.shape}, joint_dim={joint_dim}"
    )


def rel_output_path(src: Path, common_root: Path, flat_output: bool) -> Path:
    if flat_output:
        return Path(src.name)
    return src.relative_to(common_root)


def main() -> None:
    args = parse_args()
    sources = collect_inputs(args)
    template_by_body_dim = build_template_map(args)

    common_root = Path(os.path.commonpath([str(p.parent) for p in sources])).resolve()
    args.mjlab_out_dir.mkdir(parents=True, exist_ok=True)
    args.holosoma_out_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    for src in sources:
        with np.load(src, allow_pickle=True) as data:
            ensure_base_keys(data, src)

            fps = np.asarray(data["fps"])
            joint_pos = np.asarray(data["joint_pos"])
            joint_vel = np.asarray(data["joint_vel"])
            body_pos_w = np.asarray(data["body_pos_w"])
            body_quat_w = np.asarray(data["body_quat_w"])
            body_lin_vel_w = np.asarray(data["body_lin_vel_w"])
            body_ang_vel_w = np.asarray(data["body_ang_vel_w"])

            if body_pos_w.shape[1] != body_quat_w.shape[1]:
                raise ValueError(f"{src}: body_pos_w/body_quat_w body dimension mismatch")
            if body_pos_w.shape[1] != body_lin_vel_w.shape[1] or body_pos_w.shape[1] != body_ang_vel_w.shape[1]:
                raise ValueError(f"{src}: body state body dimension mismatch")

            source_body_names = np.asarray(data["body_names"]) if "body_names" in data.files else None
            source_joint_names = np.asarray(data["joint_names"]) if "joint_names" in data.files else None

            if source_body_names is not None and source_joint_names is not None:
                body_names = source_body_names
                joint_names = source_joint_names
            else:
                body_dim = int(body_pos_w.shape[1])
                template = template_by_body_dim.get(body_dim)
                if template is None:
                    raise ValueError(
                        f"{src}: missing names and no template found for body_dim={body_dim}. "
                        "Provide --template-npz or --auto-template-root."
                    )
                body_names = template.body_names
                joint_names = template.joint_names

            if int(body_names.shape[0]) != int(body_pos_w.shape[1]):
                raise ValueError(
                    f"{src}: body_names length ({body_names.shape[0]}) != body data dim ({body_pos_w.shape[1]})"
                )
            joint_dim = int(joint_names.shape[0])

            mj_joint_pos, mj_joint_vel = to_mjlab_joint_tensors(joint_pos, joint_vel)
            root_idx = pick_root_index(body_names, args.root_body_name, args.root_body_index)
            holo_joint_pos, holo_joint_vel = to_holosoma_joint_tensors(
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                body_pos_w=body_pos_w,
                body_quat_w=body_quat_w,
                body_lin_vel_w=body_lin_vel_w,
                body_ang_vel_w=body_ang_vel_w,
                joint_dim=joint_dim,
                root_body_idx=root_idx,
            )

            rel = rel_output_path(src, common_root, args.flat_output)
            out_mj = args.mjlab_out_dir / rel
            out_holo = args.holosoma_out_dir / rel

            if not args.overwrite and out_mj.exists() and out_holo.exists():
                skipped += 1
                continue

            out_mj.parent.mkdir(parents=True, exist_ok=True)
            out_holo.parent.mkdir(parents=True, exist_ok=True)

            if args.dry_run:
                print(f"[DRY-RUN] {src}")
                print(f"  -> mjlab:    {out_mj}")
                print(f"  -> holosoma: {out_holo}")
                continue

            mj_payload = {
                "fps": fps,
                "joint_pos": mj_joint_pos,
                "joint_vel": mj_joint_vel,
                "body_pos_w": body_pos_w,
                "body_quat_w": body_quat_w,
                "body_lin_vel_w": body_lin_vel_w,
                "body_ang_vel_w": body_ang_vel_w,
            }
            holo_payload = {
                "fps": fps,
                "joint_pos": holo_joint_pos,
                "joint_vel": holo_joint_vel,
                "body_pos_w": body_pos_w,
                "body_quat_w": body_quat_w,
                "body_lin_vel_w": body_lin_vel_w,
                "body_ang_vel_w": body_ang_vel_w,
                "body_names": body_names,
                "joint_names": joint_names,
            }
            for key in OPTIONAL_OBJECT_KEYS:
                if key in data.files:
                    value = np.asarray(data[key])
                    mj_payload[key] = value
                    holo_payload[key] = value

            np.savez_compressed(out_mj, **mj_payload)
            np.savez_compressed(out_holo, **holo_payload)
            converted += 1

    print(f"Done. converted={converted}, skipped={skipped}, total={len(sources)}")
    print(f"mjlab_out_dir: {args.mjlab_out_dir}")
    print(f"holosoma_out_dir: {args.holosoma_out_dir}")


if __name__ == "__main__":
    main()
