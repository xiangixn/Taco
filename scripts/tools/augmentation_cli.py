#!/usr/bin/env python3
"""Isolated simulation augmentation; all generated output stays in this checkout.

Use the Isaac Python for geometry/replay. Export/reader validation is tested with
LeRobot 0.3.3, datasets 2.19 and PyArrow 17 in a separate environment.
Existing datasets are inputs only. Example:
  python scripts/tools/augmentation_cli.py fetch-assets --output tmp/aug/assets
  python scripts/tools/augmentation_cli.py stage-assets --pack-root PACK \
      --scene-assets assets/USD --output tmp/aug/staged
  python scripts/tools/augmentation_cli.py plan --assets-root tmp/aug/staged \
      --demo-root COPIED_ASSEMBLED_DEMOS --output tmp/aug/plan --tasks 0
  python scripts/tools/augmentation_cli.py run --plan-file tmp/aug/plan/PLAN.json \
      --assets-root tmp/aug/staged --output tmp/aug/run --gpu 0 --limit 1 --tactile-video

Optional PR #2 asset preparation tools: material writes a separate material-only
USD overlay; pack-assets flattens assets and copies resolved resources into a
new package. Both preserve inputs and refuse existing output targets.

Opt-in run flags --fit-contact-mesh and --include-transparent-depth repair
object contact hulls and transparent-surface annotation visibility in fresh trial
wrappers. Source assets, tactile cameras and calibration remain unchanged.

Each run creates a unique experiment below --output and prints its path.
To continue it (also for additional shards), use --resume --output EXPERIMENT
with the same plan/options. Interrupted trials get a new attempt_XXX directory;
completed trials are skipped. Old HDF5, frames and videos are never reused.

Replay uses current main goals, tactile calibration and gripper gains by default.
Actions follow the original replay: consume one source action per environment
step (20 Hz in the current environment), without holding or resampling.
Historical force presets require --force-profile. Numeric passes remain pending
visual review; export only pairs images and HDF5 from the same new replay.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.tools.augmentation.inputs import TABLE_HEIGHT_M, TASK_SLOTS

CONFIG = ROOT / "scripts/tools/augmentation/configs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def paths(p, *names):
        for name in names:
            p.add_argument("--" + name, type=Path, required=True)

    for name in ("fetch-assets", "check-assets"):
        p = sub.add_parser(name)
        paths(p, "output" if name == "fetch-assets" else "pack-root")
        p.add_argument("--lock", type=Path, default=CONFIG / "asset_pack.lock.json")
    p = sub.add_parser("stage-assets")
    paths(p, "pack-root", "scene-assets", "output")
    p.add_argument("--lock", type=Path, default=CONFIG / "asset_pack.lock.json")
    p = sub.add_parser("material", help="Create a separate material-only USD variant (PR #2 v6 profile).")
    paths(p, "assets-root", "output")
    p.add_argument("--asset", required=True)
    p.add_argument("--replace-clear-glass", action="store_true")
    p = sub.add_parser("pack-assets", help="Create a fresh portable USD package and resource manifest.")
    paths(p, "assets-root", "index", "material-manifest", "output")
    p = sub.add_parser("overlay")
    paths(p, "assets-root", "config", "output")
    p.add_argument("--asset", required=True)
    p.add_argument("--slot", required=True)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--pose", choices=("upright", "flat"), default="upright")
    p.add_argument("--support-z", type=float, default=TABLE_HEIGHT_M)
    p = sub.add_parser("plan", help="Build replay cases from a seed list, scene, and asset directory.")
    paths(p, "assets-root", "output")
    p.add_argument("--demo-root", type=Path, required=True, help="Relative source_demo paths start here.")
    p.add_argument("--seed-plan", type=Path, default=CONFIG / "seeds.json", help="Seed JSON. Defaults to %(default)s.")
    p.add_argument(
        "--config", type=Path, default=ROOT / "benchmarks/datasets/realworld/config/pick_and_place.json",
        help="Scene JSON. Defaults to %(default)s.",
    )
    p.add_argument("--pairs-per-seed", type=int, default=48)
    p.add_argument("--tasks", type=int, nargs="+", choices=TASK_SLOTS, help="Only use these task IDs from the seed list.")
    p.add_argument("--support-z", type=float, default=TABLE_HEIGHT_M)
    p = sub.add_parser("run", help="Run the replay cases in a PLAN.json file.")
    paths(p, "plan-file", "assets-root", "output")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--sim-python", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--tactile-video", action="store_true")
    p.add_argument("--fit-contact-mesh", action="store_true",
                   help="Fit convex-decomposition hulls to visible meshes in fresh per-trial object wrappers; source assets and tactile cameras stay unchanged.")
    p.add_argument("--include-transparent-depth", action="store_true",
                   help="Include transparent object surfaces in tactile depth annotations without changing material opacity; only fresh trial wrappers are edited.")
    p.add_argument("--force-profile", choices=("main", "gentle", "firm", "crush"), default="main")
    p.add_argument("--dry-run", action="store_true", help="Prepare replay commands without launching Isaac Lab.")
    p.add_argument("--resume", action="store_true",
                   help="Continue the exact experiment at --output; otherwise create a unique experiment below it.")
    p = sub.add_parser("replay-plus", help="Collect paired Firm and Gentle replays for selected assets.")
    paths(p, "assets-root", "output", "work")
    p.add_argument("--demo-root", type=Path, required=True, help="Directory of pick_and_place EEF HDF5 files.")
    p.add_argument(
        "--reference-root", type=Path, required=True,
        help="Clean reference checkout used for provenance and default reference files.",
    )
    p.add_argument("--config", type=Path, help="Scene JSON. Defaults to pick_and_place.json in the reference checkout.")
    p.add_argument(
        "--reference-replay", type=Path,
        help="Reference replay HDF5. Defaults to benchmarks/datasets/replay/replay/replayed_demos/"
             "pick_and_place_task0_replayed_demo.hdf5 in the reference checkout.",
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--sim-python", type=Path)
    p.add_argument("--objects", nargs="+", default=None, help="Asset names to collect, for example cup.")
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--candidates", type=int, default=40)
    p.add_argument("--max-attempts", type=int, default=180)
    p.add_argument("--acceptance-profile", choices=("strict-bilateral-v1", "basket-contact-v2"),
                   default="strict-bilateral-v1")
    p.add_argument("--prepare-only", action="store_true", help="Copy and validate source trajectories without replaying.")
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("check")
    paths(p, "case", "trial", "output")
    p = sub.add_parser("review")
    paths(p, "check")
    p.add_argument("--decision", choices=("approved", "rejected", "pending"), required=True)
    p.add_argument("--evidence", type=Path, nargs="+", required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--continuous", action="store_true")
    p = sub.add_parser("manifest")
    paths(p, "checks-root", "output")
    p.add_argument("--include-pending", action="store_true")
    for name in ("export-video", "export-tabero"):
        p = sub.add_parser(name)
        paths(p, "manifest", "output")
        if name == "export-tabero":
            p.add_argument("--replay-root", type=Path)
            p.add_argument("--catalog", type=Path, default=ROOT / "scripts/tools/augmentation/asset_prompt_catalog.json")
            p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("validate-export")
    paths(p, "root")
    p = sub.add_parser("package")
    paths(p, "root", "output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kw = vars(args).copy()
    cmd = kw.pop("command")
    if cmd in ("fetch-assets", "check-assets", "stage-assets"):
        from scripts.tools.augmentation.assets import fetch_pack, verify_pack, stage_assets
        if cmd == "fetch-assets":
            result = fetch_pack(**kw)
        elif cmd == "check-assets":
            result = verify_pack(**kw)
        else:
            verify_pack(args.pack_root, args.lock)
            kw.pop("lock")
            result = stage_assets(**kw)
    elif cmd in ("material", "pack-assets"):
        from scripts.tools.augmentation.assets import build_material_variant, pack
        result = (build_material_variant if cmd == "material" else pack)(**kw)
    elif cmd == "overlay":
        from scripts.tools.augmentation.geometry import build_overlay
        result = build_overlay(**kw)
    elif cmd == "plan":
        from scripts.tools.augmentation.plan import build_plan
        plan = build_plan(**kw)
        result = dict(cases=len(plan["cases"]), plan=str(args.output / "PLAN.json"))
    elif cmd == "replay-plus":
        from scripts.tools.augmentation.replay_plus import collect
        result = collect(**kw)
    elif cmd == "run":
        from scripts.tools.augmentation.runner import run
        result = run(**kw)
    elif cmd == "check":
        from scripts.tools.augmentation.validation import validate
        from scripts.tools.augmentation.io import read_json, write_json
        result = validate(read_json(args.case), args.trial)
        write_json(args.output, result)
    elif cmd in ("review", "manifest"):
        from scripts.tools.augmentation.review import record, manifest
        result = (record if cmd == "review" else manifest)(**kw)
    elif cmd in ("validate-export", "package"):
        from scripts.tools.augmentation.delivery import validate_export, package
        result = (validate_export if cmd == "validate-export" else package)(**kw)
    else:
        if cmd == "export-video":
            from scripts.tools.augmentation.export_video import run
        else:
            from scripts.tools.augmentation.export_tabero import run
        result = run(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if cmd == "run" and (result["failed"] or (result["rejected"] and not result["automated_passed"])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
