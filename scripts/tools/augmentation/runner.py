"""Run augmentation in isolated per-trial directories using the current replay API."""
import contextlib
import fcntl
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from .audit import audit
from .inputs import AUGMENTATION_CONFIG, AUGMENTATION_SCENE_ID, LEGACY_SUITE
from .io import (
    PROJECT_ROOT,
    latest_trial_check,
    output_path,
    read_json,
    replay_output_directories,
    sha256,
    trial_checks,
    write_json,
)
from .validation import validate

FORCES = {"gentle": (80.0, 200.0), "firm": (500.0, 1000.0), "crush": (2000.0, 5000.0)}
REPLAY = PROJECT_ROOT / "scripts/tools/replay/replay_realworld.py"


def code_identity():
    paths = [REPLAY, *sorted(Path(__file__).parent.glob("*.py")),
             PROJECT_ROOT / "scripts/tools/common/camera_teardown.py",
             PROJECT_ROOT / "benchmarks/common/tabero_eef_pose.py",
             PROJECT_ROOT / "benchmarks/common/tactile_force_filter.py",
             PROJECT_ROOT / "benchmarks/convert/convert_realworld_to_lerobot.py",
             PROJECT_ROOT / "benchmarks/convert/lerobot_v21.py",
             PROJECT_ROOT / "benchmarks/common/gripper_action_mapping.py",
             PROJECT_ROOT / "source/tac_manip/tac_manip/assets/robots/xarm_umi.py",
             PROJECT_ROOT / "source/tac_manip/tac_manip/tasks/manipulation/realworld/config/xarm_umi/realworld_env_cfg.py"]
    return {str(p.relative_to(PROJECT_ROOT)): sha256(p) for p in paths}


def summary(output, plan):
    checks = [read_json(p) for p in trial_checks(output / "trials")]
    completed = sum(c.get("attempt_complete", True) for c in checks)
    result = dict(planned=len(plan["cases"]), completed=completed, interrupted=len(checks)-completed,
                  automated_passed=sum(bool(c.get("numeric_candidate")) for c in checks),
                  visual_approved=sum(c.get("visual_review_status") == "approved" for c in checks),
                  visual_pending=sum(c.get("visual_review_status") == "pending" for c in checks))
    write_json(output / "STATUS.json", result)
    return result


def _gpu_available(gpu):
    # Do not interfere with another compute job. Desktop rendering alone is fine.
    query = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
    ], text=True).strip()
    if any(line.strip().isdigit() for line in query.splitlines()):
        raise RuntimeError(f"GPU {gpu} has an existing compute process; choose a free GPU")
    free = subprocess.check_output([
        "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ], text=True).strip()
    if int(free) < 8192:
        raise RuntimeError(f"GPU {gpu} has less than 8192 MiB free")


def _stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _new_attempt(case_root):
    # mkdir is exclusive: even an empty/interrupted attempt is never reused.
    if case_root.is_symlink() or case_root.parent.is_symlink():
        raise ValueError(f"Trial directory must not be a symlink: {case_root}")
    case_root.mkdir(parents=True, exist_ok=True)
    indices = [int(p.name[8:]) for p in case_root.glob("attempt_*") if p.name[8:].isdigit()]
    number = max(indices, default=0) + 1
    while True:
        attempt = case_root / f"attempt_{number:03d}"
        try:
            attempt.mkdir()
            return attempt
        except FileExistsError:
            number += 1


def _replay_file(case, trial):
    name = case.get("replay_filename", "replayed_demo.hdf5")
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".hdf5"):
        raise ValueError("replay_filename must be a single .hdf5 filename")
    return trial / "replay_output" / name


def command_for(case, trial, sim_python, tactile_video, force_profile, runtime_cache=None):
    scene_task_id = case.get("scene_task_id", AUGMENTATION_SCENE_ID)
    cmd = [str(sim_python), "-u", str(REPLAY), "--task_suite", LEGACY_SUITE,
           "--task_id", str(case["task_id"]), "--scene_task_id", str(scene_task_id), "--demo_id", "0",
           "--dataset_file", case["demo_file"], "--dump_data", "--force_export_on_fail",
           "--augmentation_no_overwrite",
           "--output_file", str(_replay_file(case, trial)),
           "--output_failure_record_file", str(trial / "failure.jsonl"),
           "--video", "--camera_view_list", "agentview", "eye_in_hand", "--headless",
           "--augmentation_render_profile", case.get("render_profile", "material-safe-v6"), "--device", "cuda:0"]
    if tactile_video:
        cmd += ["--tactile_sensor_list", "xense_left", "xense_right",
                "--tactile_output_types", "markers_rgb", "tactile_rgb"]
    if force_profile != "main":
        effort, stiffness = FORCES[force_profile]
        cmd += ["--augmentation_effort_limit", str(effort), "--augmentation_stiffness", str(stiffness)]
    if case.get("gripper_gains"):
        if force_profile != "main":
            raise ValueError("Explicit case gripper_gains require --force-profile main")
        for key in ("stiffness", "damping"):
            value = float(case["gripper_gains"][key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid case gripper {key}: {value}")
            cmd += [f"--augmentation_{key}", str(value)]
    # Legacy isolated runtime remains the default. Paired collection may reuse
    # its private compilation caches; replay artifacts still have fresh paths.
    # Batch replay never hot-reloads extensions. Disable its per-process file
    # watchers, avoiding desktop inotify exhaustion without changing sysctl.
    kit_root = runtime_cache / "kit" if runtime_cache else trial / "runtime/kit"
    kit_args = f"--portable-root {kit_root} --/app/extensions/fsWatcherEnabled=false"
    if runtime_cache:
        # Do not carry mutable user settings from one scene/condition to another.
        kit_args += " --/app/settings/persistent=0 --/app/settings/loadUserConfig=0"
    cmd += ["--kit_args", kit_args]
    return cmd


def run(plan_file, output, assets_root, gpu, shard=0, count=1, limit=0, timeout=900,
        tactile_video=False, sim_python=None, force_profile="main", dry_run=False, resume=False,
        fit_contact_mesh=False, include_transparent_depth=False, runtime_cache=None):
    if not 0 <= shard < count or limit < 0 or timeout <= 0:
        raise ValueError("Invalid shard/count/limit/timeout")
    if force_profile != "main" and force_profile not in FORCES:
        raise ValueError(force_profile)
    sim_python = Path(sim_python or sys.executable).expanduser().resolve()
    if not sim_python.is_file():
        raise FileNotFoundError(sim_python)
    if runtime_cache is not None:
        runtime_cache = Path(runtime_cache).expanduser().absolute()
        if any(p.is_symlink() for p in (runtime_cache, *runtime_cache.parents)):
            raise ValueError("Runtime cache must not pass through a symlink")
        runtime_cache = output_path(runtime_cache)
        if runtime_cache.relative_to(PROJECT_ROOT).parts[0] != "tmp":
            raise ValueError("Reusable compilation caches must stay inside project tmp/")
        runtime_cache.mkdir(parents=True, exist_ok=True)
    plan = read_json(plan_file)
    if not plan.get("cases"):
        raise ValueError("Empty plan")
    names = [case["trial_id"] for case in plan["cases"]]
    if any(not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..") for name in names):
        raise ValueError("trial_id must be a single path component")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate trial_id values would share replay outputs")
    output, assets_root = output_path(output), Path(assets_root).resolve()
    if resume:
        if not (output / "RUN_IDENTITY.json").is_file():
            raise ValueError("--resume requires an existing augmentation experiment directory")
    else:
        output.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("run_%Y%m%d_%H%M%S_"), dir=output))
    print(f"[Augmentation] Experiment directory: {output}", flush=True)
    with (output / f"shard_{shard}.lock").open("w") as guard, contextlib.ExitStack() as stack:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if runtime_cache:
            cache_guard = stack.enter_context((runtime_cache / "use.lock").open("a"))
            fcntl.flock(cache_guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(plan_sha256=sha256(plan_file), shard_count=count, project_root=str(PROJECT_ROOT),
                        assets_root=str(assets_root), tactile_video=tactile_video, force_profile=force_profile,
                        sim_python=str(sim_python), code=code_identity(), dry_run=dry_run, output_layout=2,
                        fit_contact_mesh=fit_contact_mesh, include_transparent_depth=include_transparent_depth)
        if runtime_cache:
            identity["runtime_cache"] = str(runtime_cache)
        with (output / "identity.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            identity_file = output / "RUN_IDENTITY.json"
            if identity_file.exists() and read_json(identity_file) != identity:
                raise ValueError("Resume identity changed; use a new output directory")
            if not identity_file.exists():
                if any(p.name not in {"identity.lock", f"shard_{shard}.lock"} for p in output.iterdir()):
                    raise ValueError("Existing output has no augmentation run identity")
                write_json(identity_file, identity)
        write_json(output / "PLAN.json", plan)
        done = 0
        failed = rejected = automated_passed = 0
        for case in plan["cases"][shard::count]:
            name = case["trial_id"]
            case_root = output / "trials" / name
            check_file = latest_trial_check(case_root)
            if check_file and read_json(check_file).get("attempt_complete", False):
                continue
            if dry_run and any(case_root.glob("attempt_*/COMMAND.json")):
                continue
            if code_identity() != identity["code"]:
                raise RuntimeError("Source changed during replay; restart with a new output directory")
            trial = _new_attempt(case_root)
            from .assets import compose_trial_assets
            compose_trial_assets(assets_root, trial / "assets", case["overlays"],
                                 fit_contact_mesh=fit_contact_mesh,
                                 include_transparent_depth=include_transparent_depth)
            cmd = command_for(case, trial, sim_python, tactile_video, force_profile, runtime_cache)
            env = os.environ.copy()
            for key in ("PYTHONPATH", "GRIPPER_EFFORT_LIMIT_SIM", "GRIPPER_STIFFNESS",
                        "REALWORLD_VISUAL_SCENE_USD", "REALWORLD_RANDOMIZE_LIGHT", "XARM_USE_TASK_ROBOT_BASE",
                        "REALWORLD_EXTERNAL_SCENE_OWNS_TABLE_COLLISION", "OUTPUT_REPLAYED_FORCE_PLOTS_DIR"):
                env.pop(key, None)
            env.update(REALWORLD_CONFIG_DIR=case["config_dir"], REALWORLD_ASSETS_DATA_DIR=str(trial / "assets"),
                       REALWORLD_TASK_SUITE=LEGACY_SUITE,
                       REALWORLD_TASK_ID=str(case.get("scene_task_id", AUGMENTATION_SCENE_ID)), TASK_SUITE=LEGACY_SUITE,
                       TASK_ID=str(case["task_id"]), OUTPUT_REPLAYED_DEMOS_DIR=str(trial / "replay_output"),
                       OUTPUT_REPLAYED_VIDEOS_DIR=str(trial / "video_datasets"), CUDA_VISIBLE_DEVICES=str(gpu),
                       PYTHONPATH=os.pathsep.join([str(PROJECT_ROOT / "source/tac_manip"), str(PROJECT_ROOT)]),
                       PYTHONFAULTHANDLER="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
            for key, leaf in {"XDG_CACHE_HOME":"cache", "HF_HOME":"hf", "MPLCONFIGDIR":"mpl",
                              "NUMBA_CACHE_DIR":"numba", "CUDA_CACHE_PATH":"cuda", "TORCH_EXTENSIONS_DIR":"torch",
                              "PYTHONPYCACHEPREFIX":"pycache", "TMPDIR":"tmp"}.items():
                # Temporary files are private to the attempt; compiled modules,
                # CUDA kernels, shader caches and optical JIT kernels are reusable.
                root = runtime_cache if runtime_cache and key != "TMPDIR" else trial / "runtime"
                path = root / leaf
                path.mkdir(parents=True, exist_ok=True)
                env[key] = str(path)
            write_json(trial / "COMMAND.json", dict(argv=cmd, source_demo_sha256=sha256(case["demo_file"]),
                                                   config_sha256=sha256(Path(case["config_dir"]) / AUGMENTATION_CONFIG),
                                                   force_profile=force_profile, fit_contact_mesh=fit_contact_mesh,
                                                   include_transparent_depth=include_transparent_depth,
                                                   runtime_cache=str(runtime_cache) if runtime_cache else None,
                                                   action_timing="one_source_action_per_env_step"))
            if not dry_run:
                replay_output_directories(_replay_file(case, trial), trial / "video_datasets")
                _gpu_available(gpu)
                started = time.time()
                with (trial / "replay.log").open("w") as log:
                    proc = subprocess.Popen(cmd, env=env, cwd=PROJECT_ROOT, stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
                    timed_out = False
                    try:
                        proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        _stop(proc)
                    finally:
                        _stop(proc)
                text = (trial / "replay.log").read_text(errors="replace")
                finished = [line for line in text.splitlines() if "Finished replaying" in line]
                hdf = _replay_file(case, trial)
                record = dict(case, returncode=proc.returncode, timed_out=timed_out, elapsed_s=time.time()-started,
                              replay_log=str(trial / "replay.log"), success_from_replay=bool(finished and "success=1" in finished[-1]),
                              output_file=str(hdf) if hdf.is_file() else None, force_profile=force_profile,
                              tactile_video=tactile_video,
                              action_timing="one_source_action_per_env_step",
                              code=identity["code"], source_demo_sha256=sha256(case["demo_file"]))
                try:
                    profile = read_json(trial / "REPLAY_PROFILE.json")
                    source = Path(profile["source_module"]).resolve()
                    if PROJECT_ROOT not in source.parents:
                        raise ValueError(f"Replay imported another checkout: {source}")
                    record["replay_profile"] = profile
                    record["audit"] = audit(record, case["grasp_slot"])
                    write_json(trial / "result.json", record)
                    check = validate(case, trial)
                    write_json(trial / "RESULT.json", dict(success=record["success_from_replay"], hdf5=record["output_file"],
                        videos=[str(p) for p in (trial / "video_datasets").rglob("*.mp4")], trial_id=name))
                except Exception as error:
                    write_json(trial / "result.json", record)
                    check = dict(case, numeric_candidate=False, visual_review_status="pending", error=str(error),
                                 process_returncode=proc.returncode, timed_out=timed_out,
                                 replay_log=str(trial / "replay.log"))
                check.update(attempt=str(trial), attempt_complete=bool(
                    proc.returncode == 0 and not timed_out and finished and "error" not in check))
                write_json(trial / "CHECK.json", check)
                with (output / "summary.lock").open("w") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    summary(output, plan)
                passed = check["attempt_complete"] and bool(check.get("numeric_candidate"))
                if passed:
                    automated_passed += 1
                elif check["attempt_complete"]:
                    rejected += 1
                else:
                    failed += 1
                print(name, "automated_passed", passed, flush=True)
            done += 1
            if limit and done >= limit:
                break
        return dict(processed=done, automated_passed=automated_passed, rejected=rejected,
                    failed=failed, dry_run=dry_run, output=str(output))
