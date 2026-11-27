"""Physical and neighbour gates; automated passes remain visual-review candidates."""

from pathlib import Path
import h5py
import numpy as np
from typing import Any
from .inputs import TASK_SLOTS


def audit(record, slot):
    path = record.get("output_file")
    result = dict(
        native_success=bool(record.get("success_from_replay")),
        valid_replay=False,
        physical_validity_audit=None,
        neighbour_checks={},
        neighbours_stable=False,
        final_candidate=False,
    )
    if not path or not Path(path).is_file():
        return result
    result["valid_replay"] = True
    result["physical_validity_audit"] = evaluate_replay_hdf5(Path(path), grasped_object=slot)
    with h5py.File(path) as f:
        data = f["data/demo_0"]
        for name in ["target_object_1", "target_object_2", "target_object_3", "target_object_4"]:
            if name == slot:
                continue
            pos = np.asarray(data[f"states/rigid_object/{name}/root_pose"])[:, :3]
            distance = np.linalg.norm(pos - pos[0], axis=1)
            value = dict(
                final_displacement_m=float(distance[-1]),
                max_displacement_m=float(distance.max()),
                within_limit=bool(distance.max() <= 0.02),
            )
            if name == "target_object_4":
                result["receptacle_check"] = value
            else:
                result["neighbour_checks"][name] = value
    result["neighbours_stable"] = len(result["neighbour_checks"]) == 2 and all(
        v["within_limit"] for v in result["neighbour_checks"].values()
    )
    result["final_candidate"] = bool(
        result["native_success"]
        and result["physical_validity_audit"]["physical_validity"]
        and result["neighbours_stable"]
    )
    return result


DEFAULT_THRESHOLDS = {
    "lift_min_m": 0.05,
    "tail_force_max_n": 5.0,
    "tracking_relative_pose_ptp_max_m": 0.05,
    "tail_velocity_mean_max_mps": 0.5,
    "end_airborne_min_m": 0.05,
    "tail_steps": 10,
}

def _unique_commands(commands: np.ndarray) -> tuple[float, float] | None:
    vals = sorted(set(float(v) for v in np.unique(commands)))
    if len(vals) != 2:
        return None
    # For the exported labels, the larger value opens the gripper and the smaller
    # value closes it.  Keeping this derived rather than hard-coded makes the
    # check usable if a future recorder uses +1/-1 instead of 0/-1.
    return vals[-1], vals[0]

def _terminal_transition(commands: np.ndarray, peak_step: int) -> int | None:
    pair = _unique_commands(commands)
    if pair is None:
        return None
    open_cmd, close_cmd = pair
    for i in range(max(1, peak_step + 1), len(commands)):
        # Replay obs/actions uses 0=open, -1=close. After the lift, audit the
        # close-to-open release; the earlier open-to-close edge starts grasping.
        if commands[i - 1] == close_cmd and commands[i] == open_cmd:
            return i
    return None

def _rms(values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(values))))

def evaluate_replay_hdf5(
    h5_path: Path,
    *,
    task_id: int | None = None,
    grasped_object: str | None = None,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return physical-validity metrics and a conservative verdict."""
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    if grasped_object is None:
        if task_id is None:
            raise ValueError("give either grasped_object or task_id")
        grasped_object = TASK_SLOTS[task_id]

    h5_path = Path(h5_path)
    with h5py.File(h5_path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))
        if not demos:
            raise ValueError(f"no demos in {h5_path}")
        demo = f["data"][demos[0]]

        required = {
            "obs/actions": (None, None),
            "obs/eef_pose": (None, None),
            "obs/gripper_net_force": (None, None),
            f"states/rigid_object/{grasped_object}/root_pose": (None, None),
            f"states/rigid_object/{grasped_object}/root_velocity": (None, None),
            "states/articulation/robot/joint_position": (None, None),
        }
        for key in required:
            if key not in demo:
                raise KeyError(f"missing {key} in {h5_path}")

        commands = np.asarray(demo["obs/actions"][()])[:, -1]
        eef = np.asarray(demo["obs/eef_pose"][()])[:, :3]
        force = np.linalg.norm(
            np.asarray(demo["obs/gripper_net_force"][()]).reshape(len(commands), -1),
            axis=1,
        )
        obj = np.asarray(demo[f"states/rigid_object/{grasped_object}/root_pose"][()])[:, :3]
        vel = np.asarray(demo[f"states/rigid_object/{grasped_object}/root_velocity"][()])[:, :3]
        joints = np.asarray(demo["states/articulation/robot/joint_position"][()])
        marker_delta = None
        if "obs/gripper_marker_motion" in demo:
            marker = np.asarray(demo["obs/gripper_marker_motion"][()])
            if marker.ndim >= 2 and marker.shape[0] > 1:
                marker_delta = np.diff(marker, axis=0)

    steps = len(commands)
    if steps == 0 or any(len(a) != steps or not np.isfinite(a).all()
                         for a in (commands, eef, force, obj, vel, joints)):
        raise ValueError("Physical audit requires finite, frame-aligned, nonempty data")
    tail_steps = int(thresholds["tail_steps"])
    tail = slice(max(0, steps - tail_steps), steps)
    peak_step = int(np.argmax(obj[:, 2]))
    peak_lift = float(obj[peak_step, 2] - obj[0, 2])
    end_lift = float(obj[-1, 2] - obj[0, 2])
    transition = _terminal_transition(commands, peak_step)

    if transition is None:
        post = slice(steps - 1, steps)
    else:
        post = slice(transition, steps)

    relative = obj - eef
    post_relative_ptp = float(np.linalg.norm(np.ptp(relative[post], axis=0)))
    tail_force_max = float(force[tail].max())
    tail_force_mean = float(force[tail].mean())
    speed_tail = np.linalg.norm(vel[tail, :3], axis=1)
    tail_velocity_mean = float(speed_tail.mean())
    tail_velocity_max = float(speed_tail.max())
    end_velocity = float(np.linalg.norm(vel[-1]))

    if joints.shape[-1] >= 10:
        gap = joints[:, 9] - joints[:, 8]
        gap_tail = {
            "min_m": float(gap[tail].min()),
            "mean_m": float(gap[tail].mean()),
            "max_m": float(gap[tail].max()),
            "end_m": float(gap[-1]),
        }
    else:
        gap_tail = None

    if marker_delta is not None:
        marker_delta = _rms(marker_delta[tail])

    end_airborne = end_lift > float(thresholds["end_airborne_min_m"])
    tracking_eef = (
        post_relative_ptp < float(thresholds["tracking_relative_pose_ptp_max_m"])
        and end_airborne
    )
    force_decayed = tail_force_max <= float(thresholds["tail_force_max_n"])
    settled = tail_velocity_mean <= float(thresholds["tail_velocity_mean_max_mps"])

    if peak_lift <= float(thresholds["lift_min_m"]):
        verdict = "not_lifted"
    elif transition is None:
        verdict = "no_terminal_command_transition"
    elif not force_decayed:
        verdict = "persistent_contact_force"
    elif tracking_eef:
        verdict = "suspect_sticking"
    elif end_airborne and not settled:
        verdict = "unstable_airborne_end"
    elif end_airborne:
        verdict = "needs_visual_review"
    else:
        verdict = "physical_valid_candidate"

    physical_validity = verdict == "physical_valid_candidate"
    return {
        "hdf5": str(h5_path),
        "grasped_object": grasped_object,
        "steps": steps,
        "peak_step": peak_step,
        "peak_lift_m": peak_lift,
        "end_lift_m": end_lift,
        "terminal_transition_step": transition,
        "post_terminal_relative_pose_ptp_m": post_relative_ptp,
        "tail_force_max_n": tail_force_max,
        "tail_force_mean_n": tail_force_mean,
        "tail_velocity_mean_mps": tail_velocity_mean,
        "tail_velocity_max_mps": tail_velocity_max,
        "end_velocity_mps": end_velocity,
        "end_airborne": end_airborne,
        "tracking_eef_post_terminal": tracking_eef,
        "force_decayed_tail": force_decayed,
        "settled_tail": settled,
        "gripper_gap_tail": gap_tail,
        "marker_motion_tail_delta_rms": marker_delta,
        "verdict": verdict,
        "physical_validity": physical_validity,
        "thresholds": thresholds,
    }
