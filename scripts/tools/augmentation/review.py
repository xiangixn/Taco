"""Record explicit visual decisions and build paired manifests from checks."""

from pathlib import Path
from .io import read_json, write_json, sha256, trial_checks


def record(check, decision, evidence, reviewer, continuous=False):
    check = Path(check)
    data = read_json(check)
    if decision == "approved" and not data.get("numeric_candidate"):
        raise ValueError("Cannot approve failed automated gates")
    evidence = [Path(p).resolve() for p in evidence]
    if not evidence or any(not p.is_file() for p in evidence):
        raise ValueError("Existing review evidence required")
    if decision == "approved" and data.get("requires_continuous_video_review") and not continuous:
        raise ValueError("Continuous-frame review required for basket movement/boundary placement")
    data.update(
        visual_review_status=decision,
        visual_reviewer=reviewer,
        visual_evidence=[dict(path=str(p), sha256=sha256(p)) for p in evidence],
        continuous_frames_reviewed=continuous,
    )
    write_json(check, data)
    return data


def manifest(checks_root, output, include_pending=False):
    rows = []
    for p in trial_checks(checks_root):
        row = read_json(p)
        if not row.get("numeric_candidate") or row.get("attempt_complete") is False:
            continue
        if row.get("visual_review_status") != "approved" and not (
            include_pending and row.get("visual_review_status") == "pending"
        ):
            continue
        result = read_json(row["result"])
        assert row["hdf5"] == result["output_file"] and result["success_from_replay"]
        assert len(row["videos"]) == 2 and all(v["readable"] for v in row["videos"])
        row.update(
            episode_index=len(rows),
            output_file=row["hdf5"],
            force_profile=result.get("force_profile"),
            replay_profile=result.get("replay_profile"),
            replay_code_sha256=result.get("code"),
            source_demo_sha256=result.get("source_demo_sha256"),
            check_sha256=sha256(p),
            result_json=str(p.parent / "RESULT.json"),
            paired_source_sha256=sha256(row["hdf5"]),
        )
        rows.append(row)
    if not rows:
        raise ValueError("No eligible paired episodes")
    result = dict(
        entries=rows,
        scope=(
            "automatic candidates including pending visual review"
            if include_pending
            else "visually approved automatic candidates"
        ),
    )
    write_json(output, result)
    return dict(episodes=len(rows), scope=result["scope"])
