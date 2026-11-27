#!/usr/bin/env python3
"""Record two camera and two tactile streams in a child process.

Native videos retain acquisition timestamps. The four-panel preview uses a 20 Hz grid.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from bisect import bisect_left
from collections import deque
from pathlib import Path

STREAMS = ("third", "wrist", "left", "right")
VIDEO_SAVE_MODES = ("combined", "separate", "both")
STREAM_FILENAMES = dict(third="third_camera", wrist="wrist_camera", left="left_tactile", right="right_tactile")
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def write_json(path, value):
    path = Path(path)
    partial = path.with_suffix(".pending")
    partial.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    partial.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ProcessVideoRecorder:
    """Manage the capture worker and its recording interval."""

    def __init__(self, out_dir, prefix, *, third_topic, wrist_topic, tactile_prefix, save_mode="both"):
        if save_mode not in VIDEO_SAVE_MODES:
            raise ValueError(f"Unknown video save mode: {save_mode!r}")
        if not tactile_prefix:
            raise ValueError("Video recording requires a tactile topic prefix")
        for binary in ("ffmpeg", "ffprobe"):
            if shutil.which(binary) is None:
                raise RuntimeError(f"{binary} is required for independent recording")
        tmp = PROJECT_ROOT / "tmp"
        tmp.mkdir(exist_ok=True)
        self.work = Path(tempfile.mkdtemp(prefix="openpi_video_", dir=tmp))
        self.summary_path = self.work / "video_stats.json"
        self.config = dict(
            out_dir=str(Path(out_dir).resolve()),
            prefix=prefix,
            save_mode=save_mode,
            third_topic=third_topic.rstrip("/") + "/compressed",
            wrist_topic=wrist_topic.rstrip("/") + "/compressed",
            tactile_prefix=tactile_prefix.rstrip("/"),
            parent_pid=os.getpid(),
        )
        self.state = dict(
            start_ts=None, end_ts=None, first_action_ts=None, last_action_ts=None, stop_reason=None, finalize=False
        )
        self.lock = threading.Lock()
        self.control_lock = threading.Lock()
        self.flush_stop = threading.Event()
        self.process = None
        self.writer = None
        self.log = None
        self.error = None
        self.closed = False
        self.warned = False
        self._final_stats = None

    def _flush(self):
        with self.control_lock:
            with self.lock:
                state = dict(self.state)
            write_json(self.work / "control.json", state)

    def _flush_loop(self):
        try:
            while not self.flush_stop.wait(0.02):
                self._flush()
        except Exception as exc:
            self.error = f"Recorder control write failed: {exc}"

    def start(self, timeout=15.0):
        write_json(self.work / "config.json", self.config)
        self._flush()
        log_path = self.work / "recorder.log"
        self.log = log_path.open("ab", buffering=0)
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--work-dir", str(self.work)],
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=self.log,
            start_new_session=True,
        )
        self.writer = threading.Thread(target=self._flush_loop, daemon=True, name="video-control")
        self.writer.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status_path = self.work / "status.json"
            if status_path.exists():
                status = read_json(status_path)
                if status.get("error"):
                    self.error = f"Recorder startup failed: {status['error']}"
                    raise RuntimeError(f"Recorder startup failed: {status['error']}; {log_path}")
                if status.get("ready"):
                    print(f"[OpenPI-Real] independent recorder ready (1 s prebuffer); {log_path}")
                    return
            if self.process.poll() is not None:
                self.error = "Recorder exited during startup"
                raise RuntimeError(f"Recorder exited during startup; inspect {log_path}")
            time.sleep(0.02)
        self.error = "Recorder startup timed out"
        raise RuntimeError(
            f"Recorder needs all four streams with valid system-clock stamps; startup timed out. Inspect {log_path}"
        )

    def mark_start(self, timestamp):
        with self.lock:
            if self.state["start_ts"] is None and self.state["end_ts"] is None:
                self.state["start_ts"] = float(timestamp)

    def record_after_action(self, accepted_ts):
        with self.lock:
            if self.state["first_action_ts"] is None:
                self.state["first_action_ts"] = float(accepted_ts)
            self.state["last_action_ts"] = float(accepted_ts)

    def mark_end(self, timestamp, reason):
        with self.lock:
            if self.state["end_ts"] is None:
                self.state["end_ts"] = float(timestamp)
                self.state["stop_reason"] = str(reason)

    def report_health(self):
        """Report capture errors from the UI thread."""
        if self.warned:
            return
        status_path = self.work / "status.json"
        try:
            if status_path.exists():
                self.error = self.error or read_json(status_path).get("error")
        except (OSError, ValueError) as exc:
            self.error = self.error or f"Recorder status unavailable: {exc}"
        if self.process is not None and self.process.poll() is not None:
            self.error = self.error or "Recorder exited before run finalization"
        if self.error:
            self.warned = True
            print(f"[OpenPI-Real] recording warning: {self.error}; recovery data: {self.work}")

    def finish_capture(self):
        self.mark_end(time.time(), "cleanup")
        self._flush()
        # Control writer keeps flushing while the child drains delayed ROS frames.
        deadline = time.monotonic() + 15.0
        while self.process is not None and self.process.poll() is None:
            status_path = self.work / "status.json"
            if status_path.exists() and read_json(status_path).get("phase") in ("captured", "done"):
                return
            if time.monotonic() >= deadline:
                self.error = "Recorder capture drain timed out"
                return
            time.sleep(0.05)

    def close(self):
        if self.closed:
            return
        try:
            self.mark_end(time.time(), "cleanup")
            with self.lock:
                self.state["finalize"] = True
                duration = (
                    max(0.0, self.state["end_ts"] - self.state["start_ts"])
                    if self.state["start_ts"] is not None
                    else 0.0
                )
            self._flush()
            deadline = time.monotonic() + max(120.0, min(3600.0, duration * 10.0 + 60.0))
            next_report = time.monotonic() + 10.0
            while self.process is not None and self.process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Recorder offline encoding timed out")
                if time.monotonic() >= next_report:
                    print("[OpenPI-Real] waiting for independent recorder to finish saving...")
                    next_report += 10.0
                time.sleep(0.1)
            if self.process is not None and self.process.returncode:
                self.error = self.error or f"Recorder exited with code {self.process.returncode}"
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if self.process is not None and self.process.poll() is None:
                # Stop the entire isolated group, including an active ffmpeg child.
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    self.process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=3.0)
                except ProcessLookupError:
                    pass
            self.flush_stop.set()
            if self.writer is not None:
                self.writer.join(timeout=1.0)
            if self.log is not None:
                self.log.close()
            self.closed = True
            stats = self.alignment_stats()
            complete = bool(stats.get("recording_complete") and not self.error)
            if complete:
                stats["recovery_dir"] = None
            self._final_stats = dict(stats)
            if complete:
                shutil.rmtree(self.work)
            else:
                write_json(self.summary_path, stats)
                print(f"[OpenPI-Real] recording incomplete; recovery data: {self.work}")

    def alignment_stats(self):
        if self._final_stats is not None:
            return dict(self._final_stats)
        with self.lock:
            result = dict(self.state)
        # The child's cutoff can precede the parent's stop if capture failed or
        # the child received a signal; retain its actual recording interval.
        if self.summary_path.exists():
            result.update(read_json(self.summary_path))
        result.update(recorder="independent_ros2", recovery_dir=str(self.work), parent_error=self.error)
        if self.error or not self.summary_path.exists():
            result["recording_complete"] = False
        return result


class Capture:
    """ROS callback only retains payloads; one bounded spool worker writes them."""

    def __init__(self, work):
        self.work = Path(work)
        self.state = {}
        self.pending = queue.Queue(maxsize=256)
        self.prebuffer = {name: deque() for name in STREAMS}
        self.rows = {name: [] for name in STREAMS}
        self.window_first = {}
        self.window_last = {}
        self.received_at = {}
        self.invalid = {name: 0 for name in STREAMS}
        self.error = None
        self.done = threading.Event()
        self.bytes_written = 0
        self.limit = min(16 * 1024**3, shutil.disk_usage(work).free - 2 * 1024**3)
        self.worker = threading.Thread(target=self._write_loop, daemon=True, name="video-spool")
        self.worker.start()

    def receive(self, name, msg, compressed):
        received = time.time()
        ts = int(msg.header.stamp.sec) + int(msg.header.stamp.nanosec) * 1e-9
        if not math.isfinite(ts) or ts <= 0 or abs(ts - received) > 5.0:
            self.invalid[name] += 1
            return
        self.window_first.setdefault(name, ts)
        self.window_last[name] = ts
        self.received_at[name] = received
        row = dict(
            seq=len(self.rows[name]),
            ts=ts,
            stamp_ns=int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec),
            received_ts=received,
            status="queued",
            compressed=compressed,
        )
        if not compressed:
            row.update(height=int(msg.height), width=int(msg.width), step=int(msg.step), encoding=str(msg.encoding))
        else:
            row["format"] = str(msg.format)
        self.rows[name].append(row)
        try:
            if self.error:
                row["status"] = "capture_error"
            else:
                # Keep the message alive; avoid payload copy/decode on the ROS thread.
                self.pending.put_nowait((name, row, msg))
        except queue.Full:
            row["status"] = "queue_drop"

    def ready(self):
        now = time.time()
        return all(
            self.window_last.get(n, 0) - self.window_first.get(n, 0) >= 1.0 and now - self.received_at.get(n, 0) < 0.5
            for n in STREAMS
        )

    def _store(self, name, row, msg):
        start, end = self.state.get("start_ts"), self.state.get("end_ts")
        if start is None or row["ts"] < start or (end is not None and row["ts"] > end):
            row["status"] = "outside_window"
            return
        payload = memoryview(msg.data if row["compressed"] else msg.image_data)
        if self.bytes_written + payload.nbytes > self.limit:
            raise RuntimeError("Video spool reached disk budget (2 GiB reserve, 16 GiB maximum)")
        if row["seq"] % 128 == 0 and shutil.disk_usage(self.work).free < 2 * 1024**3:
            raise RuntimeError("Video spool stopped: less than 2 GiB free")
        path = self.work / f"{name}_{row['seq']:09d}.frame"
        path.write_bytes(payload)
        self.bytes_written += payload.nbytes
        row.update(path=str(path), status="saved")
        with (self.work / "spool.jsonl").open("a", encoding="utf-8") as index:
            index.write(json.dumps(dict(stream=name, **row)) + "\n")

    def _write_loop(self):
        try:
            while not self.done.is_set() or not self.pending.empty():
                if self.state.get("start_ts") is not None:
                    for stream, buf in self.prebuffer.items():
                        while buf:
                            row, msg = buf.popleft()
                            self._store(stream, row, msg)
                try:
                    name, row, msg = self.pending.get(timeout=0.02)
                except queue.Empty:
                    continue
                if self.state.get("start_ts") is not None:
                    self._store(name, row, msg)
                else:
                    buf = self.prebuffer[name]
                    buf.append((row, msg))
                    while buf and (len(buf) > 128 or buf[0][0]["ts"] < row["ts"] - 1.0):
                        old, _ = buf.popleft()
                        old["status"] = "prebuffer_expired"
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def stop(self):
        self.done.set()
        self.worker.join(timeout=10.0)
        if self.worker.is_alive():
            raise RuntimeError("Video spool writer did not finish")
        for buf in self.prebuffer.values():
            buf.clear()
        while not self.pending.empty():
            _, row, _ = self.pending.get_nowait()
            row["status"] = "capture_error"


def decode(row):
    import numpy as np

    import cv2

    data = Path(row["path"]).read_bytes()
    if row["compressed"]:
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid compressed image")
        return frame
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1, "rgba8": 4, "bgra8": 4}.get(row["encoding"])
    if channels is None:
        raise ValueError(f"Unsupported rectify encoding: {row['encoding']}")
    frame = np.frombuffer(data, np.uint8).reshape(row["height"], row["step"])
    frame = frame[:, : row["width"] * channels].reshape(row["height"], row["width"], channels)
    code = {
        "rgb8": cv2.COLOR_RGB2BGR,
        "mono8": cv2.COLOR_GRAY2BGR,
        "rgba8": cv2.COLOR_RGBA2BGR,
        "bgra8": cv2.COLOR_BGRA2BGR,
    }.get(row["encoding"])
    return cv2.cvtColor(frame, code) if code is not None else frame


def run_encoder(command, path, expected, timeout):
    partial = path.with_name(path.stem + ".encoding.mp4")
    try:
        result = subprocess.run(
            command + [str(partial)], stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace")[-4000:])
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,width,height,codec_name,pix_fmt",
                "-of",
                "json",
                str(partial),
            ],
            capture_output=True,
            check=True,
            timeout=timeout,
        )
        stream = json.loads(probe.stdout)["streams"][0]
        count = int(stream["nb_read_frames"])
        if count != expected:
            raise RuntimeError(f"{path.name}: expected {expected} frames, encoded {count}")
        partial.replace(path)
        return {key: stream[key] for key in ("width", "height", "codec_name", "pix_fmt")}
    finally:
        partial.unlink(missing_ok=True)


def encode_sequence(rows, path, work, *, fps=None, crf=20):
    # image2 ts_from_file=2 works with the workstation's FFmpeg 4.4, unlike
    # per-file concat options. Hard links avoid copying compressed payloads;
    # only our temporary files receive synthetic mtimes encoding the PTS.
    timestamps = []
    for row in rows:
        pts = (row["ts"] - rows[0]["ts"]) if fps is None else len(timestamps) / fps
        timestamps.append(max(pts, timestamps[-1] + 1e-6) if timestamps else 0.0)
    sequence = work / f"{path.stem}_frames"
    sequence.mkdir(exist_ok=True)
    kinds = set()
    for row in rows:
        with Path(row["path"]).open("rb") as source:
            magic = source.read(8)
        kinds.add("jpg" if magic.startswith(b"\xff\xd8") else "png" if magic.startswith(b"\x89PNG") else "other")
    extension = next(iter(kinds)) if len(kinds) == 1 and "other" not in kinds else "png"
    convert = len(kinds) != 1 or "other" in kinds
    for i, row in enumerate(rows):
        frame_path = sequence / f"frame_{i:09d}.{extension}"
        frame_path.unlink(missing_ok=True)
        if convert:
            import cv2

            if shutil.disk_usage(work).free < 2 * 1024**3:
                raise RuntimeError("Insufficient disk space for mixed-format camera conversion")
            if not cv2.imwrite(str(frame_path), decode(row)):
                raise RuntimeError("Camera format conversion failed")
        else:
            os.link(row["path"], frame_path)
        stamp_ns = 1_000_000_000_000 + round(timestamps[i] * 1e6) * 1000
        os.utime(frame_path, ns=(stamp_ns, stamp_ns))
    command = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-threads",
        "1",
        "-f",
        "image2",
        "-ts_from_file",
        "2",
        "-framerate",
        str(fps or 30),
        "-i",
        str(sequence / f"frame_%09d.{extension}"),
        "-an",
        "-vsync",
        "0",
        "-r",
        str(fps or 30),
        "-enc_time_base",
        "1:1000000",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(crf),
        "-threads",
        "2",
        "-filter_threads",
        "1",
        "-vf",
        "setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-pix_fmt",
        "yuv420p",
        "-video_track_timescale",
        "1000000",
        "-movflags",
        "+faststart",
    ]
    encoded = run_encoder(command, path, len(rows), max(60.0, timestamps[-1] * 5 + 30))
    # Release this stream's conversion images before encoding the next one.
    # The original payloads remain available if any later output fails.
    shutil.rmtree(sequence)
    return dict(
        path=str(path),
        frames=len(rows),
        crf=crf,
        **encoded,
        timestamp_adjustments=(
            sum(abs(timestamps[i] - (row["ts"] - rows[0]["ts"])) > 5e-7 for i, row in enumerate(rows))
            if fps is None
            else 0
        ),
    )


def summarize(rows, valid, start, end, invalid_count):
    ts = sorted(row["ts"] for row in rows)
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    positive = sorted(gap for gap in gaps if gap > 0)
    period = positive[len(positive) // 2] if positive else None
    # Fixed 30 Hz is only an estimate for camera streams, not a loss counter.
    return dict(
        received_frames=len(rows),
        saved_frames=sum("path" in r for r in rows),
        decodable_frames=len(valid),
        queue_drops=sum(r["status"] == "queue_drop" for r in rows),
        decode_failures=sum(r["status"] == "decode_error" for r in rows),
        invalid_stamp_messages_total=invalid_count,
        timestamp_hz=(len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else None,
        median_period_ms=period * 1000 if period else None,
        max_gap_ms=max(gaps, default=0) * 1000,
        duplicate_stamps=sum(gap == 0 for gap in gaps),
        out_of_order=sum(b["ts"] < a["ts"] for a, b in zip(rows, rows[1:])),
        first_stamp=ts[0] if ts else None,
        last_stamp=ts[-1] if ts else None,
        leading_gap_ms=(ts[0] - start) * 1000 if ts else None,
        trailing_gap_ms=(end - ts[-1]) * 1000 if ts else None,
        estimated_missing_at_30hz=sum(max(0, int(gap * 30 + 0.5) - 1) for gap in gaps),
        max_receive_lag_ms=max((r["received_ts"] - r["ts"] for r in rows), default=0) * 1000,
    )


def render(capture, config, state, result=None):
    import numpy as np

    import cv2

    cv2.setNumThreads(1)
    out = Path(config["out_dir"])
    prefix = config["prefix"]
    save_mode = config.get("save_mode", "both")
    if save_mode not in VIDEO_SAVE_MODES:
        raise ValueError(f"Unknown video save mode: {save_mode!r}")
    start, end = state.get("start_ts"), state.get("end_ts")
    if result is None:
        result = {}
    result.update(
        state,
        recording_complete=False,
        save_mode=save_mode,
        streams={},
        outputs={},
        errors=[],
        topics=config,
        prebuffer_sec=1.0,
        tail_wait_sec=1.0,
        completeness_meaning=(
            "All received in-window frames saved and outputs encoded; not proof of zero upstream loss."
        ),
        missing_frame_note="Timestamp gaps estimate missing frames; publisher losses cannot be proven.",
    )
    if capture.error:
        result["errors"].append(capture.error)
    if start is None:
        result.update(skip_reason="No action chunk was admitted", recording_complete=not capture.error)
        return result
    if end is None or end < start:
        raise ValueError("Invalid recording interval")
    good = {}
    for name in STREAMS:
        rows = [r for r in capture.rows[name] if start <= r["ts"] <= end]
        valid = []
        shape = None
        for row in sorted(rows, key=lambda r: (r["ts"], r["seq"])):
            if "path" not in row:
                continue
            try:
                frame = decode(row)
                if shape is not None and frame.shape != shape:
                    raise ValueError("Image dimensions changed during recording")
                shape = frame.shape
                valid.append(row)
            except Exception as exc:
                row.update(status="decode_error", error=str(exc))
        good[name] = valid
        stats = summarize(rows, valid, start, end, capture.invalid[name])
        stats["source_resolution"] = [shape[1], shape[0]] if shape is not None else None
        if name not in ("third", "wrist"):
            stats.pop("estimated_missing_at_30hz")
        result["streams"][name] = stats
        if len(valid) != len(rows) or not valid:
            result["errors"].append(f"{name}: {len(valid)}/{len(rows)} received frames available")
    if save_mode in {"separate", "both"}:
        # Export available native frames even when capture was partial.
        for name in STREAMS:
            if not good[name]:
                continue
            try:
                encoded = encode_sequence(
                    good[name], out / f"{prefix}_{STREAM_FILENAMES[name]}_native.mp4", capture.work, crf=16
                )
                encoded.update(
                    timing="source_timestamps_vfr",
                    source_first_stamp=good[name][0]["ts"],
                    source_last_stamp=good[name][-1]["ts"],
                    start_offset_sec=good[name][0]["ts"] - start,
                    source_resolution=result["streams"][name]["source_resolution"],
                )
                result["outputs"][name] = encoded
            except Exception as exc:
                result["errors"].append(f"{name} native encoding: {exc}")
    # A fixed grid is a preview only: nearest samples may repeat, gaps are labeled.
    if save_mode in {"combined", "both"} and any(good.values()):
        preview = []
        cached = {}
        stamps = {name: [r["ts"] for r in good[name]] for name in STREAMS}
        previous = {}
        repeats = dict.fromkeys(STREAMS, 0)
        max_skew = dict.fromkeys(STREAMS, 0.0)
        for tick in range(int(math.floor((end - start) * 20 + 1e-6)) + 1):
            target = start + tick / 20
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            for panel, name in enumerate(STREAMS):
                label = f"{name}: MISSING"
                if good[name]:
                    pos = bisect_left(stamps[name], target)
                    i = min(
                        (j for j in (pos - 1, pos) if 0 <= j < len(stamps[name])),
                        key=lambda j: abs(stamps[name][j] - target),
                    )
                    row = good[name][i]
                    offset = (row["ts"] - target) * 1000
                    repeated = previous.get(name) == i
                    repeats[name] += int(repeated)
                    previous[name] = i
                    max_skew[name] = max(max_skew[name], abs(offset))
                    if name not in cached or cached[name][0] != i:
                        frame = decode(row)
                        scale = min(640 / frame.shape[1], 330 / frame.shape[0])
                        frame = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
                        cached[name] = (i, frame)
                    frame = cached[name][1]
                    y = (panel // 2) * 360 + 30 + (330 - frame.shape[0]) // 2
                    x = (panel % 2) * 640 + (640 - frame.shape[1]) // 2
                    canvas[y : y + frame.shape[0], x : x + frame.shape[1]] = frame
                    label = f"{name}: {offset:+.1f} ms" + (" GAP" if abs(offset) > 50 else "")
                cv2.putText(
                    canvas,
                    label,
                    ((panel % 2) * 640 + 8, (panel // 2) * 360 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            path = capture.work / f"preview_{tick:09d}.jpg"
            if shutil.disk_usage(capture.work).free < 2 * 1024**3:
                raise RuntimeError("Not enough disk space for offline preview")
            if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError("Preview spool write failed")
            preview.append(dict(path=str(path), ts=target))
        try:
            result["outputs"]["four_panel"] = encode_sequence(
                preview, out / f"{prefix}_four_panel_20hz.mp4", capture.work, fps=20
            )
        except Exception as exc:
            result["errors"].append(f"Preview encoding: {exc}")
        result["preview"] = dict(fps=20, repeated_frames=repeats, max_abs_offset_ms=max_skew, interpolation="none")
    result["recording_complete"] = not result["errors"]
    return result


def child_main(work):
    config = read_json(work / "config.json")
    summary_path = Path(work) / "video_stats.json"
    capture = node = None
    result = None
    state = read_json(work / "control.json")
    interrupted = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: interrupted.set())
    signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import CompressedImage
        from tactile_umi_msgs.msg import TactileFrame

        # Keep ROS alive during the tail drain after a process signal.
        rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
        node = Node("openpi_independent_video_recorder")
        capture = Capture(work)
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=120,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        subscriptions = []
        for name in STREAMS:
            compressed = name in ("third", "wrist")
            topic = config[f"{name}_topic"] if compressed else f"{config['tactile_prefix']}/{name}/frame"
            subscriptions.append(
                node.create_subscription(
                    CompressedImage if compressed else TactileFrame,
                    topic,
                    lambda msg, n=name, c=compressed: capture.receive(n, msg, c),
                    qos,
                )
            )
            print(f"Subscribing {name}: {topic}", flush=True)
        stop_at = None
        forced_end = None
        forced_reason = None
        while True:
            state = read_json(work / "control.json")
            orphan = os.getppid() != config["parent_pid"]
            if orphan or interrupted.is_set():
                forced_end = forced_end or state.get("end_ts") or time.time()
                forced_reason = "parent_disappeared" if orphan else "recorder_signal"
                state.update(end_ts=forced_end, finalize=True, stop_reason=forced_reason)
            capture.state = state
            if state.get("end_ts") is not None and stop_at is None:
                stop_at = time.monotonic() + 1.0
            if stop_at is not None and time.monotonic() >= stop_at:
                break
            if capture.error:
                state.update(end_ts=state.get("end_ts") or time.time())
                break
            rclpy.spin_once(node, timeout_sec=0.02)
            write_json(
                work / "status.json",
                dict(phase="capturing", ready=capture.ready(), error=capture.error, invalid_stamps=capture.invalid),
            )
        capture.state = state
        node.destroy_node()
        node = None
        rclpy.shutdown()
        capture.stop()
        write_json(work / "status.json", dict(phase="captured", error=capture.error))
        # Hardware shutdown in the parent must finish before offline encoding starts.
        while not state.get("finalize") and not interrupted.is_set():
            if os.getppid() != config["parent_pid"]:
                state["stop_reason"] = "parent_disappeared"
                break
            time.sleep(0.05)
            state = read_json(work / "control.json")
        if forced_end is not None:
            state.update(end_ts=forced_end, stop_reason=forced_reason)
        if state.get("end_ts") is None:
            state.update(end_ts=time.time(), stop_reason="capture_error")
        result = {}
        render(capture, config, state, result=result)
    except BaseException as exc:
        import traceback

        traceback.print_exc()
        if result is None:
            result = dict(state, errors=[])
        result["recording_complete"] = False
        result.setdefault("errors", []).append(f"{type(exc).__name__}: {exc}")
        write_json(work / "status.json", dict(phase="failed", error=str(exc)))
    finally:
        if node is not None:
            node.destroy_node()
        if capture is not None:
            capture.done.set()
            capture.worker.join(timeout=10)
        if result is not None:
            write_json(summary_path, result)
    write_json(
        work / "status.json", dict(phase="done", error=None if result["recording_complete"] else result.get("errors"))
    )
    return 0 if result["recording_complete"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="客户端生成的控制与暂存目录")
    sys.exit(child_main(parser.parse_args().work_dir))
