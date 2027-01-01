"""Records what the tracker gets, picture by picture (`kononect.multikonnect.input_recorder`).

Studio's clip recorder runs in the window's loop: it misses pictures when drawing is slow and gives all cameras one time. To judge or tune
tracking of quick movements, every picture is needed once, with its own time. This one sits where the tracker gets its pictures. Color
is stored as JPEG, depth as it came, both on other threads.

It starts when a request file appears, so a running Studio can be recorded without touching it:

    python -m kononect.multikonnect.input_recorder --seconds 30          # asks the running tracker, waits, prints the folder
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from .types import CameraObservation

REQUEST = ".record_tracking.json"
_WAITING = 240               # pictures that may wait to be written; about 150 MB


class InputRecorder:
    """Call `step` with every step of the tracker. Costs a look at the disk while nothing is asked for."""

    def __init__(self, folder: Path) -> None:
        self.request = Path(folder) / REQUEST
        self.out: Path | None = None
        self._until = 0.0
        self._last: dict[tuple[str, str], float] = {}
        self._jobs: list[Future] = []
        self._pool: ThreadPoolExecutor | None = None
        self._files: dict[Path, Any] = {}                         # used by the writer's thread only
        self.missed = 0

    def step(self, observations: dict[str, CameraObservation], now: float, result: Any | None, more: dict[str, Any] | None = None) -> None:
        if self.out is None:
            if not self.request.exists():
                return
            try:
                self._begin(json.loads(self.request.read_text(encoding="utf-8")), now)
            except (OSError, ValueError, KeyError):
                return                                            # still being written, or not ours
        if now > self._until:
            self._end()
            return
        row: dict[str, Any] = {"now": now, "cams": {}, **(more or {})}
        for cid, o in observations.items():
            e = {
                "ts": o.timestamp, "depth_ts": o.depth_timestamp, "dcol": o.dcol, "fps": o.fps, "readout": o.readout_s, "depth_readout": o.depth_readout_s,
                "R": np.asarray(o.extrinsics.R_world_to_cam).round(7).tolist(), "t": np.asarray(o.extrinsics.t_world_to_cam).ravel().round(6).tolist(),
            }
            if o.rgb_bgr is not None and self._last.get((cid, "rgb")) != o.timestamp:
                e["rgb"] = self._keep(cid + ".jpg", o.rgb_bgr)
                self._last[cid, "rgb"] = o.timestamp
            if o.depth_m is not None and o.depth_m.size:
                when = o.depth_timestamp if o.depth_timestamp is not None else o.timestamp
                if self._last.get((cid, "depth")) != when:
                    e["depth"] = self._keep(cid + ".depth", o.depth_m)
                    self._last[cid, "depth"] = when
            row["cams"][cid] = e
        if result is not None:
            row["active"] = bool(result.active)
            row["joints"] = np.asarray(result.joints_3d[:20], dtype=float).round(4).tolist()
            row["conf"] = np.asarray(result.confidence[:20], dtype=float).round(3).tolist()
        self._rows.append(row)

    def _begin(self, want: dict[str, Any], now: float) -> None:
        self.out = Path(want["out"])
        self.out.mkdir(parents=True, exist_ok=True)
        self._until = now + float(want["seconds"])
        self._rows: list[dict[str, Any]] = []
        self._last.clear()
        self._index: dict[str, list[Future | None]] = {}
        self._encode = ThreadPoolExecutor(2, "RecordJpeg")
        self._pool = ThreadPoolExecutor(1, "RecordWrite")
        self.missed = 0
        (self.out / "started").touch()

    def _keep(self, name: str, picture: np.ndarray) -> int | None:
        """Hand a picture to the writer. Returns its number in the file, None if the disk cannot keep up."""
        self._jobs = [j for j in self._jobs if not j.done()]
        if len(self._jobs) >= _WAITING:
            self.missed += 1
            return None
        copy = picture.copy()                                     # shared memory: the next picture overwrites it
        make = self._encode.submit(self._bytes, copy)
        slot = self._index.setdefault(name, [])
        job = self._pool.submit(self._write, self._files, self.out / name, make)
        slot.append(job)
        self._jobs.append(job)
        return len(slot) - 1

    @staticmethod
    def _bytes(picture: np.ndarray) -> bytes:
        if picture.dtype == np.uint8:
            return cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        return (picture * 1000.0 + 0.5).astype(np.uint16).tobytes()

    @staticmethod
    def _write(files: dict[Path, Any], path: Path, make: Future) -> tuple[int, int]:
        data = make.result()
        if path not in files:
            files[path] = open(path, "wb")
        at = files[path].tell()
        files[path].write(data)
        return at, len(data)

    def _end(self) -> None:
        out, rows, index, files, pool = self.out, self._rows, self._index, self._files, self._pool
        self.out, self._files, self._jobs = None, {}, []
        self.request.unlink(missing_ok=True)
        missed = self.missed

        def finish() -> None:                                     # after the last picture, on the writer's thread
            where = {n: [j.result() for j in jobs] for n, jobs in index.items()}
            for f in files.values():
                f.close()
            (out / "steps.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            (out / "index.json").write_text(json.dumps({"files": where, "missed": missed}), encoding="utf-8")
            (out / "done").touch()

        pool.submit(finish)
        pool.shutdown(wait=False)
        self._encode.shutdown(wait=False)


class Recording:
    """Reads a folder that `InputRecorder` has written."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.steps = [json.loads(x) for x in (self.folder / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        self._where = json.loads((self.folder / "index.json").read_text(encoding="utf-8"))["files"]
        self._open = {n: open(self.folder / n, "rb") for n in self._where}

    def picture(self, name: str, number: int) -> np.ndarray:
        """`name`: "kinect0.jpg" (BGR) or "kinect0.depth" (meters)."""
        at, size = self._where[name][number]
        f = self._open[name]
        f.seek(at)
        data = np.frombuffer(f.read(size), dtype=np.uint8)
        if name.endswith(".jpg"):
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        return data.view(np.uint16).reshape(480, 640).astype(np.float32) * 0.001

    def close(self) -> None:
        for f in self._open.values():
            f.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Record what the tracker of a running Studio sees")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--delay", type=float, default=0.0, help="s before it starts, to get into position")
    ap.add_argument("--folder", type=Path, default=Path.home() / "Documents" / "KononectRecordings", help="Where that Studio keeps its recordings")
    a = ap.parse_args()
    if a.delay > 0.0:
        print(f"Starts in {a.delay:.0f} s ...", flush=True)
        time.sleep(a.delay)
    print(f"Recording {a.seconds:.0f} s ...", flush=True)
    out = a.folder / time.strftime("tracking_%Y%m%d_%H%M%S")
    (a.folder / REQUEST).write_text(json.dumps({"seconds": a.seconds, "out": str(out)}), encoding="utf-8")
    t0 = time.time()
    while not (out / "done").exists():
        if time.time() - t0 > 5.0 and not (out / "started").exists():
            (a.folder / REQUEST).unlink(missing_ok=True)
            print("No tracker answered. Is Studio running, with two or more cameras and the skeleton on?")
            return 1
        if time.time() - t0 > a.seconds + 60.0:
            print("The recording did not finish.")
            return 1
        time.sleep(0.1)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
