"""
video_processing.py (optimised)

Same live-video pipeline as the repo root's video_processing.py, but backed
by OnnxYolo instead of ultralytics/torch. ultralytics' `model(source,
stream=True)` opens the video source and runs the letterboxed forward pass
itself; OnnxYolo doesn't, so this version owns a plain cv2.VideoCapture loop
and does the centre-square-crop (see optimised/score_images_gui.py) before
each forward pass, matching what the ONNX models were exported/benchmarked
for.

Because the crop happens before inference (rather than after, as in the
torch version), predictions come back already expressed in crop-relative
coordinates - no resolution/crop_start adjustment step is needed.
"""

from get_scores import GetScores
from onnx_yolo import OnnxYolo

from collections import namedtuple
from dataclasses import dataclass

import numpy as np
import cv2
import queue
import threading
import time


# Correction commands sent from the GUI thread to the worker thread, applied
# by _drain_commands() at the top of each loop iteration so a whole
# iteration's scoring logic always sees a consistent, single-threaded view.
MoveCalibration = namedtuple('MoveCalibration', ['index', 'x', 'y'])
DeleteCalibration = namedtuple('DeleteCalibration', ['index'])
MoveDart = namedtuple('MoveDart', ['index', 'x', 'y'])
AddDart = namedtuple('AddDart', [])
DeleteDart = namedtuple('DeleteDart', ['index'])
CommitScoreNow = namedtuple('CommitScoreNow', [])


@dataclass
class FrameResult:
    """Snapshot of one processed frame, published by the worker thread and
    read by the Tk thread's render loop. Carries copies of any state the
    worker keeps mutating on subsequent iterations, so the GUI never renders
    a half-mutated array. Constructed with keyword arguments only (see the
    three call sites in _run) since positional args would be too easy to
    transpose given how many same-typed fields sit next to each other."""

    result: object
    H_matrix: object
    crop_start: object
    crop_size: object
    calibration_coords: object
    dart_coords: object
    score: object
    remaining: object
    fps: float
    darts_in_visit: list
    dart_coords_in_visit: list
    status: str
    game_over: bool
    frame_id: int


class _SnapshotBox:
    """Lock-protected single-slot box: the worker always overwrites, the GUI
    thread always reads whatever is freshest. Mirrors _FrameGrabber's
    always-freshest pattern for the worker-to-GUI direction."""

    def __init__(self):
        self._lock = threading.Lock()
        self._snapshot = None

    def publish(self, snapshot):
        with self._lock:
            self._snapshot = snapshot

    def read(self):
        with self._lock:
            return self._snapshot


class _FrameGrabber:
    """Continuously reads frames from a cv2.VideoCapture in a background
    thread and keeps only the most recent one.

    cv2.VideoCapture.read() returns frames from an internal buffer in FIFO
    order. If the consumer (model inference) is slower than the source, that
    buffer fills up and every read() returns an older, stale frame - the
    lag between the GUI and the live stream then grows without bound. This
    grabber instead reads as fast as the source allows and always discards
    all but the latest frame, so the consumer sees what's currently
    happening, dropping frames rather than queueing them.
    """

    def __init__(self, cap):
        self.cap = cap
        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._ret = True
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop:
            ret, frame = self.cap.read()
            with self._lock:
                self._ret = ret
                if ret:
                    self._frame = frame
                    self._frame_id += 1
            if not ret:
                break
        # release from the same thread that calls read() on it - cv2.VideoCapture
        # isn't thread-safe, and stop()'s join() can time out while a slow/stalled
        # cap.read() is still in flight, so releasing from the caller's thread can
        # race a concurrent read() and crash (observed: SIGABRT from the FFmpeg
        # backend under exactly this condition)
        self.cap.release()

    def read(self, last_seen_id=-1):
        """Return (ret, frame, frame_id). frame is None if no frame newer
        than last_seen_id has arrived yet."""
        with self._lock:
            if not self._ret:
                return False, None, self._frame_id
            if self._frame_id == last_seen_id:
                return True, None, self._frame_id
            return True, self._frame, self._frame_id

    def stop(self, timeout=1):
        self._stop = True
        self._thread.join(timeout=timeout)


class VideoProcessing:
    def __init__(self, model_path="models/dart_yolo_800_fp16.onnx", imgsz=800, conf=0.5, calibration_conf=None, max_fps=None,
                 motion_threshold=2.0, motion_heartbeat=2.0):
        self.model = OnnxYolo(model_path, imgsz=imgsz)
        self.conf = conf
        self.predict = GetScores(model_path, calibration_conf=calibration_conf)
        self.max_fps = max_fps  # None/0 = pull frames as fast as the source provides them
        self.crop_rect = None  # (x0, y0, size) in source-frame pixels; None = centre square crop

        # the model forward pass dominates per-frame cost (~130ms, see README
        # benchmarks) - skip it when the frame hasn't meaningfully changed
        # since the last one actually run through it (board static between
        # throws, which is most of the time). motion_threshold is the mean
        # absolute grayscale difference on a small (48x48) downsample of the
        # crop; 0/None disables this and always runs inference.
        # motion_heartbeat forces a real inference at least this often
        # regardless, to bound worst-case staleness and re-verify calibration
        # periodically even if nothing ever crosses the motion threshold.
        self.motion_threshold = motion_threshold
        self.motion_heartbeat = motion_heartbeat

        self.snapshot_box = _SnapshotBox()  # worker -> GUI: latest FrameResult
        self.command_queue = queue.Queue()  # GUI -> worker: correction commands
        self.game_over = False
        self._thread = None

    def _distance(self, coord1, coord2):
        return np.sqrt(np.sum((coord1 - coord2) ** 2))

    def _assess_visit(self, darts):
        darts = [dart for dart in darts if dart != '']
        score = 0
        for dart in darts:
            score += self.scorer.get_score_for_dart(dart)

        remaining = self.scorer.scores[self.scorer.current_player] - score

        if remaining <= 1 or len(darts) == 3:
            if self.wait_for_dart_removal == False:
                self.scorer.read_score(score)

            self.wait_for_dart_removal = True
        else:
            self.wait_for_dart_removal = False

        if (remaining == 0 and darts[-1][0] != 'D') or remaining == 1 or remaining < 0:
            remaining = 'BUST'

        return score, remaining

    def _commit_score(self):
        self.scorer.commit_score([dart for dart in self.darts_in_visit if dart != ''])
        self.dart_coords_in_visit, self.darts_in_visit = [], [''] * 3
        self.user_calibration = -np.ones((6, 2))
        self.wait_for_dart_removal = False
        self.pred_queue = -np.ones((5, 3, 2))
        self.pred_queue_count = 0

    def _drain_commands(self):
        """Apply every pending GUI correction command, in order. Called once
        at the top of each loop iteration so the rest of the iteration sees a
        consistent, single-threaded view of dart_coords_in_visit/user_calibration."""
        while True:
            try:
                command = self.command_queue.get_nowait()
            except queue.Empty:
                break

            if isinstance(command, MoveCalibration):
                self.user_calibration[command.index] = [command.x, command.y]
            elif isinstance(command, DeleteCalibration):
                self.user_calibration[command.index] = -np.ones(2)
            elif isinstance(command, MoveDart):
                if command.index < len(self.dart_coords_in_visit):
                    self.dart_coords_in_visit[command.index] = [command.x, command.y]
            elif isinstance(command, AddDart):
                if len(self.dart_coords_in_visit) < 3:
                    self.dart_coords_in_visit.append([0.5, 0.5])
            elif isinstance(command, DeleteDart):
                if command.index < len(self.dart_coords_in_visit):
                    self.dart_coords_in_visit.pop(command.index)
            elif isinstance(command, CommitScoreNow):
                self.wait_for_dart_removal = True

    def _square_crop(self, frame):
        h, w = frame.shape[:2]
        if self.crop_rect is not None:
            x0, y0, size = self.crop_rect
            size = min(size, w - x0, h - y0)  # clamp in case the source resolution changed since selection
        else:
            size = min(h, w)
            x0, y0 = (w - size) // 2, (h - size) // 2
        return frame[y0:y0 + size, x0:x0 + size], np.array((x0, y0), dtype=np.float64), size

    def _frame_changed(self, crop):
        """Cheap perceptual diff against the last frame actually run through
        the model (not just the previous frame - see _run), on a small
        downsample so the check itself stays far cheaper than the model
        forward pass it's gating (measured against a real static scene: noise
        floor is ~0.3-0.4 on this scale, so the default threshold of 2.0
        gives a healthy margin). Returns (changed, thumbnail); the caller
        only commits the thumbnail as the new comparison baseline when it
        actually runs inference on this frame, so a slow drift accumulates
        against a fixed reference instead of resetting every frame."""
        small = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)
        changed = self._last_thumb is None or np.abs(gray - self._last_thumb).mean() > self.motion_threshold
        return changed, gray

    def _process_predictions(self, transformed_dart_coords, repeat_threshold):
        if len(transformed_dart_coords) == 0:
            self.pred_queue[self.pred_queue_count % 5] = -np.ones((3, 2))
        else:
            self.pred_queue[self.pred_queue_count % 5] = np.vstack((transformed_dart_coords, -np.ones((3 - len(transformed_dart_coords), 2))))
        self.pred_queue_count += 1

        if self.wait_for_dart_removal:
            count = 0
            for frame in self.pred_queue:
                if np.all(frame == -1):
                    count += 1
            if count >= repeat_threshold:
                self._commit_score()

        elif self.darts_in_visit.count('') > 0:
            unique_predictions = np.unique(self.pred_queue[self.pred_queue != -1].reshape(-1, 2), axis=0)
            matches = {tuple(pred): [] for pred in unique_predictions}

            for frame in self.pred_queue:
                for pred in frame:
                    if np.any(pred == -1):
                        continue
                    for unique_pred in unique_predictions:
                        if self._distance(pred, unique_pred) < 0.01:
                            matches[tuple(unique_pred)].append(pred)
                            break
            matches = {k: v for k, v in sorted(matches.items(), key=lambda item: len(item[1]), reverse=True) if len(v) >= repeat_threshold}
            best_predictions = []
            for _, match_ in matches.items():
                best_predictions.append(np.mean(match_, axis=0))

            if len(self.dart_coords_in_visit) == 0:
                self.dart_coords_in_visit = [pred for pred in best_predictions[:3]]

            else:
                for best_pred in best_predictions:
                    if all([self._distance(coords, best_pred) > 0.01 for coords in self.dart_coords_in_visit]):
                        if len(self.dart_coords_in_visit) == 3:
                            break
                        self.dart_coords_in_visit.append(best_pred)

    def start(self, source, scorer, speaker=None):
        """Spawn the capture/inference/scoring loop on a background thread.
        Returns immediately - never blocks the caller (e.g. the Tk thread).
        game_over is reset here (not in _run) so a stop() called right after
        start() can't be clobbered by _run's own startup reset - the worker
        thread may not have run any of _run yet by the time stop() runs."""
        self.speaker = speaker
        self.game_over = False
        self._thread = threading.Thread(target=self._run, args=(source, scorer), daemon=True)
        self._thread.start()

    def request_stop(self):
        """Signal the worker to stop, without waiting for it to exit. Safe
        to call from the Tk thread - never blocks."""
        self.game_over = True

    def stop(self, timeout=2.0):
        """Signal the worker to stop and block until it exits (or timeout).
        Only call this from a thread that can afford to wait - use
        request_stop() from the Tk thread instead."""
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self, source, scorer):
        self.scorer = scorer
        self.num_corrections = 0

        self.dart_coords_in_visit, self.darts_in_visit = [], [''] * 3
        self.user_calibration = -np.ones((6, 2))
        self.wait_for_dart_removal = False

        self.pred_queue = -np.ones((5, 3, 2))  # implement FIFO queue to store the last 5 frames' predictions
        self.pred_queue_count = 0
        repeat_threshold = 3  # threshold number of frames to commit a dart

        prev_frame_time = 0
        frame_id = 0

        self._last_thumb = None  # for _frame_changed
        last_inference_time = 0.0
        cached_result = cached_calibration_coords = cached_dart_coords = None

        calibrated = False  # becomes True once >= 4 of 6 markers are found in a frame
        last_wait_log = 0.0
        wait_log_interval = 1.0  # seconds between "still waiting" log messages

        min_frame_interval = 1.0 / self.max_fps if self.max_fps else 0.0
        last_frame_time = 0.0

        print(f'Connecting to video source: {source}')
        self.snapshot_box.publish(FrameResult(
            result=None, H_matrix=None, crop_start=None, crop_size=None, calibration_coords=None, dart_coords=None,
            score=0, remaining=0, fps=0.0, darts_in_visit=[''] * 3, dart_coords_in_visit=[],
            status='connecting', game_over=False, frame_id=frame_id))
        cap = cv2.VideoCapture(0 if source == 'webcam' else f'http://{source}/video')
        grabber = _FrameGrabber(cap)
        last_frame_id = -1
        print(f'Waiting for calibration (confidence threshold: {self.predict.calibration_conf})...')

        while True:
            self._drain_commands()

            if self.game_over:
                break

            if min_frame_interval > 0:
                elapsed = time.time() - last_frame_time
                if elapsed < min_frame_interval:
                    time.sleep(min_frame_interval - elapsed)
            last_frame_time = time.time()

            ret, frame, last_frame_id = grabber.read(last_frame_id)
            if not ret:
                break
            if frame is None:  # no new frame since we last checked - avoid reprocessing a stale one
                time.sleep(0.005)
                continue

            crop, crop_start, crop_size = self._square_crop(frame)
            frame_changed, thumb = self._frame_changed(crop)

            run_inference = (
                not self.motion_threshold
                or cached_result is None
                or (time.time() - last_inference_time) >= self.motion_heartbeat
                or frame_changed
            )

            if run_inference:
                t0 = time.time()
                result = self.model(crop, conf=self.conf)
                result.speed = {'inference': (time.time() - t0) * 1000}
                result.boxes.xywh = result.boxes.xywhn * crop_size  # crop-pixel space, matches result.orig_img's crop
                calibration_coords, dart_coords = self.predict.process_yolo_output(result)
                cached_result, cached_calibration_coords, cached_dart_coords = result, calibration_coords, dart_coords
                last_inference_time = time.time()
                self._last_thumb = thumb  # new comparison baseline - only updates when we actually inferenced
            else:
                # frame is (near-)identical to the last one run through the
                # model - reuse its detections rather than repeat the ~130ms
                # forward pass for no new information
                result, calibration_coords, dart_coords = cached_result, cached_calibration_coords, cached_dart_coords
            result.orig_img = frame  # keep the displayed feed showing the current frame either way

            n_markers_found = 6 - int(np.count_nonzero(calibration_coords == -1) / 2)

            if n_markers_found < 4:
                if calibrated:
                    print(f'Calibration lost ({n_markers_found}/6 markers) - waiting to reacquire...')
                    calibrated = False
                now = time.time()
                if now - last_wait_log >= wait_log_interval:
                    print(f'Waiting for calibration: {n_markers_found}/6 markers detected (need at least 4)')
                    last_wait_log = now
                frame_id += 1
                self.snapshot_box.publish(FrameResult(
                    result=result, H_matrix=None, crop_start=crop_start, crop_size=crop_size,
                    calibration_coords=calibration_coords, dart_coords=dart_coords,
                    score=0, remaining=0, fps=0.0, darts_in_visit=list(self.darts_in_visit), dart_coords_in_visit=list(self.dart_coords_in_visit),
                    status='waiting_calibration', game_over=False, frame_id=frame_id))
                continue
            elif not calibrated:
                print(f'Calibration acquired: {n_markers_found}/6 markers detected - starting scoring')
                calibrated = True

            calibration_coords = np.where(self.user_calibration == -1, calibration_coords, self.user_calibration)

            H_matrix = self.predict.find_homography(calibration_coords, crop_size)
            transformed_dart_coords = self.predict.transform_to_boardplane(H_matrix[0], dart_coords, crop_size)

            self._process_predictions(transformed_dart_coords, repeat_threshold)

            self.darts_in_visit, score = self.predict.score(np.array(self.dart_coords_in_visit))
            while len(self.darts_in_visit) < 3:
                self.darts_in_visit.append('')

            score, remaining = self._assess_visit(self.darts_in_visit)

            if self.scorer.game_over:
                self.game_over = True

            new_frame_time = time.time()
            fps = round(1 / (new_frame_time - prev_frame_time), 1) if prev_frame_time else 0.0
            prev_frame_time = new_frame_time

            status = 'speaking' if (self.speaker and self.speaker.is_busy()) else 'scoring'
            frame_id += 1
            self.snapshot_box.publish(FrameResult(
                result=result, H_matrix=H_matrix, crop_start=crop_start, crop_size=crop_size,
                calibration_coords=calibration_coords, dart_coords=dart_coords,
                score=score, remaining=remaining, fps=fps, darts_in_visit=list(self.darts_in_visit), dart_coords_in_visit=list(self.dart_coords_in_visit),
                status='game_over' if self.game_over else status, game_over=self.game_over, frame_id=frame_id))

        grabber.stop()  # releases cap itself, from its own thread - see _FrameGrabber._run
        print(f'Number of user corrections: {self.num_corrections}')
        print(f'Number of darts thrown: {np.sum(self.scorer.num_dart_history)}')


if __name__ == "__main__":
    pass
