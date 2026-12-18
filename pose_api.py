from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from its_giving_v2 import (
    ARM as BASE_ARM,
    CALIB_MIN_SAMPLES,
    FACE_SCALE,
    HOLD_FRAMES,
    INNER_LIPS,
    POSES as BASE_POSES,
    Asset,
    Baseline,
    Body,
    Clock,
    Collector,
    Face,
    Hand,
    Motion,
    build_detectors,
    decide as base_decide,
    dist,
    load_asset,
    measure,
    over,
    overlay,
)

NEW_POSE = "six_seven"
POSES: list[str] = [NEW_POSE] + [p for p in BASE_POSES if p != NEW_POSE]
ARM: dict[str, int] = {**BASE_ARM, NEW_POSE: 2, "tongue_out": 3}

TONGUE_THRESHOLD = 0.22
TONGUE_MIN_JAW = 0.14


class AlternatingHands:
    """Detects the 'six seven' meme gesture with dropout tolerance and phase-aware scoring."""

    def __init__(self, history: int = 6, grace_frames: int = 3):
        self.history = history
        self.grace_frames = grace_frames
        self.left_y: list[float] = []
        self.right_y: list[float] = []
        self.missing_frames: int = 0
        self.last_score: float = 0.0

    def update(self, hands, face) -> bool:
        if face is None:
            self.left_y.clear()
            self.right_y.clear()
            self.missing_frames = 0
            self.last_score = 0.0
            return False

        if len(hands) < 2:
            self.missing_frames += 1
            if self.missing_frames > self.grace_frames:
                self.left_y.clear()
                self.right_y.clear()
                self.last_score = 0.0
                return False
            if len(self.left_y) < 3 or len(self.right_y) < 3:
                return False
            l_y, r_y = self.left_y[-1], self.right_y[-1]
        else:
            self.missing_frames = 0
            ordered = sorted(hands, key=lambda h: float(h.palm[0]))
            l_y, r_y = float(ordered[0].palm[1]), float(ordered[1].palm[1])
            self.left_y.append(l_y)
            self.right_y.append(r_y)
            self.left_y = self.left_y[-self.history :]
            self.right_y = self.right_y[-self.history :]

        if len(self.left_y) < 3:
            self.last_score = 0.0
            return False

        fw = max(face.w, 1.0)
        l_arr = np.asarray(self.left_y, dtype=np.float32)
        r_arr = np.asarray(self.right_y, dtype=np.float32)

        l_span = float(l_arr.max() - l_arr.min()) / fw
        r_span = float(r_arr.max() - r_arr.min()) / fw
        both_moving = l_span >= 0.06 and r_span >= 0.06

        # Loose vertical band: roughly above waist/chest through above head.
        in_meme_band = (
            face.eye_y - 2.2 * fw < l_y < face.chin[1] + 2.8 * fw
            and face.eye_y - 2.2 * fw < r_y < face.chin[1] + 2.8 * fw
        )

        l_d = np.diff(l_arr)
        r_d = np.diff(r_arr)
        eps = 0.012 * fw
        l_s = np.where(np.abs(l_d) < eps, 0.0, np.sign(l_d))
        r_s = np.where(np.abs(r_d) < eps, 0.0, np.sign(r_d))

        active_pairs = (l_s != 0.0) & (r_s != 0.0)
        if np.any(active_pairs):
            prod = l_s[active_pairs] * r_s[active_pairs]
            opp_fraction = float(np.mean(prod < 0.0))
            mean_prod = float(np.mean(prod))
        else:
            opp_fraction = 0.0
            mean_prod = 0.0

        # Also allow net opposite direction across the window (one rising, one falling).
        l_net = float(l_arr[0] - l_arr[-1]) / fw
        r_net = float(r_arr[0] - r_arr[-1]) / fw
        net_opposite = (l_net * r_net) < 0.0 and (abs(l_net) >= 0.04 or abs(r_net) >= 0.04)

        self.last_score = opp_fraction
        phase_ok = opp_fraction >= 0.35 or mean_prod <= 0.15 or net_opposite
        return bool(both_moving and in_meme_band and phase_ok)


def compute_tongue_score(frame: np.ndarray, face: Face, hands: list[Hand], m: dict) -> float:
    """Adjusted tongue detector so visible tongues don't fall through to open_mouth."""
    jaw_ok = over("tongue_jaw", m, "z_jaw", "jaw") or float(m.get("jaw", 0.0)) >= TONGUE_MIN_JAW
    if not jaw_ok:
        return 0.0
    if any(dist(h.palm, face.mouth) < 0.65 * face.w for h in hands):
        return 0.0

    poly = face.pts[INNER_LIPS].astype(np.int32)
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return 0.0

    H, W = frame.shape[:2]
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    x1, y1 = min(int(x1), W - 1), min(int(y1), H - 1)
    roi = frame[y0 : y1 + 1, x0 : x1 + 1]
    if roi.size == 0:
        return 0.0

    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly - [x0, y0]], 255)
    k = max(2, int(0.10 * (y1 - y0)))
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    n = int(np.count_nonzero(mask))
    if n < 24:
        return 0.0

    h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
    tongue_mask = ((h < 18) | (h > 155)) & (s > 45) & (v > 85)
    return float(np.count_nonzero(tongue_mask & (mask > 0)) / n)


def decide_with_poses(face, hands, body, tongue, gesture, m, alt_hands: bool = False, alt_score: float = 0.0):
    """Ordered pose checks with six_seven first and adjusted tongue_out before open_mouth."""
    if face is not None and len(hands) >= 2 and alt_hands:
        dbg = {
            "hands": len(hands),
            **m,
            "gesture": gesture,
            "tongue": tongue,
            "alt_hands": True,
            "alt_score": alt_score,
        }
        return NEW_POSE, dbg

    raw, dbg = base_decide(face, hands, body, tongue, gesture, m)
    if face is not None and raw == "open_mouth" and tongue >= TONGUE_THRESHOLD:
        raw = "tongue_out"
    elif face is not None and raw is None and tongue >= TONGUE_THRESHOLD:
        raw = "tongue_out"

    dbg["alt_hands"] = alt_hands
    dbg["alt_score"] = alt_score
    dbg["tongue_threshold"] = TONGUE_THRESHOLD
    return raw, dbg


@dataclass
class FrameResult:
    pose: Optional[str]
    raw_pose: Optional[str]
    confidence_armed: bool
    timestamp_ms: int
    face_box: Optional[tuple[int, int, int, int]] = None
    metrics: dict = field(default_factory=dict)
    overlay_box: Optional[tuple[int, int, int, int]] = None
    composite_bgr: Optional[np.ndarray] = None

    def to_dict(self, include_image_b64: bool = False) -> dict:
        payload = {
            "pose": self.pose,
            "raw_pose": self.raw_pose,
            "confidence_armed": self.confidence_armed,
            "timestamp_ms": self.timestamp_ms,
            "face_box": list(self.face_box) if self.face_box else None,
            "overlay_box": list(self.overlay_box) if self.overlay_box else None,
            "metrics": self.metrics,
        }
        if include_image_b64 and self.composite_bgr is not None:
            ok, buf = cv2.imencode(".jpg", self.composite_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                payload["composite_jpeg_b64"] = base64.b64encode(buf).decode("ascii")
        return payload


class PoseTrackerSession:
    """Stateful per-stream pose tracker with calibration, debouncing, and asset compositing."""

    def __init__(
        self,
        model_paths: dict[str, str],
        baseline: Optional[Baseline] = None,
        assets: Optional[dict[str, Asset]] = None,
        flip_horizontal: bool = True,
    ):
        self.face_det, self.hand_det, self.pose_det = build_detectors(model_paths)
        self.clock = Clock()
        self.baseline = baseline or Baseline()
        self.assets = assets or {p: load_asset(p) for p in POSES}
        self.flip_horizontal = flip_horizontal

        self.motion = Motion()
        self.alt_tracker = AlternatingHands()
        self.arm = {p: 0 for p in POSES}
        self.shown: Optional[str] = None
        self.hold = 0
        self.shown_since = 0.0
        self.forced: Optional[str] = None
        self.forced_until = 0.0
        self.sm_center: Optional[np.ndarray] = None
        self.sm_h: Optional[float] = None

        self._cal_collector: Optional[Collector] = None
        self._cal_start: Optional[float] = None
        self._cal_warmup_s = 1.5
        self._cal_duration_s = 7.0
        self._cal_seen_face = 0
        self.calibration_status: str = "idle"
        self.calibration_error: Optional[str] = None
        self.calibration_samples: int = 0
        self.calibration_completed_at: Optional[float] = None

    def start_calibration(self, duration_s: float = 7.0, warmup_s: float = 1.5) -> None:
        self._cal_collector = Collector()
        self._cal_start = time.monotonic()
        self._cal_duration_s = max(duration_s, 1.0)
        self._cal_warmup_s = max(0.0, min(warmup_s, self._cal_duration_s * 0.5))
        self._cal_seen_face = 0
        self.calibration_status = "calibrating"
        self.calibration_error = None
        self.calibration_samples = 0

    def calibration_state(self) -> dict:
        now = time.monotonic()
        active = self._cal_collector is not None and self._cal_start is not None
        remaining_s = max(0.0, (self._cal_start + self._cal_duration_s) - now) if active else 0.0
        return {
            "active": active,
            "status": self.calibration_status,
            "remaining_s": round(remaining_s, 2),
            "samples": self._cal_collector.n if active and self._cal_collector else self.calibration_samples,
            "error": self.calibration_error,
            "completed_at": self.calibration_completed_at,
            "calibrated": not self.baseline.generic,
        }

    def force_pose(self, pose: Optional[str], duration_s: float = 2.0) -> None:
        if pose is not None and pose not in POSES:
            raise ValueError(f"Unknown pose '{pose}'. Expected one of {POSES}")
        self.forced = pose
        self.forced_until = time.monotonic() + duration_s if pose else 0.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        render_composite: bool = False,
        asset_base_url: str = "/assets",
    ) -> FrameResult:
        H, W = frame_bgr.shape[:2]
        frame = cv2.flip(frame_bgr, 1) if self.flip_horizontal else frame_bgr.copy()

        ts = self.clock.next()
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
        )
        fr = self.face_det.detect_for_video(mp_img, ts)
        face = (
            Face(fr.face_landmarks[0], fr.face_blendshapes[0] if fr.face_blendshapes else None, W, H)
            if fr.face_landmarks
            else None
        )

        now = time.monotonic()
        if self._cal_collector is not None and self._cal_start is not None:
            elapsed = now - self._cal_start
            if face is not None:
                self._cal_seen_face += 1
                if elapsed > self._cal_warmup_s and face.bs:
                    self._cal_collector.add(face)
            self.calibration_samples = self._cal_collector.n

            if elapsed >= self._cal_duration_s:
                if self._cal_collector.n >= CALIB_MIN_SAMPLES:
                    self.baseline = self._cal_collector.finish()
                    self.calibration_status = "completed"
                    self.calibration_error = None
                    self.calibration_samples = self.baseline.samples
                    self.calibration_completed_at = time.time()
                else:
                    self.calibration_status = "failed"
                    self.calibration_samples = self._cal_collector.n
                    if self._cal_seen_face == 0:
                        self.calibration_error = "No face detected during calibration."
                    else:
                        self.calibration_error = (
                            f"Only {self._cal_collector.n}/{CALIB_MIN_SAMPLES} usable frames captured."
                        )
                self._cal_collector = None
                self._cal_start = None

        hr = self.hand_det.detect_for_video(mp_img, ts)
        pr = self.pose_det.detect_for_video(mp_img, ts)
        hands = [Hand(h, W, H) for h in hr.hand_landmarks]
        body = Body(pr.pose_landmarks[0], W, H) if pr.pose_landmarks else None

        m = measure(face, self.baseline) if face is not None else {}
        tongue = compute_tongue_score(frame, face, hands, m) if face is not None else 0.0
        gesture = self.motion.update(hands, face)
        alt_hands = self.alt_tracker.update(hands, face)
        raw, dbg = decide_with_poses(
            face,
            hands,
            body,
            tongue,
            gesture,
            m,
            alt_hands=alt_hands,
            alt_score=self.alt_tracker.last_score,
        )

        fired = None
        for p in POSES:
            self.arm[p] = self.arm[p] + 1 if raw == p else 0
            if raw == p and self.arm[p] >= ARM.get(p, 3):
                fired = p

        if self.forced and now < self.forced_until:
            fired = self.forced
        elif self.forced and now >= self.forced_until:
            self.forced = None

        if fired:
            if fired != self.shown:
                self.shown_since = now
            self.shown, self.hold = fired, HOLD_FRAMES
        elif self.hold > 0:
            self.hold -= 1
        else:
            self.shown = None

        if face is not None:
            c = np.array(face.center, np.float32)
            h_target = face.h * FACE_SCALE
            self.sm_center = c if self.sm_center is None else 0.7 * self.sm_center + 0.3 * c
            self.sm_h = h_target if self.sm_h is None else 0.7 * self.sm_h + 0.3 * h_target

        overlay_box = None
        composite = frame if render_composite else None
        if self.shown and self.sm_center is not None and self.sm_h is not None:
            asset = self.assets[self.shown]
            idx = asset.frame_at(int((now - self.shown_since) * 1000))
            h = int(min(self.sm_h, H * 0.98, (W * 0.98) / asset.aspect)) // 8 * 8
            sprite = asset.scaled(idx, max(h, 8))
            sh, sw = sprite.shape[:2]
            x = int(self.sm_center[0] - sw / 2)
            y = int(self.sm_center[1] - sh / 2 - 0.05 * sh)
            overlay_box = (x, y, x + sw, y + sh)
            if composite is not None:
                overlay(composite, sprite, x, y)

        metrics = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in dbg.items()}
        metrics["calibration"] = self.calibration_state()
        if self.shown:
            metrics["asset_url"] = f"{asset_base_url}/{self.shown}"

        return FrameResult(
            pose=self.shown,
            raw_pose=raw,
            confidence_armed=fired is not None,
            timestamp_ms=ts,
            face_box=face.box if face else None,
            metrics=metrics,
            overlay_box=overlay_box,
            composite_bgr=composite,
        )

    def close(self) -> None:
        self.face_det.close()
        self.hand_det.close()
        self.pose_det.close()