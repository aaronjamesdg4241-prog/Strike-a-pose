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
    FACE_SCALE,
    HOLD_FRAMES,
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
    load_asset,
    measure,
    over,
    overlay,
    tongue_score,
)

NEW_POSE = "six_seven"
POSES: list[str] = [NEW_POSE] + [p for p in BASE_POSES if p != NEW_POSE]
ARM: dict[str, int] = {**BASE_ARM, NEW_POSE: 5}


class AlternatingHands:
    """Detects both hands rising rapidly out of phase (alternating up-swings)."""

    def __init__(self, history: int = 8):
        self.history = history
        self.left_y: list[float] = []
        self.right_y: list[float] = []

    def update(self, hands, face) -> bool:
        if face is None or len(hands) < 2:
            self.left_y.clear()
            self.right_y.clear()
            return False

        ordered = sorted(hands, key=lambda h: float(h.palm[0]))
        l_y, r_y = float(ordered[0].palm[1]), float(ordered[1].palm[1])

        self.left_y.append(l_y)
        self.right_y.append(r_y)
        self.left_y = self.left_y[-self.history :]
        self.right_y = self.right_y[-self.history :]

        if len(self.left_y) < 4:
            return False

        fw = max(face.w, 1.0)
        l_rise = (self.left_y[0] - self.left_y[-1]) / fw
        r_rise = (self.right_y[0] - self.right_y[-1]) / fw

        l_deltas = np.diff(self.left_y)
        r_deltas = np.diff(self.right_y)
        alternating = bool(np.mean(np.sign(l_deltas) * np.sign(r_deltas)) < -0.2)

        both_active = abs(l_rise) > 0.25 and abs(r_rise) > 0.25
        both_raised = l_y < face.chin[1] and r_y < face.chin[1]
        return alternating and both_active and both_raised


def decide_with_poses(face, hands, body, tongue, gesture, m, alt_hands: bool = False):
    """Ordered pose checks with six_seven evaluated ahead of overlapping hand poses."""
    if face is not None and len(hands) >= 2 and alt_hands:
        dbg = {"hands": len(hands), **m, "gesture": gesture, "tongue": tongue, "alt_hands": True}
        return NEW_POSE, dbg
    raw, dbg = base_decide(face, hands, body, tongue, gesture, m)
    dbg["alt_hands"] = alt_hands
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

    def start_calibration(self, duration_s: float = 7.0, warmup_s: float = 1.5) -> None:
        self._cal_collector = Collector()
        self._cal_start = time.monotonic()
        self._cal_duration_s = duration_s
        self._cal_warmup_s = warmup_s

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

        if self._cal_collector is not None and self._cal_start is not None:
            elapsed = time.monotonic() - self._cal_start
            if face is not None and elapsed > self._cal_warmup_s and face.bs:
                self._cal_collector.add(face)
            if elapsed >= self._cal_duration_s:
                if self._cal_collector.n >= 30:
                    self.baseline = self._cal_collector.finish()
                self._cal_collector = None
                self._cal_start = None

        hr = self.hand_det.detect_for_video(mp_img, ts)
        pr = self.pose_det.detect_for_video(mp_img, ts)
        hands = [Hand(h, W, H) for h in hr.hand_landmarks]
        body = Body(pr.pose_landmarks[0], W, H) if pr.pose_landmarks else None

        m = measure(face, self.baseline) if face is not None else {}
        tongue = (
            tongue_score(frame, face, hands, over("tongue_jaw", m, "z_jaw", "jaw"))
            if face is not None
            else 0.0
        )
        gesture = self.motion.update(hands, face)
        alt_hands = self.alt_tracker.update(hands, face)
        raw, dbg = decide_with_poses(face, hands, body, tongue, gesture, m, alt_hands=alt_hands)

        fired = None
        for p in POSES:
            self.arm[p] = self.arm[p] + 1 if raw == p else 0
            if raw == p and self.arm[p] >= ARM.get(p, 3):
                fired = p

        now = time.monotonic()
        if self.forced and now < self.forced_until:
            fired = self.forced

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