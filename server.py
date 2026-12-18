import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from its_giving_v2 import (
    CALIB_FILE,
    HERE,
    Baseline,
    calibration_warnings,
    ensure_models,
    find_asset_file,
)
from pose_api import NEW_POSE, POSES, PoseTrackerSession

MODEL_PATHS = ensure_models()
SESSIONS: dict[str, PoseTrackerSession] = {}
SESSION_LOCKS: dict[str, asyncio.Lock] = {}

ASSET_MEDIA_TYPES = {
    ".gif": "image/gif",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}

POSE_DESCRIPTIONS = {
    NEW_POSE: "Six-seven meme: alternating hands rising out of phase",
    "time_out": "Referee T gesture",
    "heart": "Two-hand heart",
    "cover_nose": "Both hands over nose/mouth",
    "crashing_out": "Both hands on head while screaming",
    "dance": "Elbows up with hands near head",
    "nose_closed": "Pinching nose",
    "flirty": "Index finger near lips",
    "hand_up": "Raised open palm beside face",
    "tongue_out": "Tongue out (adjusted threshold)",
    "open_mouth": "Jaw open",
    "disgusted": "Sneer / disgust expression",
    "talking_to_wall": "Active hand gesturing",
    "suspicious": "Head turn + squint",
    "spin": "No face/hands/body in frame",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        yield
    finally:
        for sess in list(SESSIONS.values()):
            sess.close()
        SESSIONS.clear()
        SESSION_LOCKS.clear()


app = FastAPI(title="Pose Reaction API", version="1.1.0", lifespan=lifespan)


class ForcePoseRequest(BaseModel):
    pose: Optional[str] = None
    duration_s: float = 2.0


class CalibrateRequest(BaseModel):
    duration_s: float = 7.0
    warmup_s: float = 1.5


def _get_session(session_id: str) -> PoseTrackerSession:
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    return sess


def _get_lock(session_id: str) -> asyncio.Lock:
    lock = SESSION_LOCKS.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        SESSION_LOCKS[session_id] = lock
    return lock


def _cleanup_session(session_id: str) -> None:
    sess = SESSIONS.pop(session_id, None)
    SESSION_LOCKS.pop(session_id, None)
    if sess is not None:
        sess.close()


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(SESSIONS)}


@app.get("/poses")
def list_poses():
    return {
        "poses": POSES,
        "descriptions": {p: POSE_DESCRIPTIONS.get(p, p.replace("_", " ")) for p in POSES},
        "assets": {p: bool(find_asset_file(p)) for p in POSES},
    }


@app.get("/assets/{pose}")
def get_asset(pose: str):
    if pose not in POSES:
        raise HTTPException(status_code=404, detail="Unknown pose")
    path = find_asset_file(pose)
    if not path:
        raise HTTPException(status_code=404, detail="Asset file not found")
    ext = Path(path).suffix.lower()
    media_type = ASSET_MEDIA_TYPES.get(ext, "application/octet-stream")
    return FileResponse(path, media_type=media_type)


@app.post("/sessions")
def create_session(load_saved_calibration: bool = True, flip_horizontal: bool = True):
    base = Baseline.load(str(Path(HERE) / CALIB_FILE)) if load_saved_calibration else Baseline()
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = PoseTrackerSession(MODEL_PATHS, baseline=base, flip_horizontal=flip_horizontal)
    SESSION_LOCKS[session_id] = asyncio.Lock()
    return {"session_id": session_id, "calibrated": not base.generic, "poses": POSES}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    _cleanup_session(session_id)
    return {"deleted": session_id}


@app.post("/sessions/{session_id}/calibrate/start")
def start_calibration(session_id: str, req: CalibrateRequest):
    sess = _get_session(session_id)
    sess.start_calibration(duration_s=req.duration_s, warmup_s=req.warmup_s)
    return {"status": "calibrating", "duration_s": req.duration_s, "warmup_s": req.warmup_s}


@app.get("/sessions/{session_id}/calibration/status")
def calibration_status(session_id: str):
    sess = _get_session(session_id)
    return sess.calibration_state()


@app.get("/sessions/{session_id}/baseline")
def get_baseline(session_id: str):
    sess = _get_session(session_id)
    b = sess.baseline
    return {
        "generic": b.generic,
        "samples": b.samples,
        "made": b.made,
        "warnings": [] if b.generic else calibration_warnings(b),
    }


@app.post("/sessions/{session_id}/baseline/save")
def save_baseline(session_id: str):
    sess = _get_session(session_id)
    if sess.baseline.generic:
        raise HTTPException(status_code=400, detail="No calibrated baseline to save")
    path = Path(HERE) / CALIB_FILE
    sess.baseline.save(str(path))
    return {"saved": str(path), "samples": sess.baseline.samples, "made": sess.baseline.made}


@app.get("/")
def index():
    return FileResponse(str(Path(HERE) / "index.html"))


@app.post("/sessions/{session_id}/force-pose")
def force_pose(session_id: str, req: ForcePoseRequest):
    sess = _get_session(session_id)
    try:
        sess.force_pose(req.pose, duration_s=req.duration_s)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"forced": req.pose, "duration_s": req.duration_s}


@app.post("/sessions/{session_id}/track")
async def track_frame(
    session_id: str,
    file: UploadFile = File(...),
    composite: bool = Query(False),
    include_b64: bool = Query(False),
):
    sess = _get_session(session_id)
    lock = _get_lock(session_id)
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame")

    async with lock:
        res = await run_in_threadpool(sess.process_frame, frame, composite)

    if composite and res.composite_bgr is not None:
        ok, buf = cv2.imencode(".jpg", res.composite_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode composite")
        return Response(
            content=buf.tobytes(),
            media_type="image/jpeg",
            headers={"X-Detected-Pose": res.pose or ""},
        )
    return res.to_dict(include_image_b64=include_b64)


@app.websocket("/ws/{session_id}")
async def ws_track(websocket: WebSocket, session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        await websocket.close(code=4404)
        return
    lock = _get_lock(session_id)
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "invalid_frame"})
                continue
            async with lock:
                res = await run_in_threadpool(sess.process_frame, frame, False)
            await websocket.send_json(res.to_dict(include_image_b64=False))
    except WebSocketDisconnect:
        _cleanup_session(session_id)