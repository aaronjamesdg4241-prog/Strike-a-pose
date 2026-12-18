import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from pose_api import PoseTrackerSession
from its_giving_v2 import Baseline, CALIB_FILE, HERE, POSES, calibration_warnings, ensure_models, find_asset_file

app = FastAPI(title="Pose Reaction API", version="1.0.0")
MODEL_PATHS = ensure_models()
SESSIONS: dict[str, PoseTrackerSession] = {}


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


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(SESSIONS)}


@app.get("/poses")
def list_poses():
    return {"poses": POSES}


@app.get("/assets/{pose}")
def get_asset(pose: str):
    if pose not in POSES:
        raise HTTPException(status_code=404, detail="Unknown pose")
    path = find_asset_file(pose)
    if not path:
        raise HTTPException(status_code=404, detail="Asset file not found")
    media_type = "image/gif" if path.lower().endswith(".gif") else "image/png"
    return FileResponse(path, media_type=media_type)


@app.post("/sessions")
def create_session(load_saved_calibration: bool = True, flip_horizontal: bool = True):
    base = Baseline.load(str(Path(HERE) / CALIB_FILE)) if load_saved_calibration else Baseline()
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = PoseTrackerSession(MODEL_PATHS, baseline=base, flip_horizontal=flip_horizontal)
    return {"session_id": session_id, "calibrated": not base.generic}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    sess = SESSIONS.pop(session_id, None)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    sess.close()
    return {"deleted": session_id}


@app.post("/sessions/{session_id}/calibrate/start")
def start_calibration(session_id: str, req: CalibrateRequest):
    sess = _get_session(session_id)
    sess.start_calibration(duration_s=req.duration_s, warmup_s=req.warmup_s)
    return {"status": "calibrating", "duration_s": req.duration_s}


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
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image frame")

    res = sess.process_frame(frame, render_composite=composite)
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
    sess = _get_session(session_id)
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_bytes()
            arr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "invalid_frame"})
                continue
            res = sess.process_frame(frame, render_composite=False)
            await websocket.send_json(res.to_dict(include_image_b64=False))
    except WebSocketDisconnect:
        pass