import asyncio
import json
import os
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import requests
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse

from h3_engine import MiniMaxH3Engine, wait_comfy_ready

INTERNAL_SECRET = os.environ.get("INTERNAL_SECRET", "").strip()
GPU_HOURLY_USD = float(os.environ.get("GPU_HOURLY_USD", "1.15"))
CLOUDFLARE_API_URL = os.environ.get("CLOUDFLARE_API_URL", "").strip().rstrip("/")

app = FastAPI(title="MiniMax-H3 Ref2VA Creative GPU Worker", version="1.0.0")
engine = MiniMaxH3Engine()
render_executor = ThreadPoolExecutor(max_workers=1)
_poll_stop = threading.Event()
_worker_gpu = "NVIDIA GPU"
_ready = False


def _cf_headers(extra: Optional[dict] = None) -> dict:
    h = {"User-Agent": "MiniMaxH3Worker/1.0"}
    if INTERNAL_SECRET:
        h["X-Internal-Secret"] = INTERNAL_SECRET
    if extra:
        h.update(extra)
    return h


def post_status(status_url: Optional[str], payload: dict):
    if not status_url:
        return
    try:
        requests.post(status_url, json=payload, headers=_cf_headers(), timeout=30)
    except Exception as e:
        print(f"[H3Worker] Status callback failed: {e}", flush=True)


def _pull_loop():
    claim_url = f"{CLOUDFLARE_API_URL}/v1/internal/creatives/claim"
    print(f"[H3Worker] Pull-mode poller active -> {claim_url}", flush=True)
    while not _poll_stop.is_set():
        try:
            r = requests.post(claim_url, json={"worker_gpu": _worker_gpu}, headers=_cf_headers(), timeout=15)
            if r.status_code == 200:
                job = r.json().get("creative")
                if job:
                    print(f"[H3Worker] Claimed creative {job['creative_id']} from Cloudflare queue", flush=True)
                    _execute_render(job["creative_id"], job)
                    continue
        except Exception as e:
            print(f"[H3Worker] Poll error: {e}", flush=True)
        _poll_stop.wait(2.5)


@app.on_event("startup")
def on_startup():
    global _worker_gpu, _ready
    print("[H3Worker] Waiting for headless ComfyUI server...", flush=True)
    stats = wait_comfy_ready(timeout_sec=300)
    devs = stats.get("devices") or []
    if devs:
        _worker_gpu = str(devs[0].get("name", _worker_gpu)).split(":")[0].strip()
    print(f"[H3Worker] ComfyUI ready on {_worker_gpu}", flush=True)
    _ready = True
    if CLOUDFLARE_API_URL:
        t = threading.Thread(target=_pull_loop, daemon=True)
        t.start()
    print("H3_WORKER_READY", flush=True)


@app.api_route("/health", methods=["GET", "POST"])
def health():
    return {
        "status": "ok" if _ready else "starting",
        "ready": _ready,
        "engine": "MiniMax-H3 Ref2VA (int8_convrot + LightX2V Turbo)",
        "gpu": _worker_gpu,
    }


def _download_file(url: str, dest: str):
    r = requests.get(url, headers=_cf_headers(), timeout=120, stream=True)
    r.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)


def _execute_render(creative_id: str, data: dict) -> dict:
    upload_url = data.get("upload_url")
    status_url = data.get("status_url")
    post_status(status_url, {"status": "processing", "worker_gpu": _worker_gpu})

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ref_img_paths = []
            for idx, img_url in enumerate(data.get("ref_image_urls") or []):
                p = os.path.join(tmpdir, f"ref_img_{idx}.jpg")
                _download_file(img_url, p)
                ref_img_paths.append(p)

            ref_vid_path = None
            if data.get("ref_video_url"):
                ref_vid_path = os.path.join(tmpdir, "ref_video.mp4")
                _download_file(data["ref_video_url"], ref_vid_path)

            ref_aud_path = None
            if data.get("ref_audio_url"):
                ref_aud_path = os.path.join(tmpdir, "ref_audio.mp3")
                _download_file(data["ref_audio_url"], ref_aud_path)

            out_path = os.path.join(tmpdir, f"{creative_id}.mp4")

            metrics = engine.render(
                job_id=creative_id,
                prompt=data.get("prompt", ""),
                output_path=out_path,
                ref_image_paths=ref_img_paths,
                ref_video_path=ref_vid_path,
                ref_audio_path=ref_aud_path,
                duration_sec=data.get("duration_sec"),
                aspect_ratio=data.get("aspect_ratio", "9:16"),
                resolution=data.get("resolution", "768p"),
                turbo_mode=data.get("turbo_mode", "8step"),
                ref_image_size=data.get("ref_image_size", "match"),
                keep_ref_audio=bool(data.get("keep_ref_audio", True)),
                audio_mode=data.get("audio_mode", "generated"),
                remove_overlays=bool(data.get("remove_overlays", True)),
                style_preset=data.get("style_preset", "amateur_real"),
                upscale_1080p=bool(data.get("upscale_1080p", True)),
                seed=int(data.get("seed", 42)),
            )

            est_cost = round(metrics["gpu_seconds"] * (GPU_HOURLY_USD / 3600.0), 5)
            metrics["est_cost_usd"] = est_cost

            if upload_url:
                with open(out_path, "rb") as f:
                    up = requests.put(
                        upload_url,
                        data=f,
                        headers=_cf_headers({"Content-Type": "video/mp4"}),
                        timeout=180,
                    )
                    up.raise_for_status()

            post_status(
                status_url,
                {
                    "status": "completed",
                    "gpu_seconds": metrics["gpu_seconds"],
                    "video_duration_sec": metrics["video_duration_sec"],
                    "est_cost_usd": est_cost,
                    "output_resolution": metrics["output_resolution"],
                    "worker_gpu": metrics["worker_gpu"],
                },
            )
            return {"ok": True, "creative_id": creative_id, "metrics": metrics}
    except Exception as e:
        traceback.print_exc()
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[H3Worker] Creative {creative_id} FAILED: {err_msg}", flush=True)
        post_status(status_url, {"status": "failed", "error": err_msg})
        return {"ok": False, "creative_id": creative_id, "error": err_msg}


@app.post("/v1/render")
async def render_creative(request: Request, x_internal_secret: Optional[str] = Header(default=None)):
    raw = await request.json()
    data = raw.get("payload", raw) if isinstance(raw, dict) else {}

    if INTERNAL_SECRET and x_internal_secret != INTERNAL_SECRET:
        if data.get("internal_secret") != INTERNAL_SECRET:
            raise HTTPException(status_code=401, detail="Unauthorized worker request")

    creative_id = data.get("creative_id", f"h3_{int(time.time())}")
    future = render_executor.submit(_execute_render, creative_id, data)

    async def event_stream():
        yield json.dumps({"status": "accepted", "creative_id": creative_id}) + "\n"
        while not future.done():
            await asyncio.sleep(10)
            if not future.done():
                yield json.dumps({"status": "working", "creative_id": creative_id}) + "\n"
        yield json.dumps(future.result()) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")
