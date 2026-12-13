import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
COMFY_DIR = Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
COMFY_INPUT = COMFY_DIR / "input"
COMFY_OUTPUT = COMFY_DIR / "output"

UNET_NAME = os.environ.get("H3_UNET_NAME", "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
CLIP_NAME = os.environ.get("H3_CLIP_NAME", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
VIDEO_VAE_NAME = os.environ.get("H3_VIDEO_VAE_NAME", "minimax_h3_video_vae_int8_convrot.safetensors")
AUDIO_VAE_NAME = os.environ.get("H3_AUDIO_VAE_NAME", "minimax_h3_audio_vae_fp32.safetensors")
LORA_8STEP = os.environ.get("H3_LORA_8STEP", "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors")
LORA_4STEP = os.environ.get("H3_LORA_4STEP", "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors")

FPS = 24


def align_h3_frames(duration_sec: float, floor: bool = False) -> int:
    """MiniMax H3 requires frame count aligned to 17k + 5 at 24fps (trained range ~5s..15s -> 124..362 frames).
    When editing a ref_video (floor=True), floor down to match ComfyUI's ref_video frame truncation 1:1 (zero audio drift!).
    """
    raw = max(5, int(duration_sec * FPS) if floor else round(duration_sec * FPS))
    rem = raw % 17
    if rem != 5:
        if floor:
            raw -= (rem - 5) % 17
        else:
            raw += (5 - rem) % 17
    return max(22, min(362, raw))


def canvas_dims(aspect_ratio: str, resolution: str = "768p") -> tuple[int, int]:
    """Return (width, height) multiple of 32 within MiniMax H3 optimal area."""
    if resolution == "480p":
        table = {"9:16": (544, 960), "16:9": (960, 544), "1:1": (704, 704)}
    else:
        table = {"9:16": (768, 1344), "16:9": (1344, 768), "1:1": (992, 992)}
    return table.get(aspect_ratio, table["9:16"])


def probe_video_info(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration:stream=codec_type,width,height",
        "-of", "json",
        path,
    ]
    out = subprocess.check_output(cmd, text=True)
    data = json.loads(out)
    dur = float(data.get("format", {}).get("duration") or 5.0)
    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    return {"duration": dur, "has_audio": has_audio}


def normalize_ref_video_segment(src: str, dst: str, start_sec: float, seg_sec: float, target_w: int, target_h: int):
    """Trim & normalize reference video to exact 24fps H.264 MP4 matching target aspect ratio."""
    vf = (
        f"fps={FPS},"
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={target_w}:{target_h}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", src,
        "-t", f"{seg_sec:.3f}",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
        dst,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_comfy_ready(timeout_sec: int = 300):
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=5) as r:
                if r.status == 200:
                    return json.loads(r.read().decode())
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"ComfyUI at {COMFY_URL} did not become ready within {timeout_sec}s")


def _comfy_post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{COMFY_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def _comfy_get(path: str) -> dict:
    with urllib.request.urlopen(f"{COMFY_URL}{path}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


class MiniMaxH3Engine:
    def __init__(self):
        self._lock = threading.Lock()

    def build_ref2va_graph(
        self,
        prompt_text: str,
        width: int,
        height: int,
        frame_length: int,
        ref_image_names: list[str],
        ref_video_name: Optional[str],
        ref_video_has_audio: bool,
        keep_ref_audio: bool,
        ref_audio_name: Optional[str],
        turbo_mode: str,
        ref_image_size: str,
        seed: int,
        output_prefix: str,
    ) -> dict:
        """Build exact ComfyUI API prompt graph matching official MiniMaxH3ReferenceToVideo node."""
        graph: dict = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": UNET_NAME, "weight_dtype": "default"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {"clip_name": CLIP_NAME, "type": "minimax", "device": "default"},
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": VIDEO_VAE_NAME},
            },
            "4": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": AUDIO_VAE_NAME},
            },
        }

        model_ref = ["1", 0]
        if turbo_mode == "4step":
            graph["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": LORA_4STEP, "strength_model": 1.0},
            }
            model_ref = ["5", 0]
            steps = 4
            scheduler = "simple"
        elif turbo_mode == "full":
            steps = 20
            scheduler = "beta"
        else:
            # Default: 8-step v1.1 Turbo LoRA (best quality/speed ratio)
            graph["5"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": model_ref, "lora_name": LORA_8STEP, "strength_model": 1.0},
            }
            model_ref = ["5", 0]
            steps = 8
            scheduler = "beta"

        r2v_inputs: dict = {
            "clip": ["2", 0],
            "vae": ["3", 0],
            "audio_vae": ["4", 0],
            "prompt": prompt_text,
            "width": int(width),
            "height": int(height),
            "length": int(frame_length),
            "ref_image_size": "max" if ref_image_size == "max" else "match",
        }

        next_id = 20
        for idx, img_name in enumerate(ref_image_names[:9]):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {
                "class_type": "LoadImage",
                "inputs": {"image": img_name},
            }
            r2v_inputs[f"ref_images.ref_image_{idx}"] = [nid, 0]

        if ref_video_name:
            vid_nid = str(next_id)
            next_id += 1
            comp_nid = str(next_id)
            next_id += 1
            graph[vid_nid] = {
                "class_type": "LoadVideo",
                "inputs": {"file": ref_video_name},
            }
            graph[comp_nid] = {
                "class_type": "GetVideoComponents",
                "inputs": {"video": [vid_nid, 0]},
            }
            r2v_inputs["ref_videos.ref_video_0"] = [comp_nid, 0]
            if keep_ref_audio and ref_video_has_audio:
                r2v_inputs["ref_video_audios.ref_video_audio_0"] = [comp_nid, 1]

        if ref_audio_name:
            aud_nid = str(next_id)
            next_id += 1
            graph[aud_nid] = {
                "class_type": "LoadAudio",
                "inputs": {"audio": ref_audio_name},
            }
            r2v_inputs["ref_audios.ref_audio_0"] = [aud_nid, 0]

        graph["10"] = {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": r2v_inputs,
        }
        graph["11"] = {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": int(seed)},
        }
        graph["12"] = {
            "class_type": "BasicGuider",
            "inputs": {"model": model_ref, "conditioning": ["10", 0]},
        }
        graph["13"] = {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "res_multistep"},
        }
        graph["14"] = {
            "class_type": "BasicScheduler",
            "inputs": {"model": model_ref, "scheduler": scheduler, "steps": steps, "denoise": 1.0},
        }
        graph["15"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["11", 0],
                "guider": ["12", 0],
                "sampler": ["13", 0],
                "sigmas": ["14", 0],
                "latent_image": ["10", 1],
            },
        }
        graph["16"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["15", 0], "vae": ["3", 0]},
        }
        graph["17"] = {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["15", 0], "vae": ["4", 0]},
        }
        graph["18"] = {
            "class_type": "CreateVideo",
            "inputs": {"images": ["16", 0], "audio": ["17", 0], "fps": float(FPS)},
        }
        graph["19"] = {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["18", 0],
                "filename_prefix": output_prefix,
                "format": "mp4",
                "codec": "h264",
            },
        }
        return graph

    def _run_comfy_graph(self, graph: dict, timeout_sec: int = 2400) -> Path:
        res = _comfy_post("/prompt", {"prompt": graph})
        prompt_id = res.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI rejected prompt: {res}")

        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            hist = _comfy_get(f"/history/{prompt_id}")
            if prompt_id in hist:
                item = hist[prompt_id]
                status = item.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {json.dumps(status)[:600]}")
                outputs = item.get("outputs", {})
                for node_out in outputs.values():
                    for key in ("videos", "gifs", "images"):
                        entries = node_out.get(key) or []
                        for e in entries:
                            fn = e.get("filename")
                            sub = e.get("subfolder", "")
                            if fn and fn.endswith((".mp4", ".webm", ".mov", ".mkv")):
                                full = COMFY_OUTPUT / sub / fn if sub else COMFY_OUTPUT / fn
                                if full.exists():
                                    return full
                raise RuntimeError(f"ComfyUI finished without video output: {json.dumps(outputs)[:400]}")
            time.sleep(2)
        raise RuntimeError(f"ComfyUI prompt {prompt_id} timed out after {timeout_sec}s")

    def render(
        self,
        job_id: str,
        prompt: str,
        output_path: str,
        ref_image_paths: list[str],
        ref_video_path: Optional[str] = None,
        ref_audio_path: Optional[str] = None,
        duration_sec: Optional[float] = None,
        aspect_ratio: str = "9:16",
        resolution: str = "768p",
        turbo_mode: str = "8step",
        ref_image_size: str = "match",
        keep_ref_audio: bool = True,
        audio_mode: str = "generated",
        remove_overlays: bool = True,
        style_preset: str = "amateur_real",
        upscale_1080p: bool = True,
        seed: int = 42,
    ) -> dict:
        with self._lock:
            t_start = time.time()
            COMFY_INPUT.mkdir(parents=True, exist_ok=True)
            COMFY_OUTPUT.mkdir(parents=True, exist_ok=True)

            w, h = canvas_dims(aspect_ratio, resolution)
            staged_files: list[Path] = []
            segment_outputs: list[Path] = []

            try:
                # Stage reference images into ComfyUI/input/ (flatten transparent RGBA PNGs onto white to avoid black studio bleed!)
                from PIL import Image
                ref_img_names = []
                for idx, src_p in enumerate(ref_image_paths[:9]):
                    dst_name = f"h3_{job_id}_img_{idx}.jpg"
                    dst_p = COMFY_INPUT / dst_name
                    with Image.open(src_p) as im:
                        if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
                            im_rgba = im.convert("RGBA")
                            bg = Image.new("RGBA", im_rgba.size, (255, 255, 255, 255))
                            bg.paste(im_rgba, mask=im_rgba.split()[3])
                            bg.convert("RGB").save(dst_p, quality=95)
                        else:
                            im.convert("RGB").save(dst_p, quality=95)
                    staged_files.append(dst_p)
                    ref_img_names.append(dst_name)

                # Stage standalone audio if provided
                ref_aud_name = None
                if ref_audio_path:
                    ext = Path(ref_audio_path).suffix.lower() or ".mp3"
                    ref_aud_name = f"h3_{job_id}_aud{ext}"
                    dst_a = COMFY_INPUT / ref_aud_name
                    shutil.copy2(ref_audio_path, dst_a)
                    staged_files.append(dst_a)

                # Determine total duration & segment schedule (H3 native max = 15s -> >15s auto-splits cleanly!)
                vid_info = probe_video_info(ref_video_path) if ref_video_path else None
                if duration_sec is not None and duration_sec > 0:
                    total_dur = float(duration_sec)
                elif vid_info:
                    total_dur = min(30.0, vid_info["duration"])
                else:
                    total_dur = 5.0

                # Smart auto-prompt:
                # 1) For ref_video edits -> lock exact original background/lighting from frame 1
                # 2) For pure-prompt / image-ref with style_preset='amateur_real' -> enforce raw smartphone live-action & real physics (anti-CGI!)
                final_prompt = prompt.strip()
                if ref_video_path:
                    if "<Video 1>" not in final_prompt:
                        final_prompt = f"The target video is an edited version of <Video 1>. {final_prompt}"
                    elif not final_prompt.lower().startswith("the target video is an edited version"):
                        final_prompt = f"The target video is an edited version of <Video 1>. {final_prompt}"
                    if "from the very first frame" not in final_prompt.lower() and "studio background" not in final_prompt.lower():
                        final_prompt += (
                            " Strictly preserve the exact original background, environment, camera angle, framing, and natural lighting "
                            "of <Video 1> from the very first frame through the end, completely ignoring any plain white or studio background "
                            "behind reference images."
                        )
                    if remove_overlays and "watermark" not in final_prompt.lower():
                        final_prompt += " Remove all on-screen text, captions, subtitles, and watermarks cleanly."
                elif style_preset == "amateur_real":
                    final_prompt = (
                        "Raw unedited amateur handheld smartphone footage shot on a real phone camera outdoors. "
                        "Real-life human actor in real physical wardrobe and makeup photographed in the real world "
                        "(real skin pores, sweat, imperfect lighting, natural dirt, real heavy wood and forged steel — NOT CGI, NOT a 3D video game render, NOT cinematic movie grading). "
                        f"{final_prompt} "
                        "Authentic imperfect handheld camera motion, slight natural auto-exposure and autofocus breathing, subtle smartphone sensor grain, "
                        "strict real-world physics, realistic body momentum and gravity, natural raw phone microphone audio."
                    )

                # Compute segments: <=15s single pass; 15..30s -> 2 equal chunks (e.g. 20s -> 10s + 10s)
                if total_dur <= 15.0:
                    segments = [(0.0, total_dur)]
                else:
                    n_chunks = math.ceil(total_dur / 10.0)
                    chunk_len = total_dur / n_chunks
                    segments = [(i * chunk_len, chunk_len) for i in range(n_chunks)]

                with tempfile.TemporaryDirectory() as tmpdir:
                    for seg_idx, (seg_start, seg_dur) in enumerate(segments):
                        seg_vid_name = None
                        seg_has_audio = False
                        # For ref_video edits, floor frame_len to 17k+5 so output matches ref_video frame count 1:1 (exact audio sync!)
                        frame_len = align_h3_frames(seg_dur, floor=bool(ref_video_path))
                        exact_seg_dur = frame_len / float(FPS) if ref_video_path else seg_dur
                        if ref_video_path:
                            seg_vid_name = f"h3_{job_id}_vid_{seg_idx}.mp4"
                            dst_v = COMFY_INPUT / seg_vid_name
                            normalize_ref_video_segment(ref_video_path, str(dst_v), seg_start, exact_seg_dur + 0.08, w, h)
                            staged_files.append(dst_v)
                            seg_has_audio = bool(vid_info and vid_info["has_audio"])

                        graph = self.build_ref2va_graph(
                            prompt_text=final_prompt,
                            width=w,
                            height=h,
                            frame_length=frame_len,
                            ref_image_names=ref_img_names,
                            ref_video_name=seg_vid_name,
                            ref_video_has_audio=seg_has_audio,
                            keep_ref_audio=keep_ref_audio,
                            ref_audio_name=ref_aud_name if seg_idx == 0 else None,
                            turbo_mode=turbo_mode,
                            ref_image_size=ref_image_size,
                            seed=int(seed) + seg_idx,
                            output_prefix=f"h3_{job_id}_seg{seg_idx}",
                        )
                        out_mp4 = self._run_comfy_graph(graph)
                        segment_outputs.append(out_mp4)

                    # Stitch segments if multi-chunk
                    if len(segment_outputs) == 1:
                        stitched = str(segment_outputs[0])
                    else:
                        concat_txt = Path(tmpdir) / "concat.txt"
                        concat_txt.write_text(
                            "\n".join(f"file '{str(p)}'" for p in segment_outputs),
                            encoding="utf-8",
                        )
                        stitched = str(Path(tmpdir) / "stitched.mp4")
                        subprocess.run(
                            [
                                "ffmpeg", "-y", "-f", "concat", "-safe", "0",
                                "-i", str(concat_txt),
                                "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                                "-c:a", "aac", "-b:a", "192k",
                                stitched,
                            ],
                            check=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )

                    # Final 1080p upscale + optional exact trim + clean H.264/AAC encoding
                    vf = []
                    out_res = f"{w}x{h}"
                    if upscale_1080p:
                        if aspect_ratio == "9:16":
                            out_w, out_h = 1080, 1920
                        elif aspect_ratio == "16:9":
                            out_w, out_h = 1920, 1080
                        else:
                            out_w, out_h = 1080, 1080
                        out_res = f"{out_w}x{out_h}"
                        vf = [
                            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=lanczos",
                            f"crop={out_w}:{out_h}",
                            "unsharp=5:5:0.4:5:5:0.0",
                        ]
                        if style_preset == "amateur_real":
                            vf.append("noise=alls=2:allf=t")

                    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                    # Choose final audio source cleanly based on audio_mode (generated | original | tts)
                    external_audio_src = None
                    if audio_mode == "original" and ref_video_path and vid_info and vid_info["has_audio"]:
                        external_audio_src = ref_video_path
                    elif audio_mode == "tts" and ref_audio_path:
                        external_audio_src = ref_audio_path

                    if external_audio_src:
                        cmd = ["ffmpeg", "-y", "-i", stitched, "-i", external_audio_src, "-map", "0:v:0", "-map", "1:a:0"]
                    else:
                        cmd = ["ffmpeg", "-y", "-i", stitched]
                    if vf:
                        cmd += ["-vf", ",".join(vf)]
                    cmd += [
                        "-t", f"{total_dur:.3f}",
                        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-b:a", "192k",
                        "-shortest",
                        "-movflags", "+faststart",
                        output_path,
                    ]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                final_info = probe_video_info(output_path)
                elapsed = time.time() - t_start

                # GPU name from ComfyUI system_stats
                gpu_name = "RTX PRO 6000"
                try:
                    stats = _comfy_get("/system_stats")
                    devs = stats.get("devices") or []
                    if devs:
                        gpu_name = str(devs[0].get("name", gpu_name)).split(":")[0].strip()
                except Exception:
                    pass

                return {
                    "output_path": output_path,
                    "gpu_seconds": round(elapsed, 2),
                    "video_duration_sec": round(final_info["duration"], 2),
                    "output_resolution": out_res,
                    "worker_gpu": gpu_name,
                    "segments": len(segments),
                    "turbo_mode": turbo_mode,
                    "seed": seed,
                }
            finally:
                for p in staged_files:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass
                for p in segment_outputs:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass
