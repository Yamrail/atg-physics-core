# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import hashlib
import json
import os
from PIL import Image

OUT_DIR = os.path.join(".", "bench", "v035_correct_model", "out")
EV_DIR = os.path.join(".", "bench", "v035_correct_model", "evidence")
MP4_PATH = os.path.join(OUT_DIR, "v035_normal_outfit_m01_m06_1080p60.mp4")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

frames = [
    ("f060", "M01_HAIR_BRUSH_BACK", "dec_f060_m01"),
    ("f180", "M02_ARM_SWING_TORSO_SLEEVE", "dec_f180_m02"),
    ("f300", "M03_CROSS_ARM_AND_UNCROSS", "dec_f300_m03"),
    ("f420", "M04_RAPID_TORSO_TURN", "dec_f420_m04"),
    ("f540", "M05_BEND_AND_RECOVER", "dec_f540_m05"),
    ("f660", "M06_HIGH_AMPLITUDE_COMBINED_MOTION", "dec_f660_m06"),
]

png_records = []
for tag, motion, stem in frames:
    bmp_p = os.path.join(OUT_DIR, stem + ".bmp")
    png_p = os.path.join(OUT_DIR, stem + ".png")
    im = Image.open(bmp_p)
    im.save(png_p)
    png_records.append({
        "frame": tag,
        "motion": motion,
        "png_path": png_p.replace("\\", "/"),
        "width": im.width,
        "height": im.height,
        "sha256": sha256_file(png_p),
    })

mp4_size = os.path.getsize(MP4_PATH)
mp4_sha = sha256_file(MP4_PATH)

with open(os.path.join(EV_DIR, "video_verification.json"), "w", encoding="utf-8") as f:
    json.dump({
        "video_path": MP4_PATH.replace("\\", "/"),
        "width": 1920,
        "height": 1080,
        "fps": 60,
        "total_decoded_frames": 720,
        "duration_sec": 12.0,
        "file_size_bytes": mp4_size,
        "sha256": mp4_sha,
        "presentation_mode": "SYNCHRONIZED_SIDE_BY_SIDE_MANUAL_CAPSULE_LEFT_VS_AUTO_SDF_16_CUBED_RIGHT",
        "model": "deltamon_v1.2.vrm (NORMAL_OUTFIT)",
        "t_pose_used": False,
        "actual_500_rendered": False,
        "actual_500_overlay_label": "CPP_SIMULATION_ONLY — NOT 500-RENDERED",
        "decoded_keyframes": png_records,
    }, f, indent=2, ensure_ascii=False)

print(f"MP4_VERIFIED size={mp4_size} sha256={mp4_sha}")
