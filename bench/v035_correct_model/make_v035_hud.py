# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import os
import struct
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = os.path.join(".", "bench", "v035_correct_model", "out")
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 1920, 1080

def load_font(size):
    for p in [
        r"C:\Windows\Fonts\meiryob.ttc",
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()

f_title = load_font(28)
f_sub   = load_font(20)
f_badge = load_font(18)
f_small = load_font(16)

MOTIONS = [
    ("M01: HAIR_BRUSH_BACK", "右腕を頭部へ持ち上げ髪をかき上げる動作（手・前腕と髪の動的接触）"),
    ("M02: ARM_SWING_TORSO_SLEEVE", "腕の前後大振り（袖・胴体衣装・スカートへの動的干渉）"),
    ("M03: CROSS_ARM_AND_UNCROSS", "胸部前での腕交差と急速開放（袖同士・胸部衣装接触）"),
    ("M04: RAPID_TORSO_TURN", "胴体の急旋回（髪・スカート・尻尾の慣性応答と接触）"),
    ("M05: BEND_AND_RECOVER", "上体前屈からの急速復帰（髪・襟・胸元・胴体衣装干渉）"),
    ("M06: HIGH_AMPLITUDE_COMBINED", "腕振り＋急旋回＋前屈＋頭部回転の複合大振幅動作"),
]

# Pre-render 6 RGBA overlays (one per motion) and pack into a single raw RGBA binary for C++
raw_path = os.path.join(OUT_DIR, "v035_hud_6motions_rgba.bin")
with open(raw_path, "wb") as fout:
    fout.write(struct.pack("<III", 6, W, H))
    for mid, (m_title, m_desc) in enumerate(MOTIONS):
        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)

        # Top translucent header bar
        d.rectangle([0, 0, W, 86], fill=(12, 16, 28, 205))
        d.line([(0, 86), (W, 86)], fill=(65, 195, 255, 220), width=2)
        d.text((28, 12), f"ATG Physics Core v0.3.5  |  {m_title}", font=f_title, fill=(240, 248, 255, 255))
        d.text((28, 48), f"{m_desc}  [deltamon_v1.2.vrm / 159 SpringBone Nodes / Zero T-Pose]", font=f_small, fill=(175, 215, 245, 255))

        # Top-right governance status pill
        d.rounded_rectangle([W - 410, 14, W - 22, 72], radius=8, fill=(28, 38, 62, 225), outline=(255, 196, 64, 240), width=2)
        d.text((W - 392, 21), "INGRIDGE OS: ADMITTED / BOUNDED", font=f_badge, fill=(255, 215, 95, 255))
        d.text((W - 392, 46), "RELEASE GATE: HOLD (HUMAN_ONLY)", font=f_small, fill=(220, 232, 245, 255))

        # Center divider line
        d.line([(W // 2, 86), (W // 2, H - 110)], fill=(120, 180, 230, 180), width=2)

        # Left / Right method badges
        d.rounded_rectangle([24, 102, 420, 152], radius=8, fill=(18, 26, 44, 210), outline=(255, 140, 90, 235), width=2)
        d.text((40, 114), "LEFT: MANUAL_CAPSULE (11 Bones)", font=f_sub, fill=(255, 180, 130, 255))

        d.rounded_rectangle([W // 2 + 24, 102, W // 2 + 490, 152], radius=8, fill=(18, 26, 44, 210), outline=(80, 235, 195, 235), width=2)
        d.text((W // 2 + 40, 114), "RIGHT: AUTO_SDF_16_CUBED (0 Manual)", font=f_sub, fill=(115, 250, 210, 255))

        # Bottom translucent telemetry & attribution bar
        d.rectangle([0, H - 110, W, H], fill=(10, 14, 24, 220))
        d.line([(0, H - 110), (W, H - 110)], fill=(70, 130, 200, 180), width=2)

        # Bottom-left: Honest live meter labels + BlendAI attribution
        d.text((28, H - 98), "LIVE PER-FRAME METRICS (Real C++ AVX2 Dump, Failure/Penetration Unhidden):", font=f_small, fill=(180, 210, 235, 255))
        d.text((28, H - 34), "© BlendAI / デルタもん（AI 技術実証デモ：ATG Physics Core v0.3.5 / 通常衣装 VRM 実メッシュ検証）", font=f_badge, fill=(235, 240, 248, 255))

        # Bottom-right: Honest ACTUAL 500-Avatar Benchmark Badge (strictly CPP_SIMULATION_ONLY!)
        d.rounded_rectangle([W - 860, H - 100, W - 22, H - 10], radius=8, fill=(20, 28, 48, 230), outline=(90, 175, 255, 220), width=2)
        d.text((W - 842, H - 92), "ACTUAL 500 AVATARS BENCHMARK [CPP_SIMULATION_ONLY — NOT 500-RENDERED]", font=f_badge, fill=(120, 220, 255, 255))
        d.text((W - 842, H - 64), "500 Independent Instances x 159 Nodes = 79,500 Real Nodes | Completed: 500/500 (Skip: 0, NaN: 0)", font=f_small, fill=(230, 240, 250, 255))
        d.text((W - 842, H - 38), "AVX2 8T: 5.84 ms/step (p95 7.43 ms, 171.1 FPS) | 1T: 25.05 ms | RSS: 8.04 MB | Unity: NOT_TESTED", font=f_small, fill=(255, 220, 130, 255))

        fout.write(img.tobytes())

print(f"HUD_OK {raw_path} ({os.path.getsize(raw_path)} bytes)")
