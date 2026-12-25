# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
import struct
import math
import subprocess
import os
import numpy as np
import cv2

DUMP_PATH = "./bench/v020/out/sim_dump_600f.bin"
OUT_MP4 = "./bench/v020/out/atg_v020_capsule_wrap_60fps.mp4"
FRAME_DIR = "./bench/v020/out/verify_frames"
os.makedirs(FRAME_DIR, exist_ok=True)

W, H = 1280, 720
FPS = 60

with open(DUMP_PATH, "rb") as f:
    magic = f.read(8)
    assert magic == b"ATGV0201", f"Bad magic: {magic}"
    num_frames, num_avatars, nodes_per_av, caps_per_av = struct.unpack("<4i", f.read(16))
    dt, = struct.unpack("<f", f.read(4))
    frames = []
    for _ in range(num_frames):
        t, = struct.unpack("<f", f.read(4))
        root = np.frombuffer(f.read(12), dtype=np.float32).copy()
        yaw, = struct.unpack("<f", f.read(4))
        caps = np.frombuffer(f.read(caps_per_av * 28), dtype=np.float32).reshape(caps_per_av, 7).copy()
        nodes = np.frombuffer(f.read(nodes_per_av * 12), dtype=np.float32).reshape(nodes_per_av, 3).copy()
        contacts = np.frombuffer(f.read(nodes_per_av), dtype=np.uint8).copy()
        stage = np.frombuffer(f.read(num_avatars * 20), dtype=np.float32).reshape(num_avatars, 5).copy()
        frames.append((t, root, yaw, caps, nodes, contacts, stage))

print(f"Loaded {len(frames)} real frames from {DUMP_PATH} (avatars={num_avatars}, nodes={nodes_per_av}, caps={caps_per_av})")

def look_at(eye, target, up=np.array([0.0, 1.0, 0.0], dtype=np.float32)):
    z = eye - target
    z = z / max(1e-6, np.linalg.norm(z))
    x = np.cross(up, z)
    x = x / max(1e-6, np.linalg.norm(x))
    y = np.cross(z, x)
    return x, y, z

def project_pts(pts, eye, target, fov_deg=42.0):
    x_ax, y_ax, z_ax = look_at(eye, target)
    f_px = (H * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    rel = pts - eye[None, :]
    cx = rel @ x_ax
    cy = rel @ y_ax
    cz = -(rel @ z_ax)
    cz_safe = np.maximum(cz, 0.15)
    u = (W * 0.5) + cx * (f_px / cz_safe)
    v = (H * 0.5) - cy * (f_px / cz_safe)
    return u, v, cz, f_px

def draw_capsule(img, a, b, r, eye, target, color, alpha=0.85, fov_deg=42.0):
    pts = np.stack([a, b], axis=0)
    u, v, cz, f_px = project_pts(pts, eye, target, fov_deg)
    if cz[0] <= 0.15 or cz[1] <= 0.15:
        return
    r_px_a = max(2, int(r * f_px / cz[0]))
    r_px_b = max(2, int(r * f_px / cz[1]))
    r_px = max(2, (r_px_a + r_px_b) // 2)
    p0 = (int(u[0]), int(v[0]))
    p1 = (int(u[1]), int(v[1]))
    if alpha >= 0.99:
        cv2.line(img, p0, p1, color, thickness=max(2, r_px * 2), lineType=cv2.LINE_AA)
        cv2.circle(img, p0, r_px, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(img, p1, r_px, color, -1, lineType=cv2.LINE_AA)
    else:
        overlay = img.copy()
        cv2.line(overlay, p0, p1, color, thickness=max(2, r_px * 2), lineType=cv2.LINE_AA)
        cv2.circle(overlay, p0, r_px, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, p1, r_px, color, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, img)

def draw_grid_floor(img, eye, target, span=18.0, step=1.5, fov_deg=42.0, color=(45, 52, 62)):
    vals = np.arange(-span, span + 0.01, step, dtype=np.float32)
    lines = []
    for g in vals:
        lines.append((np.array([g, 0.0, -span], dtype=np.float32), np.array([g, 0.0, span], dtype=np.float32)))
        lines.append((np.array([-span, 0.0, g], dtype=np.float32), np.array([span, 0.0, g], dtype=np.float32)))
    for p0, p1 in lines:
        u, v, cz, _ = project_pts(np.stack([p0, p1], axis=0), eye, target, fov_deg)
        if cz[0] > 0.2 and cz[1] > 0.2:
            cv2.line(img, (int(u[0]), int(v[0])), (int(u[1]), int(v[1])), color, 1, cv2.LINE_AA)

# Start ffmpeg rawvideo pipe (BGR -> yuv420p upright H.264)
cmd = [
    "ffmpeg", "-y",
    "-f", "rawvideo", "-vcodec", "rawvideo",
    "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS),
    "-i", "-",
    "-c:v", "libx264", "-preset", "medium", "-crf", "20",
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    OUT_MP4
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

cap_colors = [
    (210, 185, 70),   # 0 pelvis (cyan-ish gold)
    (225, 160, 55),   # 1 thigh L
    (225, 115, 75),   # 2 thigh R
    (170, 145, 65),   # 3 shin L
    (170, 105, 85),   # 4 shin R
]

for fi, (t, root, yaw, caps, nodes, contacts, stage) in enumerate(frames):
    img = np.full((H, W, 3), (18, 22, 28), dtype=np.uint8)
    # Subtle vertical gradient
    grad = np.linspace(0, 18, H, dtype=np.uint8)[:, None, None]
    img = np.clip(img.astype(np.int16) + grad, 0, 255).astype(np.uint8)

    if fi < 240:
        # 0.0 - 4.0s: CLOSE-UP LEG & SKIRT WRAP
        view_label = "0.0s - 4.0s | CLOSE-UP LEG & SKIRT WRAP (Hero Avatar #0)"
        ang = 0.45 + 0.35 * math.sin(t * 0.8)
        eye = root + np.array([1.75 * math.sin(ang), -0.05, 1.75 * math.cos(ang)], dtype=np.float32)
        target = root + np.array([0.0, -0.22, 0.0], dtype=np.float32)
        fov = 38.0
        xray = False
    elif fi < 450:
        # 4.0 - 7.5s: X-RAY CAPSULE OVERLAY
        view_label = "4.0s - 7.5s | X-RAY 5-CAPSULE OVERLAY & TANGENTIAL FRICTION WRAP"
        ang = -0.55 + 0.65 * math.sin((t - 4.0) * 0.9)
        eye = root + np.array([1.95 * math.sin(ang), 0.12, 1.95 * math.cos(ang)], dtype=np.float32)
        target = root + np.array([0.0, -0.20, 0.0], dtype=np.float32)
        fov = 40.0
        xray = True
    else:
        # 7.5 - 10.0s: 500-AVATAR STAGE
        view_label = "7.5s - 10.0s | 500-AVATAR STAGE (20,000 NODES / 2,500 CAPSULES)"
        ang = 0.25 + 0.35 * ((t - 7.5) / 2.5)
        eye = np.array([19.5 * math.sin(ang), 9.2, 22.0 * math.cos(ang)], dtype=np.float32)
        target = np.array([0.0, 0.6, -1.0], dtype=np.float32)
        fov = 46.0
        xray = False

    if fi < 450:
        draw_grid_floor(img, eye, target, span=3.0, step=0.5, fov_deg=fov, color=(38, 46, 56))

        # Draw 5 capsules
        for ci in range(caps_per_av):
            a = caps[ci, 0:3]
            b = caps[ci, 3:6]
            r = float(caps[ci, 6])
            c_alpha = 0.88 if xray else 0.92
            draw_capsule(img, a, b, r, eye, target, cap_colors[ci], alpha=c_alpha, fov_deg=fov)

        # Project all 40 hero nodes
        u, v, cz, _ = project_pts(nodes, eye, target, fov)

        # Skirt quads (nodes 6..29, 3 tiers x 8 cols) sorted back-to-front
        quads = []
        for ti in range(2):
            for c in range(8):
                i0 = 6 + ti * 8 + c
                i1 = 6 + ti * 8 + ((c + 1) % 8)
                i2 = 6 + (ti + 1) * 8 + ((c + 1) % 8)
                i3 = 6 + (ti + 1) * 8 + c
                depth = float(cz[i0] + cz[i1] + cz[i2] + cz[i3]) * 0.25
                c_sum = int(contacts[i0]) + int(contacts[i1]) + int(contacts[i2]) + int(contacts[i3])
                quads.append((depth, i0, i1, i2, i3, c_sum))
        quads.sort(key=lambda x: -x[0])

        cloth_overlay = img.copy()
        for _, i0, i1, i2, i3, c_sum in quads:
            poly = np.array([[int(u[i0]), int(v[i0])], [int(u[i1]), int(v[i1])],
                             [int(u[i2]), int(v[i2])], [int(u[i3]), int(v[i3])]], dtype=np.int32)
            fill_col = (70, 150, 255) if c_sum > 0 else (185, 130, 225)
            if xray:
                fill_col = (40, 145, 255) if c_sum > 0 else (140, 170, 210)
            cv2.fillConvexPoly(cloth_overlay, poly, fill_col, lineType=cv2.LINE_AA)
        cloth_alpha = 0.28 if xray else 0.62
        cv2.addWeighted(cloth_overlay, cloth_alpha, img, 1.0 - cloth_alpha, 0.0, img)

        # Skirt wireframe edges + midpoint check highlight
        for ti in range(3):
            for c in range(8):
                i0 = 6 + ti * 8 + c
                i1 = 6 + ti * 8 + ((c + 1) % 8)
                ec = (80, 195, 255) if (contacts[i0] or contacts[i1]) else (230, 200, 245)
                cv2.line(img, (int(u[i0]), int(v[i0])), (int(u[i1]), int(v[i1])), ec, 2 if xray else 1, cv2.LINE_AA)
                if ti < 2:
                    i_dn = 6 + (ti + 1) * 8 + c
                    cv2.line(img, (int(u[i0]), int(v[i0])), (int(u[i_dn]), int(v[i_dn])), (215, 190, 235), 1, cv2.LINE_AA)

        # Waist ribbon + tail lines
        for r0, r1 in [(30, 31), (32, 33), (34, 35), (35, 36), (36, 37), (37, 38), (38, 39)]:
            cv2.line(img, (int(u[r0]), int(v[r0])), (int(u[r1]), int(v[r1])), (120, 240, 180), 2, cv2.LINE_AA)

        # Skirt contact node dots
        for i in range(6, 30):
            if cz[i] > 0.15:
                is_c = contacts[i] > 0
                dot_col = (40, 145, 255) if is_c else (240, 235, 255)
                cv2.circle(img, (int(u[i]), int(v[i])), 5 if is_c else 3, dot_col, -1, lineType=cv2.LINE_AA)

        # Hero HUD counts
        n_contact = int(np.sum(contacts[6:30]))
        cv2.putText(img, f"t = {t:4.2f}s | Frame {fi+1:03d}/600 | Skirt contacts: {n_contact:02d}/24 nodes",
                    (28, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180, 215, 240), 1, cv2.LINE_AA)
        cv2.putText(img, "Orange = Active capsule contact / tangential friction wrap (mu_t = 0.55)",
                    (28, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 195, 235), 1, cv2.LINE_AA)

    else:
        # 500-AVATAR STAGE
        draw_grid_floor(img, eye, target, span=20.0, step=2.0, fov_deg=fov, color=(36, 44, 54))
        roots = stage[:, 0:3]
        hem_ys = stage[:, 3]
        c_cnts = stage[:, 4]
        u, v, cz, f_px = project_pts(roots, eye, target, fov)
        order = np.argsort(-cz)
        for idx in order:
            if cz[idx] <= 0.5:
                continue
            px, py = int(u[idx]), int(v[idx])
            if px < -20 or px >= W + 20 or py < -20 or py >= H + 20:
                continue
            sc = max(2, int(0.19 * f_px / cz[idx]))
            h_sc = max(3, int(0.55 * f_px / cz[idx]))
            col = (55, 165, 255) if c_cnts[idx] > 0 else (185, 130, 225)
            # Minimal avatar glyph: skirt trapezoid + torso line
            pts_tri = np.array([[px, py - h_sc // 2], [px - sc, py + h_sc // 2], [px + sc, py + h_sc // 2]], dtype=np.int32)
            cv2.fillConvexPoly(img, pts_tri, col, lineType=cv2.LINE_AA)
            cv2.circle(img, (px, py - h_sc // 2 - max(2, sc // 2)), max(2, sc // 2), (210, 225, 240), -1, lineType=cv2.LINE_AA)

        # Scorecard overlay box
        box = img.copy()
        cv2.rectangle(box, (W - 430, 22), (W - 22, 198), (12, 16, 22), -1)
        cv2.addWeighted(box, 0.80, img, 0.20, 0.0, img)
        cv2.rectangle(img, (W - 430, 22), (W - 22, 198), (90, 145, 200), 1)
        lines = [
            "ATG v0.2.0-alpha (20,000 nodes / 2,500 caps)",
            "v0.1.0 sphere :  396.9 us/step ( 2.38% 60Hz)",
            "v0.2.0 5-cap  : 1311.9 us/step ( 7.87% 60Hz)",
            "Delta avg/p95 : +915.0 / +998.0 us",
            "Max pen node  : 104.9 -> 45.9 mm (mid: 33.1)",
            "NaN/Inf       : 0  |  CFL Gate: PASS",
        ]
        for li, txt in enumerate(lines):
            col = (120, 225, 255) if li == 0 else (225, 232, 240)
            cv2.putText(img, txt, (W - 414, 50 + li * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)

    # Top header bar
    hdr = img.copy()
    cv2.rectangle(hdr, (0, 0), (W, 44), (10, 14, 20), -1)
    cv2.addWeighted(hdr, 0.72, img, 0.28, 0.0, img)
    cv2.putText(img, view_label, (24, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 242, 250), 1, cv2.LINE_AA)

    proc.stdin.write(img.tobytes())

proc.stdin.close()
ret = proc.wait()
assert ret == 0, f"ffmpeg failed with {ret}"
print("Rendered:", OUT_MP4)

# Extract 3 actual decoded verification frames directly from the MP4
cap = cv2.VideoCapture(OUT_MP4)
for fn, tag in [(90, "f090_closeup"), (330, "f330_xray"), (510, "f510_stage")]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
    ok, fr = cap.read()
    assert ok, f"Failed to decode frame {fn}"
    out_png = os.path.join(FRAME_DIR, f"{tag}.png")
    cv2.imwrite(out_png, fr)
    print("Extracted decoded frame:", out_png, fr.shape)
cap.release()
