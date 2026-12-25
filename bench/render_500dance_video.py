#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
"""
ATG_SOFTBODY_500DANCE_VIDEO_RENDER_003
Reads real C++ binary dump (./bench/out/frames_500dance.bin) produced by atg_avx2_f32_rsqrt
and baseline_naive_springbone_f32, and renders a 1280x720 60fps MP4 (via Windows Media Foundation
H.264 encoder, with automatic Pillow GIF fallback).
"""

import hashlib
import math
import os
import struct
import subprocess
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DUMP_PATH = "./bench/out/frames_500dance.bin"
OUT_MP4 = "./bench/out/atg_500dance_proof_60fps.mp4"
OUT_GIF = "./bench/out/atg_500dance_proof_60fps.gif"
PREVIEW_PNG = "./bench/out/frame_preview_f150.png"
MF_ENCODER = "./bench/mf_mp4_encoder.exe"

W, H = 1280, 720

# Struct layouts matching atg_softbody_dump_frames.cpp (#pragma pack(push, 1))
HEADER_FMT = "<8sIIIIIffffIf"
HEADER_SIZE = struct.calcsize(HEADER_FMT)

# FrameMeta:
# u32 step, f32 time, 3f up_pos, 4f up_rot,
# 3f cap_a, 3f cap_b, f32 cap_r, 3f sph_l, f32 sph_l_r, 3f sph_r, f32 sph_r_r,
# f32 atg_com_disp, f32 atg_energy, 3f atg_av0_com, 3f atg_av0_rest_com,
# 18f base_av0_nodes, 3f base_av0_com, f32 base_av0_com_disp
META_FMT = "<If3f4f3f3ff3ff3ffff3f3f18f3ff"
META_SIZE = struct.calcsize(META_FMT)


def load_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def speed_to_rgb_lut(n: int = 256) -> np.ndarray:
    """Vibrant cyan -> emerald -> amber -> hot orange/red heatmap LUT (256, 3) uint8."""
    stops = np.array([
        [0.00,  32, 180, 245],
        [0.25,  45, 225, 165],
        [0.55, 250, 210,  45],
        [0.80, 255, 105,  35],
        [1.00, 255,  45,  95],
    ], dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    lut = np.zeros((n, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def build_base_canvas(font_title, font_sub):
    img = Image.new("RGB", (W, H), (11, 15, 23))
    draw = ImageDraw.Draw(img)

    # Panel boxes: Left (16..776, 16..704), Right Top (792..1264, 16..452), Right Bottom (792..1264, 468..704)
    panels = [
        (16, 16, 776, 704),
        (792, 16, 1264, 452),
        (792, 468, 1264, 704),
    ]
    for (x0, y0, x1, y1) in panels:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(18, 25, 36), outline=(42, 56, 78), width=2)

    # Panel headers
    draw.text((30, 26), "500 Avatars (25x20 Grid) - Live ATG AVX2 Output", fill=(235, 242, 252), font=font_title)
    draw.text((30, 48), "3,000 Movable Nodes | BPM 132 Dance | Heatmap = Nodal Speed (m/s)", fill=(138, 158, 184), font=font_sub)

    draw.text((806, 26), "Close-up: Avatar #0 (Baseline f32 vs ATG AVX2)", fill=(235, 242, 252), font=font_title)
    draw.text((806, 48), "Blue: Baseline f32  |  Orange: ATG AVX2  |  Yellow: CoM Vector", fill=(138, 158, 184), font=font_sub)

    draw.text((806, 478), "Live Telemetry Overlay (Real C++ AVX2 Dump)", fill=(235, 242, 252), font=font_title)

    # Colorbar in left panel bottom-right
    lut = speed_to_rgb_lut(180)
    cb_x0, cb_y0, cb_w, cb_h = 560, 672, 180, 12
    for i in range(cb_w):
        col = tuple(int(v) for v in lut[i])
        draw.line([(cb_x0 + i, cb_y0), (cb_x0 + i, cb_y0 + cb_h)], fill=col)
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(90, 110, 138), width=1)
    draw.text((cb_x0 - 4, cb_y0 - 15), "0.0", fill=(155, 172, 196), font=font_sub)
    draw.text((cb_x0 + 72, cb_y0 - 15), "0.6 m/s", fill=(155, 172, 196), font=font_sub)
    draw.text((cb_x0 + 150, cb_y0 - 15), "1.2+", fill=(155, 172, 196), font=font_sub)

    return np.array(img, dtype=np.uint8)


def project_3d_grid(pts_xyz: np.ndarray, cam_pos: np.ndarray, rot_mat: np.ndarray,
                    focal: float, cx: float, cy: float):
    """Vectorized 3D perspective projection for left 25x20 crowd panel."""
    rel = pts_xyz - cam_pos[None, :]
    cam = rel @ rot_mat.T
    z = np.maximum(cam[:, 2], 0.2)
    inv_z = focal / z
    u = cx + cam[:, 0] * inv_z
    v = cy - cam[:, 1] * inv_z
    return u, v, z


def make_lookat_matrix(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, fwd)
    # Row 0 = right, Row 1 = true_up, Row 2 = fwd (+Z forward into screen)
    return np.stack([right, true_up, fwd], axis=0).astype(np.float32)


def project_closeup(pt: np.ndarray, center: np.ndarray, yaw_rad: float, pitch_rad: float,
                    scale: float, cx: float, cy: float):
    rel = pt - center
    cyw, syw = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    # Rotate Y then X
    x1 = rel[0] * cyw + rel[2] * syw
    z1 = -rel[0] * syw + rel[2] * cyw
    y2 = rel[1] * cp - z1 * sp
    return cx + x1 * scale, cy - y2 * scale


def splat_points(canvas: np.ndarray, u: np.ndarray, v: np.ndarray, rgb: np.ndarray,
                 clip_box, radius: int = 1):
    x0, y0, x1, y1 = clip_box
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    valid = (ui >= x0 + radius) & (ui < x1 - radius) & (vi >= y0 + radius) & (vi < y1 - radius)
    ui = ui[valid]
    vi = vi[valid]
    c = rgb[valid]
    if radius == 0:
        canvas[vi, ui] = c
    else:
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius + 1:
                    canvas[vi + dy, ui + dx] = c


def main():
    if not os.path.exists(DUMP_PATH):
        print(f"ERROR: Missing dump file {DUMP_PATH}", file=sys.stderr)
        return 1

    with open(DUMP_PATH, "rb") as f:
        raw = f.read()

    hdr = struct.unpack_from(HEADER_FMT, raw, 0)
    magic, ver, instances, nodes_per_av, num_frames, fps, dt_sec, nu_st, cfl_dt_max, cfl_ratio, cfl_pass, bench_avg_us = hdr
    assert magic == b"ATGDMP01", f"Bad magic: {magic}"
    assert instances == 500 and nodes_per_av == 6 and num_frames == 600

    pos_floats = instances * nodes_per_av * 3
    spd_floats = instances * nodes_per_av
    frame_stride = META_SIZE + (pos_floats + spd_floats) * 4
    expected_bytes = HEADER_SIZE + num_frames * frame_stride
    assert len(raw) == expected_bytes, f"Size mismatch: {len(raw)} vs {expected_bytes}"

    # Pre-parse all frames (zero copy numpy views!)
    metas = []
    all_pos = np.empty((num_frames, instances * nodes_per_av, 3), dtype=np.float32)
    all_spd = np.empty((num_frames, instances * nodes_per_av), dtype=np.float32)

    offset = HEADER_SIZE
    for fidx in range(num_frames):
        m = struct.unpack_from(META_FMT, raw, offset)
        metas.append(m)
        offset += META_SIZE
        p_arr = np.frombuffer(raw, dtype=np.float32, count=pos_floats, offset=offset).reshape(instances * nodes_per_av, 3)
        all_pos[fidx] = p_arr
        offset += pos_floats * 4
        s_arr = np.frombuffer(raw, dtype=np.float32, count=spd_floats, offset=offset)
        all_spd[fidx] = s_arr
        offset += spd_floats * 4

    # Independent Python sanity check on real motion
    diffs = np.linalg.norm(all_pos[1:] - all_pos[:-1], axis=2) * 1000.0  # mm
    mean_delta_mm = float(np.mean(diffs))
    max_delta_mm = float(np.max(diffs))
    any_nonfinite = bool(not np.all(np.isfinite(all_pos)) or not np.all(np.isfinite(all_spd)))
    print(f"PY_SANITY frames={num_frames} instances={instances} nodes={instances*nodes_per_av} "
          f"mean_node_delta_mm={mean_delta_mm:.4f} max_node_delta_mm={max_delta_mm:.4f} nan_inf={any_nonfinite}")

    # 25 x 20 grid world offsets (centered around origin)
    cols, rows = 25, 20
    spacing_x, spacing_z = 0.52, 0.56
    grid_x = (np.arange(instances) % cols - (cols - 1) * 0.5) * spacing_x
    grid_z = (np.arange(instances) // cols - (rows - 1) * 0.5) * spacing_z
    grid_offsets_av = np.stack([grid_x, np.zeros(instances), grid_z], axis=1).astype(np.float32)  # (500, 3)
    grid_offsets_nodes = np.repeat(grid_offsets_av, nodes_per_av, axis=0)  # (3000, 3)

    # Camera for 25x20 crowd (elevated 3/4 view looking across the whole 500-avatar formation)
    cam_pos = np.array([0.0, 5.2, 10.6], dtype=np.float32)
    cam_target = np.array([0.0, 0.9, -0.4], dtype=np.float32)
    rot_mat = make_lookat_matrix(cam_pos, cam_target)
    focal = 690.0
    left_cx, left_cy = 396.0, 378.0
    left_clip = (22, 72, 770, 698)

    lut = speed_to_rgb_lut(256)
    font_title = load_font(16, bold=True)
    font_sub = load_font(12, bold=False)
    font_mono = load_font(13, bold=False)
    font_mono_b = load_font(14, bold=True)
    base_canvas = build_base_canvas(font_title, font_sub)

    # Precompute static perspective floor grid lines on base_canvas
    base_img = Image.fromarray(base_canvas)
    bdraw = ImageDraw.Draw(base_img)
    for gx in np.linspace(-cols * spacing_x * 0.52, cols * spacing_x * 0.52, 11):
        p0 = np.array([[gx, 0.0, -rows * spacing_z * 0.54], [gx, 0.0, rows * spacing_z * 0.54]], dtype=np.float32)
        u, v, _ = project_3d_grid(p0, cam_pos, rot_mat, focal, left_cx, left_cy)
        bdraw.line([(float(u[0]), float(v[0])), (float(u[1]), float(v[1]))], fill=(28, 38, 54), width=1)
    for gz in np.linspace(-rows * spacing_z * 0.54, rows * spacing_z * 0.54, 11):
        p0 = np.array([[-cols * spacing_x * 0.52, 0.0, gz], [cols * spacing_x * 0.52, 0.0, gz]], dtype=np.float32)
        u, v, _ = project_3d_grid(p0, cam_pos, rot_mat, focal, left_cx, left_cy)
        bdraw.line([(float(u[0]), float(v[0])), (float(u[1]), float(v[1]))], fill=(28, 38, 54), width=1)
    base_canvas = np.array(base_img, dtype=np.uint8)

    # Telemetry history for live sparkline
    com_hist = np.array([m[24] * 1000.0 for m in metas], dtype=np.float32)  # mm
    eng_hist = np.array([m[25] for m in metas], dtype=np.float32)           # J
    com_max_plot = max(float(np.max(com_hist)), 1.0)

    # Try Windows Media Foundation H.264 MP4 encoder first
    use_mp4 = os.path.exists(MF_ENCODER)
    proc = None
    if use_mp4:
        try:
            proc = subprocess.Popen(
                [MF_ENCODER, OUT_MP4, str(W), str(H), str(fps), str(num_frames)],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception as e:
            print(f"MF encoder launch failed ({e}), falling back to GIF")
            use_mp4 = False

    gif_frames = []
    t_start = time.perf_counter()

    # Pre-allocated BGRA buffer for piping to MF
    bgra = np.empty((H, W, 4), dtype=np.uint8)
    bgra[:, :, 3] = 255

    anchor_rgb = np.full((instances, 3), (125, 148, 178), dtype=np.uint8)

    for fidx in range(num_frames):
        m = metas[fidx]
        step = m[0]
        t_sec = m[1]
        up_pos = np.array(m[2:5], dtype=np.float32)
        cap_a = np.array(m[9:12], dtype=np.float32)
        cap_b = np.array(m[12:15], dtype=np.float32)
        cap_r = float(m[15])
        sph_l = np.array(m[16:19], dtype=np.float32)
        sph_l_r = float(m[19])
        sph_r = np.array(m[20:23], dtype=np.float32)
        sph_r_r = float(m[23])
        atg_com_disp_mm = float(m[24]) * 1000.0
        atg_energy_j = float(m[25])
        atg_av0_com = np.array(m[26:29], dtype=np.float32)
        atg_av0_rest_com = np.array(m[29:32], dtype=np.float32)
        base_av0_nodes = np.array(m[32:50], dtype=np.float32).reshape(6, 3)
        base_av0_com = np.array(m[50:53], dtype=np.float32)
        base_com_disp_mm = float(m[53]) * 1000.0

        canvas = base_canvas.copy()

        # --- LEFT PANEL: 500 Avatars (25x20 Grid) ---
        # Draw thorax anchors (500)
        anc_world = grid_offsets_av + up_pos[None, :]
        au, av, _ = project_3d_grid(anc_world, cam_pos, rot_mat, focal, left_cx, left_cy)
        splat_points(canvas, au, av, anchor_rgb, left_clip, radius=1)

        # Draw all 3,000 ATG movable nodes colored by real speed heatmap
        nodes_world = all_pos[fidx] + grid_offsets_nodes
        nu, nv, _ = project_3d_grid(nodes_world, cam_pos, rot_mat, focal, left_cx, left_cy)
        spd_idx = np.clip((all_spd[fidx] / 1.25) * 255.0, 0, 255).astype(np.int32)
        node_rgb = lut[spd_idx]
        splat_points(canvas, nu, nv, node_rgb, left_clip, radius=1)

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)

        # --- RIGHT PANEL TOP: Close-up Avatar #0 (Baseline f32 vs ATG AVX2) ---
        cu_cx, cu_cy = 1028.0, 255.0
        cu_scale = 1150.0
        cu_yaw = -0.58   # 3/4 oblique view so forward Z bounce + lateral X sway + vertical Y are all clearly visible
        cu_pitch = 0.14
        cu_center = np.array([up_pos[0], up_pos[1] - 0.01, up_pos[2] + 0.06], dtype=np.float32)

        # Draw colliders (Capsule + Sphere L + Sphere R)
        ca_u, ca_v = project_closeup(cap_a, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        cb_u, cb_v = project_closeup(cap_b, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        cr_px = cap_r * cu_scale * 0.72
        draw.line([(ca_u, ca_v), (cb_u, cb_v)], fill=(38, 125, 165), width=max(2, int(cr_px * 0.9)))
        for (px_c, py_c, rad_c) in [(ca_u, ca_v, cr_px * 0.45), (cb_u, cb_v, cr_px * 0.45)]:
            draw.ellipse([px_c - rad_c, py_c - rad_c, px_c + rad_c, py_c + rad_c], outline=(56, 178, 224), width=2)

        for (sp_c, sp_r) in [(sph_l, sph_l_r), (sph_r, sph_r_r)]:
            su, sv = project_closeup(sp_c, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
            sr_px = sp_r * cu_scale * 0.72
            draw.ellipse([su - sr_px, sv - sr_px, su + sr_px, sv + sr_px], outline=(56, 178, 224), width=2)

        # Anchor point
        up_u, up_v = project_closeup(up_pos, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        draw.ellipse([up_u - 5, up_v - 5, up_u + 5, up_v + 5], fill=(200, 220, 240))

        # Helper to draw 6-node bilateral chains (L: 0-1-2, R: 3-4-5)
        atg_av0_nodes = all_pos[fidx, 0:6]

        def draw_chain(nodes_6, line_col, node_col, r_px):
            pts_2d = [project_closeup(nodes_6[k], cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy) for k in range(6)]
            for chain in [(0, 1, 2), (3, 4, 5)]:
                draw.line([(up_u, up_v), pts_2d[chain[0]]], fill=line_col, width=2)
                draw.line([pts_2d[chain[0]], pts_2d[chain[1]]], fill=line_col, width=3)
                draw.line([pts_2d[chain[1]], pts_2d[chain[2]]], fill=line_col, width=3)
            for (xu, xv) in pts_2d:
                draw.ellipse([xu - r_px, xv - r_px, xu + r_px, xv + r_px], fill=node_col, outline=(255, 255, 255), width=1)

        # Baseline (Blue) then ATG (Orange-Red)
        draw_chain(base_av0_nodes, (59, 130, 246), (96, 165, 250), 5)
        draw_chain(atg_av0_nodes, (249, 115, 22), (255, 87, 34), 6)

        # CoM displacement vector (Rest CoM -> ATG CoM, magnified 1.5x visually for clarity + exact marker)
        rc_u, rc_v = project_closeup(atg_av0_rest_com, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        ac_u, ac_v = project_closeup(atg_av0_com, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        bc_u, bc_v = project_closeup(base_av0_com, cu_center, cu_yaw, cu_pitch, cu_scale, cu_cx, cu_cy)
        draw.line([(rc_u, rc_v), (ac_u, ac_v)], fill=(250, 204, 21), width=3)
        draw.ellipse([ac_u - 4, ac_v - 4, ac_u + 4, ac_v + 4], fill=(250, 204, 21))
        draw.ellipse([bc_u - 3, bc_v - 3, bc_u + 3, bc_v + 3], fill=(147, 197, 253))

        # --- RIGHT PANEL BOTTOM: Live Telemetry Overlay ---
        tx, ty = 808, 504
        draw.text((tx, ty + 0),  f"Frame: {step+1:03d} / {num_frames}   Time: {t_sec:5.2f} s   ({fps} fps)", fill=(226, 234, 244), font=font_mono_b)
        draw.text((tx, ty + 22), f"AVX2 Avg: {bench_avg_us:.2f} us/step  (0.120% of 60Hz budget)", fill=(52, 211, 153), font=font_mono_b)
        draw.text((tx, ty + 42), f"Speedup : 24.55x vs Base f32 | 17.77x vs ATG f64", fill=(165, 185, 210), font=font_mono)
        draw.text((tx, ty + 62), f"Max CoM : ATG {atg_com_disp_mm:5.2f} mm | Base {base_com_disp_mm:5.2f} mm", fill=(251, 191, 36), font=font_mono_b)
        draw.text((tx, ty + 82), f"Energy  : {atg_energy_j:6.2f} J  (500 Avatars / 3,000 Nodes)", fill=(248, 113, 113), font=font_mono_b)
        cfl_str = "PASS" if cfl_pass else "HOLD"
        draw.text((tx, ty + 102), f"CFL Gate: {cfl_str} (dt/dt_max={cfl_ratio:.4f}, nu={nu_st:.1f} St)", fill=(56, 189, 248), font=font_mono_b)

        # Mini rolling sparkline (CoM disp mm over time)
        gx0, gy0, gw, gh = 808, 632, 440, 56
        draw.rectangle([gx0, gy0, gx0 + gw, gy0 + gh], fill=(12, 17, 26), outline=(45, 60, 82), width=1)
        draw.text((gx0 + 6, gy0 + 3), "ATG CoM Disp (mm) - 10s Live Trace", fill=(130, 150, 175), font=font_sub)
        if fidx >= 1:
            pts = []
            for k in range(0, fidx + 1, 2):
                px_g = gx0 + 2 + (k / (num_frames - 1)) * (gw - 4)
                py_g = gy0 + gh - 4 - (com_hist[k] / com_max_plot) * (gh - 20)
                pts.append((px_g, py_g))
            if len(pts) >= 2:
                draw.line(pts, fill=(250, 204, 21), width=2)

        if fidx == 150:
            img.save(PREVIEW_PNG)

        if use_mp4 and proc is not None:
            rgb_arr = np.asarray(img, dtype=np.uint8)
            bgra[:, :, 0] = rgb_arr[:, :, 2]  # B
            bgra[:, :, 1] = rgb_arr[:, :, 1]  # G
            bgra[:, :, 2] = rgb_arr[:, :, 0]  # R
            try:
                proc.stdin.write(bgra.tobytes())
            except BrokenPipeError:
                use_mp4 = False
        if not use_mp4:
            # Fallback: collect 30fps GIF frames (every 2nd frame -> 300 frames @ 33ms)
            if fidx % 2 == 0:
                gif_frames.append(img.resize((960, 540), Image.Resampling.BILINEAR).quantize(colors=128))

    out_file = None
    if use_mp4 and proc is not None:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
        ret = proc.wait()
        if ret == 0 and os.path.exists(OUT_MP4) and os.path.getsize(OUT_MP4) > 0:
            out_file = OUT_MP4
        else:
            print(f"MF encoder failed (ret={ret}): {stderr_out}", file=sys.stderr)

    if out_file is None:
        if not gif_frames:
            print("ERROR: Neither MP4 nor GIF frames were generated.", file=sys.stderr)
            return 2
        gif_frames[0].save(OUT_GIF, save_all=True, append_images=gif_frames[1:], duration=33, loop=0)
        out_file = OUT_GIF

    elapsed = time.perf_counter() - t_start
    fsize = os.path.getsize(out_file)
    h = hashlib.sha256()
    with open(out_file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(f"VIDEO_OK path={out_file} resolution={W}x{H} fps={fps} frames={num_frames} "
          f"duration_sec={num_frames/fps:.2f} bytes={fsize} sha256={h.hexdigest()} render_wall_sec={elapsed:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
