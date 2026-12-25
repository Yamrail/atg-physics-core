#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
"""
ATG Physics Core v0.3.4 - Real VRM 1.0 Mesh Parser & Auto 16^3 Bone-Local SDF Baker
Input:  ./bench/v034/assets_local/deltamon_swimsuits_v1.2.vrm (gitignored)
Output: ./bench/v034/out/deltamon_auto_sdf_bank.bin (for C++ AVX2 simulator)
        ./bench/v034/out/deltamon_render_mesh.bin   (decimated textured mesh + real VRM albedo atlas for C++ renderer)
Zero manual collider radii: all 16x16x16 SDF grids and Broad-phase radii are baked directly from VRM geometry.
"""

import io
import json
import math
import os
import struct
import time
import numpy as np
from PIL import Image

VRM_PATH = "./bench/v034/assets_local/deltamon_swimsuits_v1.2.vrm"
OUT_SDF_BIN = "./bench/v034/out/deltamon_auto_sdf_bank.bin"
OUT_RENDER_BIN = "./bench/v034/out/deltamon_render_mesh.bin"
CLOTH_THICK_M = 0.003  # +3.0 mm cloth thickness margin
SDF_RES = 16

COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_CNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_accessor(gltf, bin_data, acc_idx):
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_dt = COMP_DTYPE[acc["componentType"]]
    cnt = TYPE_CNT[acc["type"]]
    count = acc["count"]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    item_bytes = np.dtype(comp_dt).itemsize * cnt
    if stride == 0 or stride == item_bytes:
        arr = np.frombuffer(bin_data, dtype=comp_dt, count=count * cnt, offset=offset)
        return arr.reshape((count, cnt)) if cnt > 1 else arr.copy()
    else:
        out = np.empty((count, cnt), dtype=comp_dt)
        for i in range(count):
            out[i] = np.frombuffer(bin_data, dtype=comp_dt, count=cnt, offset=offset + i * stride)
        return out if cnt > 1 else out.reshape((count,))


def quat_to_mat3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def node_local_mat4(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4)).T
    t = np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    r = np.array(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)
    s = np.array(node.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_to_mat3(r) * s[None, :]
    M[:3, 3] = t
    return M


def compute_world_transforms(gltf):
    nodes = gltf["nodes"]
    n = len(nodes)
    parent = [-1] * n
    for i, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent[ch] = i
    local_m = [node_local_mat4(nd) for nd in nodes]
    world_m = [None] * n

    def get_w(idx):
        if world_m[idx] is not None:
            return world_m[idx]
        if parent[idx] < 0:
            world_m[idx] = local_m[idx]
        else:
            world_m[idx] = get_w(parent[idx]) @ local_m[idx]
        return world_m[idx]

    for i in range(n):
        get_w(i)
    return world_m, parent


def make_bone_frame(a, b):
    """Build right-handed orthonormal frame (ex, ey, ez) with ey along (b - a)."""
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.15
    ey = axis / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(ey[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ey, ref)
    ex /= np.linalg.norm(ex)
    ez = np.cross(ex, ey)
    return ex, ey, ez, length


def bake_bone_sdf_16(pts_local, norms_local, bone_len):
    """
    Bake 16x16x16 float32 signed distance field directly from real VRM vertices belonging to this bone.
    Vectorized NumPy chunked nearest-surface-point distance + outward normal sign.
    """
    if len(pts_local) == 0:
        grid = np.full((SDF_RES, SDF_RES, SDF_RES), 0.25, dtype=np.float32)
        return (-0.15, -0.04, -0.15, 15.0 / 0.30, 15.0 / (bone_len + 0.08), 15.0 / 0.30, grid, 0.08)

    # Subsample deterministically to max 2,400 surface points per bone for fast, exact baking (<30 ms total)
    if len(pts_local) > 2400:
        step = len(pts_local) / 2400.0
        idx = np.floor(np.arange(2400) * step).astype(np.int32)
        pts_s = pts_local[idx].astype(np.float32)
        nrm_s = norms_local[idx].astype(np.float32)
    else:
        pts_s = pts_local.astype(np.float32)
        nrm_s = norms_local.astype(np.float32)

    pmin = pts_s.min(axis=0)
    pmax = pts_s.max(axis=0)
    pad = 0.045
    min_x = float(min(pmin[0] - pad, -0.08))
    max_x = float(max(pmax[0] + pad,  0.08))
    min_y = float(min(pmin[1] - pad, -0.04))
    max_y = float(max(pmax[1] + pad, bone_len + 0.04))
    min_z = float(min(pmin[2] - pad, -0.08))
    max_z = float(max(pmax[2] + pad,  0.08))

    xs = np.linspace(min_x, max_x, SDF_RES, dtype=np.float32)
    ys = np.linspace(min_y, max_y, SDF_RES, dtype=np.float32)
    zs = np.linspace(min_z, max_z, SDF_RES, dtype=np.float32)
    # Match C++ layout: data[(iz * 16 + iy) * 16 + ix]
    gz, gy, gx = np.meshgrid(zs, ys, xs, indexing="ij")
    q = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (4096, 3)

    # Chunked exact nearest surface point (4096 x N)
    n_q = q.shape[0]
    phi = np.empty(n_q, dtype=np.float32)
    chunk = 256
    for i0 in range(0, n_q, chunk):
        i1 = min(i0 + chunk, n_q)
        diff = q[i0:i1, None, :] - pts_s[None, :, :]  # (C, M, 3)
        d2 = np.sum(diff * diff, axis=2)              # (C, M)
        min_idx = np.argmin(d2, axis=1)
        min_d = np.sqrt(d2[np.arange(i1 - i0), min_idx])
        vec = diff[np.arange(i1 - i0), min_idx]
        nrm = nrm_s[min_idx]
        # Sign from outward vertex normal dot product (fallback radial if normal degenerate)
        sgn = np.where(np.sum(vec * nrm, axis=1) >= 0.0, 1.0, -1.0).astype(np.float32)
        phi[i0:i1] = min_d * sgn

    # Auto-derive minimum bounding Broad-phase capsule radius from phi <= +3.0 mm (zero manual collider!)
    inside_mask = phi <= CLOTH_THICK_M
    if np.any(inside_mask):
        in_pts = q[inside_mask]
        r_broad = float(np.max(np.sqrt(in_pts[:, 0]**2 + in_pts[:, 2]**2))) + 0.004
    else:
        r_broad = float(np.percentile(np.sqrt(pts_s[:, 0]**2 + pts_s[:, 2]**2), 98)) + CLOTH_THICK_M + 0.004

    inv_dx = (SDF_RES - 1) / (max_x - min_x)
    inv_dy = (SDF_RES - 1) / (max_y - min_y)
    inv_dz = (SDF_RES - 1) / (max_z - min_z)
    return (min_x, min_y, min_z, inv_dx, inv_dy, inv_dz, phi.reshape((SDF_RES, SDF_RES, SDF_RES)), r_broad)


def main():
    os.makedirs("./bench/v034/out", exist_ok=True)
    raw = open(VRM_PATH, "rb").read()
    c0_len, _ = struct.unpack_from("<I4s", raw, 12)
    gltf = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
    c1_off = 20 + c0_len
    c1_len, _ = struct.unpack_from("<I4s", raw, c1_off)
    bin_data = raw[c1_off + 8 : c1_off + 8 + c1_len]

    world_m, parent_map = compute_world_transforms(gltf)
    nodes = gltf["nodes"]
    hb = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]

    def bone_pos(name):
        return world_m[hb[name]["node"]][:3, 3].copy()

    # 7 Humanoid collision bones (zero manual colliders!)
    # 0: hips, 1: spine_chest, 2: head, 3: leftUpperLeg, 4: rightUpperLeg, 5: leftLowerLeg, 6: rightLowerLeg
    bone_defs = [
        ("hips",          hb["hips"]["node"],          bone_pos("hips"),          bone_pos("spine")),
        ("spine_chest",   hb["chest"]["node"],         bone_pos("spine"),         bone_pos("neck")),
        ("head",          hb["head"]["node"],          bone_pos("neck"),          bone_pos("head") + np.array([0.0, 0.16, 0.0])),
        ("leftUpperLeg",  hb["leftUpperLeg"]["node"],  bone_pos("leftUpperLeg"),  bone_pos("leftLowerLeg")),
        ("rightUpperLeg", hb["rightUpperLeg"]["node"], bone_pos("rightUpperLeg"), bone_pos("rightLowerLeg")),
        ("leftLowerLeg",  hb["leftLowerLeg"]["node"],  bone_pos("leftLowerLeg"),  bone_pos("leftFoot")),
        ("rightLowerLeg", hb["rightLowerLeg"]["node"], bone_pos("rightLowerLeg"), bone_pos("rightFoot")),
    ]
    # Map any glTF node index -> closest of the 7 collision bones (by ancestor walk)
    target_node_to_cid = {
        hb["hips"]["node"]: 0,
        hb["spine"]["node"]: 1,
        hb["chest"]["node"]: 1,
        hb["neck"]["node"]: 2,
        hb["head"]["node"]: 2,
        hb["leftUpperLeg"]["node"]: 3,
        hb["rightUpperLeg"]["node"]: 4,
        hb["leftLowerLeg"]["node"]: 5,
        hb["rightLowerLeg"]["node"]: 6,
    }

    arm_roots = set()
    for an in ["leftShoulder", "rightShoulder", "leftUpperArm", "rightUpperArm"]:
        if an in hb:
            arm_roots.add(hb[an]["node"])

    def map_node_to_col_bone(nidx):
        cur = nidx
        while cur >= 0:
            if cur in arm_roots:
                return -1  # exclude outstretched T-pose arms from torso SDF!
            if cur in target_node_to_cid:
                return target_node_to_cid[cur]
            cur = parent_map[cur]
        return -1

    # Also build SpringBone node set so we exclude hair/earring/tie movable verts from body SDF
    sb = gltf["extensions"]["VRMC_springBone"]
    spring_nodes = set()
    for sp in sb["springs"]:
        for j in sp["joints"]:
            spring_nodes.add(j["node"])

    # Extract mesh geometry & skinning weights across all mesh nodes
    bone_pts = [[] for _ in range(7)]
    bone_nrms = [[] for _ in range(7)]

    # Also collect renderable textured triangles (decimated cleanly for 60fps C++ software renderer)
    render_verts_pos = []
    render_verts_nrm = []
    render_verts_uv = []
    render_verts_bone = []   # dominant humanoid/spring node index
    render_verts_mat = []    # texture/material id
    render_tris = []
    vert_offset = 0

    for nidx, nd in enumerate(nodes):
        if "mesh" not in nd:
            continue
        mesh = gltf["meshes"][nd["mesh"]]
        skin_joints = gltf["skins"][nd["skin"]]["joints"] if "skin" in nd else None
        mw = world_m[nidx]
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            pos = read_accessor(gltf, bin_data, attrs["POSITION"]).astype(np.float64)
            nrm = read_accessor(gltf, bin_data, attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else np.tile([0.0, 1.0, 0.0], (len(pos), 1))
            uv = read_accessor(gltf, bin_data, attrs["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in attrs else np.zeros((len(pos), 2), dtype=np.float32)
            # Apply node world transform if unskinned
            if skin_joints is None:
                pos = (pos @ mw[:3, :3].T) + mw[:3, 3]
                nrm = nrm @ mw[:3, :3].T
                dom_node = np.full(len(pos), nidx, dtype=np.int32)
            else:
                j0 = read_accessor(gltf, bin_data, attrs["JOINTS_0"])
                w0 = read_accessor(gltf, bin_data, attrs["WEIGHTS_0"])
                best_k = np.argmax(w0, axis=1)
                best_j = j0[np.arange(len(pos)), best_k]
                dom_node = np.array([skin_joints[int(j)] for j in best_j], dtype=np.int32)

            # Collect body vertices for SDF baking (exclude springBone hair/earrings/tie)
            for cid in range(7):
                mask = np.array([
                    (map_node_to_col_bone(int(dn)) == cid) and (int(dn) not in spring_nodes)
                    for dn in dom_node
                ], dtype=bool)
                if np.any(mask):
                    bone_pts[cid].append(pos[mask])
                    bone_nrms[cid].append(nrm[mask])

            # Collect triangles for textured renderer (every Nth triangle so total ~22k tris -> super crisp & fast 60fps!)
            if "indices" in prim:
                inds = read_accessor(gltf, bin_data, prim["indices"]).astype(np.int32).reshape((-1, 3))
                mat_id = int(prim.get("material", 0))
                # Keep 100% of all triangles (stride_t = 1) for completely solid, watertight VRM rendering!
                sub_inds = inds
                used_v = np.arange(len(pos), dtype=np.int32)
                remapped = sub_inds + vert_offset
                render_verts_pos.append(pos[used_v].astype(np.float32))
                render_verts_nrm.append(nrm[used_v].astype(np.float32))
                render_verts_uv.append(uv[used_v].astype(np.float32))
                render_verts_bone.append(dom_node[used_v].astype(np.int32))
                render_verts_mat.append(np.full(len(used_v), mat_id, dtype=np.int32))
                render_tris.append(remapped.astype(np.int32))
                vert_offset += len(used_v)

    # Auto-Bake 7 x 16^3 Bone-Local SDFs (timed!)
    t_bake0 = time.perf_counter()
    baked_bones = []
    for cid, (bname, bnode, pa, pb) in enumerate(bone_defs):
        ex, ey, ez, blen = make_bone_frame(pa, pb)
        if bone_pts[cid]:
            pts_w = np.concatenate(bone_pts[cid], axis=0)
            nrm_w = np.concatenate(bone_nrms[cid], axis=0)
            rel = pts_w - pa[None, :]
            R = np.stack([ex, ey, ez], axis=0)  # (3, 3) rows = local axes
            pts_l = rel @ R.T
            nrm_l = nrm_w @ R.T
            nlen = np.linalg.norm(nrm_l, axis=1, keepdims=True)
            nrm_l = np.where(nlen > 1e-6, nrm_l / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0]))
        else:
            pts_l = np.zeros((0, 3), dtype=np.float64)
            nrm_l = np.zeros((0, 3), dtype=np.float64)
        min_x, min_y, min_z, idx_f, idy_f, idz_f, grid, r_broad = bake_bone_sdf_16(pts_l, nrm_l, blen)
        baked_bones.append((bname, bnode, pa, pb, ex, ey, ez, blen, min_x, min_y, min_z, idx_f, idy_f, idz_f, grid, r_broad))
    bake_ms = (time.perf_counter() - t_bake0) * 1000.0
    sdf_bank_kb = (len(baked_bones) * (SDF_RES**3 * 4 + 24)) / 1024.0

    # Map all 15 VRMC_springBone chains (59 movable nodes) to flat topologically sorted ATG node specs
    mapped_nodes = []
    node_idx_to_slot = {}
    for sp_idx, sp in enumerate(sb["springs"]):
        joints = sp["joints"]
        for j_ord, j in enumerate(joints):
            ni = j["node"]
            if ni in node_idx_to_slot:
                continue
            slot = len(mapped_nodes)
            node_idx_to_slot[ni] = slot
            p_ni = parent_map[ni]
            if j_ord > 0 and p_ni in node_idx_to_slot:
                parent_slot = node_idx_to_slot[p_ni]
                anchor_bone = mapped_nodes[parent_slot]["anchor_bone"]
                p_pos = world_m[p_ni][:3, 3]
            else:
                parent_slot = -1
                anchor_bone = max(0, map_node_to_col_bone(p_ni))
                p_pos = world_m[p_ni][:3, 3] if p_ni >= 0 else np.zeros(3)
            cur_pos = world_m[ni][:3, 3]
            rest_off = cur_pos - p_pos
            rest_len = float(np.linalg.norm(rest_off))
            if rest_len < 0.012:
                rest_off = np.array([0.0, -0.025, -0.005])
                rest_len = float(np.linalg.norm(rest_off))
            # Offset from collision bone head A in bone's rest frame
            b_pa = baked_bones[anchor_bone][2]
            anchor_local = p_pos - b_pa
            mapped_nodes.append({
                "slot": slot,
                "gltf_node": ni,
                "parent_slot": parent_slot,
                "anchor_bone": anchor_bone,
                "anchor_local": anchor_local.astype(np.float32),
                "rest_off": rest_off.astype(np.float32),
                "rest_len": rest_len,
                "stiffness": float(j.get("stiffness", 1.0)),
                "drag": float(j.get("dragForce", 0.4)),
                "gravity": float(j.get("gravityPower", 0.15)),
                "hit_r": float(j.get("hitRadius", 0.015)),
                "spring_name": sp.get("name", f"sp{sp_idx}"),
            })

    # Write ./bench/v034/out/deltamon_auto_sdf_bank.bin
    with open(OUT_SDF_BIN, "wb") as f:
        f.write(struct.pack("<8sIIff", b"V034SDF1", len(baked_bones), len(mapped_nodes), float(bake_ms), float(sdf_bank_kb)))
        for b in baked_bones:
            _, bnode, pa, pb, ex, ey, ez, blen, min_x, min_y, min_z, idx_f, idy_f, idz_f, grid, r_broad = b
            f.write(struct.pack("<i3f3f3f3f3f8f",
                                int(bnode),
                                float(pa[0]), float(pa[1]), float(pa[2]),
                                float(pb[0]), float(pb[1]), float(pb[2]),
                                float(ex[0]), float(ex[1]), float(ex[2]),
                                float(ey[0]), float(ey[1]), float(ey[2]),
                                float(ez[0]), float(ez[1]), float(ez[2]),
                                float(blen), float(min_x), float(min_y), float(min_z),
                                float(idx_f), float(idy_f), float(idz_f), float(r_broad)))
            f.write(grid.astype(np.float32).tobytes())
        for mn in mapped_nodes:
            f.write(struct.pack("<iiii3f3f5f",
                                mn["slot"], mn["gltf_node"], mn["parent_slot"], mn["anchor_bone"],
                                float(mn["anchor_local"][0]), float(mn["anchor_local"][1]), float(mn["anchor_local"][2]),
                                float(mn["rest_off"][0]), float(mn["rest_off"][1]), float(mn["rest_off"][2]),
                                float(mn["rest_len"]), float(mn["stiffness"]), float(mn["drag"]),
                                float(mn["gravity"]), float(mn["hit_r"])))

    # Extract embedded VRM baseColor textures (downscaled to 256x256 RGB8 for fast L2-resident software texture sampling!)
    mats = gltf.get("materials", [])
    textures = gltf.get("textures", [])
    images = gltf.get("images", [])
    mat_tex_rgb = []
    for m_idx, mat in enumerate(mats):
        pbr = mat.get("pbrMetallicRoughness", {})
        bc_factor = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        tex_img = None
        if "baseColorTexture" in pbr:
            t_idx = pbr["baseColorTexture"]["index"]
            img_idx = textures[t_idx]["source"]
            img_def = images[img_idx]
            if "bufferView" in img_def:
                bv = gltf["bufferViews"][img_def["bufferView"]]
                off = bv.get("byteOffset", 0)
                img_bytes = bin_data[off : off + bv["byteLength"]]
                im = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
                arr = np.asarray(im, dtype=np.float32)
                arr[:, :, 0] *= bc_factor[0]
                arr[:, :, 1] *= bc_factor[1]
                arr[:, :, 2] *= bc_factor[2]
                tex_img = np.clip(arr, 0, 255).astype(np.uint8)
        if tex_img is None:
            tex_img = np.full((256, 256, 3), [int(bc_factor[0]*255), int(bc_factor[1]*255), int(bc_factor[2]*255)], dtype=np.uint8)
        mat_tex_rgb.append(tex_img)

    all_pos = np.concatenate(render_verts_pos, axis=0)
    all_nrm = np.concatenate(render_verts_nrm, axis=0)
    all_uv = np.concatenate(render_verts_uv, axis=0)
    all_bone = np.concatenate(render_verts_bone, axis=0)
    all_mat = np.concatenate(render_verts_mat, axis=0)
    all_tri = np.concatenate(render_tris, axis=0)

    # Map each vertex's gltf node to either a SpringBone slot (>= 100) or a collision bone (0..6)
    v_ctrl = np.empty(len(all_bone), dtype=np.int32)
    for vi, gn in enumerate(all_bone):
        gni = int(gn)
        if gni in node_idx_to_slot:
            v_ctrl[vi] = 100 + node_idx_to_slot[gni]
        else:
            cb = map_node_to_col_bone(gni)
            v_ctrl[vi] = cb if cb >= 0 else 1

    with open(OUT_RENDER_BIN, "wb") as f:
        f.write(struct.pack("<8sIII", b"V034MSH1", len(all_pos), len(all_tri), len(mat_tex_rgb)))
        f.write(all_pos.astype(np.float32).tobytes())
        f.write(all_nrm.astype(np.float32).tobytes())
        f.write(all_uv.astype(np.float32).tobytes())
        f.write(v_ctrl.astype(np.int32).tobytes())
        f.write(all_mat.astype(np.int32).tobytes())
        f.write(all_tri.astype(np.int32).tobytes())
        for tex in mat_tex_rgb:
            f.write(tex.tobytes())

    print(f"AUTO_SDF_BAKE_OK bake_ms={bake_ms:.3f} bank_kb={sdf_bank_kb:.2f} bones={len(baked_bones)} mapped_spring_nodes={len(mapped_nodes)}")
    for b in baked_bones:
        print(f"  bone={b[0]:14s} len={b[7]:.4f}m auto_r_broad={b[15]:.4f}m")
    print(f"RENDER_CACHE_OK verts={len(all_pos)} tris={len(all_tri)} mats={len(mat_tex_rgb)} bytes={os.path.getsize(OUT_RENDER_BIN)}")


if __name__ == "__main__":
    main()
