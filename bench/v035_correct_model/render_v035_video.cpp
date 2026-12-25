// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.3.5 - 1920x1080 60fps Synchronized Side-by-Side Comparison Renderer
// Left: MANUAL_CAPSULE | Right: AUTO_SDF_16_CUBED (Normal-Outfit deltamon_v1.2.vrm, M01..M06, Zero T-Pose)
// 100% driven by real C++ AVX2 dump (sim_dump_v035_m01_m06_720f.bin). Outputs top-down BGRA32 to stdout.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <fcntl.h>
#include <io.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kW = 1920;
constexpr int kH = 1080;
constexpr int kHalfW = kW / 2;

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot3(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float len3(const Vec3& a) noexcept { return std::sqrt(dot3(a, a)); }
inline Vec3 norm3(const Vec3& a) noexcept { float l = len3(a); return (l > 1e-6f) ? (a * (1.0f / l)) : Vec3{0, 1, 0}; }

struct DumpBonePose {
  float a[3], b[3], ex[3], ey[3], ez[3], r_broad;
};

struct BoneRest {
  Vec3 a, b, ex, ey, ez;
};

struct SpringMeta {
  int32_t parent_slot, anchor_bone;
  Vec3 rest_pos;
};

struct Cam {
  Vec3 pos, right, up, fwd;
  float fx, fy, cx, cy;
};

inline Cam make_cam(const Vec3& pos, const Vec3& target, float fov_y_deg, int x0, int vw, int vh) {
  Vec3 fwd = norm3(target - pos);
  Vec3 right = norm3(cross3(fwd, {0, 1, 0}));
  Vec3 up = cross3(right, fwd);
  float fy = (vh * 0.5f) / std::tan(fov_y_deg * 0.5f * 3.14159265f / 180.0f);
  return {pos, right, up, fwd, fy, fy, x0 + vw * 0.5f, vh * 0.5f};
}

inline bool project(const Cam& c, const Vec3& p, float& sx, float& sy, float& sz) noexcept {
  Vec3 d = p - c.pos;
  sz = dot3(d, c.fwd);
  if (sz < 0.08f) return false;
  float inv = 1.0f / sz;
  sx = c.cx + dot3(d, c.right) * c.fx * inv;
  sy = c.cy - dot3(d, c.up) * c.fy * inv;
  return true;
}

inline void put_px(std::vector<uint8_t>& fb, int x, int y, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
  if (x < 0 || x >= kW || y < 0 || y >= kH) return;
  size_t idx = (static_cast<size_t>(y) * kW + x) * 4;
  if (a == 255) {
    fb[idx] = b; fb[idx + 1] = g; fb[idx + 2] = r; fb[idx + 3] = 255;
  } else {
    uint32_t ia = 255 - a;
    fb[idx]     = static_cast<uint8_t>((b * a + fb[idx]     * ia) >> 8);
    fb[idx + 1] = static_cast<uint8_t>((g * a + fb[idx + 1] * ia) >> 8);
    fb[idx + 2] = static_cast<uint8_t>((r * a + fb[idx + 2] * ia) >> 8);
  }
}

void draw_line(std::vector<uint8_t>& fb, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, uint8_t a, int x_min, int x_max) {
  int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
  int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  for (;;) {
    if (x0 >= x_min && x0 < x_max) put_px(fb, x0, y0, r, g, b, a);
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x0 += sx; }
    if (e2 <= dx) { err += dx; y0 += sy; }
  }
}

void draw_disk(std::vector<uint8_t>& fb, int cx, int cy, int rad, uint8_t r, uint8_t g, uint8_t b, uint8_t a, int x_min, int x_max) {
  for (int dy = -rad; dy <= rad; ++dy) {
    for (int dx = -rad; dx <= rad; ++dx) {
      if (dx * dx + dy * dy <= rad * rad) {
        int px = cx + dx, py = cy + dy;
        if (px >= x_min && px < x_max) put_px(fb, px, py, r, g, b, a);
      }
    }
  }
}

void draw_rect(std::vector<uint8_t>& fb, int x0, int y0, int w, int h, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
  int x1 = std::min(kW, x0 + w), y1 = std::min(kH, y0 + h);
  for (int y = std::max(0, y0); y < y1; ++y)
    for (int x = std::max(0, x0); x < x1; ++x)
      put_px(fb, x, y, r, g, b, a);
}

// Simple 5x7 ASCII bitmap font for live dynamic per-frame numeric readout
static const uint8_t kDigits[13][7] = {
  {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, // 0
  {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, // 1
  {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, // 2
  {0x1F,0x02,0x04,0x06,0x01,0x11,0x0E}, // 3
  {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, // 4
  {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, // 5
  {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, // 6
  {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, // 7
  {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, // 8
  {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}, // 9
  {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}, // . (10)
  {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}, // - (11)
  {0x00,0x04,0x04,0x00,0x04,0x04,0x00}, // : (12)
};

void draw_num_str(std::vector<uint8_t>& fb, int x, int y, const std::string& s, int scale, uint8_t r, uint8_t g, uint8_t b) {
  int cx = x;
  for (char c : s) {
    int idx = -1;
    if (c >= '0' && c <= '9') idx = c - '0';
    else if (c == '.') idx = 10;
    else if (c == '-') idx = 11;
    else if (c == ':') idx = 12;
    if (idx >= 0) {
      for (int row = 0; row < 7; ++row) {
        uint8_t bits = kDigits[idx][row];
        for (int col = 0; col < 5; ++col) {
          if (bits & (1 << (4 - col))) {
            draw_rect(fb, cx + col * scale, y + row * scale, scale, scale, r, g, b, 255);
          }
        }
      }
    }
    cx += 6 * scale;
  }
}

} // namespace

int main() {
  _setmode(_fileno(stdout), _O_BINARY);

  const std::string out_dir = "./bench/v035_correct_model/out";

  // 1. Load SDF bank metadata (rest bone poses + spring meta)
  std::ifstream fsdf(out_dir + "/deltamon_v12_auto_sdf_bank.bin", std::ios::binary);
  if (!fsdf) { std::cerr << "ERR: open sdf bank\n"; return 1; }
  char smagic[8]; uint32_t nb = 0, nn = 0; float bake_ms = 0, bank_kb = 0;
  constexpr uint32_t sres = 16;
  fsdf.read(smagic, 8); fsdf.read(reinterpret_cast<char*>(&nb), 4);
  fsdf.read(reinterpret_cast<char*>(&nn), 4);
  fsdf.read(reinterpret_cast<char*>(&bake_ms), 4); fsdf.read(reinterpret_cast<char*>(&bank_kb), 4);
  std::vector<BoneRest> bone_rest(nb);
  for (uint32_t b = 0; b < nb; ++b) {
    int32_t gn; float len, mx, my, mz, idx, idy, idz, rb;
    fsdf.read(reinterpret_cast<char*>(&gn), 4);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].a), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].b), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ex), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ey), 12);
    fsdf.read(reinterpret_cast<char*>(&bone_rest[b].ez), 12);
    fsdf.read(reinterpret_cast<char*>(&len), 4);
    fsdf.read(reinterpret_cast<char*>(&mx), 4); fsdf.read(reinterpret_cast<char*>(&my), 4); fsdf.read(reinterpret_cast<char*>(&mz), 4);
    fsdf.read(reinterpret_cast<char*>(&idx), 4); fsdf.read(reinterpret_cast<char*>(&idy), 4); fsdf.read(reinterpret_cast<char*>(&idz), 4);
    fsdf.read(reinterpret_cast<char*>(&rb), 4);
    fsdf.seekg(static_cast<std::streamoff>(sres * sres * sres * 4), std::ios::cur);
  }
  std::vector<SpringMeta> smeta(nn);
  for (uint32_t i = 0; i < nn; ++i) {
    int32_t slot, gn, ps, ab; Vec3 aloc, roff; float rl, st, dr, gr, hr;
    fsdf.read(reinterpret_cast<char*>(&slot), 4); fsdf.read(reinterpret_cast<char*>(&gn), 4);
    fsdf.read(reinterpret_cast<char*>(&ps), 4); fsdf.read(reinterpret_cast<char*>(&ab), 4);
    fsdf.read(reinterpret_cast<char*>(&aloc), 12); fsdf.read(reinterpret_cast<char*>(&roff), 12);
    fsdf.read(reinterpret_cast<char*>(&rl), 4); fsdf.read(reinterpret_cast<char*>(&st), 4);
    fsdf.read(reinterpret_cast<char*>(&dr), 4); fsdf.read(reinterpret_cast<char*>(&gr), 4); fsdf.read(reinterpret_cast<char*>(&hr), 4);
    smeta[i].parent_slot = ps;
    smeta[i].anchor_bone = ab;
    const auto& br = bone_rest[ab];
    smeta[i].rest_pos = br.a + br.ex * aloc.x + br.ey * aloc.y + br.ez * aloc.z + roff;
  }
  fsdf.close();

  // 2. Load real textured VRM mesh (100% solid watertight triangles!)
  std::ifstream fmsh(out_dir + "/deltamon_v12_render_mesh.bin", std::ios::binary);
  if (!fmsh) { std::cerr << "ERR: open render mesh\n"; return 1; }
  char mmagic[8]; uint32_t nv = 0, nt = 0, nmat = 0;
  fmsh.read(mmagic, 8); fmsh.read(reinterpret_cast<char*>(&nv), 4);
  fmsh.read(reinterpret_cast<char*>(&nt), 4); fmsh.read(reinterpret_cast<char*>(&nmat), 4);
  std::vector<Vec3> v_pos(nv), v_nrm(nv);
  std::vector<float> v_uv(nv * 2);
  std::vector<int32_t> v_ctrl(nv), v_mat(nv), tris(nt * 3);
  fmsh.read(reinterpret_cast<char*>(v_pos.data()), static_cast<std::streamsize>(nv * 12));
  fmsh.read(reinterpret_cast<char*>(v_nrm.data()), static_cast<std::streamsize>(nv * 12));
  fmsh.read(reinterpret_cast<char*>(v_uv.data()), static_cast<std::streamsize>(nv * 8));
  fmsh.read(reinterpret_cast<char*>(v_ctrl.data()), static_cast<std::streamsize>(nv * 4));
  fmsh.read(reinterpret_cast<char*>(v_mat.data()), static_cast<std::streamsize>(nv * 4));
  fmsh.read(reinterpret_cast<char*>(tris.data()), static_cast<std::streamsize>(nt * 12));
  std::vector<uint8_t> textures(static_cast<size_t>(nmat) * 256 * 256 * 3);
  fmsh.read(reinterpret_cast<char*>(textures.data()), static_cast<std::streamsize>(textures.size()));
  fmsh.close();

  // Precompute local coordinates of every vertex relative to its controlling bone
  std::vector<Vec3> v_local_p(nv), v_local_n(nv);
  std::vector<int32_t> v_bone_id(nv), v_spring_id(nv, -1);
  for (uint32_t i = 0; i < nv; ++i) {
    int32_t c = v_ctrl[i];
    int32_t b = (c >= 100) ? smeta[c - 100].anchor_bone : std::clamp(c, 0, static_cast<int32_t>(nb) - 1);
    v_bone_id[i] = b;
    if (c >= 100) v_spring_id[i] = c - 100;
    const auto& br = bone_rest[b];
    Vec3 d = v_pos[i] - br.a;
    v_local_p[i] = {dot3(d, br.ex), dot3(d, br.ey), dot3(d, br.ez)};
    v_local_n[i] = {dot3(v_nrm[i], br.ex), dot3(v_nrm[i], br.ey), dot3(v_nrm[i], br.ez)};
  }

  // 3. Load pre-rendered 6-motion Japanese RGBA HUD overlays
  std::ifstream fhud(out_dir + "/v035_hud_6motions_rgba.bin", std::ios::binary);
  if (!fhud) { std::cerr << "ERR: open hud\n"; return 1; }
  uint32_t nhud = 0, hw = 0, hh = 0;
  fhud.read(reinterpret_cast<char*>(&nhud), 4);
  fhud.read(reinterpret_cast<char*>(&hw), 4);
  fhud.read(reinterpret_cast<char*>(&hh), 4);
  std::vector<uint8_t> hud_all(static_cast<size_t>(nhud) * kW * kH * 4);
  fhud.read(reinterpret_cast<char*>(hud_all.data()), static_cast<std::streamsize>(hud_all.size()));
  fhud.close();

  // 4. Open 720-frame real simulation dump
  std::ifstream fdmp(out_dir + "/sim_dump_v035_m01_m06_720f.bin", std::ios::binary);
  if (!fdmp) { std::cerr << "ERR: open sim dump\n"; return 1; }
  char dmagic[8]; uint32_t dbones = 0, dnodes = 0, dframes = 0, dfps = 0;
  fdmp.read(dmagic, 8);
  fdmp.read(reinterpret_cast<char*>(&dbones), 4);
  fdmp.read(reinterpret_cast<char*>(&dnodes), 4);
  fdmp.read(reinterpret_cast<char*>(&dframes), 4);
  fdmp.read(reinterpret_cast<char*>(&dfps), 4);

  // Precompute studio stage background (subtle gradient + clean floor grid)
  std::vector<uint8_t> bg(static_cast<size_t>(kW) * kH * 4, 255);
  for (int y = 0; y < kH; ++y) {
    float v = static_cast<float>(y) / kH;
    uint8_t r = static_cast<uint8_t>(18 + 22 * (1.0f - v));
    uint8_t g = static_cast<uint8_t>(24 + 28 * (1.0f - v));
    uint8_t b = static_cast<uint8_t>(38 + 42 * (1.0f - v));
    if (y > 780) {
      float fv = (y - 780) / 300.0f;
      r = static_cast<uint8_t>(24 + 14 * fv);
      g = static_cast<uint8_t>(30 + 18 * fv);
      b = static_cast<uint8_t>(44 + 22 * fv);
    }
    for (int x = 0; x < kW; ++x) {
      size_t idx = (static_cast<size_t>(y) * kW + x) * 4;
      bg[idx] = b; bg[idx + 1] = g; bg[idx + 2] = r; bg[idx + 3] = 255;
    }
  }

  // Working buffers
  std::vector<uint8_t> fb(static_cast<size_t>(kW) * kH * 4);
  std::vector<float> zbuf(static_cast<size_t>(kW) * kH);
  std::vector<DumpBonePose> f_bones(dbones);
  std::vector<Vec3> f_man(dnodes), f_sdf(dnodes);
  std::vector<Vec3> s_delta_man(dnodes), s_delta_sdf(dnodes);
  std::vector<Vec3> wpos(nv), wnrm(nv);
  std::vector<float> sx_arr(nv), sy_arr(nv), sz_arr(nv);
  std::vector<uint8_t> vis_arr(nv);

  const unsigned int n_thr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  const Vec3 light_dir = norm3({0.35f, 0.72f, 0.60f});

  auto render_half = [&](int x_min, int x_max, const Cam& cam, const std::vector<Vec3>& spring_pos, const std::vector<Vec3>& spring_delta, bool is_sdf) {
    // 1. Skin & project vertices in parallel
    {
      std::vector<std::thread> ts;
      uint32_t chunk = (nv + n_thr - 1) / n_thr;
      for (unsigned int t = 0; t < n_thr; ++t) {
        uint32_t i0 = t * chunk, i1 = std::min(nv, i0 + chunk);
        if (i0 >= i1) break;
        ts.emplace_back([&, i0, i1]() {
          for (uint32_t i = i0; i < i1; ++i) {
            int32_t b = v_bone_id[i];
            const auto& bp = f_bones[b];
            Vec3 ba{bp.a[0], bp.a[1], bp.a[2]};
            Vec3 bex{bp.ex[0], bp.ex[1], bp.ex[2]}, bey{bp.ey[0], bp.ey[1], bp.ey[2]}, bez{bp.ez[0], bp.ez[1], bp.ez[2]};
            const Vec3& lp = v_local_p[i];
            Vec3 wp = ba + bex * lp.x + bey * lp.y + bez * lp.z;
            int32_t sid = v_spring_id[i];
            if (sid >= 0) {
              wp = wp + spring_delta[sid];
            }
            const Vec3& ln = v_local_n[i];
            Vec3 wn = norm3(bex * ln.x + bey * ln.y + bez * ln.z);
            wpos[i] = wp;
            wnrm[i] = wn;
            float sx = 0, sy = 0, sz = 0;
            vis_arr[i] = project(cam, wp, sx, sy, sz) ? 1 : 0;
            sx_arr[i] = sx; sy_arr[i] = sy; sz_arr[i] = sz;
          }
        });
      }
      for (auto& th : ts) th.join();
    }

    // 2. Tile-banded multithreaded rasterization (zero race on horizontal Y bands!)
    {
      std::vector<std::thread> ts;
      int band_h = (kH + static_cast<int>(n_thr) - 1) / static_cast<int>(n_thr);
      for (unsigned int t = 0; t < n_thr; ++t) {
        int y_lo = static_cast<int>(t) * band_h;
        int y_hi = std::min(kH, y_lo + band_h);
        if (y_lo >= y_hi) break;
        ts.emplace_back([&, y_lo, y_hi]() {
          for (uint32_t ti = 0; ti < nt; ++ti) {
            int32_t i0 = tris[ti * 3], i1 = tris[ti * 3 + 1], i2 = tris[ti * 3 + 2];
            if (!vis_arr[i0] || !vis_arr[i1] || !vis_arr[i2]) continue;
            float x0 = sx_arr[i0], y0 = sy_arr[i0], z0 = sz_arr[i0];
            float x1 = sx_arr[i1], y1 = sy_arr[i1], z1 = sz_arr[i1];
            float x2 = sx_arr[i2], y2 = sy_arr[i2], z2 = sz_arr[i2];
            int miny = std::max(y_lo, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
            int maxy = std::min(y_hi - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
            if (miny > maxy) continue;
            int minx = std::max(x_min, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
            int maxx = std::min(x_max - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
            if (minx > maxx) continue;

            float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if (std::abs(area) < 0.05f) continue;
            float inv_a = 1.0f / area;

            // MToon-style cel lighting + rim light
            Vec3 fn = norm3(wnrm[i0] + wnrm[i1] + wnrm[i2]);
            float ndl = dot3(fn, light_dir);
            float toon = (ndl > 0.12f) ? 1.0f : ((ndl > -0.18f) ? 0.84f : 0.66f);
            Vec3 vd = norm3(cam.pos - wpos[i0]);
            float rim = std::pow(std::clamp(1.0f - std::abs(dot3(fn, vd)), 0.0f, 1.0f), 3.0f) * 0.24f;

            int mat = std::clamp(v_mat[i0], 0, static_cast<int>(nmat) - 1);
            const uint8_t* tex = textures.data() + static_cast<size_t>(mat) * 256 * 256 * 3;
            float u0 = v_uv[i0 * 2], v0 = v_uv[i0 * 2 + 1];
            float u1 = v_uv[i1 * 2], v1 = v_uv[i1 * 2 + 1];
            float u2 = v_uv[i2 * 2], v2 = v_uv[i2 * 2 + 1];

            for (int py = miny; py <= maxy; ++py) {
              float fy = py + 0.5f;
              for (int px = minx; px <= maxx; ++px) {
                float fx = px + 0.5f;
                float w0 = ((x1 - fx) * (y2 - fy) - (x2 - fx) * (y1 - fy)) * inv_a;
                float w1 = ((x2 - fx) * (y0 - fy) - (x0 - fx) * (y2 - fy)) * inv_a;
                float w2 = 1.0f - w0 - w1;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                size_t zi = static_cast<size_t>(py) * kW + px;
                if (z >= zbuf[zi]) continue;
                zbuf[zi] = z;

                float uu = w0 * u0 + w1 * u1 + w2 * u2;
                float vv = w0 * v0 + w1 * v1 + w2 * v2;
                int tx = static_cast<int>(uu * 255.0f) & 255;
                int ty = static_cast<int>(vv * 255.0f) & 255;
                const uint8_t* tp = tex + (ty * 256 + tx) * 3;
                float cr = std::min(255.0f, tp[0] * toon + rim * 195.0f);
                float cg = std::min(255.0f, tp[1] * toon + rim * 225.0f);
                float cb = std::min(255.0f, tp[2] * toon + rim * 255.0f);
                size_t pi = zi * 4;
                fb[pi]     = static_cast<uint8_t>(cb);
                fb[pi + 1] = static_cast<uint8_t>(cg);
                fb[pi + 2] = static_cast<uint8_t>(cr);
              }
            }
          }
        });
      }
      for (auto& th : ts) th.join();
    }

    // 3. Draw real SpringBone chain wireframe overlay (subtle semi-transparent so real dynamics & contact difference pop!)
    uint8_t cr = is_sdf ? 60 : 255;
    uint8_t cg = is_sdf ? 245 : 145;
    uint8_t cb = is_sdf ? 205 : 70;
    for (uint32_t s = 0; s < dnodes; ++s) {
      float sx = 0, sy = 0, sz = 0;
      if (!project(cam, spring_pos[s], sx, sy, sz)) continue;
      if (smeta[s].parent_slot >= 0) {
        float px = 0, py = 0, pz = 0;
        if (project(cam, spring_pos[smeta[s].parent_slot], px, py, pz)) {
          draw_line(fb, static_cast<int>(px), static_cast<int>(py), static_cast<int>(sx), static_cast<int>(sy), cr, cg, cb, 145, x_min, x_max);
        }
      }
      draw_disk(fb, static_cast<int>(sx), static_cast<int>(sy), 2, cr, cg, cb, 180, x_min, x_max);
    }
  };

  for (uint32_t f = 0; f < dframes; ++f) {
    uint32_t mid = 0;
    float man_clr = 0, sdf_clr = 0, man_pen = 0, sdf_pen = 0;
    fdmp.read(reinterpret_cast<char*>(&mid), 4);
    fdmp.read(reinterpret_cast<char*>(&man_clr), 4);
    fdmp.read(reinterpret_cast<char*>(&sdf_clr), 4);
    fdmp.read(reinterpret_cast<char*>(&man_pen), 4);
    fdmp.read(reinterpret_cast<char*>(&sdf_pen), 4);
    fdmp.read(reinterpret_cast<char*>(f_bones.data()), static_cast<std::streamsize>(dbones * sizeof(DumpBonePose)));
    fdmp.read(reinterpret_cast<char*>(f_man.data()), static_cast<std::streamsize>(dnodes * 12));
    fdmp.read(reinterpret_cast<char*>(f_sdf.data()), static_cast<std::streamsize>(dnodes * 12));

    // Compute SpringBone displacement from rigid-bone-transformed rest position
    for (uint32_t s = 0; s < dnodes; ++s) {
      int b = smeta[s].anchor_bone;
      const auto& br = bone_rest[b];
      const auto& bp = f_bones[b];
      Vec3 d = smeta[s].rest_pos - br.a;
      Vec3 ba{bp.a[0], bp.a[1], bp.a[2]};
      Vec3 bex{bp.ex[0], bp.ex[1], bp.ex[2]}, bey{bp.ey[0], bp.ey[1], bp.ey[2]}, bez{bp.ez[0], bp.ez[1], bp.ez[2]};
      Vec3 rigid_p = ba + bex * dot3(d, br.ex) + bey * dot3(d, br.ey) + bez * dot3(d, br.ez);
      s_delta_man[s] = f_man[s] - rigid_p;
      s_delta_sdf[s] = f_sdf[s] - rigid_p;
    }

    // Clear framebuffer & zbuffer
    std::memcpy(fb.data(), bg.data(), fb.size());
    std::fill(zbuf.begin(), zbuf.end(), 1e9f);

    // Front-facing (+Z) camera with gentle cinematic framing (no T-pose, slight angle for hair/sleeve/skirt depth)
    float yaw = 0.24f * std::sin(static_cast<float>(f) * 0.015f);
    Vec3 target{0.0f, 0.92f, 0.0f};
    float dist = 2.05f;
    Vec3 cpos{target.x + std::sin(yaw) * dist, target.y + 0.14f, target.z + std::cos(yaw) * dist};

    Cam cam_l = make_cam(cpos, target, 40.0f, 0, kHalfW, kH);
    Cam cam_r = make_cam(cpos, target, 40.0f, kHalfW, kHalfW, kH);

    render_half(0, kHalfW, cam_l, f_man, s_delta_man, false);
    render_half(kHalfW, kW, cam_r, f_sdf, s_delta_sdf, true);

    // Composite pre-rendered Japanese RGBA HUD for active motion
    uint32_t hidx = std::min(mid, nhud - 1);
    const uint8_t* hp = hud_all.data() + static_cast<size_t>(hidx) * kW * kH * 4;
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p) {
      uint8_t a = hp[p * 4 + 3];
      if (a == 0) continue;
      uint32_t ia = 255 - a;
      size_t idx = p * 4;
      fb[idx]     = static_cast<uint8_t>((hp[p * 4 + 2] * a + fb[idx]     * ia) >> 8);
      fb[idx + 1] = static_cast<uint8_t>((hp[p * 4 + 1] * a + fb[idx + 1] * ia) >> 8);
      fb[idx + 2] = static_cast<uint8_t>((hp[p * 4 + 0] * a + fb[idx + 2] * ia) >> 8);
    }

    // Live per-frame numeric metrics & bars in bottom-left telemetry panel
    char buf1[64], buf2[64];
    std::snprintf(buf1, sizeof(buf1), "%03u", f);
    draw_num_str(fb, 28, kH - 72, buf1, 2, 160, 220, 255);

    // Clearance bars (scale: 0..60 mm -> 0..220 px)
    int w_mc = std::clamp(static_cast<int>(man_clr * 3.6f), 2, 220);
    int w_sc = std::clamp(static_cast<int>(sdf_clr * 3.6f), 2, 220);
    draw_rect(fb, 110, kH - 74, 220, 10, 40, 48, 66);
    draw_rect(fb, 110, kH - 74, w_mc, 10, 255, 145, 70);
    draw_rect(fb, 110, kH - 58, 220, 10, 40, 48, 66);
    draw_rect(fb, 110, kH - 58, w_sc, 10, 75, 245, 200);
    std::snprintf(buf1, sizeof(buf1), "%.1f", man_clr);
    std::snprintf(buf2, sizeof(buf2), "%.1f", sdf_clr);
    draw_num_str(fb, 340, kH - 75, buf1, 2, 255, 175, 110);
    draw_num_str(fb, 340, kH - 59, buf2, 2, 110, 250, 215);

    // Max penetration bars (honest, unhidden! scale: 0..150 mm -> 0..220 px)
    int w_mp = std::clamp(static_cast<int>(man_pen * 1.45f), 2, 220);
    int w_sp = std::clamp(static_cast<int>(sdf_pen * 1.45f), 2, 220);
    draw_rect(fb, 470, kH - 74, 220, 10, 40, 48, 66);
    draw_rect(fb, 470, kH - 74, w_mp, 10, 255, 90, 90);
    draw_rect(fb, 470, kH - 58, 220, 10, 40, 48, 66);
    draw_rect(fb, 470, kH - 58, w_sp, 10, 255, 190, 80);
    std::snprintf(buf1, sizeof(buf1), "%.1f", man_pen);
    std::snprintf(buf2, sizeof(buf2), "%.1f", sdf_pen);
    draw_num_str(fb, 700, kH - 75, buf1, 2, 255, 120, 120);
    draw_num_str(fb, 700, kH - 59, buf2, 2, 255, 210, 110);

    std::fwrite(fb.data(), 1, fb.size(), stdout);
    if ((f + 1) % 120 == 0) {
      std::fprintf(stderr, "RENDER_PROGRESS %u/%u (M0%u)\n", f + 1, dframes, mid + 1);
    }
  }
  std::fflush(stdout);
  return 0;
}
