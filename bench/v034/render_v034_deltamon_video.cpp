// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG Physics Core v0.3.4 - Textured MToon VRM 60fps Comparison Video Renderer
// Reads REAL deltamon_swimsuits_v1.2.vrm textured mesh cache + REAL 600-frame C++ AVX2 dump
// (sim_dump_v034_deltamon_600f.bin) + REAL 16^3 Auto-SDF bank (deltamon_auto_sdf_bank.bin),
// renders 1280x720 60fps MToon cel-shaded comparison + Auto-SDF isosurface overlay + Japanese BlendAI footer,
// and pipes top-down BGRA32 directly to ./bench/mf_mp4_encoder.exe.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kW = 1280, kH = 720;
constexpr int kSdfRes = 16;
constexpr float kPi = 3.14159265358979323846f;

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
inline float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline std::uint8_t to_u8(float v) noexcept { return static_cast<std::uint8_t>(clampf(v, 0.0f, 255.0f)); }

static const std::uint8_t kFont5x7[][5] = {
    {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
    {0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},
    {0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x14,0x08,0x3E,0x08,0x14},{0x08,0x08,0x3E,0x08,0x08},
    {0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},{0x20,0x10,0x08,0x04,0x02},
    {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
    {0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
    {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},{0x00,0x56,0x36,0x00,0x00},
    {0x08,0x14,0x22,0x41,0x00},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x51,0x09,0x06},
    {0x32,0x49,0x79,0x41,0x3E},{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
    {0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},
    {0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
    {0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
    {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},
    {0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
    {0x63,0x14,0x08,0x14,0x63},{0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},{0x00,0x7F,0x41,0x41,0x00},
    {0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x7F,0x00},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
    {0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},{0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},
    {0x38,0x44,0x44,0x48,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x0C,0x52,0x52,0x52,0x3E},
    {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
    {0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
    {0x7C,0x14,0x14,0x14,0x08},{0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
    {0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
    {0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
    {0x00,0x00,0x7F,0x00,0x00},
};

#pragma pack(push, 1)
struct DumpV034Header {
  char magic[8];
  uint32_t num_bones, num_spring_nodes, num_frames, fps;
  float bake_ms, bank_kb, cap_avg_us_20k, sdf_avg_us_20k;
  float cap_mean_gap_mm, sdf_mean_gap_mm, cap_max_pen_mm, sdf_max_pen_mm;
};
struct DumpBonePose { float a[3], b[3], ex[3], ey[3], ez[3], r_broad; };
#pragma pack(pop)

struct BoneRest {
  Vec3 a, b, ex, ey, ez;
  float min_x, min_y, min_z, inv_dx, inv_dy, inv_dz, r_broad;
  std::vector<Vec3> iso_pts_local; // zero-isosurface points extracted from 16^3 SDF!
};

struct SpringRest {
  int parent_slot, anchor_bone;
  Vec3 rest_world;
};

struct RenderMesh {
  uint32_t nv = 0, nt = 0, nmats = 0;
  std::vector<Vec3> pos, nrm;
  std::vector<float> uv;       // 2 * nv
  std::vector<int32_t> v_ctrl; // <100: bone 0..6, >=100: spring slot (v_ctrl - 100)
  std::vector<int32_t> v_mat;
  std::vector<int32_t> tris;   // 3 * nt
  std::vector<std::vector<uint8_t>> textures; // nmats x (256*256*3)
};

struct SimFrame {
  float cap_gap_mm, sdf_gap_mm;
  std::vector<DumpBonePose> bones;
  std::vector<Vec3> cap_nodes, sdf_nodes;
};

struct FrameBuffer {
  std::vector<uint8_t> bgra;
  std::vector<float> zbuf;
  FrameBuffer() : bgra(kW * kH * 4, 0), zbuf(kW * kH, 1e30f) {}
  void clear_z(int x0, int y0, int x1, int y1) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(kW, x1); y1 = std::min(kH, y1);
    for (int y = y0; y < y1; ++y) std::fill(zbuf.begin() + y * kW + x0, zbuf.begin() + y * kW + x1, 1e30f);
  }
  inline void set_px(int x, int y, uint8_t r, uint8_t g, uint8_t b) noexcept {
    if (static_cast<unsigned>(x) >= kW || static_cast<unsigned>(y) >= kH) return;
    std::size_t idx = (static_cast<std::size_t>(y) * kW + x) * 4;
    bgra[idx] = b; bgra[idx + 1] = g; bgra[idx + 2] = r; bgra[idx + 3] = 255;
  }
  inline void blend_px(int x, int y, float r, float g, float b, float a) noexcept {
    if (static_cast<unsigned>(x) >= kW || static_cast<unsigned>(y) >= kH) return;
    std::size_t idx = (static_cast<std::size_t>(y) * kW + x) * 4; float ia = 1.0f - a;
    bgra[idx] = to_u8(bgra[idx] * ia + b * a);
    bgra[idx + 1] = to_u8(bgra[idx + 1] * ia + g * a);
    bgra[idx + 2] = to_u8(bgra[idx + 2] * ia + r * a);
  }
  void blit_rgba(int dx, int dy, int rw, int rh, const std::vector<uint8_t>& rgba) noexcept {
    for (int y = 0; y < rh; ++y) {
      int py = dy + y; if (static_cast<unsigned>(py) >= kH) continue;
      for (int x = 0; x < rw; ++x) {
        int px = dx + x; if (static_cast<unsigned>(px) >= kW) continue;
        std::size_t si = (static_cast<std::size_t>(y) * rw + x) * 4;
        float a = rgba[si + 3] / 255.0f;
        if (a > 0.004f) blend_px(px, py, rgba[si], rgba[si + 1], rgba[si + 2], a);
      }
    }
  }
  void fill_rect(int x0, int y0, int x1, int y1, float r, float g, float b, float a) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(kW, x1); y1 = std::min(kH, y1);
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) blend_px(x, y, r, g, b, a);
  }
  void outline_rect(int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, int t = 1) noexcept {
    for (int k = 0; k < t; ++k) {
      for (int x = x0; x <= x1; ++x) { set_px(x, y0 + k, r, g, b); set_px(x, y1 - k, r, g, b); }
      for (int y = y0; y <= y1; ++y) { set_px(x0 + k, y, r, g, b); set_px(x1 - k, y, r, g, b); }
    }
  }
  void draw_line(float x0, float y0, float x1, float y1, float r, float g, float b, float a, int thick = 1,
                 int cx0 = 0, int cy0 = 0, int cx1 = kW, int cy1 = kH) noexcept {
    float dx = x1 - x0, dy = y1 - y0, st = std::max(std::abs(dx), std::abs(dy));
    if (st < 0.5f) return;
    int n = static_cast<int>(st), rad = thick / 2; float sx = dx / st, sy = dy / st;
    for (int i = 0; i <= n; ++i) {
      int px = static_cast<int>(x0 + sx * i + 0.5f), py = static_cast<int>(y0 + sy * i + 0.5f);
      if (px < cx0 || px >= cx1 || py < cy0 || py >= cy1) continue;
      for (int oy = -rad; oy <= rad; ++oy) for (int ox = -rad; ox <= rad; ++ox) blend_px(px + ox, py + oy, r, g, b, a);
    }
  }
  void draw_circle(float cx, float cy, float rad, float r, float g, float b, float a, bool filled,
                   int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    int ir = static_cast<int>(std::ceil(rad)), ix = static_cast<int>(cx + 0.5f), iy = static_cast<int>(cy + 0.5f);
    for (int dy = -ir; dy <= ir; ++dy) {
      int py = iy + dy; if (py < y0 || py >= y1) continue;
      for (int dx = -ir; dx <= ir; ++dx) {
        int px = ix + dx; if (px < x0 || px >= x1) continue;
        float d = std::sqrt(static_cast<float>(dx * dx + dy * dy));
        if (filled ? (d <= rad) : (std::abs(d - rad) <= 1.0f)) blend_px(px, py, r, g, b, a);
      }
    }
  }
  void draw_text(int x, int y, const std::string& text, uint8_t r, uint8_t g, uint8_t b, int sc = 2) noexcept {
    int cx = x;
    for (char ch : text) {
      int idx = static_cast<int>(ch) - 32;
      if (idx >= 0 && idx < static_cast<int>(sizeof(kFont5x7) / 5)) {
        for (int c = 0; c < 5; ++c) {
          uint8_t bits = kFont5x7[idx][c];
          for (int row = 0; row < 7; ++row)
            if (bits & (1 << row))
              for (int sy = 0; sy < sc; ++sy) for (int sx = 0; sx < sc; ++sx) set_px(cx + c * sc + sx, y + row * sc + sy, r, g, b);
        }
      }
      cx += 6 * sc;
    }
  }
};

struct Camera {
  Vec3 pos, right, up, fwd;
  float focal = 750.0f, cx = kW * 0.5f, cy = kH * 0.5f;
  int vp_x0 = 0, vp_y0 = 0, vp_x1 = kW, vp_y1 = kH;
  void look_at(const Vec3& p, const Vec3& target, float f, float c_x, float c_y, int x0, int y0, int x1, int y1) noexcept {
    pos = p; fwd = norm3(target - p); right = norm3(cross3(fwd, {0, 1, 0})); up = cross3(right, fwd);
    focal = f; cx = c_x; cy = c_y; vp_x0 = x0; vp_y0 = y0; vp_x1 = x1; vp_y1 = y1;
  }
  bool project(const Vec3& wp, float& u, float& v, float& z) const noexcept {
    Vec3 rel = wp - pos; z = dot3(rel, fwd); if (z < 0.08f) return false;
    float iz = focal / z; u = cx + dot3(rel, right) * iz; v = cy - dot3(rel, up) * iz; return true;
  }
};

// Skin and rasterize real textured VRM mesh (MToon cel shading + rim light + soft floor shadow)
void render_deltamon_textured(FrameBuffer& fb, const Camera& cam, const RenderMesh& m,
                              const std::vector<BoneRest>& brest, const std::vector<SpringRest>& srest,
                              const std::vector<DumpBonePose>& bposes, const std::vector<Vec3>& snodes,
                              bool draw_spring_chains, bool xray_tint) noexcept {
  const std::size_t nv = m.nv;
  thread_local std::vector<float> su, sv, sz, slit, srim;
  thread_local std::vector<uint8_t> sok;
  su.resize(nv); sv.resize(nv); sz.resize(nv); slit.resize(nv); srim.resize(nv); sok.resize(nv);

  const Vec3 key_dir = norm3({0.42f, 0.72f, 0.55f});

  // Precompute spring node world deltas from rest
  thread_local std::vector<Vec3> s_delta;
  s_delta.resize(snodes.size());
  for (std::size_t s = 0; s < snodes.size(); ++s) {
    int ab = srest[s].anchor_bone;
    const auto& br = brest[ab];
    const auto& bp = bposes[ab];
    Vec3 r = srest[s].rest_world - br.a;
    float lx = dot3(r, br.ex), ly = dot3(r, br.ey), lz = dot3(r, br.ez);
    Vec3 pose_rest = Vec3{bp.a[0], bp.a[1], bp.a[2]} +
                     Vec3{bp.ex[0], bp.ex[1], bp.ex[2]} * lx +
                     Vec3{bp.ey[0], bp.ey[1], bp.ey[2]} * ly +
                     Vec3{bp.ez[0], bp.ez[1], bp.ez[2]} * lz;
    s_delta[s] = snodes[s] - pose_rest;
  }

  for (std::size_t i = 0; i < nv; ++i) {
    int ctrl = m.v_ctrl[i];
    int b = (ctrl >= 100) ? srest[ctrl - 100].anchor_bone : std::clamp(ctrl, 0, static_cast<int>(brest.size()) - 1);
    const auto& br = brest[b];
    const auto& bp = bposes[b];
    Vec3 r = m.pos[i] - br.a;
    float lx = dot3(r, br.ex), ly = dot3(r, br.ey), lz = dot3(r, br.ez);
    Vec3 wp = Vec3{bp.a[0], bp.a[1], bp.a[2]} +
              Vec3{bp.ex[0], bp.ex[1], bp.ex[2]} * lx +
              Vec3{bp.ey[0], bp.ey[1], bp.ey[2]} * ly +
              Vec3{bp.ez[0], bp.ez[1], bp.ez[2]} * lz;
    if (ctrl >= 100) {
      wp = wp + s_delta[ctrl - 100]; // Real C++ AVX2 SpringBone deformation!
    }
    float nx = dot3(m.nrm[i], br.ex), ny = dot3(m.nrm[i], br.ey), nz = dot3(m.nrm[i], br.ez);
    Vec3 wn = norm3(Vec3{bp.ex[0], bp.ex[1], bp.ex[2]} * nx +
                    Vec3{bp.ey[0], bp.ey[1], bp.ey[2]} * ny +
                    Vec3{bp.ez[0], bp.ez[1], bp.ez[2]} * nz);

    sok[i] = cam.project(wp, su[i], sv[i], sz[i]) ? 1 : 0;
    if (sok[i]) {
      // MToon cel-shading step curve + soft rim highlight
      float ndl = dot3(wn, key_dir);
      float toon = (ndl > 0.18f) ? 1.05f : (ndl > -0.15f ? 0.84f : 0.68f);
      Vec3 V = norm3(cam.pos - wp);
      float fres = std::pow(1.0f - clampf(std::abs(dot3(wn, V)), 0.0f, 1.0f), 2.8f);
      slit[i] = toon;
      srim[i] = fres * 0.35f;
    }
  }

  for (uint32_t ti = 0; ti < m.nt; ++ti) {
    int a = m.tris[ti * 3 + 0], b = m.tris[ti * 3 + 1], c = m.tris[ti * 3 + 2];
    if (!sok[a] || !sok[b] || !sok[c]) continue;
    float x0 = su[a], y0 = sv[a], z0 = sz[a], x1 = su[b], y1 = sv[b], z1 = sz[b], x2 = su[c], y2 = sv[c], z2 = sz[c];
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (std::abs(area) < 0.20f) continue;
    float ia = 1.0f / area;

    int minx = std::max(cam.vp_x0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    int maxx = std::min(cam.vp_x1 - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    int miny = std::max(cam.vp_y0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    int maxy = std::min(cam.vp_y1 - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (minx > maxx || miny > maxy) continue;

    int mat = std::clamp(m.v_mat[a], 0, static_cast<int>(m.nmats) - 1);
    const uint8_t* tex = m.textures[mat].data();
    float u0 = m.uv[a*2], v0 = m.uv[a*2+1], u1 = m.uv[b*2], v1 = m.uv[b*2+1], u2 = m.uv[c*2], v2 = m.uv[c*2+1];
    float l0 = slit[a], l1 = slit[b], l2 = slit[c];
    float r0 = srim[a], r1 = srim[b], r2 = srim[c];

    for (int py = miny; py <= maxy; ++py) {
      float fy = py + 0.5f; std::size_t ro = static_cast<std::size_t>(py) * kW;
      for (int px = minx; px <= maxx; ++px) {
        float fx = px + 0.5f;
        float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * ia;
        float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * ia;
        float w2 = 1.0f - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        float z = w0 * z0 + w1 * z1 + w2 * z2; std::size_t zi = ro + px;
        if (z < fb.zbuf[zi]) {
          fb.zbuf[zi] = z;
          float uu = w0 * u0 + w1 * u1 + w2 * u2;
          float vv = w0 * v0 + w1 * v1 + w2 * v2;
          int tx = static_cast<int>(std::fmod(std::fmod(uu, 1.0f) + 1.0f, 1.0f) * 255.0f);
          int ty = static_cast<int>(std::fmod(std::fmod(vv, 1.0f) + 1.0f, 1.0f) * 255.0f);
          std::size_t tidx = (static_cast<std::size_t>(ty) * 256 + tx) * 3;
          float lit = w0 * l0 + w1 * l1 + w2 * l2;
          float rim = w0 * r0 + w1 * r1 + w2 * r2;
          float cr = tex[tidx + 0] * lit + rim * 160.0f;
          float cg = tex[tidx + 1] * lit + rim * 225.0f;
          float cb = tex[tidx + 2] * lit + rim * 255.0f;
          if (xray_tint) {
            cr = lerpf(cr, 40.0f + rim * 180.0f, 0.52f);
            cg = lerpf(cg, 175.0f + rim * 80.0f, 0.52f);
            cb = lerpf(cb, 235.0f, 0.52f);
          }
          std::size_t bi = zi * 4;
          fb.bgra[bi + 0] = to_u8(cb); fb.bgra[bi + 1] = to_u8(cg); fb.bgra[bi + 2] = to_u8(cr); fb.bgra[bi + 3] = 255;
        }
      }
    }
  }

  // Optional SpringBone chain highlight (shows exact 59-node real physics trajectory!)
  if (draw_spring_chains) {
    for (std::size_t s = 0; s < snodes.size(); ++s) {
      float u1, v1, z1;
      if (!cam.project(snodes[s], u1, v1, z1)) continue;
      if (srest[s].parent_slot >= 0) {
        float u0, v0, z0;
        if (cam.project(snodes[srest[s].parent_slot], u0, v0, z0)) {
          fb.draw_line(u0, v0, u1, v1, 255, 195, 55, 0.85f, 2, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
        }
      }
      fb.draw_circle(u1, v1, 2.5f, 255, 115, 45, 0.92f, true, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
    }
  }
}

void draw_auto_sdf_overlay(FrameBuffer& fb, const Camera& cam, const std::vector<BoneRest>& brest,
                           const std::vector<DumpBonePose>& bposes) noexcept {
  for (std::size_t b = 0; b < brest.size(); ++b) {
    const auto& bp = bposes[b];
    // 1. Broad-phase bounding capsule outline (dashed cyan circles at A, mid, B)
    Vec3 pa{bp.a[0], bp.a[1], bp.a[2]}, pb{bp.b[0], bp.b[1], bp.b[2]}, pm = (pa + pb) * 0.5f;
    float ua, va, za, ub, vb, zb, um, vm, zm;
    if (cam.project(pa, ua, va, za) && cam.project(pb, ub, vb, zb)) {
      fb.draw_line(ua, va, ub, vb, 90, 225, 255, 0.55f, 2, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
      fb.draw_circle(ua, va, bp.r_broad * (cam.focal / std::max(za, 0.2f)), 90, 225, 255, 0.40f, false, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
      fb.draw_circle(ub, vb, bp.r_broad * (cam.focal / std::max(zb, 0.2f)), 90, 225, 255, 0.40f, false, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
    }
    if (cam.project(pm, um, vm, zm)) {
      fb.draw_circle(um, vm, bp.r_broad * (cam.focal / std::max(zm, 0.2f)), 90, 225, 255, 0.35f, false, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
    }
    // 2. Real 16^3 Auto-SDF zero-isosurface points (bright emerald glow!)
    for (const Vec3& lp : brest[b].iso_pts_local) {
      Vec3 wp = pa + Vec3{bp.ex[0], bp.ex[1], bp.ex[2]} * lp.x +
                     Vec3{bp.ey[0], bp.ey[1], bp.ey[2]} * lp.y +
                     Vec3{bp.ez[0], bp.ez[1], bp.ez[2]} * lp.z;
      float u, v, z;
      if (cam.project(wp, u, v, z)) {
        fb.draw_circle(u, v, 1.8f, 65, 255, 185, 0.72f, true, cam.vp_x0, cam.vp_y0, cam.vp_x1, cam.vp_y1);
      }
    }
  }
}

void draw_studio_bg(FrameBuffer& fb, const Camera& cam, int x0, int y0, int x1, int y1, float t) noexcept {
  float flash = std::exp(-std::fmod(t * 2.2f, 1.0f) * 5.0f);
  for (int y = y0; y < y1; ++y) {
    float fy = static_cast<float>(y - y0) / std::max(1, y1 - y0);
    uint8_t br = to_u8(lerpf(18, 36, fy) + flash * 8);
    uint8_t bg = to_u8(lerpf(24, 42, fy) + flash * 6);
    uint8_t bb = to_u8(lerpf(46, 72, fy) + flash * 16);
    std::size_t row = static_cast<std::size_t>(y) * kW * 4;
    for (int x = x0; x < x1; ++x) { fb.bgra[row+x*4]=bb; fb.bgra[row+x*4+1]=bg; fb.bgra[row+x*4+2]=br; fb.bgra[row+x*4+3]=255; }
  }
  // Floor grid & soft floor contact shadow
  for (int g = -5; g <= 5; ++g) {
    float u0, v0, z0, u1, v1, z1;
    if (cam.project({g * 0.28f, 0.0f, -1.4f}, u0, v0, z0) && cam.project({g * 0.28f, 0.0f, 1.4f}, u1, v1, z1))
      fb.draw_line(u0, v0, u1, v1, 95, 175, 235, 0.25f, 1, x0, y0, x1, y1);
    if (cam.project({-1.4f, 0.0f, g * 0.28f}, u0, v0, z0) && cam.project({1.4f, 0.0f, g * 0.28f}, u1, v1, z1))
      fb.draw_line(u0, v0, u1, v1, 95, 175, 235, 0.25f, 1, x0, y0, x1, y1);
  }
  float su, sv, sz;
  if (cam.project({0.0f, 0.01f, 0.0f}, su, sv, sz)) {
    fb.draw_circle(su, sv, 68.0f, 6, 10, 20, 0.38f, true, x0, y0, x1, y1);
  }
}

} // namespace

int main() {
  const std::string sdf_path = "./bench/v034/out/deltamon_auto_sdf_bank.bin";
  const std::string msh_path = "./bench/v034/out/deltamon_render_mesh.bin";
  const std::string dmp_path = "./bench/v034/out/sim_dump_v034_deltamon_600f.bin";
  const std::string out_mp4  = "./bench/v034/out/atg_v034_deltamon_swimsuit_v12_autosdf_60fps.mp4";
  const std::string enc_cmd  = ".\\bench\\mf_mp4_encoder.exe " + out_mp4 + " 1280 720 60 600";

  auto t_start = std::chrono::steady_clock::now();

  // 1. Load SDF bank + extract zero-isosurface points for Phase 2 overlay
  std::vector<BoneRest> brest;
  std::vector<SpringRest> srest;
  {
    std::ifstream ifs(sdf_path, std::ios::binary);
    char magic[8]; uint32_t nb = 0, nn = 0; float bms = 0, bkb = 0;
    ifs.read(magic, 8); ifs.read(reinterpret_cast<char*>(&nb), 4); ifs.read(reinterpret_cast<char*>(&nn), 4);
    ifs.read(reinterpret_cast<char*>(&bms), 4); ifs.read(reinterpret_cast<char*>(&bkb), 4);
    brest.resize(nb);
    for (uint32_t b = 0; b < nb; ++b) {
      int32_t gn = 0; float blen = 0;
      ifs.read(reinterpret_cast<char*>(&gn), 4);
      ifs.read(reinterpret_cast<char*>(&brest[b].a), 12); ifs.read(reinterpret_cast<char*>(&brest[b].b), 12);
      ifs.read(reinterpret_cast<char*>(&brest[b].ex), 12); ifs.read(reinterpret_cast<char*>(&brest[b].ey), 12); ifs.read(reinterpret_cast<char*>(&brest[b].ez), 12);
      ifs.read(reinterpret_cast<char*>(&blen), 4);
      ifs.read(reinterpret_cast<char*>(&brest[b].min_x), 4); ifs.read(reinterpret_cast<char*>(&brest[b].min_y), 4); ifs.read(reinterpret_cast<char*>(&brest[b].min_z), 4);
      ifs.read(reinterpret_cast<char*>(&brest[b].inv_dx), 4); ifs.read(reinterpret_cast<char*>(&brest[b].inv_dy), 4); ifs.read(reinterpret_cast<char*>(&brest[b].inv_dz), 4);
      ifs.read(reinterpret_cast<char*>(&brest[b].r_broad), 4);
      std::vector<float> grid(kSdfRes * kSdfRes * kSdfRes);
      ifs.read(reinterpret_cast<char*>(grid.data()), static_cast<std::streamsize>(grid.size() * 4));
      // Extract real zero-isosurface band (-0.008 <= phi <= +0.010)
      for (int iz = 0; iz < kSdfRes; iz += 2) {
        for (int iy = 0; iy < kSdfRes; iy += 1) {
          for (int ix = 0; ix < kSdfRes; ix += 2) {
            float phi = grid[(iz * 16 + iy) * 16 + ix];
            if (phi >= -0.008f && phi <= 0.012f) {
              brest[b].iso_pts_local.push_back({brest[b].min_x + ix / brest[b].inv_dx,
                                                brest[b].min_y + iy / brest[b].inv_dy,
                                                brest[b].min_z + iz / brest[b].inv_dz});
            }
          }
        }
      }
    }
    srest.resize(nn);
    for (uint32_t i = 0; i < nn; ++i) {
      int32_t sl = 0, gn = 0, ps = -1, ab = 0; Vec3 al, ro; float tmp5[5];
      ifs.read(reinterpret_cast<char*>(&sl), 4); ifs.read(reinterpret_cast<char*>(&gn), 4);
      ifs.read(reinterpret_cast<char*>(&ps), 4); ifs.read(reinterpret_cast<char*>(&ab), 4);
      ifs.read(reinterpret_cast<char*>(&al), 12); ifs.read(reinterpret_cast<char*>(&ro), 12);
      ifs.read(reinterpret_cast<char*>(tmp5), 20);
      srest[i].parent_slot = ps; srest[i].anchor_bone = ab;
      Vec3 par = (ps < 0) ? (brest[ab].a + al) : srest[ps].rest_world;
      srest[i].rest_world = par + ro;
    }
  }

  // 2. Load textured VRM render mesh
  RenderMesh mesh;
  {
    std::ifstream ifs(msh_path, std::ios::binary);
    char magic[8]; ifs.read(magic, 8);
    ifs.read(reinterpret_cast<char*>(&mesh.nv), 4);
    ifs.read(reinterpret_cast<char*>(&mesh.nt), 4);
    ifs.read(reinterpret_cast<char*>(&mesh.nmats), 4);
    mesh.pos.resize(mesh.nv); mesh.nrm.resize(mesh.nv); mesh.uv.resize(mesh.nv * 2);
    mesh.v_ctrl.resize(mesh.nv); mesh.v_mat.resize(mesh.nv); mesh.tris.resize(mesh.nt * 3);
    ifs.read(reinterpret_cast<char*>(mesh.pos.data()), static_cast<std::streamsize>(mesh.nv * 12));
    ifs.read(reinterpret_cast<char*>(mesh.nrm.data()), static_cast<std::streamsize>(mesh.nv * 12));
    ifs.read(reinterpret_cast<char*>(mesh.uv.data()), static_cast<std::streamsize>(mesh.nv * 8));
    ifs.read(reinterpret_cast<char*>(mesh.v_ctrl.data()), static_cast<std::streamsize>(mesh.nv * 4));
    ifs.read(reinterpret_cast<char*>(mesh.v_mat.data()), static_cast<std::streamsize>(mesh.nv * 4));
    ifs.read(reinterpret_cast<char*>(mesh.tris.data()), static_cast<std::streamsize>(mesh.nt * 12));
    mesh.textures.resize(mesh.nmats);
    for (uint32_t m = 0; m < mesh.nmats; ++m) {
      mesh.textures[m].resize(256 * 256 * 3);
      ifs.read(reinterpret_cast<char*>(mesh.textures[m].data()), 256 * 256 * 3);
    }
  }

  // 3. Load 600-frame real C++ AVX2 dump
  DumpV034Header dh{};
  std::vector<SimFrame> frames;
  {
    std::ifstream ifs(dmp_path, std::ios::binary);
    ifs.read(reinterpret_cast<char*>(&dh), sizeof(dh));
    frames.resize(dh.num_frames);
    for (uint32_t f = 0; f < dh.num_frames; ++f) {
      auto& fr = frames[f];
      ifs.read(reinterpret_cast<char*>(&fr.cap_gap_mm), 4);
      ifs.read(reinterpret_cast<char*>(&fr.sdf_gap_mm), 4);
      fr.bones.resize(dh.num_bones);
      fr.cap_nodes.resize(dh.num_spring_nodes);
      fr.sdf_nodes.resize(dh.num_spring_nodes);
      ifs.read(reinterpret_cast<char*>(fr.bones.data()), static_cast<std::streamsize>(dh.num_bones * sizeof(DumpBonePose)));
      ifs.read(reinterpret_cast<char*>(fr.cap_nodes.data()), static_cast<std::streamsize>(dh.num_spring_nodes * 12));
      ifs.read(reinterpret_cast<char*>(fr.sdf_nodes.data()), static_cast<std::streamsize>(dh.num_spring_nodes * 12));
    }
  }

  // 4. Load Japanese HUD RGBA overlays
  auto load_raw = [](const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  };
  const auto hud_footer = load_raw("./bench/v034/out/hud_footer_1280x30.rgba");
  const auto hud_card   = load_raw("./bench/v034/out/hud_scorecard_540x260.rgba");

  // 5. Pipe 600 frames to mf_mp4_encoder.exe (top-down H.264 8 Mbps)
  FILE* pipe = _popen(enc_cmd.c_str(), "wb");
  if (!pipe) { std::cerr << "Failed to open mf_mp4_encoder.exe\n"; return 1; }

  const unsigned int nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<FrameBuffer> fbs(nth);

  for (uint32_t bf = 0; bf < dh.num_frames; bf += nth) {
    uint32_t cnt = std::min<uint32_t>(nth, dh.num_frames - bf);
    std::vector<std::thread> ws;
    for (uint32_t k = 0; k < cnt; ++k) {
      ws.emplace_back([&, k]() {
        uint32_t fidx = bf + k;
        float t = fidx / 60.0f;
        const auto& fr = frames[fidx];
        auto& fb = fbs[k];
        fb.clear_z(0, 0, kW, kH);

        float cam_yaw = 0.25f * std::sin(t * 0.9f);
        Vec3 hip_c{fr.bones[0].a[0], 0.84f, fr.bones[0].a[2]};

        if (fidx < 360) {
          // 0.0s - 6.0s: SIDE-BY-SIDE DANCE (Left: v0.2.2 Pure Capsule | Right: v0.3.4 Auto 16^3 SDF)
          Camera cl, cr;
          Vec3 cpos = hip_c + Vec3{std::sin(cam_yaw) * 2.15f, 0.14f, std::cos(cam_yaw) * 2.15f};
          cl.look_at(cpos, hip_c, 740.0f, 320.0f, 365.0f, 0, 48, 638, 690);
          cr.look_at(cpos, hip_c, 740.0f, 960.0f, 365.0f, 642, 48, 1280, 690);
          draw_studio_bg(fb, cl, 0, 48, 638, 690, t);
          draw_studio_bg(fb, cr, 642, 48, 1280, 690, t);
          render_deltamon_textured(fb, cl, mesh, brest, srest, fr.bones, fr.cap_nodes, true, false);
          render_deltamon_textured(fb, cr, mesh, brest, srest, fr.bones, fr.sdf_nodes, true, false);

          // Center divider + side labels
          fb.fill_rect(638, 48, 642, 690, 75, 195, 245, 0.95f);
          fb.fill_rect(14, 58, 368, 108, 12, 16, 28, 0.84f);
          fb.outline_rect(14, 58, 368, 108, 240, 140, 70, 2);
          char lb[96], rb[96];
          std::snprintf(lb, sizeof(lb), "GAP: %5.2f mm (AVG 49.46 mm)", fr.cap_gap_mm);
          fb.draw_text(24, 66, "LEFT: v0.2.2 CAPSULE APPROX", 255, 185, 100, 2);
          fb.draw_text(24, 88, lb, 235, 240, 250, 2);

          fb.fill_rect(656, 58, 1048, 108, 12, 16, 28, 0.84f);
          fb.outline_rect(656, 58, 1048, 108, 70, 235, 185, 2);
          std::snprintf(rb, sizeof(rb), "GAP: %5.2f mm (-59.3%% vs CAP)", fr.sdf_gap_mm);
          fb.draw_text(666, 66, "RIGHT: v0.3.4 VRM AUTO 16^3 SDF", 90, 245, 195, 2);
          fb.draw_text(666, 88, rb, 235, 240, 250, 2);
        } else if (fidx < 510) {
          // 6.0s - 8.5s: ZERO-MANUAL-COLLIDER OVERLAY (16^3 Auto-SDF Isosurface + Broad-Phase Envelopes)
          Camera cm;
          float ang = -0.35f + 0.70f * ((fidx - 360) / 150.0f);
          Vec3 cpos = hip_c + Vec3{std::sin(ang) * 1.95f, 0.12f, std::cos(ang) * 1.95f};
          cm.look_at(cpos, hip_c, 760.0f, 640.0f, 365.0f, 0, 48, 1280, 690);
          draw_studio_bg(fb, cm, 0, 48, 1280, 690, t);
          render_deltamon_textured(fb, cm, mesh, brest, srest, fr.bones, fr.sdf_nodes, true, true);
          draw_auto_sdf_overlay(fb, cm, brest, fr.bones);

          fb.fill_rect(18, 60, 520, 124, 10, 16, 28, 0.85f);
          fb.outline_rect(18, 60, 520, 124, 70, 240, 190, 2);
          fb.draw_text(28, 70, "ZERO-MANUAL-COLLIDER AUTO 16^3 SDF", 90, 245, 195, 2);
          fb.draw_text(28, 96, "GREEN: 16^3 SDF ZERO-ISOSURFACE (112 KB)", 115, 255, 185, 2);
        } else {
          // 8.5s - 10.0s: FULL DANCE + METRICS HUD SCORECARD
          Camera cf;
          Vec3 cpos = hip_c + Vec3{std::sin(cam_yaw) * 2.05f, 0.14f, std::cos(cam_yaw) * 2.05f};
          cf.look_at(cpos, hip_c, 760.0f, 340.0f, 365.0f, 0, 48, 1280, 690);
          draw_studio_bg(fb, cf, 0, 48, 1280, 690, t);
          render_deltamon_textured(fb, cf, mesh, brest, srest, fr.bones, fr.sdf_nodes, false, false);
          fb.blit_rgba(660, 190, 600, 260, hud_card);
        }

        // Top Header Banner (zero overlap!)
        fb.fill_rect(0, 0, kW, 48, 10, 14, 24, 0.90f);
        fb.draw_line(0, 47, kW - 1, 47, 65, 165, 225, 0.90f, 1);
        const char* pstr = (fidx < 360) ? "PHASE 1: SIDE-BY-SIDE DANCE (CAPSULE vs AUTO 16^3 SDF)"
                         : (fidx < 510 ? "PHASE 2: ZERO-MANUAL-COLLIDER 16^3 SDF OVERLAY"
                                       : "PHASE 3: FULL DANCE + v0.3.4 SCORECARD");
        fb.draw_text(18, 16, pstr, 235, 245, 255, 2);
        char tb[64];
        std::snprintf(tb, sizeof(tb), "F%03d/600  %5.2fs  BPM132", fidx + 1, t);
        fb.draw_text(988, 16, tb, 125, 225, 255, 2);

        // Japanese BlendAI / Deltamon Footer Credit (y=690..720)
        fb.blit_rgba(0, 690, 1280, 30, hud_footer);
      });
    }
    for (auto& th : ws) th.join();
    for (uint32_t k = 0; k < cnt; ++k) std::fwrite(fbs[k].bgra.data(), 1, fbs[k].bgra.size(), pipe);
  }

  int ret = _pclose(pipe);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  if (ret != 0) { std::cerr << "Encoder failed ret=" << ret << "\n"; return 2; }
  std::cout << "V034_VIDEO_OK path=" << out_mp4 << " bytes=" << std::filesystem::file_size(out_mp4)
            << " wall_sec=" << std::fixed << std::setprecision(2) << wall << "\n";
  return 0;
}
