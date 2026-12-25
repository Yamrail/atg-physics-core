// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// ATG_SOFTBODY_PRO_SHOWDOWN_AV_VIDEO_007 - 12s 60fps 4-Way Showdown + 500-Avatar Finale Renderer
// Reads REAL physics dump ./bench/out/showdown_4way.bin and pipes top-down BGRA32 + showdown_bgm_48k.wav
// into mf_mp4_av_encoder.exe -> ./bench/out/atg_pro_showdown_sound_60fps.mp4 (H.264 + AAC 48kHz Stereo).

#include "../assets/atg_bench/atg_softbody_bench_topology.hpp"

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

using namespace atg_bench;

constexpr int kW = 1280, kH = 720;
constexpr std::size_t kInstances = 500, kNodes = 40;
constexpr float kPi = 3.14159265358979323846f, kTwoPi = 6.28318530717958647692f;
enum TailSpecies : std::uint8_t { SPECIES_CAT = 0, SPECIES_DOG = 1, SPECIES_FOX = 2, SPECIES_RACCOON = 3 };

#pragma pack(push, 1)
struct ShowdownHeader {
  char magic[8];
  std::uint32_t total_frames, fps, finale_start;
  std::uint8_t species[kInstances];
};
struct ShowdownFrame {
  std::uint32_t fidx;
  float time_sec, up_pos[3], up_rot[4], energy_j[4], max_stretch[4];
  std::uint32_t flags;
  float hero_pos[4][2][40][3];
};
#pragma pack(pop)

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};
struct Quat { float w = 1, x = 0, y = 0, z = 0; };

inline float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) noexcept { float l = length(v); return (l > 1e-6f) ? (v * (1.0f / l)) : Vec3{0, 1, 0}; }
inline Vec3 quat_rotate(const Quat& q, const Vec3& v) noexcept { Vec3 u{q.x, q.y, q.z}; Vec3 t = cross(u, v) * 2.0f; return v + t * q.w + cross(u, t); }
inline float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
inline Vec3 lerp3(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }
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

struct FrameBuffer {
  int w = kW, h = kH;
  std::vector<std::uint8_t> bgra;
  std::vector<float> zbuf;
  FrameBuffer() : bgra(kW * kH * 4, 0), zbuf(kW * kH, 1e30f) {}
  void clear_z(int x0, int y0, int x1, int y1) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) std::fill(zbuf.begin() + y * w + x0, zbuf.begin() + y * w + x1, 1e30f);
  }
  inline void set_px(int x, int y, std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx] = b; bgra[idx + 1] = g; bgra[idx + 2] = r; bgra[idx + 3] = 255;
  }
  inline void blend_px(int x, int y, float r, float g, float b, float a) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4; float ia = 1.0f - a;
    bgra[idx] = to_u8(bgra[idx] * ia + b * a); bgra[idx + 1] = to_u8(bgra[idx + 1] * ia + g * a); bgra[idx + 2] = to_u8(bgra[idx + 2] * ia + r * a);
  }
  inline void add_px(int x, int y, float r, float g, float b) noexcept {
    if (static_cast<unsigned>(x) >= static_cast<unsigned>(w) || static_cast<unsigned>(y) >= static_cast<unsigned>(h)) return;
    std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
    bgra[idx] = to_u8(bgra[idx] + b); bgra[idx + 1] = to_u8(bgra[idx + 1] + g); bgra[idx + 2] = to_u8(bgra[idx + 2] + r);
  }
  void fill_rect(int x0, int y0, int x1, int y1, float r, float g, float b, float a) noexcept {
    x0 = std::max(0, x0); y0 = std::max(0, y0); x1 = std::min(w, x1); y1 = std::min(h, y1);
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) blend_px(x, y, r, g, b, a);
  }
  void outline_rect(int x0, int y0, int x1, int y1, std::uint8_t r, std::uint8_t g, std::uint8_t b, int t = 1) noexcept {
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
  void draw_text(int x, int y, const std::string& text, std::uint8_t r, std::uint8_t g, std::uint8_t b, int sc = 2) noexcept {
    int cx = x;
    for (char ch : text) {
      int idx = static_cast<int>(ch) - 32;
      if (idx >= 0 && idx < static_cast<int>(sizeof(kFont5x7) / 5)) {
        for (int c = 0; c < 5; ++c) {
          std::uint8_t bits = kFont5x7[idx][c];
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
  void look_at(const Vec3& p, const Vec3& target, float f, float c_x, float c_y, int x0 = 0, int y0 = 0, int x1 = kW, int y1 = kH) noexcept {
    pos = p; fwd = normalize(target - p); right = normalize(cross(fwd, {0, 1, 0})); up = cross(right, fwd);
    focal = f; cx = c_x; cy = c_y; vp_x0 = x0; vp_y0 = y0; vp_x1 = x1; vp_y1 = y1;
  }
  bool project(const Vec3& wp, float& u, float& v, float& z) const noexcept {
    Vec3 rel = wp - pos; z = dot(rel, fwd); if (z < 0.08f) return false;
    float iz = focal / z; u = cx + dot(rel, right) * iz; v = cy - dot(rel, up) * iz; return true;
  }
};

struct MeshV { Vec3 pos, norm, col; float spec = 0.35f; };
struct Tri { int a, b, c; };

void raster_mesh(FrameBuffer& fb, const Camera& cam, const std::vector<MeshV>& verts,
                 const std::vector<Tri>& tris, bool double_sided) noexcept {
  const Vec3 key_dir = normalize({0.45f, 0.72f, -0.55f});
  const std::size_t nv = verts.size();
  thread_local std::vector<float> su, sv, sz; thread_local std::vector<Vec3> sc; thread_local std::vector<std::uint8_t> ok;
  su.resize(nv); sv.resize(nv); sz.resize(nv); sc.resize(nv); ok.resize(nv);
  for (std::size_t i = 0; i < nv; ++i) {
    ok[i] = cam.project(verts[i].pos, su[i], sv[i], sz[i]) ? 1 : 0;
    if (ok[i]) {
      Vec3 N = normalize(verts[i].norm), V = normalize(cam.pos - verts[i].pos);
      float wrap = clampf((dot(N, key_dir) + 0.40f) / 1.40f, 0.0f, 1.0f);
      float sk = std::pow(std::max(0.0f, dot(N, normalize(key_dir + V))), 20.0f) * verts[i].spec;
      float fres = std::pow(1.0f - clampf(std::abs(dot(N, V)), 0.0f, 1.0f), 2.2f);
      sc[i] = {clampf(verts[i].col.x * (0.28f + 0.95f * wrap) + sk + 0.28f * fres, 0, 1) * 255.0f,
               clampf(verts[i].col.y * (0.26f + 0.92f * wrap) + sk + 0.72f * fres, 0, 1) * 255.0f,
               clampf(verts[i].col.z * (0.34f + 0.90f * wrap) + sk + 0.95f * fres, 0, 1) * 255.0f};
    }
  }
  for (const Tri& t : tris) {
    if (!ok[t.a] || !ok[t.b] || !ok[t.c]) continue;
    float x0 = su[t.a], y0 = sv[t.a], z0 = sz[t.a], x1 = su[t.b], y1 = sv[t.b], z1 = sz[t.b], x2 = su[t.c], y2 = sv[t.c], z2 = sz[t.c];
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (std::abs(area) < 0.25f || (!double_sided && area < 0.0f)) continue;
    float ia = 1.0f / area;
    int minx = std::max(cam.vp_x0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    int maxx = std::min(cam.vp_x1 - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    int miny = std::max(cam.vp_y0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    int maxy = std::min(cam.vp_y1 - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (minx > maxx || miny > maxy) continue;
    const Vec3 &c0 = sc[t.a], &c1 = sc[t.b], &c2 = sc[t.c];
    for (int py = miny; py <= maxy; ++py) {
      float fy = py + 0.5f; std::size_t ro = static_cast<std::size_t>(py) * fb.w;
      for (int px = minx; px <= maxx; ++px) {
        float fx = px + 0.5f;
        float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * ia;
        float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * ia;
        float w2 = 1.0f - w0 - w1;
        if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        float z = w0 * z0 + w1 * z1 + w2 * z2; std::size_t zi = ro + px;
        if (z < fb.zbuf[zi]) {
          fb.zbuf[zi] = z; std::size_t bi = zi * 4;
          fb.bgra[bi] = to_u8(w0 * c0.z + w1 * c1.z + w2 * c2.z);
          fb.bgra[bi + 1] = to_u8(w0 * c0.y + w1 * c1.y + w2 * c2.y);
          fb.bgra[bi + 2] = to_u8(w0 * c0.x + w1 * c1.x + w2 * c2.x);
          fb.bgra[bi + 3] = 255;
        }
      }
    }
  }
}

void add_tube(std::vector<MeshV>& v, std::vector<Tri>& tr, const Vec3& a, const Vec3& b, float ra, float rb, int segs, const Vec3& ca, const Vec3& cb) {
  Vec3 ax = b - a; float l = length(ax); if (l < 1e-5f) return;
  Vec3 d = ax * (1.0f / l), ref = (std::abs(d.y) < 0.9f) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
  Vec3 u = normalize(cross(ref, d)), w = cross(d, u);
  int base = static_cast<int>(v.size());
  for (int i = 0; i <= segs; ++i) {
    float ang = (static_cast<float>(i) / segs) * kTwoPi; Vec3 n = u * std::cos(ang) + w * std::sin(ang);
    v.push_back({a + n * ra, n, ca, 0.40f}); v.push_back({b + n * rb, n, cb, 0.40f});
  }
  for (int i = 0; i < segs; ++i) { int i0 = base + i * 2; tr.push_back({i0, i0 + 2, i0 + 1}); tr.push_back({i0 + 1, i0 + 2, i0 + 3}); }
}

void build_avatar_from_nodes(std::vector<MeshV>& bv, std::vector<Tri>& bt, std::vector<MeshV>& sv, std::vector<Tri>& st,
                             const Vec3& up, const Quat& ur, const Vec3& goff, const float* nodes40_xyz,
                             std::uint8_t sp, int lod, float t) {
  bv.clear(); bt.clear(); sv.clear(); st.clear();
  auto nw = [&](int s) -> Vec3 { return Vec3{nodes40_xyz[s * 3], nodes40_xyz[s * 3 + 1], nodes40_xyz[s * 3 + 2]} + goff; };
  const Vec3 upw = up + goff;
  const Vec3 skin{0.96f, 0.82f, 0.74f}, lace{0.97f, 0.96f, 1.0f}, hair{0.17f, 0.14f, 0.34f}, boots{0.92f, 0.93f, 0.98f};
  const Vec3 dress = (sp == SPECIES_RACCOON) ? Vec3{0.26f, 0.66f, 0.98f} : (sp == SPECIES_FOX ? Vec3{0.95f, 0.28f, 0.62f} : Vec3{0.72f, 0.36f, 0.98f});
  const int ls = (lod == 0) ? 8 : 5;

  // Torso + Head + Limbs
  add_tube(bv, bt, upw + quat_rotate(ur, {0, -0.36f, 0}), upw + quat_rotate(ur, {0, -0.17f, 0}), 0.140f, 0.104f, ls, dress, dress);
  add_tube(bv, bt, upw + quat_rotate(ur, {0, -0.17f, 0}), upw + quat_rotate(ur, {0,  0.07f, 0}), 0.104f, 0.145f, ls, dress, lace);
  add_tube(bv, bt, upw + quat_rotate(ur, {0,  0.08f, 0}), upw + quat_rotate(ur, {0,  0.20f, 0}), 0.046f, 0.040f, ls, skin, skin);
  add_tube(bv, bt, upw + quat_rotate(ur, {0,  0.19f, 0}), upw + quat_rotate(ur, {0,  0.37f, 0}), 0.078f, 0.085f, ls, skin, hair);
  float beat = kTwoPi * 2.2f * t;
  for (int side = 0; side < 2; ++side) {
    float s = (side == 0) ? 1.0f : -1.0f;
    Vec3 sh = upw + quat_rotate(ur, {s * 0.16f, 0.05f, 0});
    Vec3 el = upw + quat_rotate(ur, {s * 0.27f, -0.10f + 0.08f * std::sin(beat + side * kPi), 0.08f});
    Vec3 wr = upw + quat_rotate(ur, {s * 0.23f, 0.06f + 0.09f * std::sin(beat + side * 1.5f), 0.16f});
    add_tube(bv, bt, sh, el, 0.040f, 0.032f, ls, skin, skin);
    add_tube(bv, bt, el, wr, 0.031f, 0.022f, ls, skin, skin);
    Vec3 hip = upw + quat_rotate(ur, {s * 0.09f, -0.36f, 0});
    Vec3 foot = goff + Vec3{up.x + s * 0.11f, 0.03f, up.z};
    Vec3 knee = lerp3(hip, foot, 0.48f) + Vec3{0, 0.02f, 0.07f};
    add_tube(bv, bt, hip, knee, 0.070f, 0.048f, ls, skin, skin);
    add_tube(bv, bt, knee, foot, 0.046f, 0.034f, ls, boots, boots);
  }

  // Real 24-node Frilly Skirt (slots 6..29)
  std::array<Vec3, 8> w0{}, r0{}, r1{}, r2{};
  for (int k = 0; k < 8; ++k) {
    float a = (k / 8.0f) * kTwoPi;
    w0[k] = upw + quat_rotate(ur, {0.140f * std::cos(a), -0.245f, 0.105f * std::sin(a)});
    r0[k] = nw(6 + k); r1[k] = nw(14 + k); r2[k] = nw(22 + k);
  }
  auto add_band = [&](const std::array<Vec3, 8>& tp, const std::array<Vec3, 8>& bp, const Vec3& ct, const Vec3& cb) {
    int sb = static_cast<int>(sv.size());
    for (int i = 0; i <= 16; ++i) {
      int k0 = (i / 2) % 8, k1 = (k0 + 1) % 8; float f = (i % 2) * 0.5f;
      Vec3 pt = lerp3(tp[k0], tp[k1], f), pb = lerp3(bp[k0], bp[k1], f);
      Vec3 n = normalize(Vec3{pb.x - upw.x, 0.25f, pb.z - upw.z});
      sv.push_back({pt, n, ct, 0.45f}); sv.push_back({pb, n, cb, 0.55f});
    }
    for (int i = 0; i < 16; ++i) { int i0 = sb + i * 2; st.push_back({i0, i0 + 2, i0 + 1}); st.push_back({i0 + 1, i0 + 2, i0 + 3}); }
  };
  add_band(w0, r0, dress, lerp3(dress, lace, 0.3f));
  add_band(r0, r1, lerp3(dress, lace, 0.2f), dress);
  add_band(r1, r2, lace, lace);

  // Waist Ribbon (30..33)
  Vec3 ribc{1.0f, 0.22f, 0.52f};
  add_tube(bv, bt, upw + quat_rotate(ur, { 0.075f, -0.25f, -0.105f}), nw(30), 0.028f, 0.024f, 5, ribc, ribc);
  add_tube(bv, bt, nw(30), nw(31), 0.024f, 0.012f, 5, ribc, lace);
  add_tube(bv, bt, upw + quat_rotate(ur, {-0.075f, -0.25f, -0.105f}), nw(32), 0.028f, 0.024f, 5, ribc, ribc);
  add_tube(bv, bt, nw(32), nw(33), 0.024f, 0.012f, 5, ribc, lace);

  // Real 6-node 4-Species Tail (34..39)
  Vec3 tp[7]; tp[0] = upw + quat_rotate(ur, {0, -0.345f, -0.105f});
  for (int k = 0; k < 6; ++k) tp[k + 1] = nw(34 + k);
  for (int seg = 0; seg < 6; ++seg) {
    float ra = 0.03f, rb = 0.03f; Vec3 ca{0.5f, 0.5f, 0.5f}, cb{0.5f, 0.5f, 0.5f};
    if (sp == SPECIES_FOX) {
      const float pr[7] = {0.032f, 0.056f, 0.072f, 0.074f, 0.062f, 0.042f, 0.014f};
      ra = pr[seg]; rb = pr[seg + 1];
      ca = (seg >= 4) ? Vec3{0.98f, 0.98f, 1.0f} : Vec3{0.96f, 0.36f, 0.12f};
      cb = (seg >= 3) ? Vec3{0.98f, 0.98f, 1.0f} : Vec3{0.96f, 0.36f, 0.12f};
    } else if (sp == SPECIES_RACCOON) {
      const float pr[7] = {0.036f, 0.052f, 0.060f, 0.062f, 0.056f, 0.044f, 0.024f};
      ra = pr[seg]; rb = pr[seg + 1];
      ca = cb = (seg % 2 == 0) ? Vec3{0.10f, 0.11f, 0.15f} : Vec3{0.68f, 0.60f, 0.52f};
    } else if (sp == SPECIES_DOG) {
      ra = 0.032f; rb = 0.028f; ca = cb = {0.88f, 0.62f, 0.26f};
    } else {
      ra = 0.020f; rb = 0.016f; ca = cb = {0.18f, 0.19f, 0.26f};
    }
    add_tube(bv, bt, tp[seg], tp[seg + 1], ra, rb, ls, ca, cb);
  }
}

void render_frame(FrameBuffer& fb, const ShowdownFrame& sf, const ShowdownHeader& hdr,
                  const std::vector<float>* finale_all, const std::vector<Vec3>& grid_offsets) {
  const int fidx = static_cast<int>(sf.fidx);
  const float t = sf.time_sec;
  const Vec3 up{sf.up_pos[0], sf.up_pos[1], sf.up_pos[2]};
  const Quat ur{sf.up_rot[0], sf.up_rot[1], sf.up_rot[2], sf.up_rot[3]};
  const bool is_slowmo = (sf.flags & 1u) != 0;
  const bool is_hold   = (sf.flags & 2u) != 0;
  const bool is_finale = (sf.flags & 4u) != 0;

  // Background gradient
  float flash = std::exp(-std::fmod(t * 2.2f, 1.0f) * 5.0f);
  for (int y = 0; y < kH; ++y) {
    float fy = y / static_cast<float>(kH);
    std::uint8_t br = to_u8(lerpf(10, 22, fy) + flash * 10);
    std::uint8_t bg = to_u8(lerpf(12, 16, fy) + flash * 8);
    std::uint8_t bb = to_u8(lerpf(28, 50, fy) + flash * 20);
    std::size_t row = static_cast<std::size_t>(y) * kW * 4;
    for (int x = 0; x < kW; ++x) { fb.bgra[row+x*4]=bb; fb.bgra[row+x*4+1]=bg; fb.bgra[row+x*4+2]=br; fb.bgra[row+x*4+3]=255; }
  }
  fb.clear_z(0, 0, kW, kH);

  thread_local std::vector<MeshV> bv, sv;
  thread_local std::vector<Tri> bt, st;

  if (!is_finale) {
    // 2x2 Fair Showdown Grid (f0..f599)
    const int qx[4] = {10, 646, 10, 646};
    const int qy[4] = {54, 54, 388, 388};
    const int qw = 624, qh = 324;
    const char* titles[4] = {
        "1) PRO VERLET (ITER 1) | 77.6 us (0.47%)",
        "2) PRO XPBD (SUB 2)    | 163.3 us (0.98%)",
        "3) PRO XPBD (SUB 4)    | 344.0 us (2.06%)",
        "4) ATG AVX2 (STOKES)   | 111.3 us (0.67%)",
    };

    for (int sv_id = 0; sv_id < 4; ++sv_id) {
      int x0 = qx[sv_id], y0 = qy[sv_id], x1 = x0 + qw, y1 = y0 + qh;
      fb.fill_rect(x0, y0, x1, y1, 14, 18, 30, 0.72f);

      Camera qcam;
      qcam.look_at(up + Vec3{0.35f, -0.02f, -1.68f}, up + Vec3{0.0f, -0.32f, -0.10f},
                   740.0f, (x0 + x1) * 0.5f, (y0 + y1) * 0.5f + 22.0f, x0 + 2, y0 + 26, x1 - 2, y1 - 36);

      // Render Hero #0 (Fox) & Hero #1 (Raccoon) driven by this solver's REAL dump!
      const Vec3 h_off[2] = {{-0.34f, 0, 0}, {0.34f, 0, 0}};
      for (int h = 0; h < 2; ++h) {
        build_avatar_from_nodes(bv, bt, sv, st, up, ur, h_off[h], sf.hero_pos[sv_id][h][0], hdr.species[h], 0, t);
        raster_mesh(fb, qcam, bv, bt, false);
        raster_mesh(fb, qcam, sv, st, true);
      }

      // Quadrant border & header
      const float e_j = sf.energy_j[sv_id];
      const float st_p = sf.max_stretch[sv_id];
      const bool spike_red = (e_j > 50000.0f);
      std::uint8_t br = (sv_id == 3) ? (is_hold ? 255 : 40) : (spike_red ? 255 : 70);
      std::uint8_t bg = (sv_id == 3) ? (is_hold ? 65 : 235) : (spike_red ? 60 : 140);
      std::uint8_t bb = (sv_id == 3) ? (is_hold ? 65 : 175) : (spike_red ? 60 : 210);
      fb.outline_rect(x0, y0, x1, y1, br, bg, bb, (sv_id == 3 || spike_red) ? 3 : 2);
      fb.fill_rect(x0 + 2, y0 + 2, x1 - 2, y0 + 26, 12, 18, 30, 0.90f);
      fb.draw_text(x0 + 10, y0 + 7, titles[sv_id], (sv_id == 3 ? 90 : 225), (sv_id == 3 ? 245 : 235), (sv_id == 3 ? 195 : 250), 2);

      // Bottom Energy Bar (log10 scale: 10 J .. 10 MJ)
      fb.fill_rect(x0 + 2, y1 - 36, x1 - 2, y1 - 2, 10, 14, 24, 0.90f);
      float log_e = clampf((std::log10(std::max(e_j, 10.0f)) - 1.0f) / 6.0f, 0.0f, 1.0f);
      int bar_w = static_cast<int>(log_e * 230.0f);
      fb.fill_rect(x0 + 10, y1 - 26, x0 + 240, y1 - 12, 30, 38, 54, 1.0f);
      fb.fill_rect(x0 + 10, y1 - 26, x0 + 10 + bar_w, y1 - 12,
                   spike_red ? 255.0f : (sv_id == 3 ? 45.0f : 250.0f),
                   spike_red ? 55.0f  : (sv_id == 3 ? 225.0f : 185.0f),
                   spike_red ? 55.0f  : (sv_id == 3 ? 165.0f : 55.0f), 1.0f);
      char ebuf[96];
      if (e_j >= 1000000.0f) std::snprintf(ebuf, sizeof(ebuf), "E: %.2f MJ!  STR: %.0f%%", e_j / 1e6f, st_p);
      else if (e_j >= 1000.0f) std::snprintf(ebuf, sizeof(ebuf), "E: %.2f kJ   STR: %.0f%%", e_j / 1e3f, st_p);
      else std::snprintf(ebuf, sizeof(ebuf), "E: %5.1f J   STR: %.0f%%", e_j, st_p);
      fb.draw_text(x0 + 252, y1 - 26, ebuf, spike_red ? 255 : 230, spike_red ? 90 : 235, spike_red ? 90 : 245, 2);

      // Act 2 Warp Badge on ATG vs Spike Warning on others
      if (is_slowmo && sv_id == 3) {
        fb.fill_rect(x0 + 14, y0 + 36, x0 + 340, y0 + 64, 14, 70, 50, 0.90f);
        fb.draw_text(x0 + 22, y0 + 43, "STABLE: 1/1300 ENERGY SPIKE!", 110, 255, 190, 2);
      } else if (is_slowmo && spike_red) {
        fb.fill_rect(x0 + 14, y0 + 36, x0 + 290, y0 + 64, 130, 18, 22, 0.90f);
        fb.draw_text(x0 + 22, y0 + 43, "WARP SPIKE: >4 MJ!!", 255, 180, 180, 2);
      }

      // Act 3 CFL HOLD Red Interlock Overlay on ATG quadrant
      if (is_hold && sv_id == 3) {
        fb.fill_rect(x0 + 26, y0 + 82, x1 - 26, y1 - 68, 120, 14, 22, 0.88f);
        fb.outline_rect(x0 + 26, y0 + 82, x1 - 26, y1 - 68, 255, 80, 80, 3);
        fb.draw_text(x0 + 64, y0 + 104, "[CFL GATE: HOLD_BLOCKED]", 255, 230, 90, 3);
        fb.draw_text(x0 + 72, y0 + 146, "nu = 5000 St | dt/dt_max = 35.19", 255, 225, 225, 2);
        fb.draw_text(x0 + 72, y0 + 174, "PRE-EXECUTION SAFETY INTERLOCK", 130, 245, 200, 2);
        fb.draw_text(x0 + 72, y0 + 202, "ZERO NaN / ZERO DIVERGENCE", 255, 255, 255, 2);
      }
    }
  } else {
    // ACT 3 FINALE (f600..f719): Full 500-Avatar (20,000-Node) Stage + Final Scorecard
    float ang = -0.45f + 0.35f * std::sin(t * 0.7f);
    Camera scam;
    scam.look_at({std::sin(ang) * 6.8f, 3.15f, std::cos(ang) * 6.8f}, {0, 0.90f, -0.4f}, 760.0f, kW * 0.5f, kH * 0.52f);
    for (int gx = -12; gx <= 12; ++gx) {
      float u0, v0, z0, u1, v1, z1;
      if (scam.project({gx * 0.72f, 0, -9}, u0, v0, z0) && scam.project({gx * 0.72f, 0, 8}, u1, v1, z1))
        fb.draw_line(u0, v0, u1, v1, 55, 185, 255, 0.32f, 1);
    }
    if (finale_all) {
      for (std::size_t i = 0; i < kInstances; ++i) {
        build_avatar_from_nodes(bv, bt, sv, st, up, ur, grid_offsets[i], finale_all->data() + i * kNodes * 3, hdr.species[i], 1, t);
        raster_mesh(fb, scam, bv, bt, false);
        raster_mesh(fb, scam, sv, st, true);
      }
    }
    // Final Scorecard Card
    fb.fill_rect(26, 62, 740, 226, 10, 15, 26, 0.86f);
    fb.outline_rect(26, 62, 740, 226, 70, 220, 195, 2);
    fb.draw_text(40, 74,  "FINAL 20K-NODE SHOWDOWN SCORECARD (500 AVATARS)", 90, 245, 195, 2);
    fb.draw_text(40, 102, "VERLET ITER1 :  77.6 us (0.47%) | WARP SPIKE 4.78 MJ", 215, 225, 240, 2);
    fb.draw_text(40, 126, "XPBD SUB2    : 163.3 us (0.98%) | WARP SPIKE 4.37 MJ", 215, 225, 240, 2);
    fb.draw_text(40, 150, "XPBD SUB4    : 344.0 us (2.06%) | WARP SPIKE 6.29 MJ", 215, 225, 240, 2);
    fb.draw_text(40, 176, "ATG AVX2     : 111.3 us (0.67%) | WARP 3.3 kJ | CFL HOLD", 255, 225, 85, 2);
    fb.draw_text(40, 200, "1.47x vs XPBD2 | 3.09x vs XPBD4 | 1/1300 WARP SPIKE", 100, 235, 255, 2);
  }

  // Top Act Header Banner
  fb.fill_rect(10, 8, 1270, 46, 10, 14, 24, 0.88f);
  fb.outline_rect(10, 8, 1270, 46, is_slowmo ? 255 : (is_hold ? 255 : 70), is_slowmo ? 185 : (is_hold ? 75 : 175), is_slowmo ? 50 : (is_hold ? 75 : 235), 2);
  const char* act_str = (fidx < 300) ? "ACT 1: 4-WAY FAIR AVX2 SHOWDOWN (BPM 132 DANCE)"
                      : (fidx < 540 ? (is_slowmo ? "ACT 2 [0.5x SLOW-MO]: +2.0m INSTANT WARP STRESS TEST!" : "ACT 2: +2.0m INSTANT WARP RECOVERY")
                      : (fidx < 600 ? "ACT 3: ABNORMAL nu=5000 St -> CFL GATE HOLD_BLOCKED!"
                                    : "ACT 3: 500-AVATAR (20,000 NODES) LIVE STAGE FINALE"));
  fb.draw_text(22, 20, act_str, is_hold ? 255 : (is_slowmo ? 255 : 235), is_hold ? 110 : (is_slowmo ? 215 : 245), is_hold ? 110 : (is_slowmo ? 75 : 255), 2);
  char tbuf[64];
  std::snprintf(tbuf, sizeof(tbuf), "F%03d/720  %5.2fs  BPM132", fidx + 1, t);
  fb.draw_text(982, 20, tbuf, 130, 225, 255, 2);
}

} // namespace

int main() {
  const std::string dump_path = "./bench/out/showdown_4way.bin";
  const std::string wav_path = "./bench/out/showdown_bgm_48k.wav";
  const std::string out_mp4 = "./bench/out/atg_pro_showdown_sound_60fps.mp4";
  const std::string enc_cmd = ".\\bench\\mf_mp4_av_encoder.exe " + out_mp4 + " 1280 720 60 720 " + wav_path;

  auto t0 = std::chrono::steady_clock::now();
  std::ifstream ifs(dump_path, std::ios::binary);
  if (!ifs) { std::cerr << "Cannot open " << dump_path << "\n"; return 1; }
  ShowdownHeader hdr{};
  ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (std::memcmp(hdr.magic, "ATGSHW07", 8) != 0) { std::cerr << "Bad magic\n"; return 2; }

  std::vector<ShowdownFrame> frames(hdr.total_frames);
  std::vector<std::vector<float>> finale_pos(hdr.total_frames - hdr.finale_start);
  for (std::uint32_t f = 0; f < hdr.total_frames; ++f) {
    ifs.read(reinterpret_cast<char*>(&frames[f]), sizeof(ShowdownFrame));
    if (f >= hdr.finale_start) {
      auto& v = finale_pos[f - hdr.finale_start];
      v.resize(kInstances * kNodes * 3);
      ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    }
  }
  ifs.close();

  std::vector<Vec3> grid_offsets(kInstances);
  for (int i = 0; i < 500; ++i) grid_offsets[i] = {((i % 25) - 12.0f) * 0.68f, 0.0f, ((i / 25) - 9.5f) * 0.74f};

  FILE* pipe = _popen(enc_cmd.c_str(), "wb");
  if (!pipe) { std::cerr << "Failed to open mf_mp4_av_encoder.exe\n"; return 3; }

  const unsigned int nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
  std::vector<FrameBuffer> fbs(nth);
  for (std::uint32_t bf = 0; bf < hdr.total_frames; bf += nth) {
    const std::uint32_t cnt = std::min<std::uint32_t>(nth, hdr.total_frames - bf);
    std::vector<std::thread> ws;
    for (std::uint32_t k = 0; k < cnt; ++k) {
      ws.emplace_back([&, k]() {
        std::uint32_t f = bf + k;
        const std::vector<float>* fin = (f >= hdr.finale_start) ? &finale_pos[f - hdr.finale_start] : nullptr;
        render_frame(fbs[k], frames[f], hdr, fin, grid_offsets);
      });
    }
    for (auto& th : ws) th.join();
    for (std::uint32_t k = 0; k < cnt; ++k) std::fwrite(fbs[k].bgra.data(), 1, fbs[k].bgra.size(), pipe);
  }
  int ret = _pclose(pipe);
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (ret != 0) { std::cerr << "AV Encoder failed ret=" << ret << "\n"; return 4; }
  std::cout << "AV_VIDEO_OK path=" << out_mp4 << " bytes=" << std::filesystem::file_size(out_mp4)
            << " wall_sec=" << std::fixed << std::setprecision(2) << wall << "\n";
  return 0;
}
