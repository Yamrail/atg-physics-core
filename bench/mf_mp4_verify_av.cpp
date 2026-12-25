// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// Decodes and verifies BOTH Video (H.264) and Audio (AAC) streams in an MP4 via IMFSourceReader
// Usage: mf_mp4_verify_av.exe <in.mp4> <frame1> <out1.bmp> [frame2 out2.bmp ...]

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")

static void write_bmp(const std::string& path, const std::uint8_t* bgra, int w, int h, int stride) {
  std::ofstream ofs(path, std::ios::binary);
  const int row_bytes = w * 3;
  const int img_size = row_bytes * h;
  std::uint8_t hdr[54] = {0};
  hdr[0] = 'B'; hdr[1] = 'M';
  int fs = 54 + img_size, off = 54, isz = 40;
  std::uint16_t pl = 1, bpp = 24;
  std::memcpy(hdr + 2, &fs, 4); std::memcpy(hdr + 10, &off, 4); std::memcpy(hdr + 14, &isz, 4);
  std::memcpy(hdr + 18, &w, 4); std::memcpy(hdr + 22, &h, 4);
  std::memcpy(hdr + 26, &pl, 2); std::memcpy(hdr + 28, &bpp, 2); std::memcpy(hdr + 34, &img_size, 4);
  ofs.write(reinterpret_cast<const char*>(hdr), 54);
  std::vector<std::uint8_t> row(row_bytes);
  for (int y = h - 1; y >= 0; --y) {
    const std::uint8_t* src = bgra + static_cast<std::size_t>(y) * stride;
    for (int x = 0; x < w; ++x) { row[x*3]=src[x*4]; row[x*3+1]=src[x*4+1]; row[x*3+2]=src[x*4+2]; }
    ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  std::string in_utf8 = argv[1];
  std::wstring in_wide(in_utf8.begin(), in_utf8.end());
  std::vector<std::pair<int, std::string>> targets;
  for (int i = 2; i + 1 < argc; i += 2) targets.emplace_back(std::atoi(argv[i]), argv[i + 1]);

  CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
  MFStartup(MF_VERSION);

  IMFAttributes* attrs = nullptr;
  IMFSourceReader* reader = nullptr;
  MFCreateAttributes(&attrs, 1);
  attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
  HRESULT hr = MFCreateSourceReaderFromURL(in_wide.c_str(), attrs, &reader);
  if (FAILED(hr)) { std::fprintf(stderr, "Open failed: 0x%08lx\n", hr); return 2; }

  // Inspect native audio & video media types
  IMFMediaType *nat_v = nullptr, *nat_a = nullptr;
  GUID v_sub = GUID_NULL, a_sub = GUID_NULL;
  UINT32 a_sr = 0, a_ch = 0, a_bps = 0;
  if (SUCCEEDED(reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, &nat_v))) {
    nat_v->GetGUID(MF_MT_SUBTYPE, &v_sub);
    nat_v->Release();
  }
  bool has_audio = false;
  if (SUCCEEDED(reader->GetNativeMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, &nat_a))) {
    has_audio = true;
    nat_a->GetGUID(MF_MT_SUBTYPE, &a_sub);
    nat_a->GetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, &a_sr);
    nat_a->GetUINT32(MF_MT_AUDIO_NUM_CHANNELS, &a_ch);
    nat_a->GetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, &a_bps);
    nat_a->Release();
  }

  // Decode video to RGB32
  IMFMediaType* v_out = nullptr;
  MFCreateMediaType(&v_out);
  v_out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
  v_out->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
  reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, nullptr, v_out);
  v_out->Release();

  IMFMediaType* cur_v = nullptr;
  UINT32 w = 0, h = 0, fps_n = 0, fps_d = 1, stride = 0;
  reader->GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM, &cur_v);
  MFGetAttributeSize(cur_v, MF_MT_FRAME_SIZE, &w, &h);
  MFGetAttributeRatio(cur_v, MF_MT_FRAME_RATE, &fps_n, &fps_d);
  stride = w * 4;
  cur_v->GetUINT32(MF_MT_DEFAULT_STRIDE, &stride);
  cur_v->Release();

  int v_frames = 0;
  while (true) {
    DWORD flags = 0; LONGLONG ts = 0; IMFSample* smp = nullptr;
    hr = reader->ReadSample(MF_SOURCE_READER_FIRST_VIDEO_STREAM, 0, nullptr, &flags, &ts, &smp);
    if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) { if (smp) smp->Release(); break; }
    if (smp) {
      for (const auto& kv : targets) {
        if (kv.first == v_frames) {
          IMFMediaBuffer* mb = nullptr;
          if (SUCCEEDED(smp->ConvertToContiguousBuffer(&mb))) {
            BYTE* p = nullptr; DWORD ml = 0, cl = 0;
            if (SUCCEEDED(mb->Lock(&p, &ml, &cl))) {
              write_bmp(kv.second, p, static_cast<int>(w), static_cast<int>(h), static_cast<int>(stride));
              mb->Unlock();
            }
            mb->Release();
          }
        }
      }
      smp->Release();
      ++v_frames;
    }
  }

  // Decode audio to PCM16 and measure peak / RMS / duration
  double a_dur_sec = 0.0, a_peak = 0.0, a_rms = 0.0;
  std::size_t a_samples = 0;
  if (has_audio) {
    IMFMediaType* a_out = nullptr;
    MFCreateMediaType(&a_out);
    a_out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    a_out->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
    a_out->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    reader->SetCurrentMediaType(MF_SOURCE_READER_FIRST_AUDIO_STREAM, nullptr, a_out);
    a_out->Release();

    double sum_sq = 0.0;
    while (true) {
      DWORD flags = 0; LONGLONG ts = 0; IMFSample* smp = nullptr;
      hr = reader->ReadSample(MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, nullptr, &flags, &ts, &smp);
      if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) { if (smp) smp->Release(); break; }
      if (smp) {
        IMFMediaBuffer* mb = nullptr;
        if (SUCCEEDED(smp->ConvertToContiguousBuffer(&mb))) {
          BYTE* p = nullptr; DWORD ml = 0, cl = 0;
          if (SUCCEEDED(mb->Lock(&p, &ml, &cl))) {
            const std::int16_t* s16 = reinterpret_cast<const std::int16_t*>(p);
            std::size_t cnt = cl / 2;
            for (std::size_t i = 0; i < cnt; ++i) {
              double v = std::abs(static_cast<double>(s16[i])) / 32768.0;
              if (v > a_peak) a_peak = v;
              sum_sq += v * v;
            }
            a_samples += cnt;
            mb->Unlock();
          }
          mb->Release();
        }
        smp->Release();
      }
    }
    if (a_sr > 0 && a_ch > 0) a_dur_sec = static_cast<double>(a_samples) / (a_sr * a_ch);
    if (a_samples > 0) a_rms = std::sqrt(sum_sq / static_cast<double>(a_samples));
  }

  double peak_dbfs = (a_peak > 1e-9) ? (20.0 * std::log10(a_peak)) : -120.0;
  double rms_dbfs = (a_rms > 1e-9) ? (20.0 * std::log10(a_rms)) : -120.0;

  std::printf("VERIFY_VIDEO codec=%s res=%ux%u fps=%u/%u frames=%d dur=%.2fs\n",
              (v_sub == MFVideoFormat_H264 ? "H264" : "OTHER"), w, h, fps_n, fps_d, v_frames,
              static_cast<double>(v_frames) * fps_d / std::max(1u, fps_n));
  std::printf("VERIFY_AUDIO present=%s codec=%s sr=%u ch=%u kbps=%u dur=%.2fs peak=%.4f(%.2fdBFS) rms=%.4f(%.2fdBFS)\n",
              has_audio ? "YES" : "NO",
              (a_sub == MFAudioFormat_AAC ? "AAC" : "OTHER"),
              a_sr, a_ch, (a_bps * 8) / 1000, a_dur_sec, a_peak, peak_dbfs, a_rms, rms_dbfs);

  reader->Release();
  attrs->Release();
  MFShutdown();
  CoUninitialize();
  return 0;
}
