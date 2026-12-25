// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Takehiro Otsu (YamRail / SIEVE)
// Windows Media Foundation H.264 + AAC MP4 Muxer
// Reads top-down BGRA32 video frames from stdin + 16-bit 48kHz Stereo WAV file,
// interleaves H.264 (8 Mbps) + AAC (192 kbps) into a single MP4.
// Usage: mf_mp4_av_encoder.exe <out.mp4> <w> <h> <fps> <num_frames> <audio.wav>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <io.h>
#include <string>
#include <vector>

#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
#pragma comment(lib, "ole32.lib")

static bool load_wav_pcm16(const std::string& path, std::vector<std::int16_t>& pcm,
                           UINT32& sample_rate, UINT32& channels) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) return false;
  char riff[12];
  ifs.read(riff, 12);
  if (std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0) return false;
  sample_rate = 48000;
  channels = 2;
  while (ifs) {
    char cid[4];
    std::uint32_t csz = 0;
    ifs.read(cid, 4);
    ifs.read(reinterpret_cast<char*>(&csz), 4);
    if (!ifs) break;
    if (std::memcmp(cid, "fmt ", 4) == 0) {
      std::vector<std::uint8_t> fmt(csz);
      ifs.read(reinterpret_cast<char*>(fmt.data()), csz);
      if (csz >= 16) {
        std::uint16_t ch = 0;
        std::uint32_t sr = 0;
        std::memcpy(&ch, fmt.data() + 2, 2);
        std::memcpy(&sr, fmt.data() + 4, 4);
        channels = ch;
        sample_rate = sr;
      }
    } else if (std::memcmp(cid, "data", 4) == 0) {
      pcm.resize(csz / 2);
      ifs.read(reinterpret_cast<char*>(pcm.data()), csz);
      return true;
    } else {
      ifs.seekg(csz, std::ios::cur);
    }
  }
  return false;
}

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "Usage: %s <out.mp4> <w> <h> <fps> <frames> <audio.wav>\n", argv[0]);
    return 1;
  }
  const std::string out_utf8 = argv[1];
  const UINT32 width = static_cast<UINT32>(std::strtoul(argv[2], nullptr, 10));
  const UINT32 height = static_cast<UINT32>(std::strtoul(argv[3], nullptr, 10));
  const UINT32 fps = static_cast<UINT32>(std::strtoul(argv[4], nullptr, 10));
  const UINT32 num_frames = static_cast<UINT32>(std::strtoul(argv[5], nullptr, 10));
  const std::string wav_path = argv[6];

  std::vector<std::int16_t> pcm;
  UINT32 sample_rate = 48000, channels = 2;
  if (!load_wav_pcm16(wav_path, pcm, sample_rate, channels)) {
    std::fprintf(stderr, "Failed to load WAV: %s\n", wav_path.c_str());
    return 2;
  }

  _setmode(_fileno(stdin), _O_BINARY);
  std::wstring out_wide(out_utf8.begin(), out_utf8.end());

  HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
  if (FAILED(hr)) return 3;
  hr = MFStartup(MF_VERSION);
  if (FAILED(hr)) { CoUninitialize(); return 4; }

  IMFSinkWriter* writer = nullptr;
  IMFMediaType *v_out = nullptr, *v_in = nullptr, *a_out = nullptr, *a_in = nullptr;
  DWORD v_stream = 0, a_stream = 0;

  do {
    hr = MFCreateSinkWriterFromURL(out_wide.c_str(), nullptr, nullptr, &writer);
    if (FAILED(hr)) { std::fprintf(stderr, "CreateSinkWriter failed: 0x%08lx\n", hr); break; }

    // 1. Video Stream: H.264 8 Mbps
    MFCreateMediaType(&v_out);
    v_out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    v_out->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
    v_out->SetUINT32(MF_MT_AVG_BITRATE, 8000000);
    v_out->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(v_out, MF_MT_FRAME_SIZE, width, height);
    MFSetAttributeRatio(v_out, MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(v_out, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    hr = writer->AddStream(v_out, &v_stream);
    if (FAILED(hr)) { std::fprintf(stderr, "AddStream video failed: 0x%08lx\n", hr); break; }

    // 2. Audio Stream: AAC 48 kHz Stereo 192 kbps (24000 bytes/sec)
    MFCreateMediaType(&a_out);
    a_out->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    a_out->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_AAC);
    a_out->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    a_out->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate);
    a_out->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, channels);
    a_out->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, 24000); // 192 kbps
    a_out->SetUINT32(MF_MT_AAC_PAYLOAD_TYPE, 0);
    a_out->SetUINT32(MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, 0x29);
    hr = writer->AddStream(a_out, &a_stream);
    if (FAILED(hr)) { std::fprintf(stderr, "AddStream audio failed: 0x%08lx\n", hr); break; }

    // Video Input: Top-Down RGB32 (BGRA32, positive stride)
    MFCreateMediaType(&v_in);
    v_in->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    v_in->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    v_in->SetUINT32(MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
    MFSetAttributeSize(v_in, MF_MT_FRAME_SIZE, width, height);
    MFSetAttributeRatio(v_in, MF_MT_FRAME_RATE, fps, 1);
    MFSetAttributeRatio(v_in, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
    v_in->SetUINT32(MF_MT_DEFAULT_STRIDE, width * 4);
    hr = writer->SetInputMediaType(v_stream, v_in, nullptr);
    if (FAILED(hr)) { std::fprintf(stderr, "SetInput video failed: 0x%08lx\n", hr); break; }

    // Audio Input: 16-bit Stereo PCM
    MFCreateMediaType(&a_in);
    a_in->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Audio);
    a_in->SetGUID(MF_MT_SUBTYPE, MFAudioFormat_PCM);
    a_in->SetUINT32(MF_MT_AUDIO_BITS_PER_SAMPLE, 16);
    a_in->SetUINT32(MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate);
    a_in->SetUINT32(MF_MT_AUDIO_NUM_CHANNELS, channels);
    a_in->SetUINT32(MF_MT_AUDIO_BLOCK_ALIGNMENT, channels * 2);
    a_in->SetUINT32(MF_MT_AUDIO_AVG_BYTES_PER_SECOND, sample_rate * channels * 2);
    hr = writer->SetInputMediaType(a_stream, a_in, nullptr);
    if (FAILED(hr)) { std::fprintf(stderr, "SetInput audio failed: 0x%08lx\n", hr); break; }

    hr = writer->BeginWriting();
    if (FAILED(hr)) { std::fprintf(stderr, "BeginWriting failed: 0x%08lx\n", hr); break; }

    const DWORD v_bytes = width * height * 4;
    const LONGLONG v_dur = 10000000LL / static_cast<LONGLONG>(fps);
    const std::size_t total_audio_frames = pcm.size() / channels;
    const std::size_t audio_chunk_frames = 1024;
    std::size_t audio_pos = 0;

    std::vector<std::uint8_t> vbuf(v_bytes);

    auto write_audio_chunk = [&](std::size_t count) -> HRESULT {
      const DWORD abytes = static_cast<DWORD>(count * channels * 2);
      IMFMediaBuffer* mb = nullptr;
      IMFSample* smp = nullptr;
      HRESULT ahr = MFCreateMemoryBuffer(abytes, &mb);
      if (FAILED(ahr)) return ahr;
      BYTE* dst = nullptr;
      ahr = mb->Lock(&dst, nullptr, nullptr);
      if (SUCCEEDED(ahr)) {
        std::memcpy(dst, pcm.data() + audio_pos * channels, abytes);
        mb->Unlock();
        mb->SetCurrentLength(abytes);
      }
      if (SUCCEEDED(ahr)) ahr = MFCreateSample(&smp);
      if (SUCCEEDED(ahr)) {
        LONGLONG ts = static_cast<LONGLONG>(audio_pos) * 10000000LL / static_cast<LONGLONG>(sample_rate);
        LONGLONG dur = static_cast<LONGLONG>(count) * 10000000LL / static_cast<LONGLONG>(sample_rate);
        smp->AddBuffer(mb);
        smp->SetSampleTime(ts);
        smp->SetSampleDuration(dur);
        ahr = writer->WriteSample(a_stream, smp);
      }
      if (smp) smp->Release();
      if (mb) mb->Release();
      audio_pos += count;
      return ahr;
    };

    for (UINT32 f = 0; f < num_frames; ++f) {
      std::size_t got = std::fread(vbuf.data(), 1, v_bytes, stdin);
      if (got != v_bytes) { hr = E_FAIL; break; }

      LONGLONG v_ts = static_cast<LONGLONG>(f) * v_dur;

      // Interleave audio chunks up to current video timestamp
      while (audio_pos < total_audio_frames) {
        LONGLONG a_ts = static_cast<LONGLONG>(audio_pos) * 10000000LL / static_cast<LONGLONG>(sample_rate);
        if (a_ts > v_ts) break;
        std::size_t cnt = std::min(audio_chunk_frames, total_audio_frames - audio_pos);
        hr = write_audio_chunk(cnt);
        if (FAILED(hr)) break;
      }
      if (FAILED(hr)) break;

      IMFMediaBuffer* mb = nullptr;
      IMFSample* smp = nullptr;
      hr = MFCreateMemoryBuffer(v_bytes, &mb);
      if (FAILED(hr)) break;
      BYTE* dst = nullptr;
      hr = mb->Lock(&dst, nullptr, nullptr);
      if (SUCCEEDED(hr)) {
        std::memcpy(dst, vbuf.data(), v_bytes); // Top-down BGRA32 (positive stride)
        mb->Unlock();
        mb->SetCurrentLength(v_bytes);
      }
      if (SUCCEEDED(hr)) hr = MFCreateSample(&smp);
      if (SUCCEEDED(hr)) {
        smp->AddBuffer(mb);
        smp->SetSampleTime(v_ts);
        smp->SetSampleDuration(v_dur);
        hr = writer->WriteSample(v_stream, smp);
      }
      if (smp) smp->Release();
      if (mb) mb->Release();
      if (FAILED(hr)) break;
    }

    // Flush remaining audio frames
    while (SUCCEEDED(hr) && audio_pos < total_audio_frames) {
      std::size_t cnt = std::min(audio_chunk_frames, total_audio_frames - audio_pos);
      hr = write_audio_chunk(cnt);
    }

    if (SUCCEEDED(hr)) hr = writer->Finalize();
  } while (false);

  if (a_in) a_in->Release();
  if (a_out) a_out->Release();
  if (v_in) v_in->Release();
  if (v_out) v_out->Release();
  if (writer) writer->Release();
  MFShutdown();
  CoUninitialize();
  return SUCCEEDED(hr) ? 0 : 5;
}
