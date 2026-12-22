/*
Adapted from Nvidia video sdk, FFmepgStreamer.
*/
#pragma once
extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
};
#include <fstream>

class FFmpegWriter {
  public:
    FFmpegWriter(AVCodecID eCodecId, int nWidth, int nHeight, int nFps,
                 const char *szOutFilePath, const char *metadata_file,
                 const uint8_t *extradata = nullptr, int extradata_size = 0);
    ~FFmpegWriter();
    // Crash-safe files. A plain mp4 keeps its index (moov) in memory until
    // the file is closed, so a chunk interrupted by a crash or power cut is
    // unreadable. When enabled, new writers produce a fragmented mp4: a
    // self-contained fragment per GOP, readable up to the last complete one.
    // Applies to AV1 only (H.264/HEVC files stay plain mp4). Also enabled by
    // the environment variable ORANGE_FRAGMENTED_MP4=1.
    static void set_fragmented(bool on);
    // is_keyframe (optional) reports whether the packet was flagged as a key
    // frame (IDR / parameter sets) in the container.
    bool write_packet(uint8_t *pData, int nBytes, int nPts,
                      bool *is_keyframe = nullptr);

  private:
    AVFormatContext *oc = NULL;
    AVStream *vs = NULL;
    int nFps = 0;
    std::ofstream *metadata;
};
