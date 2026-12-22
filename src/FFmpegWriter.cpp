#include "FFmpegWriter.h"
#include "libavutil/rational.h"
#include <cstdio>  // for FILE*
#include <cstdlib> // for getenv
#include <cstring> // for memcpy
#include <iostream>

static bool g_fragmented = [] {
    const char *e = getenv("ORANGE_FRAGMENTED_MP4");
    return e && e[0] == '1';
}();
void FFmpegWriter::set_fragmented(bool on) { g_fragmented = on; }

FFmpegWriter::FFmpegWriter(AVCodecID eCodecId, int nWidth, int nHeight,
                           int nFps, const char *szOutFilePath,
                           const char *metadata_file, const uint8_t *extradata,
                           int extradata_size)
    : nFps(nFps) {
    oc = avformat_alloc_context();
    if (!oc) {
        printf("FFMPEG: avformat_alloc_context error");
        return;
    }

    // Set format on oc
    AVOutputFormat *fmt = av_guess_format("mp4", NULL, NULL);
    if (!fmt) {
        printf("Invalid format");
        return;
    }
    fmt->video_codec = eCodecId;
    oc->oformat = fmt;

    // Add video stream to oc
    vs = avformat_new_stream(oc, NULL);
    if (!vs) {
        printf("FFMPEG: Could not alloc video stream");
        return;
    }
    vs->id = 0;

    // Set video parameters
    AVCodecParameters *vpar = vs->codecpar;
    vpar->codec_id = fmt->video_codec;
    vpar->codec_type = AVMEDIA_TYPE_VIDEO;
    vpar->width = nWidth;
    vpar->height = nHeight;
    // Set correct codec_tag for Apple compatibility
    if (vpar->codec_id == AV_CODEC_ID_H264) {
        vpar->codec_tag = MKTAG('a', 'v', 'c', '1');
    } else if (vpar->codec_id == AV_CODEC_ID_HEVC) {
        vpar->codec_tag = MKTAG('h', 'v', 'c', '1');
    }

    // Codec configuration known up front (AV1: the sequence header OBU). With
    // it the muxer writes a complete av1C box; without it the box is empty,
    // which FFmpeg 4.x demuxers refuse ("Empty AV1 Codec Configuration Box").
    if (extradata && extradata_size > 0) {
        vpar->extradata = (uint8_t *)av_mallocz(extradata_size +
                                                AV_INPUT_BUFFER_PADDING_SIZE);
        if (vpar->extradata) {
            memcpy(vpar->extradata, extradata, extradata_size);
            vpar->extradata_size = extradata_size;
        }
    }

    vs->time_base = AVRational{1, 90000};
    vs->r_frame_rate = (AVRational){nFps, 1};

    // Everything is ready. Now open the output stream.
    if (avio_open(&oc->pb, szOutFilePath, AVIO_FLAG_WRITE) < 0) {
        printf("FFMPEG: Could not open %s", szOutFilePath);
        return;
    }

    // Write the container header
    AVDictionary *mux_opts = NULL;
    // AV1 only: its codec configuration is known before the first packet.
    // H.264/HEVC parameter sets reach the muxer with the first packet, too
    // late for the up-front header a fragmented file needs.
    if (g_fragmented && eCodecId == AV_CODEC_ID_AV1)
        av_dict_set(&mux_opts, "movflags",
                    "frag_keyframe+empty_moov+default_base_moof", 0);
    int hdr_ret = avformat_write_header(oc, &mux_opts);
    av_dict_free(&mux_opts);
    if (hdr_ret) {
        printf("FFMPEG: avformat_write_header error!");
        return;
    }

    // metadata = new std::ofstream();
    // metadata->open(metadata_file);
    // if (!(*metadata)) {
    //     std::cout << "File did not open!";
    //     return;
    // }
}

FFmpegWriter::~FFmpegWriter() {
    // if (metadata) {
    //     metadata->close();
    //     delete metadata;
    // }

    if (oc) {
        av_write_trailer(oc);
        avio_close(oc->pb);
        avformat_free_context(oc);
    }
}

// Walk the OBUs of one AV1 temporal unit (low-overhead format: every OBU
// carries its size) and report whether it contains a sequence header
// (obu_type 1). NVENC is configured to emit one with every key frame and
// only then, so this identifies key frames without parsing frame headers.
static bool av1_has_sequence_header(const uint8_t *p, int n) {
    int i = 0;
    while (i < n) {
        uint8_t hdr = p[i++];
        int type = (hdr >> 3) & 0xF;
        bool has_ext = hdr & 0x4;
        bool has_size = hdr & 0x2;
        if (has_ext)
            i++;
        if (!has_size) // last OBU of the unit may omit its size
            return type == 1;
        uint64_t size = 0;
        for (int shift = 0; shift < 56 && i < n; shift += 7) {
            uint8_t b = p[i++];
            size |= (uint64_t)(b & 0x7F) << shift;
            if (!(b & 0x80))
                break;
        }
        if (type == 1)
            return true;
        if (size > (uint64_t)(n - i))
            return false; // malformed
        i += (int)size;
    }
    return false;
}

bool FFmpegWriter::write_packet(uint8_t *pData, int nBytes, int nPts,
                                bool *is_keyframe_out) {
    AVPacket *pkt = av_packet_alloc();
    if (!pkt) {
        std::cerr << "Failed to allocate AVPacket\n";
        return false;
    }

    pkt->data = pData;
    pkt->size = nBytes;
    pkt->pts = av_rescale_q(nPts, AVRational{1, nFps}, vs->time_base);
    pkt->dts = pkt->pts;
    pkt->stream_index = vs->index;
    pkt->duration = av_rescale_q(1, AVRational{1, nFps}, vs->time_base);

    bool is_keyframe = false;

    if (vs->codecpar->codec_id == AV_CODEC_ID_AV1) {
        is_keyframe = av1_has_sequence_header(pData, nBytes);
    } else if (nBytes >= 6 && !memcmp(pData, "\x00\x00\x00\x01", 4)) {
        uint8_t nal_unit_type = pData[4] & 0x1F; // H.264
        if (nal_unit_type == 5 || nal_unit_type == 7)
            is_keyframe = true;

        uint8_t hevc_nal_type = (pData[4] >> 1) & 0x3F; // HEVC
        if (hevc_nal_type == 19 || hevc_nal_type == 20 || hevc_nal_type == 32 ||
            hevc_nal_type == 33)
            is_keyframe = true;
    }

    if (is_keyframe)
        pkt->flags |= AV_PKT_FLAG_KEY;
    if (is_keyframe_out)
        *is_keyframe_out = is_keyframe;

    // if (metadata && metadata->is_open()) {
    //     *metadata << "frame_id: " << nPts
    //               << ", keyframe: " << (is_keyframe ? 1 : 0)
    //               << ", pts: " << pkt->pts << ", dts: " << pkt->dts
    //               << ", duration: " << pkt->duration
    //               << ", time_base: " << vs->time_base.num << "/"
    //               << vs->time_base.den << "\n";
    // }

    int ret = av_write_frame(oc, pkt);
    if (ret < 0) {
        std::cerr << "FFMPEG: Error while writing frame\n";
    }

    av_packet_unref(pkt);
    av_packet_free(&pkt);
    return true;
}
