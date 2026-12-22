// Offline test of orange's encode + mux path (no camera, no root).
//
// Reads raw 8-bit gray frames from stdin, encodes them with the same NvEncoder
// classes, option string and FFmpegWriter that the recorder uses, and rolls the
// output file over every <chunk_frames> frames the same way chunked recording
// does (forced key frame, packets routed past NVENC's output delay).
//
//   encoder_file_test W H FPS "<encoder setup>" OUT_PREFIX CHUNK_FRAMES < frames.gray
//
// e.g. "<encoder setup>" = "-codec av1 -preset p1 -rc constqp -constqp 50"
// Writes OUT_PREFIX_00000.mp4, OUT_PREFIX_00001.mp4, ...
#include "FFmpegWriter.h"
#include "NvEncoder/NvCodecUtils.h"
#include "NvEncoder/NvEncoderCLIOptions.h"
#include "NvEncoder/NvEncoderCuda.h"
#include <chrono>
#include <cstdio>
#include <cuda.h>
#include <deque>
#include <string>
#include <vector>

simplelogger::Logger *logger =
    simplelogger::LoggerFactory::CreateConsoleLogger();

struct Out {
    int chunk;
    FFmpegWriter *w;
    long packets = 0;
    long bytes = 0;
    bool first_key = false;
};

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: %s W H FPS \"<setup>\" OUT_PREFIX CHUNK_FRAMES "
                        "< frames.gray\n", argv[0]);
        return 2;
    }
    int W = atoi(argv[1]), H = atoi(argv[2]), fps = atoi(argv[3]);
    std::string setup = argv[4], prefix = argv[5];
    long chunk_frames = atol(argv[6]);
    AVCodecID codec = setup.find("av1") != std::string::npos    ? AV_CODEC_ID_AV1
                      : setup.find("h264") != std::string::npos ? AV_CODEC_ID_H264
                                                                : AV_CODEC_ID_HEVC;
    try {
        ck(cuInit(0));
        CUdevice dev;
        ck(cuDeviceGet(&dev, 0));
        CUcontext ctx = NULL;
#if CUDA_VERSION >= 13000
        ck(cuCtxCreate(&ctx, NULL, 0, dev));
#else
        ck(cuCtxCreate(&ctx, 0, dev));
#endif
        NV_ENC_BUFFER_FORMAT fmt = NV_ENC_BUFFER_FORMAT_ABGR;
        NvEncoderCuda enc(ctx, W, H, fmt);
        NvEncoderInitParam opts((setup + " -fps " + std::to_string(fps) +
                                 " -gop " + std::to_string(fps)).c_str());
        NV_ENC_INITIALIZE_PARAMS ip = {NV_ENC_INITIALIZE_PARAMS_VER};
        NV_ENC_CONFIG cfg = {NV_ENC_CONFIG_VER};
        ip.encodeConfig = &cfg;
        enc.CreateDefaultEncoderParams(&ip, opts.GetEncodeGUID(),
                                       opts.GetPresetGUID(), opts.GetTuningInfo());
        opts.SetInitParams(&ip, fmt);
        enc.CreateEncoder(&ip);
        std::vector<uint8_t> seq_header;
        if (codec == AV_CODEC_ID_AV1) {
            enc.GetSequenceParams(seq_header);
            printf("AV1 sequence header: %zu bytes, first byte 0x%02x\n",
                   seq_header.size(), seq_header.empty() ? 0 : seq_header[0]);
        }

        auto open = [&](int chunk) {
            char name[1024];
            snprintf(name, sizeof(name), "%s_%05d.mp4", prefix.c_str(), chunk);
            Out *o = new Out();
            o->chunk = chunk;
            o->w = new FFmpegWriter(codec, W, H, fps, name, "",
                                    seq_header.data(), (int)seq_header.size());
            return o;
        };
        auto close = [&](Out *o) {
            delete o->w;
            printf("chunk %05d: %ld packets, %.2f MB, first packet key=%d\n",
                   o->chunk, o->packets, o->bytes / 1e6, (int)o->first_key);
            delete o;
        };

        std::vector<uint8_t> gray((size_t)W * H), abgr((size_t)W * H * 4);
        std::vector<std::vector<uint8_t>> pk;
        std::deque<Out *> pending;
        Out *row = open(0), *packet = row;
        auto route = [&]() {
            for (auto &p : pk) {
                Out *o = packet;
                if (!pending.empty()) {
                    o = pending.front();
                    pending.pop_front();
                }
                if (o != packet) {
                    close(packet);
                    packet = o;
                }
                bool key = false;
                o->w->write_packet(p.data(), (int)p.size(), (int)o->packets, &key);
                if (o->packets == 0)
                    o->first_key = key;
                o->packets++;
                o->bytes += (long)p.size();
            }
        };

        long n = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (fread(gray.data(), 1, gray.size(), stdin) == gray.size()) {
            for (size_t i = 0; i < gray.size(); i++) {
                uint8_t g = gray[i];
                abgr[4 * i] = g;
                abgr[4 * i + 1] = g;
                abgr[4 * i + 2] = g;
                abgr[4 * i + 3] = 255;
            }
            bool force = false;
            int chunk = chunk_frames > 0 ? (int)(n / chunk_frames) : 0;
            if (chunk != row->chunk) {
                row = open(chunk);
                force = true;
            }
            const NvEncInputFrame *in = enc.GetNextInputFrame();
            NvEncoderCuda::CopyToDeviceFrame(
                ctx, abgr.data(), 0, (CUdeviceptr)in->inputPtr, (int)in->pitch,
                enc.GetEncodeWidth(), enc.GetEncodeHeight(), CU_MEMORYTYPE_HOST,
                in->bufferFormat, in->chromaOffsets, in->numChromaPlanes);
            NV_ENC_PIC_PARAMS pp = {};
            if (force)
                pp.encodePicFlags =
                    NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
            pending.push_back(row);
            enc.EncodeFrame(pk, force ? &pp : nullptr);
            route();
            n++;
        }
        enc.EndEncode(pk);
        route();
        double s = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count();
        enc.DestroyEncoder();
        close(packet);
        if (row != packet)
            close(row);
        printf("%ld frames in %.1f s (%.1f fps incl. host copy)\n", n, s, n / s);
    } catch (const std::exception &e) {
        fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
