#ifndef ORANGE_UTILS
#define ORANGE_UTILS
#include "camera.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <npp.h>
#include <stdint.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>

#define CHECK(call)                                                            \
    do {                                                                       \
        const cudaError_t error_code = call;                                   \
        if (error_code != cudaSuccess) {                                       \
            printf("CUDA Error:\n");                                           \
            printf("    File:       %s\n", __FILE__);                          \
            printf("    Line:       %d\n", __LINE__);                          \
            printf("    Error code: %d\n", error_code);                        \
            printf("    Error text: %s\n", cudaGetErrorString(error_code));    \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

inline float tick() {
    struct timespec ts;
    uint32_t res = clock_gettime(CLOCK_MONOTONIC, &ts);
    if (res == -1) {
        return 0;
    }
    return ((float)((ts.tv_sec * 1e9) + ts.tv_nsec)) / (float)1.0e9;
}

inline int find_cfg_index(const std::vector<std::string> &folders,
                          std::string base) {
    for (int i = 0; i < (int)folders.size(); ++i) {
        if (std::filesystem::path(folders[i]).filename() == base)
            return i;
    }
    return -1;
}

// Increment value with a lock and return the previous value
inline uint64_t sync_fetch_and_add(volatile uint64_t *x, uint64_t by) {
    // NOTE(dd): we're using a gcc/clang compiler extension to do this
    // because mutexes were for some reason slower
    return __sync_fetch_and_add(x, by);
}

inline NppStreamContext make_npp_stream_context(int device_id,
                                                cudaStream_t stream) {
    NppStreamContext ctx = {};
    cudaDeviceProp prop;

    // Set device
    cudaSetDevice(device_id);
    cudaGetDeviceProperties(&prop, device_id);

    ctx.hStream = stream;
    ctx.nCudaDeviceId = device_id;
    ctx.nMultiProcessorCount = prop.multiProcessorCount;
    ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
    ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
    ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;

    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                           cudaDevAttrComputeCapabilityMajor, device_id);
    cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                           cudaDevAttrComputeCapabilityMinor, device_id);

    unsigned int stream_flags = 0;
    cudaStreamGetFlags(stream, &stream_flags);
    ctx.nStreamFlags = stream_flags;

    // DO NOT touch ctx.nReserved0

    return ctx;
}

// Per-rig start-up state of the GUI, read from ~/.config/orange/config.json
// ("stream_default", "chunk_recording", "chunk_minutes"). Each is only the
// initial value of a control the user can still change.
struct RigDefaults {
    bool stream_default = false;  // tick "stream" for every camera on open
    bool chunk_recording = false; // tick "Chunk recording"
    float chunk_minutes = 30.0f;
    bool fragmented_mp4 = false;  // crash-safe video files (FFmpegWriter.h)
};

void prepare_application_folders(std::string &orange_root_dir,
                                 std::string &recording_root_dir,
                                 std::string &encoder_codec,
                                 int &encoder_constqp,
                                 RigDefaults &rig_defaults);
std::vector<std::string> string_split(std::string s, std::string delimiter);
std::vector<std::string> string_split_char(char *string_c,
                                           std::string delimiter);
std::string get_current_time_milliseconds();
std::string get_current_date();
std::string get_current_date_time();
std::string format_elapsed_time(std::chrono::seconds elapsed_seconds);
void init_galvo_camera_params(CameraParams *camera_params, int camera_id,
                              int num_cameras, int gain, int exposure);
void init_65MP_camera_params_mono(CameraParams *camera_params, int camera_id,
                                  int num_cameras, int gain, int exposure,
                                  int gpu_id, int frame_rate);
void init_65MP_camera_params_color(CameraParams *camera_params, int camera_id,
                                   int num_cameras, int gain, int exposure,
                                   int gpu_id, int frame_rate);
void init_7MP_camera_params_color(CameraParams *camera_params, int camera_id,
                                  int num_cameras, int gain, int exposure,
                                  int gpu_id, int frame_rate);
void init_7MP_camera_params_mono(CameraParams *camera_params, int camera_id,
                                 int num_cameras, int gain, int exposure,
                                 int gpu_id, int frame_rate);
bool make_folder(std::string folder_name);
// Hand a path created while running under sudo back to the invoking user
// (chown to $SUDO_UID/$SUDO_GID). No-op off Linux or when not root-via-sudo.
void chown_to_invoking_user(const std::string &path, bool recursive = false);

// Resolve an asset path (e.g. "fonts/forkawesome-webfont.ttf") relative to the
// executable so orange finds its assets regardless of the working directory.
// Falls back to the path as-given (CWD-relative) if it can't be located.
std::string resolve_asset_path(const std::string &rel);
void update_camera_configs(std::vector<std::string> &camera_config_files,
                           std::string input_folder);
void select_cameras_have_configs(std::vector<std::string> &camera_config_files,
                                 GigEVisionDeviceInfo *device_info,
                                 std::vector<bool> &check, int cam_count);
void allocate_camera_frame_buffers(CameraEmergent *ecams,
                                   CameraParams *cameras_params,
                                   int evt_buffer_size, int num_cameras);
void poll_ptp_offset_and_dump(int num_cameras, CameraEmergent *ecams,
                              CameraParams *cameras_params);

#endif
