#include "camera.h"
#include "global.h"
#include "gui.h"
#include "imgui.h"
#include "implot.h"
#include "lighting_control.h"
#include "lighting_panel.h"
#include "utils.h"
#include "video_capture.h"
#include "FFmpegWriter.h"
#include <algorithm>
#include <ImGuiFileDialog.h>
#include <cstdlib> // setenv
#include <iostream>
#include <sys/stat.h>

// Control flags
std::atomic<bool> g_workerRunning{false};
std::atomic<bool> g_workerShouldStop{false};

// Day/night lighting cycle (see lighting_control.h). orange only ever drives
// one controller, so a single config + thread is enough.
static LightingConfig g_lighting_config;
static std::thread g_lighting_thread;

// Optional: store last measurement for UI display
std::mutex g_resultsMutex;
std::vector<int> g_lastOffsets; // size = num_cameras

void poll_ptp_offset_and_dump(int num_cameras, CameraEmergent *ecams,
                              CameraParams *cameras_params,
                              const std::string &orange_root_dir) {
    // One timestamped file per logging run, under <orange_data>/logs/ — a stable
    // home (not the launch CWD) alongside the rest of orange's output.
    std::string log_dir = orange_root_dir + "/logs";
    make_folder(log_dir);
    std::string csv_path =
        log_dir + "/ptp_offsets_" + get_current_date_time() + ".csv";

    std::ofstream ofs(csv_path);
    if (!ofs) {
        printf("Failed to open %s\n", csv_path.c_str());
        g_workerRunning = false;
        return;
    }
    chown_to_invoking_user(csv_path); // hand back to the user (orange runs as root)
    printf("Logging PTP offsets to %s\n", csv_path.c_str());

    // Check if file is empty -> write header once
    bool needHeader = (ofs.tellp() == std::streampos(0));
    if (needHeader) {
        // Optional first column: timestamp
        ofs << "timestamp";
        for (int i = 0; i < num_cameras; ++i) {
            ofs << ","
                << cameras_params[i].camera_serial; // adjust field name/type
        }
        ofs << "\n";
        ofs.flush();
    }

    // NOTE: this worker must not issue any GVCP request (no ptp_camera_sync, no
    // EVT_CameraGetInt32Param) — the capture threads already talk GVCP to these
    // cameras every frame, and a second thread doing concurrent GVCP on the same
    // camera collides (GVCP ACK error 0300) and crashes the EVT SDK. PtpMode is
    // enabled via the "PTP Stream Sync" checkbox at stream start (gui.cpp); here
    // we only READ the cached per-frame offsets the capture threads publish.
    (void)ecams;

    // Prepare buffer for offsets
    std::vector<int> offsets(num_cameras);

    // Main loop
    while (!g_workerShouldStop.load()) {

        for (int i = 0; i < num_cameras && i < kMaxCameras; i++) {
            offsets[i] = g_cam_ptp_offset[i].load(std::memory_order_relaxed);
        }

        // 3) Append row to CSV
        // Optional timestamp in seconds since epoch
        auto now = std::chrono::system_clock::now();
        auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                         now.time_since_epoch())
                         .count();
        ofs << now_s;
        for (int i = 0; i < num_cameras; ++i) {
            ofs << "," << offsets[i];
        }
        ofs << "\n";
        ofs.flush(); // ensure data is written promptly

        // 4) Update latest offsets for UI (optional)
        {
            std::lock_guard<std::mutex> lock(g_resultsMutex);
            g_lastOffsets = offsets;
        }

        // 5) Throttle: PtpOffset only changes slowly, so ~10 Hz keeps the CSV
        //    small and readable instead of writing thousands of rows/second.
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    g_workerRunning = false;
}

static void print_usage(const char *prog) {
    printf("usage: %s [--preset NAME] [--record-seconds N] [--chunk-seconds S]\n"
           "          [--record-dir DIR] [--codec C] [--constqp Q] [--enc-preset P]\n"
           "  --codec C            h264, hevc or av1 (overrides config.json)\n"
           "  --constqp Q          constant-quality encoding at quantizer Q\n"
           "                       (hevc/h264 1-51, av1 1-255; 0 = bitrate mode)\n"
           "  --enc-preset P       NVENC preset p1..p7 (default p1)\n"
           "  --preset NAME        select config/local/NAME at startup\n"
           "  --chunk-seconds S    start with chunked recording on, S s per chunk\n"
           "  --record-dir DIR     record into DIR instead of <root>/exp/unsorted\n"
           "  --record-seconds N   unattended run: with --preset, open every\n"
           "                       camera, record N s of video, stop and exit\n",
           prog);
}

int main(int argc, char **args) {
    // The launcher pipes stdout into a log file; without this, output sits in
    // a block buffer until exit and a running recording cannot be monitored.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // Command line. Everything here can also be set in the GUI; the options
    // exist so a recording (e.g. a chunking soak test) can run unattended.
    std::string cli_preset;
    std::string cli_record_dir;
    double cli_record_seconds = 0.0;
    double cli_chunk_seconds = 0.0;
    std::string cli_codec;
    std::string cli_enc_preset;
    int cli_constqp = -1; // -1 = not given
    for (int a = 1; a < argc; a++) {
        std::string opt = args[a];
        bool has_val = a + 1 < argc;
        if (opt == "--preset" && has_val) {
            cli_preset = args[++a];
        } else if (opt == "--record-seconds" && has_val) {
            cli_record_seconds = atof(args[++a]);
        } else if (opt == "--chunk-seconds" && has_val) {
            cli_chunk_seconds = atof(args[++a]);
        } else if (opt == "--record-dir" && has_val) {
            cli_record_dir = args[++a];
        } else if (opt == "--codec" && has_val) {
            cli_codec = args[++a];
        } else if (opt == "--constqp" && has_val) {
            cli_constqp = atoi(args[++a]);
        } else if (opt == "--enc-preset" && has_val) {
            cli_enc_preset = args[++a];
        } else {
            print_usage(args[0]);
            return opt == "-h" || opt == "--help" ? 0 : 1;
        }
    }
    if (cli_record_seconds > 0.0 && cli_preset.empty()) {
        printf("--record-seconds needs --preset\n");
        return 1;
    }
    if (!cli_codec.empty() && cli_codec != "h264" && cli_codec != "hevc" &&
        cli_codec != "av1") {
        printf("--codec must be h264, hevc or av1\n");
        return 1;
    }
    // Deterministic device numbering (matches nvidia-smi) across reboots/machines,
    // so per-camera gpu_id values in configs stay stable. Must precede any CUDA call.
    setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1);

    gx_context *window = (gx_context *)malloc(sizeof(gx_context));
    *window =
        (gx_context){.swap_interval = 1, // use vsync
                     .width = 1920,
                     .height = 1080,
                     .render_target_title = (char *)malloc(100), // window title
                     .glsl_version = (char *)malloc(100)};

    render_initialize_target(window);

    // Display GPU = whichever CUDA device backs the GL context (the monitor's GPU).
    // Detect it instead of assuming index 0 — portable to any GPU count/ordering.
    int display_gpu_id = 0;
    unsigned int gl_dev_count = 0;
    int gl_devs[16];
    cudaError_t gl_err =
        cudaGLGetDevices(&gl_dev_count, gl_devs, 16, cudaGLDeviceListAll);
    if (gl_err == cudaSuccess && gl_dev_count > 0) {
        display_gpu_id = gl_devs[0];
        printf("Display GPU: CUDA device %d drives the GL context\n",
               display_gpu_id);
    } else {
        cudaGetLastError(); // clear the sticky error
        printf("WARN: cudaGLGetDevices failed (%s); defaulting display to device 0\n",
               cudaGetErrorString(gl_err));
    }
    CHECK(cudaSetDevice(display_gpu_id));

    const int max_cameras = 20;
    GigEVisionDeviceInfo unsorted_device_info[max_cameras];
    int cam_count = scan_cameras(max_cameras, unsorted_device_info);
    GigEVisionDeviceInfo device_info[max_cameras];
    sort_cameras_ip(unsorted_device_info, device_info, cam_count);

    std::string orange_root_dir_str;
    std::string encoder_codec = "hevc"; // default; overridable via config.json "codec"
    std::string recording_root_dir_str;
    // Constant-quality QP; 0 keeps NVENC's default bitrate-driven rate control.
    // Overridable via config.json "constqp" and --constqp.
    int encoder_constqp = 0;
    RigDefaults rig_defaults;
    prepare_application_folders(orange_root_dir_str, recording_root_dir_str,
                                encoder_codec, encoder_constqp, rig_defaults);
    if (rig_defaults.fragmented_mp4)
        FFmpegWriter::set_fragmented(true);
    if (!cli_codec.empty())
        encoder_codec = cli_codec;
    if (cli_constqp >= 0)
        encoder_constqp = cli_constqp;

    std::string input_folder = recording_root_dir_str + "/exp/unsorted";
    if (!cli_record_dir.empty()) {
        input_folder = cli_record_dir;
        make_folder(input_folder);
    }

    std::vector<bool> check;
    for (int i = 0; i < cam_count; i++) {
        check.push_back(false);
    }
    CameraParams *cameras_params;
    CameraEachSelect *cameras_select;
    CameraEmergent *ecams;
    std::vector<std::thread> camera_threads;
    GL_Texture *tex_gl = nullptr;
    int num_cameras = 0;
    CameraControl *camera_control =
        new CameraControl{false, false, false, false, false};

    int evt_buffer_size{100};
    PTPParams *ptp_params =
        new PTPParams{0, 0, 0, 0, false, false, false, false};

    std::string encoder_preset = cli_enc_preset.empty() ? "p1" : cli_enc_preset;

    // Max recording duration: when enabled, auto-stop the recording (all cameras,
    // same path as a manual Stop) once this many hours of real recorded time have
    // elapsed. Set before starting a recording. 0 disables even if the box is on.
    bool limit_record_duration = false;
    float max_record_hours = 6.0f;

    // Chunked recording: roll every camera's output over to a new chunk folder
    // every chunk_minutes while the cameras keep streaming (no frames lost, all
    // cameras cut on the same exposure). Set before starting a recording.
    bool chunk_recording =
        cli_chunk_seconds > 0.0 || rig_defaults.chunk_recording;
    float chunk_minutes = cli_chunk_seconds > 0.0
                              ? float(cli_chunk_seconds / 60.0)
                              : rig_defaults.chunk_minutes;

    ScrollingBuffer *realtime_plot_data;
    bool show_realtime_plot = false;
    ScrollingBuffer *brightness_plot_data = nullptr;
    bool show_brightness_plot = false;
    // PTP sync on by default: the `orange` launcher always runs a PTP grandmaster,
    // so every preview/record is synchronized. (Recording force-enables it anyway.)
    bool ptp_stream_sync = true;

    std::vector<std::string> local_config_folders;
    std::string local_start_folder_name = orange_root_dir_str + "/config/local";
    for (const auto &entry :
         std::filesystem::directory_iterator(local_start_folder_name)) {
        local_config_folders.push_back(entry.path().string());
    }
    std::sort(local_config_folders.begin(), local_config_folders.end());

    // Unattended run (--record-seconds): select the preset and all cameras,
    // open them, record, stop, exit. Driven from the GUI loop below by
    // "pressing" the same buttons a user would.
    enum AutoRun { AUTO_OFF, AUTO_OPEN, AUTO_RECORD, AUTO_RECORDING, AUTO_EXIT };
    AutoRun autorun = AUTO_OFF;
    double autorun_t = 0.0;
    int cli_preset_index = -1;
    for (int i = 0; i < (int)local_config_folders.size(); i++) {
        if (std::filesystem::path(local_config_folders[i]).filename() ==
            cli_preset)
            cli_preset_index = i;
    }
    if (!cli_preset.empty() && cli_preset_index < 0) {
        printf("preset '%s' not found in %s\n", cli_preset.c_str(),
               local_start_folder_name.c_str());
        return 1;
    }
    std::string picture_save_folder =
        orange_root_dir_str + "/pictures/" + get_current_date();

    int local_config_select = cli_preset_index >= 0 ? cli_preset_index : 0;
    bool select_all_cameras = false;
    if (cli_record_seconds > 0.0) {
        select_all_cameras = true;
        for (int i = 0; i < cam_count; i++)
            check[i] = true;
        autorun = AUTO_OPEN;
        printf("[autorun] preset %s, record %.1f s, chunk %.1f s, into %s\n",
               cli_preset.c_str(), cli_record_seconds, cli_chunk_seconds,
               input_folder.c_str());
    }
    char *temp_string = (char *)malloc(128);
    *temp_string = '\0';
    bool save_image_all_ready{true};

    std::vector<std::string> color_temps = {"CT_Off",   "CT_2800K", "CT_3000K",
                                            "CT_4000K", "CT_5000K", "CT_6500K",
                                            "CT_Custom"};
    bool show_error = false;
    std::string error_message;

    int current_picture_format = 0;
    const char *picture_format_items[] = {"jpg", "png"};
    std::string selected_picture_format = picture_format_items[0];

    while (!glfwWindowShouldClose(window->render_target)) {
        create_new_frame();

        if (ImGui::Begin("Orange", nullptr)) {
            ImGui::Text("Application average %.3f ms/frame (%.1f FPS)",
                        1000.0f / ImGui::GetIO().Framerate,
                        ImGui::GetIO().Framerate);

            if (camera_control->open) {
                ImGui::BeginDisabled();
            }

            if (ImGui::BeginTable("Cameras", 3,
                                  ImGuiTableFlags_Resizable |
                                      ImGuiTableFlags_NoSavedSettings |
                                      ImGuiTableFlags_Borders)) {
                for (int i = 0; i < cam_count; i++) {
                    sprintf(temp_string, "%d", i);
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::Selectable(temp_string, check[i],
                                      ImGuiSelectableFlags_SpanAllColumns);
                    ImGui::TableNextColumn();
                    ImGui::Text("%s", device_info[i].serialNumber);
                    ImGui::TableNextColumn();
                    ImGui::Text("%s", device_info[i].currentIp);
                }
                ImGui::EndTable();
            }

            if (ImGui::Button(select_all_cameras ? "Clear all"
                                                 : "Select all")) {
                select_all_cameras = !select_all_cameras;
                if (select_all_cameras) {
                    for (int i = 0; i < cam_count; i++) {
                        check[i] = true;
                    }
                } else {
                    for (int i = 0; i < cam_count; i++) {
                        check[i] = false;
                    }
                }
            }

            if (camera_control->open) {
                ImGui::EndDisabled();
            }

            if (camera_control->subscribe) {
                ImGui::BeginDisabled();
            }

            ImGui::Separator();
            ImGui::Spacing();

            ImGui::PushStyleColor(ImGuiCol_Button,
                                  ImVec4(0.5f, 0.0f, 0.7f, 1.0f)); // normal
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                  ImVec4(0.7f, 0.2f, 0.9f, 1.0f)); // hover
            ImGui::PushStyleColor(ImGuiCol_ButtonActive,
                                  ImVec4(0.4f, 0.0f, 0.6f, 1.0f)); // active
            if (ImGui::Button("Save to")) {
                IGFD::FileDialogConfig config;
                config.countSelectionMax = 1;
                config.path = input_folder;
                config.flags = ImGuiFileDialogFlags_Modal;
                ImGuiFileDialog::Instance()->OpenDialog("ChooseRecordingDir",
                                                        "Choose a Directory",
                                                        nullptr, config);
            }
            ImGui::PopStyleColor(3);
            ImGui::SameLine();
            ImGui::Text("%s", input_folder.c_str());

            {
                const char *codecs[] = {"h264", "hevc", "av1"};
                static int codec_current = -1;

                if (codec_current == -1) {
                    for (int i = 0; i < IM_ARRAYSIZE(codecs); ++i) {
                        if (encoder_codec == codecs[i]) {
                            codec_current = i;
                            break;
                        }
                    }
                }

                if (ImGui::Combo("Codec", &codec_current, codecs,
                                 IM_ARRAYSIZE(codecs))) {
                    encoder_codec = codecs[codec_current];
                    // QP scales differ (av1 1-255, h264/hevc 1-51): reset to
                    // the new codec's default rather than carry a value over.
                    if (encoder_constqp > 0)
                        encoder_constqp = encoder_codec == "av1" ? 50 : 20;
                }
            }

            {
                const char *presets[] = {"p1", "p2", "p3", "p4",
                                         "p5", "p6", "p7"};
                static int preset_current = -1;

                if (preset_current == -1) {
                    for (int i = 0; i < IM_ARRAYSIZE(presets); ++i) {
                        if (encoder_preset == presets[i]) {
                            preset_current = i;
                            break;
                        }
                    }
                }

                if (ImGui::Combo("Preset", &preset_current, presets,
                                 IM_ARRAYSIZE(presets))) {
                    encoder_preset = presets[preset_current];
                }
            }

            int fps_temp =
                streaming_target_fps.load(); // get the current atomic value

            if (ImGui::InputInt("Streaming FPS", &fps_temp)) {
                // Clamp if necessary
                if (fps_temp < 1)
                    fps_temp = 1;
                if (fps_temp > 240)
                    fps_temp = 240;
                streaming_target_fps.store(fps_temp);
            }

            // Constant quality: every frame is encoded with the same
            // quantizer, so image quality does not swing with scene content
            // the way the default bitrate-driven mode does. Lower = better
            // quality and larger files. Set before recording.
            {
                bool const_quality = encoder_constqp > 0;
                const int qp_max = encoder_codec == "av1" ? 255 : 51;
                if (ImGui::Checkbox("Constant quality", &const_quality))
                    encoder_constqp =
                        const_quality ? (encoder_codec == "av1" ? 50 : 20) : 0;
                if (const_quality) {
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(120.0f);
                    ImGui::InputInt(encoder_codec == "av1" ? "QP (1-255)"
                                                           : "QP (1-51)",
                                    &encoder_constqp, 1, 10);
                    if (encoder_constqp < 1)
                        encoder_constqp = 1;
                    if (encoder_constqp > qp_max)
                        encoder_constqp = qp_max;
                }
            }

            // Auto-stop after a maximum recording duration. Set before recording;
            // the actual stop is triggered next to the record button below.
            ImGui::Checkbox("Limit recording", &limit_record_duration);
            if (limit_record_duration) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(120.0f);
                if (ImGui::InputFloat("Max hours", &max_record_hours, 0.5f, 1.0f,
                                      "%.1f")) {
                    if (max_record_hours < 0.0f)
                        max_record_hours = 0.0f;
                }
            }

            ImGui::Checkbox("Chunk recording", &chunk_recording);
            if (chunk_recording) {
                ImGui::SameLine();
                ImGui::SetNextItemWidth(120.0f);
                if (ImGui::InputFloat("Chunk minutes", &chunk_minutes, 1.0f,
                                      10.0f, "%.2f")) {
                    if (chunk_minutes < 0.1f) // 6 s floor
                        chunk_minutes = 0.1f;
                }
            }

            if (camera_control->subscribe) {
                ImGui::EndDisabled();
            }

            if (camera_control->open) {
                if (camera_control->subscribe) {
                    ImGui::BeginDisabled();
                }

                bool stream_all_cameras = true;
                for (int i = 0; i < num_cameras; i++) {
                    if (!cameras_select[i].stream_on) {
                        stream_all_cameras = false;
                        break;
                    }
                }

                bool record_all_cameras = true;
                for (int i = 0; i < num_cameras; i++) {
                    if (!cameras_select[i].record) {
                        record_all_cameras = false;
                        break;
                    }
                }

                if (ImGui::BeginTable("Camera Control Setting", 4,
                                      ImGuiTableFlags_Resizable |
                                          ImGuiTableFlags_NoSavedSettings |
                                          ImGuiTableFlags_Borders)) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::Text("name");
                    ImGui::TableNextColumn();
                    ImGui::Text("serial");
                    ImGui::TableNextColumn();
                    ImGui::Text("stream ");
                    ImGui::SameLine();
                    if (ImGui::Checkbox("all##stream", &stream_all_cameras)) {
                        if (stream_all_cameras) {
                            for (int i = 0; i < num_cameras; i++) {
                                cameras_select[i].stream_on = true;
                            }
                        } else {
                            for (int i = 0; i < num_cameras; i++) {
                                cameras_select[i].stream_on = false;
                            }
                        }
                    }

                    ImGui::TableNextColumn();
                    ImGui::Text("record ");
                    ImGui::SameLine();
                    if (ImGui::Checkbox("all##record", &record_all_cameras)) {
                        if (record_all_cameras) {
                            for (int i = 0; i < num_cameras; i++) {
                                cameras_select[i].record = true;
                            }
                        } else {
                            for (int i = 0; i < num_cameras; i++) {
                                cameras_select[i].record = false;
                            }
                        }
                    }

                    for (int i = 0; i < num_cameras; i++) {
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::Text("%s",
                                    cameras_params[i].camera_name.c_str());
                        ImGui::TableNextColumn();
                        ImGui::Text("%s",
                                    cameras_params[i].camera_serial.c_str());
                        ImGui::TableNextColumn();
                        sprintf(temp_string, "##checkbox_stream%d", i);
                        ImGui::Checkbox(temp_string,
                                        &cameras_select[i].stream_on);
                        ImGui::SameLine();
                        if (cameras_select[i].stream_on) {
                            {
                                static const char *downsample_labels[] = {
                                    "1", "2", "4", "8", "16", "32"};
                                static const int downsample_options[] = {
                                    1, 2, 4, 8, 16, 32};
                                const int num_options =
                                    IM_ARRAYSIZE(downsample_options);

                                // Find index from current value
                                int current_index = 0;
                                for (int j = 0; j < num_options; ++j) {
                                    if (cameras_select[i].downsample ==
                                        downsample_options[j]) {
                                        current_index = j;
                                        break;
                                    }
                                }

                                // Show Combo by index
                                ImGui::PushItemWidth(50);
                                std::string ds_label =
                                    "downsample##" + std::to_string(i);
                                if (ImGui::Combo(
                                        ds_label.c_str(), &current_index,
                                        downsample_labels, num_options)) {
                                    // Update value from selected index
                                    cameras_select[i].downsample =
                                        downsample_options[current_index];
                                }
                                ImGui::PopItemWidth();
                            }
                        }

                        ImGui::TableNextColumn();
                        sprintf(temp_string, "##checkbox_record%d", i);
                        ImGui::Checkbox(temp_string, &cameras_select[i].record);
                    }
                    ImGui::EndTable();
                }

                if (camera_control->subscribe) {
                    ImGui::EndDisabled();
                }

                if (camera_control->record_video) {
                    ImGui::BeginDisabled();
                }

                set_camera_properties(ecams, cameras_params, cameras_select,
                                      num_cameras, color_temps);

                if (camera_control->record_video) {
                    ImGui::EndDisabled();
                }

                ImGui::Checkbox("Show camera temperature", &show_realtime_plot);
                ImGui::Checkbox("Show camera brightness", &show_brightness_plot);
                if (ImGui::Button("Start PTP Logging")) {
                    if (!g_workerRunning) {
                        g_workerShouldStop = false;
                        g_workerRunning = true;

                        // Start worker thread
                        std::thread([num_cameras, ecams, cameras_params,
                                     orange_root_dir_str] {
                            poll_ptp_offset_and_dump(num_cameras, ecams,
                                                     cameras_params,
                                                     orange_root_dir_str);
                        }).detach();
                    }
                }

                ImGui::SameLine();
                if (ImGui::Button("Stop PTP Logging")) {
                    g_workerShouldStop = true;
                }

                if (g_workerRunning) {
                    ImGui::Text("Status: logging to orange_data/logs/");
                } else {
                    ImGui::Text("Status: stopped");
                }

                // Optional: display last offsets
                {
                    std::lock_guard<std::mutex> lock(g_resultsMutex);
                    if (!g_lastOffsets.empty()) {
                        for (int i = 0; i < num_cameras; ++i) {
                            ImGui::Text("Cam %d (%s): %d", i,
                                        cameras_params[i].camera_serial.c_str(),
                                        g_lastOffsets[i]);
                        }
                    }
                }

                if (camera_control->subscribe == true) {
                    if (ImGui::Button("Picture save to")) {
                        make_folder(picture_save_folder);
                        for (int i = 0; i < num_cameras; i++) {
                            cameras_select[i].pictures_counter = 0;
                        }
                        IGFD::FileDialogConfig config;
                        config.countSelectionMax = 1;
                        config.path = picture_save_folder;
                        config.flags = ImGuiFileDialogFlags_Modal;
                        ImGuiFileDialog::Instance()->OpenDialog(
                            "ChoosePictureDir", "Choose a Directory", nullptr,
                            config);
                    }
                    ImGui::SameLine();
                    ImGui::Text("%s", picture_save_folder.c_str());

                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(100.0f);

                    if (ImGui::Combo("Picture format", &current_picture_format,
                                     picture_format_items,
                                     IM_ARRAYSIZE(picture_format_items))) {
                        selected_picture_format = std::string(
                            picture_format_items[current_picture_format]);
                        for (int i = 0; i < num_cameras; i++) {
                            cameras_select[i].frame_save_format =
                                selected_picture_format;
                        }
                    }

                    save_image_all_ready = true;
                    for (int i = 0; i < num_cameras; i++) {
                        if (cameras_select[i].sigs->frame_save_state.load() !=
                            State_Frame_Idle) {
                            save_image_all_ready = false;
                            break;
                        }
                    }

                    if (!save_image_all_ready) {
                        ImGui::BeginDisabled();
                    }

                    ImGui::SameLine();
                    if (ImGui::Button("Save pictures")) {
                        make_folder(picture_save_folder);
                        std::string frame_save_name =
                            get_current_time_milliseconds();
                        for (int i = 0; i < num_cameras; i++) {
                            cameras_select[i].frame_save_name = frame_save_name;
                            cameras_select[i].frame_save_format =
                                selected_picture_format;
                            cameras_select[i].picture_save_folder =
                                picture_save_folder;
                            cameras_select[i].sigs->frame_save_state.store(
                                State_Copy_New_Frame);
                        }
                    }

                    if (!save_image_all_ready) {
                        ImGui::EndDisabled();
                    }
                }
            }

            // Day/night lighting cycle, embedded in the main window.
            ImGui::Separator();
            if (ImGui::CollapsingHeader("Lighting")) {
                render_lighting_controls(g_lighting_config, g_lighting_thread);
            }
        }
        ImGui::End();

        // file explorer display
        if (ImGuiFileDialog::Instance()->Display("ChooseRecordingDir")) {
            // => will show a dialog
            if (ImGuiFileDialog::Instance()->IsOk()) {
                // action if OK
                auto selected_folder =
                    ImGuiFileDialog::Instance()->GetSelection();
                input_folder = ImGuiFileDialog::Instance()->GetCurrentPath();
            }
            // close
            ImGuiFileDialog::Instance()->Close();
        }

        if (ImGuiFileDialog::Instance()->Display("ChoosePictureDir")) {
            // => will show a dialog
            if (ImGuiFileDialog::Instance()->IsOk()) {
                // action if OK
                auto selected_folder =
                    ImGuiFileDialog::Instance()->GetSelection();
                picture_save_folder =
                    ImGuiFileDialog::Instance()->GetCurrentPath();
            }
            // close
            ImGuiFileDialog::Instance()->Close();
        }

        if (ImGui::Begin("Local")) {
            if (camera_control->open) {
                ImGui::BeginDisabled();
            }

            // Wrap the preset list: on one row, a box with many presets runs
            // off the window and the last ones can't be clicked.
            const float preset_wrap_x =
                ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
            for (int i = 0; i < local_config_folders.size(); i++) {
                std::vector<std::string> folder_token =
                    string_split(local_config_folders[i], "/");
                sprintf(temp_string, "%s", folder_token.back().c_str());
                ImGui::RadioButton(temp_string, &local_config_select, i);
                std::string next_label = "Null";
                if (i + 1 < local_config_folders.size()) {
                    next_label =
                        string_split(local_config_folders[i + 1], "/").back();
                }
                const ImGuiStyle &style = ImGui::GetStyle();
                float next_width = ImGui::GetFrameHeight() +
                                   style.ItemInnerSpacing.x +
                                   ImGui::CalcTextSize(next_label.c_str()).x;
                if (ImGui::GetItemRectMax().x + style.ItemSpacing.x +
                        next_width < preset_wrap_x) {
                    ImGui::SameLine();
                }
            }
            ImGui::RadioButton("Null", &local_config_select,
                               local_config_folders.size());

            if (camera_control->open) {
                ImGui::EndDisabled();
            }

            if (camera_control->subscribe) {
                ImGui::BeginDisabled();
            }

            bool open_clicked = ImGui::Button(
                camera_control->open ? "Close Camera" : "Open camera");
            if (autorun == AUTO_OPEN && !camera_control->open) {
                open_clicked = true;
                autorun = AUTO_RECORD;
                autorun_t = steady_now_seconds();
            }
            if (open_clicked) {
                if (!camera_control->open) {
                    std::vector<std::string> camera_config_files;
                    if (local_config_select < local_config_folders.size()) {
                        update_camera_configs(
                            camera_config_files,
                            local_config_folders[local_config_select]);
                        select_cameras_have_configs(
                            camera_config_files, device_info, check, cam_count);
                    }

                    num_cameras = 0;
                    for (int i = 0; i < cam_count; i++) {
                        if (check[i]) {
                            num_cameras++;
                        }
                    }
                    if (num_cameras > 0) {
                        camera_control->open = true;
                        cameras_params = new CameraParams[num_cameras];
                        cameras_select = new CameraEachSelect[num_cameras];

                        std::vector<int> selected_cameras;
                        for (int i = 0; i < cam_count; i++) {
                            if (check[i]) {
                                selected_cameras.push_back(i);
                            }
                        }

                        std::vector<bool> skip_setting_params;
                        skip_setting_params.resize(num_cameras);
                        for (int i = 0; i < num_cameras; i++) {
                            if (!set_camera_params(
                                    &cameras_params[i], &cameras_select[i],
                                    &device_info[selected_cameras[i]],
                                    camera_config_files, selected_cameras[i],
                                    num_cameras)) {
                                skip_setting_params[i] = true;
                                cameras_params[i].camera_id =
                                    selected_cameras[i];
                                cameras_params[i].num_cameras = num_cameras;
                            } else {
                                skip_setting_params[i] = false;
                            }
                        }

                        for (int i = 0; i < num_cameras; i++) {
                            cameras_select[i].stream_on =
                                rig_defaults.stream_default;
                            if (cameras_params[i].camera_name ==
                                "ceiling_center") {
                                cameras_select[i].stream_on = true;
                            }

                            if (cameras_params[i].camera_name == "shelter") {
                                cameras_select[i].stream_on = true;
                            }
                        }

                        ecams = new CameraEmergent[num_cameras];
                        for (int i = 0; i < num_cameras; i++) {
                            if (!skip_setting_params[i]) {
                                open_camera_with_params(
                                    &ecams[i].camera,
                                    &device_info[cameras_params[i].camera_id],
                                    &cameras_params[i]);
                            } else {
                                update_camera_params(
                                    &ecams[i].camera,
                                    &device_info[cameras_params[i].camera_id],
                                    &cameras_params[i]);
                            }
                        }
                        realtime_plot_data = new ScrollingBuffer[num_cameras];
                        brightness_plot_data = new ScrollingBuffer[num_cameras];
                        // Hold the whole recording at the GUI sample rate
                        // (~10 Hz): ~1 h before the ring starts to scroll.
                        for (int bi = 0; bi < num_cameras; bi++)
                            brightness_plot_data[bi].MaxSize = 36000;
                    }
                } else {
                    camera_control->open = false;
                    for (int i = 0; i < num_cameras; i++) {
                        close_camera(&ecams[i].camera, &cameras_params[i]);
                    }
                    delete[] cameras_params;
                    delete[] cameras_select;
                    delete[] ecams;
                }
            }
            if (camera_control->subscribe) {
                ImGui::EndDisabled();
            }

            if (!camera_control->record_video && camera_control->open) {
                if (camera_control->subscribe) {
                    ImGui::BeginDisabled();
                }
                // PTP Stream Sync is always on (see ptp_stream_sync init) — the
                // `orange` launcher always runs a grandmaster — so no toggle here.
                // ImGui::Checkbox("Trigger Mode",
                // &camera_control->trigger_mode);
                if (camera_control->subscribe) {
                    ImGui::EndDisabled();
                }
                if (ImGui::Button(camera_control->subscribe
                                      ? "Stop streaming"
                                      : "Start streaming")) {
                    (camera_control->subscribe) = !(camera_control->subscribe);
                    if (camera_control->subscribe) {
                        cudaSetDevice(display_gpu_id);
                        tex_gl = new GL_Texture[num_cameras];
                        for (int i = 0; i < num_cameras; i++) {
                            if (cameras_select[i].stream_on) {
                                int camera_width =
                                    int(cameras_params[i].width /
                                        cameras_select[i].downsample);
                                int camera_height =
                                    int(cameras_params[i].height /
                                        cameras_select[i].downsample);
                                setup_texture(tex_gl[i], camera_width,
                                              camera_height);
                            }
                        }
                        start_camera_streaming(
                            camera_threads, camera_control, ecams,
                            cameras_params, cameras_select, tex_gl, num_cameras,
                            evt_buffer_size, ptp_stream_sync, "", "",
                            ptp_params);
                    } else {
                        stop_camera_streaming(
                            camera_threads, camera_control, ecams,
                            cameras_params, cameras_select, num_cameras,
                            evt_buffer_size, ptp_params);
                        for (int i = 0; i < num_cameras; i++) {
                            if (cameras_select[i].stream_on) {
                                int camera_width =
                                    int(cameras_params[i].width /
                                        cameras_select[i].downsample);
                                int camera_height =
                                    int(cameras_params[i].height /
                                        cameras_select[i].downsample);
                                clear_upload_and_cleanup(
                                    tex_gl[i], camera_width, camera_height);
                            }
                        }
                        delete[] tex_gl;
                        tex_gl = nullptr;
                    }
                }
            }

            if (camera_control->stop_record) {
                ImGui::PushStyleColor(ImGuiCol_Button,
                                      ImVec4{0.4f, 0.0f, 0.0f, 1.0f});
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                      ImVec4{0.7f, 0.1f, 0.1f, 1.0f});
                ImGui::PushStyleColor(ImGuiCol_ButtonActive,
                                      ImVec4{0.5f, 0.0f, 0.0f, 1.0f});
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button,
                                      ImVec4{0.0f, 0.5f, 0.0f, 1.0f});
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                                      ImVec4{0.2f, 0.8f, 0.2f, 1.0f});
                ImGui::PushStyleColor(ImGuiCol_ButtonActive,
                                      ImVec4{0.1f, 0.6f, 0.1f, 1.0f});
            }

            if (camera_control->open) {
                bool do_toggle = ImGui::Button(camera_control->stop_record
                                                   ? ICON_FK_PAUSE
                                                   : ICON_FK_PLAY);

                if (autorun == AUTO_RECORD && !camera_control->stop_record &&
                    steady_now_seconds() - autorun_t > 3.0) {
                    do_toggle = true;
                    autorun = AUTO_RECORDING;
                } else if (autorun == AUTO_RECORDING &&
                           camera_control->stop_record) {
                    double elapsed = recording_elapsed_seconds();
                    if (elapsed >= cli_record_seconds) {
                        do_toggle = true;
                        autorun = AUTO_EXIT;
                    }
                }

                // Auto-stop: while recording, once the configured max duration is
                // reached, take the same path as a manual Stop press so all
                // cameras stop cleanly. recording_elapsed_seconds() measures from
                // the actual encoder start (real recorded time, not click time).
                if (!do_toggle && camera_control->stop_record &&
                    limit_record_duration && max_record_hours > 0.0f) {
                    double elapsed = recording_elapsed_seconds();
                    if (elapsed >= 0.0 &&
                        elapsed >= double(max_record_hours) * 3600.0) {
                        do_toggle = true;
                    }
                }

                if (do_toggle) {
                    (camera_control->stop_record) =
                        !(camera_control->stop_record);
                    if (camera_control->stop_record) {
                        if (camera_control->subscribe) {
                            camera_control->subscribe = false;
                            stop_camera_streaming(
                                camera_threads, camera_control, ecams,
                                cameras_params, cameras_select, num_cameras,
                                evt_buffer_size, ptp_params);
                            for (int i = 0; i < num_cameras; i++) {
                                if (cameras_select[i].stream_on) {
                                    int camera_width =
                                        int(cameras_params[i].width /
                                            cameras_select[i].downsample);
                                    int camera_height =
                                        int(cameras_params[i].height /
                                            cameras_select[i].downsample);
                                    clear_upload_and_cleanup(
                                        tex_gl[i], camera_width, camera_height);
                                }
                            }
                            delete[] tex_gl;
                            tex_gl = nullptr;
                        }

                        camera_control->subscribe = true;
                        camera_control->chunk_seconds =
                            chunk_recording ? double(chunk_minutes) * 60.0
                                            : 0.0;
                        std::string encoder_setup = "-codec " + encoder_codec +
                                                    " -preset " +
                                                    encoder_preset;
                        if (encoder_constqp > 0) {
                            int qp_max = encoder_codec == "av1" ? 255 : 51;
                            int qp = std::min(encoder_constqp, qp_max);
                            encoder_setup += " -rc constqp -constqp " +
                                             std::to_string(qp);
                        }
                        camera_control->record_video = true;
                        std::string folder_name =
                            input_folder + "/" + get_current_date_time();
                        make_folder(folder_name);
                        // if (num_cameras > 1) {
                        ptp_stream_sync = true;
                        // } else {
                        //     ptp_stream_sync = false;
                        // }

                        cudaSetDevice(display_gpu_id);
                        tex_gl = new GL_Texture[num_cameras];
                        for (int i = 0; i < num_cameras; i++) {
                            if (cameras_select[i].stream_on) {
                                int camera_width =
                                    int(cameras_params[i].width /
                                        cameras_select[i].downsample);
                                int camera_height =
                                    int(cameras_params[i].height /
                                        cameras_select[i].downsample);
                                setup_texture(tex_gl[i], camera_width,
                                              camera_height);
                            }
                        }

                        start_camera_streaming(
                            camera_threads, camera_control, ecams,
                            cameras_params, cameras_select, tex_gl, num_cameras,
                            evt_buffer_size, ptp_stream_sync, encoder_setup,
                            folder_name, ptp_params);
                    } else {
                        camera_control->subscribe = false;
                        stop_camera_streaming(
                            camera_threads, camera_control, ecams,
                            cameras_params, cameras_select, num_cameras,
                            evt_buffer_size, ptp_params);
                        // Keep PTP sync on for the next preview (always-PTP rig).
                        ptp_stream_sync = true;
                        for (int i = 0; i < num_cameras; i++) {
                            if (cameras_select[i].stream_on) {
                                int camera_width =
                                    int(cameras_params[i].width /
                                        cameras_select[i].downsample);
                                int camera_height =
                                    int(cameras_params[i].height /
                                        cameras_select[i].downsample);
                                clear_upload_and_cleanup(
                                    tex_gl[i], camera_width, camera_height);
                            }
                        }
                        delete[] tex_gl;
                        tex_gl = nullptr;
                        camera_control->record_video = false;
                        if (autorun == AUTO_EXIT)
                            glfwSetWindowShouldClose(window->render_target, 1);
                    }
                }
            }

            ImGui::PopStyleColor(3);
        }
        ImGui::End();

        if (camera_control->subscribe) {
            for (int i = 0; i < num_cameras; i++) {
                if (cameras_select[i].stream_on) {
                    int camera_width = int(cameras_params[i].width /
                                           cameras_select[i].downsample);
                    int camera_height = int(cameras_params[i].height /
                                            cameras_select[i].downsample);
                    upload_texture_from_pbo(tex_gl[i], camera_width,
                                            camera_height);
                }
            }

            std::string g_formatted_elapsed_time;
            std::string g_formatted_limit_time;
            int64_t start_ns = -1;

            if (camera_control->record_video) {
                start_ns = record_start_time_ns.load();
                if (start_ns > 0) {
                    int64_t now_ns =
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();

                    auto elapsed_sec = std::chrono::seconds(
                        (now_ns - start_ns) / 1'000'000'000);
                    g_formatted_elapsed_time = format_elapsed_time(elapsed_sec);

                    // Show the configured limit alongside the elapsed time.
                    if (limit_record_duration && max_record_hours > 0.0f) {
                        auto limit_sec = std::chrono::seconds(
                            int64_t(double(max_record_hours) * 3600.0));
                        g_formatted_limit_time = format_elapsed_time(limit_sec);
                    }
                }
            }

            for (int i = 0; i < num_cameras; i++) {
                if (cameras_select[i].stream_on) {
                    std::string window_name = cameras_params[i].camera_name;
                    ImGui::Begin(window_name.c_str());

                    if (start_ns > 0) {
                        if (!g_formatted_limit_time.empty()) {
                            ImGui::TextColored(ImVec4{0.0, 1.0f, 0, 1.0f},
                                               "Elapsed Time: %s / %s",
                                               g_formatted_elapsed_time.c_str(),
                                               g_formatted_limit_time.c_str());
                        } else {
                            ImGui::TextColored(ImVec4{0.0, 1.0f, 0, 1.0f},
                                               "Elapsed Time: %s",
                                               g_formatted_elapsed_time.c_str());
                        }
                    } else {
                        if (camera_control->record_video) {
                            ImGui::TextColored(ImVec4{1.0, 1.0f, 0, 1.0f},
                                               "Recording starting...");

                        } else {
                            ImGui::TextColored(ImVec4{1.0, 0.0f, 0, 1.0f},
                                               "NOT RECORDING, ");
                        }
                    }

                    ImGui::SameLine();

                    using Clock = std::chrono::steady_clock;
                    auto now = Clock::now();
                    auto last =
                        cameras_select[i]
                            .camera_track_state->last_progress_time.load(
                                std::memory_order_relaxed);

                    float idle_seconds =
                        std::chrono::duration<float>(now - last).count();
                    bool hung =
                        idle_seconds > 3.0f; // e.g. hung if idle > 3 seconds

                    if (hung) {
                        ImGui::TextColored(ImVec4(1.0f, 0.2f, 0.2f, 1.0f),
                                           ICON_FK_CIRCLE); // red
                    } else {
                        ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.2f, 1.0f),
                                           ICON_FK_CIRCLE); // green
                    }
                    ImGui::SameLine();

                    std::ostringstream oss;
                    oss << std::fixed << std::setprecision(1);

                    oss << "Streaming FPS: " << streaming_fps.load();
                    oss << "  |  "
                        << "Capture FPS: "
                        << cameras_select[i].capture_fps_estimator.get_fps();
                    oss << "  |  "
                        << "Dropped Frames: "
                        << cameras_select[i].dropped_frames;

                    if (cameras_select[i].record &&
                        camera_control->record_video) {
                        oss << "  |  "
                            << "Encoding FPS: "
                            << cameras_select[i]
                                   .encoder_fps_estimator.get_fps();
                    }
                    std::string text = oss.str();
                    ImGui::Text("%s", text.c_str());

                    ImVec2 avail_size = ImGui::GetContentRegionAvail();

                    // ImGui::Image((void*)(intptr_t)texture[i],
                    // avail_size);
                    ImPlotAxisFlags axisFlags = ImPlotAxisFlags_NoTickLabels |
                                                ImPlotAxisFlags_NoTickMarks |
                                                ImPlotAxisFlags_NoGridLines;
                    if (ImPlot::BeginPlot("##no_plot_name", avail_size,
                                          ImPlotFlags_Equal |
                                              ImPlotAxisFlags_AutoFit)) {
                        ImPlot::SetupAxesLimits(0, cameras_params[i].width, 0,
                                                cameras_params[i].height);
                        ImPlot::SetupAxis(ImAxis_X1, nullptr,
                                          axisFlags); // X-axis
                        ImPlot::SetupAxis(ImAxis_Y1, nullptr,
                                          axisFlags); // Y-axis
                        ImPlot::PlotImage("##no_image_name",
                                          (void *)(intptr_t)tex_gl[i].texture,
                                          ImVec2(0, 0),
                                          ImVec2(cameras_params[i].width,
                                                 cameras_params[i].height));

                        ImPlot::EndPlot();
                    }
                    ImGui::End();
                }
            }
        }

        if (camera_control->open && show_realtime_plot) {
            ImGui::Begin("Realtime Plots");
            {
                static float t = 0;
                t += ImGui::GetIO().DeltaTime;
                for (int i = 0; i < num_cameras; i++) {
                    get_senstemp_value(&ecams[i].camera, &cameras_params[i]);
                    realtime_plot_data[i].AddPoint(t,
                                                   cameras_params[i].sens_temp);
                }

                static float history = 10.0f;
                ImGui::SliderFloat("History", &history, 1, 30, "%.1f s");

                static ImPlotAxisFlags flags = ImPlotAxisFlags_NoTickMarks;
                ImVec2 avail_size = ImGui::GetContentRegionAvail();

                if (ImPlot::BeginPlot("Camera Sensor Temperature",
                                      avail_size)) {
                    ImPlot::SetupAxes(nullptr, nullptr, flags, flags);
                    ImPlot::SetupAxisLimits(ImAxis_X1, t - history, t,
                                            ImGuiCond_Always);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, 30, 90);
                    ImPlot::SetNextFillStyle(IMPLOT_AUTO_COL, 0.5f);

                    for (int i = 0; i < num_cameras; i++) {
                        std::string line_name =
                            std::string(cameras_params[i].camera_serial);
                        ImPlot::PlotLine(
                            line_name.c_str(), &realtime_plot_data[i].Data[0].x,
                            &realtime_plot_data[i].Data[0].y,
                            realtime_plot_data[i].Data.size(), 0,
                            realtime_plot_data[i].Offset, 2 * sizeof(float));
                    }
                    ImPlot::EndPlot();
                }
                ImGui::End();
            }
        }

        if (camera_control->open && show_brightness_plot) {
            // Accumulate a per-camera brightness trace from when acquisition
            // (preview OR record) starts — same style for both, keyed on elapsed
            // acquisition time. Brightness is published by the display thread
            // (preview) and the encoder thread (record). The trace resets when a
            // new acquisition session starts.
            static bool bright_was_active = false;
            static double bright_session_start = 0.0;
            static double bright_next_sample = 0.0;
            // Running Y extents across ALL plotted cameras this session, so the
            // axis spans every camera's range (ImPlot per-series AutoFit doesn't
            // reliably cover multiple lines at different levels).
            static float bright_ymin = 1e30f, bright_ymax = -1e30f;
            bool active = camera_control->subscribe;
            double bnow = steady_now_seconds();
            if (active && !bright_was_active) {
                bright_session_start = bnow;
                bright_next_sample = bnow;
                if (brightness_plot_data)
                    for (int i = 0; i < num_cameras; i++)
                        brightness_plot_data[i].Erase();
                for (int i = 0; i < num_cameras; i++) // drop last session's value
                    g_cam_brightness[i].store(-1.0f, std::memory_order_relaxed);
                bright_ymin = 1e30f;
                bright_ymax = -1e30f;
            }
            bright_was_active = active;

            if (active && brightness_plot_data && bnow >= bright_next_sample) {
                bright_next_sample = bnow + kBrightSamplePeriodSec; // ~10 Hz
                float elapsed = (float)(bnow - bright_session_start);
                for (int i = 0; i < num_cameras; i++) {
                    float b =
                        g_cam_brightness[i].load(std::memory_order_relaxed);
                    if (b >= 0.0f) {
                        brightness_plot_data[i].AddPoint(elapsed, b);
                        if (b < bright_ymin)
                            bright_ymin = b;
                        if (b > bright_ymax)
                            bright_ymax = b;
                    }
                }
            }

            ImGui::Begin("Camera Brightness");
            ImGui::TextUnformatted("Average frame brightness (mono 0-255) over "
                                   "the acquisition. A downward drift = dimming.");
            if (!active)
                ImGui::TextDisabled(
                    "(waiting for streaming/recording to start...)");
            ImVec2 avail = ImGui::GetContentRegionAvail();
            if (ImPlot::BeginPlot("##brightness", avail)) {
                ImPlot::SetupAxes("acquisition time (s)", "avg brightness",
                                  ImPlotAxisFlags_AutoFit, 0);
                // Pin Y to span every camera's range (+ a small margin) so no
                // line is clipped; falls back to 0-255 before any data arrives.
                if (bright_ymax >= bright_ymin) {
                    float pad = (bright_ymax - bright_ymin) * 0.08f;
                    if (pad < 1.0f)
                        pad = 1.0f;
                    ImPlot::SetupAxisLimits(ImAxis_Y1, bright_ymin - pad,
                                            bright_ymax + pad, ImGuiCond_Always);
                } else {
                    ImPlot::SetupAxisLimits(ImAxis_Y1, 0, 255, ImGuiCond_Always);
                }
                if (brightness_plot_data) {
                    for (int i = 0; i < num_cameras; i++) {
                        if (brightness_plot_data[i].Data.empty())
                            continue;
                        ImPlot::PlotLine(
                            cameras_params[i].camera_serial.c_str(),
                            &brightness_plot_data[i].Data[0].x,
                            &brightness_plot_data[i].Data[0].y,
                            brightness_plot_data[i].Data.size(), 0,
                            brightness_plot_data[i].Offset, 2 * sizeof(float));
                    }
                }
                ImPlot::EndPlot();
            }
            ImGui::End();
        }

        if (show_error) {
            ImGui::OpenPopup("Error");
            show_error = false; // Reset the flag so it only opens once
        }

        if (ImGui::BeginPopupModal("Error", NULL,
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::Text("%s", error_message.c_str());
            ImGui::Separator();

            if (ImGui::Button("OK")) {
                ImGui::CloseCurrentPopup();
                show_error = false;
            }

            ImGui::EndPopup();
        }

        render_a_frame(window);
    }

    // Window closed while still streaming/recording: stop the capture threads
    // first (same path as the Stop button). Otherwise they keep polling a
    // closed camera (EVT error 271), touch freed buffers and the reset CUDA
    // context, and orange dies with a double free / segfault on exit.
    if (camera_control->subscribe) {
        camera_control->subscribe = false;
        stop_camera_streaming(camera_threads, camera_control, ecams,
                              cameras_params, cameras_select, num_cameras,
                              evt_buffer_size, ptp_params);
    }

    if (camera_control->open) {
        for (int i = 0; i < num_cameras; i++) {
            close_camera(&ecams[i].camera, &cameras_params[i]);
        }
        delete[] cameras_params;
        delete[] ecams;
        delete[] cameras_select;
    }

    if (g_lighting_running.load(std::memory_order_relaxed))
        stop_lighting_thread(g_lighting_thread);

    // Cleanup
    gx_cleanup(window);
    cudaDeviceReset();

    return 0;
}
