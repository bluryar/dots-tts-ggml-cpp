cmake_minimum_required(VERSION 3.15)

project(dots-tts-ggml-cpp
    VERSION 0.1.0
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build dots.tts.cpp dependencies as static libraries" FORCE)

set(DOTS_TTS_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ggml" CACHE PATH "Path to vendored ggml")
set(DOTS_TTS_TOKENIZERS_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/tokenizers.cpp" CACHE PATH "Path to vendored tokenizers.cpp")
set(DOTS_TTS_NLOHMANN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/nlohmann" CACHE PATH "Path to vendored nlohmann/json")
set(DOTS_TTS_MINIAUDIO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/miniaudio" CACHE PATH "Path to vendored miniaudio")
set(DOTS_TTS_HTTPLIB_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/httplib" CACHE PATH "Path to vendored cpp-httplib")
set(DOTS_TTS_SHINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/shine" CACHE PATH "Path to vendored shine")
option(DOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK "Allow local ggbond workbench ggml fallback when vendor/ggml is missing" OFF)
option(DOTS_TTS_ALLOW_WORKBENCH_TOKENIZERS_ICU_FALLBACK "Allow local ggbond workbench tokenizers.cpp ICU fallback when vendor/tokenizers.cpp ICU is missing" ON)
option(DOTS_TTS_BUILD_DEV_TOOLS "Build fixture/parity development tools" ON)

if(NOT EXISTS "${DOTS_TTS_GGML_DIR}/CMakeLists.txt")
    set(DOTS_TTS_WORKBENCH_GGML_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor/ggml")
    if(DOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK AND EXISTS "${DOTS_TTS_WORKBENCH_GGML_DIR}/CMakeLists.txt")
        message(STATUS "vendor/ggml is missing; using workbench ggml at ${DOTS_TTS_WORKBENCH_GGML_DIR}")
        set(DOTS_TTS_GGML_DIR "${DOTS_TTS_WORKBENCH_GGML_DIR}")
    else()
        message(FATAL_ERROR "vendor/ggml is missing; run git submodule update --init --recursive, pass -DDOTS_TTS_GGML_DIR=/path/to/ggml, or set -DDOTS_TTS_ALLOW_WORKBENCH_GGML_FALLBACK=ON for local ggbond development.")
    endif()
endif()

if(NOT EXISTS "${DOTS_TTS_TOKENIZERS_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "vendor/tokenizers.cpp is missing; restore the vendored HuggingFace tokenizer C++ runtime or pass -DDOTS_TTS_TOKENIZERS_CPP_DIR=/path/to/tokenizers.cpp.")
endif()

if(NOT EXISTS "${DOTS_TTS_TOKENIZERS_CPP_DIR}/third_party/icu4c-install/include/unicode/utypes.h")
    set(DOTS_TTS_WORKBENCH_TOKENIZERS_ICU_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../mineru-ggml-cpp/vendor/tokenizers.cpp/third_party/icu4c-install")
    if(DOTS_TTS_ALLOW_WORKBENCH_TOKENIZERS_ICU_FALLBACK AND EXISTS "${DOTS_TTS_WORKBENCH_TOKENIZERS_ICU_ROOT}/include/unicode/utypes.h")
        message(STATUS "tokenizers.cpp ICU install is missing locally; using MinerU ICU at ${DOTS_TTS_WORKBENCH_TOKENIZERS_ICU_ROOT}")
        set(TOKENIZERS_CPP_ICU_ROOT "${DOTS_TTS_WORKBENCH_TOKENIZERS_ICU_ROOT}" CACHE PATH "Path to vendored ICU4C install prefix" FORCE)
    else()
        message(FATAL_ERROR "tokenizers.cpp ICU install is missing; run '(cd vendor/tokenizers.cpp && scripts/dev/build_vendored_icu4c.sh)' or set -DDOTS_TTS_ALLOW_WORKBENCH_TOKENIZERS_ICU_FALLBACK=ON for local ggbond development.")
    endif()
endif()

add_subdirectory("${DOTS_TTS_GGML_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml")
set(TOKENIZERS_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TOKENIZERS_CPP_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(TOKENIZERS_CPP_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory("${DOTS_TTS_TOKENIZERS_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/tokenizers.cpp")

add_library(dots_tts_shine STATIC
    vendor/shine/src/lib/bitstream.c
    vendor/shine/src/lib/huffman.c
    vendor/shine/src/lib/l3bitstream.c
    vendor/shine/src/lib/l3loop.c
    vendor/shine/src/lib/l3mdct.c
    vendor/shine/src/lib/l3subband.c
    vendor/shine/src/lib/layer3.c
    vendor/shine/src/lib/reservoir.c
    vendor/shine/src/lib/tables.c
)
target_include_directories(dots_tts_shine PUBLIC "${DOTS_TTS_SHINE_DIR}/src/lib")

add_library(dots_tts_miniaudio STATIC vendor/miniaudio/miniaudio.c)
target_include_directories(dots_tts_miniaudio PUBLIC "${DOTS_TTS_MINIAUDIO_DIR}")

add_library(dots_tts_ggml_cpp STATIC
    src/runtime/audio.cpp
    src/runtime/audio_vae.cpp
    src/runtime/audio_vae_utils.cpp
    src/runtime/backend_contract.cpp
    src/runtime/campplus.cpp
    src/runtime/core.cpp
    src/runtime/core_runtime.cpp
    src/runtime/dit.cpp
    src/runtime/dots_tts.cpp
    src/runtime/generation.cpp
    src/runtime/graph_helpers.cpp
    src/runtime/model.cpp
    src/runtime/patch_encoder_runtime.cpp
    src/runtime/patch_encoder.cpp
    src/runtime/prompt_runtime.cpp
    src/runtime/qwen2_runtime.cpp
    src/runtime/qwen2.cpp
    src/runtime/runtime_trace.cpp
    src/runtime/schedule.cpp
    src/runtime/speaker_features.cpp
    src/runtime/streaming_session.cpp
    src/runtime/tokenizer.cpp
)

target_include_directories(dots_tts_ggml_cpp
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
        "${DOTS_TTS_GGML_DIR}/include"
        "${DOTS_TTS_GGML_DIR}/src"
        "${DOTS_TTS_NLOHMANN_DIR}"
        "${DOTS_TTS_MINIAUDIO_DIR}"
        "${DOTS_TTS_HTTPLIB_DIR}"
        "${DOTS_TTS_SHINE_DIR}"
)

target_link_libraries(dots_tts_ggml_cpp PUBLIC ggml)
target_link_libraries(dots_tts_ggml_cpp PRIVATE tokenizers_cpp::tokenizers_cpp dots_tts_shine dots_tts_miniaudio)

if(DOTS_TTS_BUILD_DEV_TOOLS)
    add_library(dots_tts_ggml_cpp_debug STATIC
        src/debug/debug_runtime.cpp
        src/debug/debug_runtime_facades.cpp
        src/debug/debug_qwen2.cpp
        src/debug/debug_campplus.cpp
        src/debug/debug_patch_encoder.cpp
        src/debug/debug_dit.cpp
        src/debug/debug_core.cpp
    )
    target_link_libraries(dots_tts_ggml_cpp_debug PUBLIC dots_tts_ggml_cpp)
    target_include_directories(dots_tts_ggml_cpp_debug
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime"
    )
endif()

add_executable(dots-tts-cli apps/dots_tts_cli.cpp)
target_include_directories(dots-tts-cli PRIVATE
    "${DOTS_TTS_NLOHMANN_DIR}"
    "${DOTS_TTS_MINIAUDIO_DIR}"
    "${DOTS_TTS_HTTPLIB_DIR}"
    "${DOTS_TTS_SHINE_DIR}"
)
target_link_libraries(dots-tts-cli PRIVATE dots_tts_ggml_cpp)

add_executable(dots-tts-server apps/dots_tts_server.cpp)
target_include_directories(dots-tts-server PRIVATE
    "${DOTS_TTS_NLOHMANN_DIR}"
    "${DOTS_TTS_MINIAUDIO_DIR}"
    "${DOTS_TTS_HTTPLIB_DIR}"
    "${DOTS_TTS_SHINE_DIR}"
)
target_link_libraries(dots-tts-server PRIVATE dots_tts_ggml_cpp)

if(DOTS_TTS_BUILD_DEV_TOOLS)
    add_executable(dots-tts-debug-cli apps/dots_tts_debug_cli.cpp)
    target_link_libraries(dots-tts-debug-cli PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-qwen2-logits-fixture tools/dev/dots_tts_qwen2_logits_fixture.cpp)
    target_link_libraries(dots-tts-qwen2-logits-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-qwen2-prefill-block0-fixture tools/dev/dots_tts_qwen2_prefill_block0_fixture.cpp)
    target_link_libraries(dots-tts-qwen2-prefill-block0-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-qwen2-prefill-fixture tools/dev/dots_tts_qwen2_prefill_fixture.cpp)
    target_link_libraries(dots-tts-qwen2-prefill-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-qwen2-fixed-cache-block-fixture tools/dev/dots_tts_qwen2_fixed_cache_block_fixture.cpp)
    target_link_libraries(dots-tts-qwen2-fixed-cache-block-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-qwen2-fixed-cache-fixture tools/dev/dots_tts_qwen2_fixed_cache_fixture.cpp)
    target_link_libraries(dots-tts-qwen2-fixed-cache-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-patch-downsample-fixture tools/dev/dots_tts_patch_downsample_fixture.cpp)
    target_link_libraries(dots-tts-patch-downsample-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-patch-fixed-cache-block-fixture tools/dev/dots_tts_patch_fixed_cache_block_fixture.cpp)
    target_link_libraries(dots-tts-patch-fixed-cache-block-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-patch-fixed-cache-fixture tools/dev/dots_tts_patch_fixed_cache_fixture.cpp)
    target_link_libraries(dots-tts-patch-fixed-cache-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-patch-qwen2-feedback-fixture tools/dev/dots_tts_patch_qwen2_feedback_fixture.cpp)
    target_link_libraries(dots-tts-patch-qwen2-feedback-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-latent-contract-fixture tools/dev/dots_tts_latent_contract_fixture.cpp)
    target_link_libraries(dots-tts-latent-contract-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-latent-sampling-fixture tools/dev/dots_tts_prompt_latent_sampling_fixture.cpp)
    target_link_libraries(dots-tts-prompt-latent-sampling-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-encoder-pre-fixture tools/dev/dots_tts_prompt_encoder_pre_fixture.cpp)
    target_link_libraries(dots-tts-prompt-encoder-pre-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-encoder-stage-fixture tools/dev/dots_tts_prompt_encoder_stage_fixture.cpp)
    target_link_libraries(dots-tts-prompt-encoder-stage-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-encoder-post-fixture tools/dev/dots_tts_prompt_encoder_post_fixture.cpp)
    target_link_libraries(dots-tts-prompt-encoder-post-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-encoder-mi-pre-proj-fixture tools/dev/dots_tts_prompt_encoder_mi_pre_proj_fixture.cpp)
    target_link_libraries(dots-tts-prompt-encoder-mi-pre-proj-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-latents-from-audio-fixture tools/dev/dots_tts_prompt_latents_from_audio_fixture.cpp)
    target_link_libraries(dots-tts-prompt-latents-from-audio-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-prefill-fixture tools/dev/dots_tts_prompt_prefill_fixture.cpp)
    target_link_libraries(dots-tts-prompt-prefill-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-prompt-streaming-fixture tools/dev/dots_tts_prompt_streaming_fixture.cpp)
    target_link_libraries(dots-tts-prompt-streaming-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-streaming-session-fixture tools/dev/dots_tts_streaming_session_fixture.cpp)
    target_link_libraries(dots-tts-streaming-session-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-streaming-session-ws-client tools/dev/dots_tts_streaming_session_ws_client.cpp)
    target_include_directories(dots-tts-streaming-session-ws-client PRIVATE
        "${DOTS_TTS_NLOHMANN_DIR}"
        "${DOTS_TTS_HTTPLIB_DIR}"
    )

    add_executable(dots-tts-vocoder-front-fixture tools/dev/dots_tts_vocoder_front_fixture.cpp)
    target_link_libraries(dots-tts-vocoder-front-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-vocoder-full-fixture tools/dev/dots_tts_vocoder_full_fixture.cpp)
    target_link_libraries(dots-tts-vocoder-full-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-vocoder-bench tools/dev/dots_tts_vocoder_bench.cpp)
    target_link_libraries(dots-tts-vocoder-bench PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-speaker-fbank-fixture tools/dev/dots_tts_speaker_fbank_fixture.cpp)
    target_link_libraries(dots-tts-speaker-fbank-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-fm-assembly-fixture tools/dev/dots_tts_fm_assembly_fixture.cpp)
    target_link_libraries(dots-tts-fm-assembly-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-core-projection-fixture tools/dev/dots_tts_core_projection_fixture.cpp)
    target_link_libraries(dots-tts-core-projection-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-fcm-conv1-fixture tools/dev/dots_tts_campplus_fcm_conv1_fixture.cpp)
    target_link_libraries(dots-tts-campplus-fcm-conv1-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-fcm-head-fixture tools/dev/dots_tts_campplus_fcm_head_fixture.cpp)
    target_link_libraries(dots-tts-campplus-fcm-head-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-tdnn-fixture tools/dev/dots_tts_campplus_tdnn_fixture.cpp)
    target_link_libraries(dots-tts-campplus-tdnn-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-camdense-layer-fixture tools/dev/dots_tts_campplus_camdense_layer_fixture.cpp)
    target_link_libraries(dots-tts-campplus-camdense-layer-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-camdense-block-fixture tools/dev/dots_tts_campplus_camdense_block_fixture.cpp)
    target_link_libraries(dots-tts-campplus-camdense-block-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-transit-fixture tools/dev/dots_tts_campplus_transit_fixture.cpp)
    target_link_libraries(dots-tts-campplus-transit-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-stats-dense-fixture tools/dev/dots_tts_campplus_stats_dense_fixture.cpp)
    target_link_libraries(dots-tts-campplus-stats-dense-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-campplus-xvector-fixture tools/dev/dots_tts_campplus_xvector_fixture.cpp)
    target_link_libraries(dots-tts-campplus-xvector-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-eos-fixture tools/dev/dots_tts_eos_fixture.cpp)
    target_link_libraries(dots-tts-eos-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-dit-basic-fixture tools/dev/dots_tts_dit_basic_fixture.cpp)
    target_link_libraries(dots-tts-dit-basic-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-dit-block-fixture tools/dev/dots_tts_dit_block_fixture.cpp)
    target_link_libraries(dots-tts-dit-block-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-dit-velocity-fixture tools/dev/dots_tts_dit_velocity_fixture.cpp)
    target_link_libraries(dots-tts-dit-velocity-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-dit-solver-fixture tools/dev/dots_tts_dit_solver_fixture.cpp)
    target_link_libraries(dots-tts-dit-solver-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-scheduler-latent-fixture tools/dev/dots_tts_scheduler_latent_fixture.cpp)
    target_link_libraries(dots-tts-scheduler-latent-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-scheduler-chain-fixture tools/dev/dots_tts_scheduler_chain_fixture.cpp)
    target_link_libraries(dots-tts-scheduler-chain-fixture PRIVATE dots_tts_ggml_cpp_debug)

    add_executable(dots-tts-streaming-schedule-fixture tools/dev/dots_tts_streaming_schedule_fixture.cpp)
    target_link_libraries(dots-tts-streaming-schedule-fixture PRIVATE dots_tts_ggml_cpp_debug)
endif()

install(TARGETS dots_tts_ggml_cpp dots-tts-cli dots-tts-server
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)

install(DIRECTORY include/
    DESTINATION include
)

install(DIRECTORY docs/
    DESTINATION share/dots-tts-ggml-cpp/docs
)

install(DIRECTORY scripts/
    DESTINATION share/dots-tts-ggml-cpp/scripts
    USE_SOURCE_PERMISSIONS
)
