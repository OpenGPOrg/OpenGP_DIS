cmake_minimum_required(VERSION 3.14)
project(opengp-engine LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optional evaluation diagnostics (zero runtime overhead when OFF)
option(OPENGP_ENABLE_DIAGNOSTICS "Enable opt-in numerical and wire evaluation diagnostics" OFF)
execute_process(
    COMMAND git rev-parse --short=12 HEAD
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    OUTPUT_VARIABLE OPENGP_GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT OPENGP_GIT_COMMIT)
    set(OPENGP_GIT_COMMIT "unknown")
endif()
add_compile_definitions(OPENGP_GIT_COMMIT="${OPENGP_GIT_COMMIT}")
if(OPENGP_ENABLE_DIAGNOSTICS)
    add_compile_definitions(OPENGP_ENABLE_DIAGNOSTICS=1)
    message(STATUS "OpenGP: Evaluation diagnostics ENABLED (OPENGP_ENABLE_DIAGNOSTICS=ON)")
endif()

# -----------------------------------------------------------------------------
# 1. Self-Contained Vendor: GGML & GGUF (In-Tree)
# -----------------------------------------------------------------------------
add_subdirectory(vendor/ggml)

# Include directories: local headers and vendor GGML headers
include_directories(
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/ggml/include"
)

# -----------------------------------------------------------------------------
# 2. Modular Perception Engine Core Library
# -----------------------------------------------------------------------------
add_library(opengp_perception_core STATIC
    src/common/eval_utils.cpp
    src/perception/tokenizer_config.cpp
    src/perception/prompt_template.cpp
    src/perception/dynamic_regex.cpp
    src/perception/bpe_engine.cpp
    src/perception/embed_table.cpp
    src/perception/perception_pipeline.cpp
)

target_link_libraries(opengp_perception_core PUBLIC ggml)

# -----------------------------------------------------------------------------
# 3. Dedicated Perception Engine CLI Executable
# -----------------------------------------------------------------------------
add_executable(opengp_perception src/perception/main_perception.cpp)
target_link_libraries(opengp_perception PRIVATE opengp_perception_core)

# -----------------------------------------------------------------------------
# 4. Modular Reasoner Engine Core Library (Phase 2)
# -----------------------------------------------------------------------------
add_library(opengp_reasoner_core STATIC
    src/reasoner/backend_selector.cpp
    src/reasoner/model_config.cpp
    src/reasoner/weight_store.cpp
    src/reasoner/moe_expert_cache.cpp
    src/reasoner/moe_executor.cpp
    src/reasoner/kv_cache.cpp
    src/reasoner/recurrent_cache.cpp
    src/reasoner/layer_graph.cpp
    src/reasoner/reasoner_engine.cpp
)

target_link_libraries(opengp_reasoner_core PUBLIC ggml opengp_perception_core)

# -----------------------------------------------------------------------------
# 5. Dedicated Reasoner Engine CLI Executable
# -----------------------------------------------------------------------------
add_executable(opengp_reasoner src/reasoner/main_reasoner.cpp)
target_link_libraries(opengp_reasoner PRIVATE opengp_reasoner_core)

# -----------------------------------------------------------------------------
# 6. Modular Responder Engine Core Library (Phase 3)
# -----------------------------------------------------------------------------
add_library(opengp_responder_core STATIC
    src/responder/lm_head.cpp
    src/responder/sampler.cpp
    src/responder/detokenizer.cpp
    src/responder/responder_engine.cpp
)

target_link_libraries(opengp_responder_core PUBLIC ggml opengp_perception_core opengp_reasoner_core)

# -----------------------------------------------------------------------------
# 7. Unified End-to-End Inference CLI Executable (Phase 1 -> 2 -> 3)
# -----------------------------------------------------------------------------
add_executable(opengp_infer src/responder/main_infer.cpp)
target_link_libraries(opengp_infer PRIVATE opengp_responder_core)

# -----------------------------------------------------------------------------
# 8. Standalone OpenAI-Compatible HTTP Server Executable (/v1/chat/completions)
# -----------------------------------------------------------------------------
find_package(Threads REQUIRED)
add_executable(opengp_server
    src/server/mini_json.cpp
    src/server/http_server.cpp
    src/server/main_server.cpp
)
target_link_libraries(opengp_server PRIVATE opengp_responder_core Threads::Threads)

# -----------------------------------------------------------------------------
# 9. Optional go-libp2p Bridge & Distributed Executor CLI
# -----------------------------------------------------------------------------

set(OPENGP_LIBP2P "AUTO" CACHE STRING "Enable go-libp2p transport: AUTO, ON, OFF")
set_property(CACHE OPENGP_LIBP2P PROPERTY STRINGS AUTO ON OFF)

set(OPENGP_DISTRIBUTED_SOURCES
    src/server/mini_json.cpp
    src/server/http_server.cpp
    src/distributed/config.cpp
    src/distributed/node_benchmark.cpp
    src/distributed/system_probe.cpp
    src/distributed/communicator.cpp
    src/distributed/activation_codec.cpp
    src/distributed/eval_tracer.cpp
    src/distributed/tcp_connection.cpp
    src/distributed/tcp_communicator.cpp
    src/distributed/fault_detector.cpp
    src/distributed/passive_checkpoint.cpp
    src/distributed/control_client.cpp
    src/distributed/timing_stats.cpp
    src/distributed/executor.cpp
)

set(OPENGP_LIBP2P_ENABLED OFF)
if (NOT OPENGP_LIBP2P STREQUAL "OFF")
    find_program(OPENGP_GO_EXECUTABLE go HINTS "$ENV{HOME}/.local/go/bin" /usr/local/go/bin /usr/bin)
    if (OPENGP_GO_EXECUTABLE)
        set(OPENGP_LIBP2P_ENABLED ON)
        message(STATUS "OpenGP: Go found (${OPENGP_GO_EXECUTABLE}) — enabling libp2p transport (QUIC + Circuit Relay v2 + DCUtR)")
    elseif (OPENGP_LIBP2P STREQUAL "ON")
        message(FATAL_ERROR "OPENGP_LIBP2P=ON requested, but Go compiler was not found")
    else ()
        message(STATUS "OpenGP: Go not found — building without libp2p transport")
    endif()
endif()

if (OPENGP_LIBP2P_ENABLED)
    set(LIBP2P_SO  "${CMAKE_CURRENT_BINARY_DIR}/libopengp_libp2p.so")
    set(LIBP2P_HDR "${CMAKE_CURRENT_BINARY_DIR}/libopengp_libp2p.h")
    set(LIBP2P_RELAY_BIN "${CMAKE_CURRENT_BINARY_DIR}/opengp_libp2p_relay")

    add_custom_command(
        OUTPUT "${LIBP2P_SO}" "${LIBP2P_HDR}"
        COMMAND "${OPENGP_GO_EXECUTABLE}" build -buildmode=c-shared -o "${LIBP2P_SO}" .
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge/go.mod"
            "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge/bridge.go"
        COMMENT "Building go-libp2p C-shared bridge (libopengp_libp2p.so)"
    )
    add_custom_target(opengp_libp2p_bridge DEPENDS "${LIBP2P_SO}" "${LIBP2P_HDR}")

    add_custom_command(
        OUTPUT "${LIBP2P_RELAY_BIN}"
        COMMAND "${OPENGP_GO_EXECUTABLE}" build -o "${LIBP2P_RELAY_BIN}" ./cmd/relay
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge/go.mod"
            "${CMAKE_CURRENT_SOURCE_DIR}/vendor/libp2p_bridge/cmd/relay/main.go"
        COMMENT "Building opengp_libp2p_relay (Circuit Relay v2 server)"
    )
    add_custom_target(opengp_libp2p_relay_bin ALL DEPENDS "${LIBP2P_RELAY_BIN}")

    list(APPEND OPENGP_DISTRIBUTED_SOURCES src/distributed/libp2p_communicator.cpp)
endif()

find_package(Threads REQUIRED)
add_library(opengp_distributed_core STATIC ${OPENGP_DISTRIBUTED_SOURCES})

target_link_libraries(opengp_distributed_core PUBLIC opengp_responder_core Threads::Threads)

option(OPENGP_ACTIVATION_COMPRESSION "Enable lossless remote prefill when Zstd and zlib are installed" ON)
if (OPENGP_ACTIVATION_COMPRESSION)
    find_path(OPENGP_ZSTD_INCLUDE zstd.h)
    find_library(OPENGP_ZSTD_LIBRARY NAMES zstd)
    find_package(ZLIB QUIET)
    if (OPENGP_ZSTD_INCLUDE AND OPENGP_ZSTD_LIBRARY AND ZLIB_FOUND)
        target_compile_definitions(opengp_distributed_core PRIVATE OPENGP_HAS_ZSTD=1)
        target_include_directories(opengp_distributed_core PRIVATE "${OPENGP_ZSTD_INCLUDE}")
        target_link_libraries(opengp_distributed_core PRIVATE "${OPENGP_ZSTD_LIBRARY}" ZLIB::ZLIB)
        message(STATUS "OpenGP: lossless activation compression available")
    else()
        message(WARNING "OpenGP: missing Zstd or zlib development files, using raw activations")
    endif()
endif()

if (OPENGP_LIBP2P_ENABLED)
    add_dependencies(opengp_distributed_core opengp_libp2p_bridge)
    target_compile_definitions(opengp_distributed_core PUBLIC OPENGP_HAS_LIBP2P=1)
    target_include_directories(opengp_distributed_core PUBLIC "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(opengp_distributed_core PUBLIC "${LIBP2P_SO}")
endif()

add_executable(opengp_executor src/distributed/main_executor.cpp)
target_link_libraries(opengp_executor PRIVATE opengp_distributed_core)
if (OPENGP_LIBP2P_ENABLED)
    set_target_properties(opengp_executor PROPERTIES BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR}")
endif()

option(OPENGP_BUILD_TESTS "Build OpenGP tests" OFF)
if (OPENGP_BUILD_TESTS)
    enable_testing()
    add_executable(activation_codec_test tests/activation_codec_test.cpp)
    target_link_libraries(activation_codec_test PRIVATE opengp_distributed_core)
    add_test(NAME activation_codec COMMAND activation_codec_test)

    add_executable(perception_tokenizer_test tests/perception_tokenizer_test.cpp)
    target_link_libraries(perception_tokenizer_test PRIVATE opengp_responder_core)
    add_test(NAME perception_tokenizer COMMAND perception_tokenizer_test)
endif()
