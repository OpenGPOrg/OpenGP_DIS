cmake_minimum_required(VERSION 3.16)
project(vsi_p2p_core C)

set(CMAKE_C_STANDARD 11)

add_library(vsi_p2p_core STATIC
    src/vsi_p2p_config.c
    src/vsi_p2p_net.c
    src/vsi_p2p_ws.c
    src/vsi_p2p_probe.c
    src/vsi_protocol.c
    src/vsi_cc.c
    src/vsi_transfer.c
)

target_include_directories(vsi_p2p_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(vsi_p2p_core PUBLIC m)
