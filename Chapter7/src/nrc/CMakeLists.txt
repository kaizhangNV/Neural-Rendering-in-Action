# NRC library — all host-side code that manages NRC GPU resources.
#
# Linked into GLTF_renderer by the root CMakeLists.txt.

add_library(nrc STATIC
    nrc_pass.cpp
    nrc_pass_integration.cpp
    nrc_mlp_layout.cpp
)

set(NRC_SLANG_LIBRARY_FILES
    shaders/nrc.slang
    shaders/nrc/records.slang
    shaders/nrc/encoders.slang
    shaders/nrc/features.slang
    shaders/nrc/estimator.slang
    shaders/nrc/network.slang
    shaders/nrc_renderer_adapter.h.slang
)
set_source_files_properties(${NRC_SLANG_LIBRARY_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(nrc PRIVATE ${NRC_SLANG_LIBRARY_FILES})
source_group("Shaders/Modules" FILES ${NRC_SLANG_LIBRARY_FILES})

message(STATUS "Cmake Binary Dir: ${CMAKE_BINARY_DIR}")

target_include_directories(nrc
    PUBLIC  ${CMAKE_SOURCE_DIR}/src
    PRIVATE ${CMAKE_BINARY_DIR}/${PROJECT_NAME}
)

target_link_libraries(nrc
    PUBLIC  Vulkan::Vulkan
)
if(TARGET volk)
    target_link_libraries(nrc PUBLIC volk)
endif()

target_compile_definitions(nrc PUBLIC VK_NO_PROTOTYPES)

target_compile_features(nrc PUBLIC cxx_std_20)

# Expose Slang module search paths via a generated .cpp so the runtime compiler
# can resolve NRC and RTXNS imports through the CMake-configured paths.
set(NRC_SHADER_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "${RTXNS_ROOT}/src/NeuralShading_Shaders"
    CACHE INTERNAL "Slang shader include directories for NRC"
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/nrc_slang_paths.cpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/nrc_slang_paths.cpp
    @ONLY
)
target_sources(nrc PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/nrc_slang_paths.cpp)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# Host-side smoke test for the frozen record allocation sizes. Compiled Slang
# layout compatibility is checked during refactor verification.
add_executable(nrc_feature_pack_test tests/test_feature_pack_sizes.cpp)
set_target_properties(nrc_feature_pack_test PROPERTIES FOLDER "Tests/NRC")

# Compile-only smoke test that nrc_pass.h + nrc_pass_integration.h parse.
add_executable(nrc_pass_compiles_test tests/test_nrc_pass_compiles.cpp)
target_link_libraries(nrc_pass_compiles_test PRIVATE nrc)
set_target_properties(nrc_pass_compiles_test PROPERTIES FOLDER "Tests/NRC")

# Slang shader compile test — verifies that the multi-file nrc module
# typechecks against RTXNS with the same compiler used by production shaders.
# Run as:
#   cmake --build . --target nrc_shader_compile_test
if(Slang_SLANGC_EXECUTABLE)
    message(STATUS "NRC shader tests use slangc: ${Slang_SLANGC_EXECUTABLE}")
    add_custom_target(nrc_shader_compile_test
        COMMAND ${Slang_SLANGC_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/shaders/tests/test_mlp_facade.comp.slang
                -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders
                -I ${RTXNS_ROOT}/src/NeuralShading_Shaders
                -target spirv -profile spirv_1_6
                -capability spvCooperativeVectorNV+spvCooperativeVectorTrainingNV
                -restrictive-capability-check
                -emit-spirv-directly
                -matrix-layout-row-major
                -force-glsl-scalar-layout
                -stage compute -entry main
                -o ${CMAKE_CURRENT_BINARY_DIR}/test_mlp_facade.spv
        COMMENT "slangc: compiling the NRC Slang module"
        VERBATIM
    )
    set_target_properties(nrc_shader_compile_test PROPERTIES FOLDER "Tests/NRC")
else()
    message(WARNING "Slang package has no slangc executable — NRC shader compile test disabled")
endif()
