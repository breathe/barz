# LiteRT's WebGPU accelerator, libLiteRtWebGpuAccelerator.so, built in LiteRT's own CMake tree
# (added to it by ../default.nix), so that it compiles against the same sources, flags, Abseil
# and FlatBuffers as libLiteRt, and links the same TFLite archive.
#
# LiteRT's CMake builds no accelerator; its Bazel BUILD files say what goes into one. The
# sources, defines and schemas here are read from them at configure time by bazel_sources.py,
# for the target the shared library is made from,
# //litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_runtimecapi, on Linux.
# Two choices differ from Google's Linux build:
# - Dawn is linked, not opened at run time (LiteRT's Bazel default on Linux,
#   litert_webgpu_dawn_dynamic_loader): libwebgpu_dawn.so is in the store, found by RUNPATH.
# - TFLite comes from LiteRT's CMake (the archive libLiteRt links), not its Bazel targets.

cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED BARZ_DAWN_DIR)
  message(FATAL_ERROR "BARZ_DAWN_DIR: the Dawn install to build the WebGPU accelerator with")
endif()

# LiteRT's source root: the top-level CMake project is its litert/ directory.
set(_root "${CMAKE_SOURCE_DIR}/..")
set(_ml_drift "${ml_drift_SOURCE_DIR}")
set(_gen "${CMAKE_CURRENT_BINARY_DIR}/gen")

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(_arch aarch64)
else()
  set(_arch x86_64)
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/bazel_sources.py"
          "${_root}" "${_ml_drift}"
          //litert/runtime/accelerators/gpu:ml_drift_webgpu_accelerator_runtimecapi
          # select() conditions true for this build.
          //litert:linux //litert:linux_${_arch} @platforms//os:linux
  OUTPUT_FILE "${CMAKE_CURRENT_BINARY_DIR}/bazel_sources.cmake"
  RESULT_VARIABLE _status)
if(NOT _status EQUAL 0)
  message(FATAL_ERROR "bazel_sources.py failed (${_status})")
endif()
include("${CMAKE_CURRENT_BINARY_DIR}/bazel_sources.cmake")

list(TRANSFORM BARZ_LITERT_SOURCES PREPEND "${_root}/")
# TFLite is LiteRT's CMake archive (tensorflow-lite, linked below), and its schema header is
# in the tree. Of TFLite's sources, only those the archive lacks are compiled here (its
# tools/versioning, for one).
get_target_property(_tflite_sources tensorflow-lite SOURCES)
get_target_property(_tflite_dir tensorflow-lite SOURCE_DIR)
set(_in_archive)
foreach(_source IN LISTS _tflite_sources)
  get_filename_component(_source "${_source}" REALPATH BASE_DIR "${_tflite_dir}")
  list(APPEND _in_archive "${_source}")
endforeach()
set(_sources)
foreach(_source IN LISTS BARZ_LITERT_SOURCES)
  get_filename_component(_real "${_source}" REALPATH)
  if(NOT _real IN_LIST _in_archive)
    list(APPEND _sources "${_source}")
  endif()
endforeach()
set(BARZ_LITERT_SOURCES ${_sources})
list(FILTER BARZ_SCHEMAS EXCLUDE REGEX "^LITERT\\|tflite/")
list(TRANSFORM BARZ_ML_DRIFT_SOURCES PREPEND "${_ml_drift}/")

# FlatBuffers headers, generated as Bazel's flatbuffer_cc_library would, beside their schemas'
# paths under ${_gen} (so "ml_drift/common/gpu_model_generated.h" resolves from it).
set(_generated)
foreach(_schema IN LISTS BARZ_SCHEMAS)
  string(REPLACE "|" ";" _schema "${_schema}")
  list(GET _schema 0 _where)
  list(GET _schema 1 _path)
  list(GET _schema 2 _args)
  if(_where STREQUAL "ML_DRIFT")
    set(_source "${_ml_drift}/${_path}")
  else()
    set(_source "${_root}/${_path}")
  endif()
  get_filename_component(_dir "${_path}" DIRECTORY)
  get_filename_component(_name "${_path}" NAME_WE)
  set(_header "${_gen}/${_dir}/${_name}_generated.h")
  separate_arguments(_args UNIX_COMMAND "${_args}")
  add_custom_command(
    OUTPUT "${_header}"
    COMMAND "${LITERT_FLATC_EXECUTABLE}" --cpp ${_args} -I "${_ml_drift}" -I "${_root}"
            -o "${_gen}/${_dir}" "${_source}"
    DEPENDS "${_source}"
    COMMENT "flatc ${_path}")
  list(APPEND _generated "${_header}")
  # flatc names an included schema's header by its file name alone; Bazel puts each schema's
  # directory on the include path (flatbuffer_cc_library's `includes`), and so does this.
  list(APPEND _generated_dirs "${_gen}/${_dir}")
endforeach()

# The one genrule among the sources: a hash of the files that lay out cached weights
# (serialization_weight_cache/BUILD, generate_build_identifier, whose srcs these are).
set(_build_identifier_dir "${_root}/ml_drift_delegate/delegate/serialization_weight_cache")
list(FILTER BARZ_LITERT_SOURCES EXCLUDE REGEX "/srcs/build_identifier\\.cc$")
set(_build_identifier_inputs
  "${_ml_drift}/ml_drift/common/task/weights_conversion.h"
  "${_ml_drift}/ml_drift/common/task/weights_conversion.cc"
  "${_ml_drift}/ml_drift/common/task/weights_layout.h"
  "${_ml_drift}/ml_drift/common/task/weights_layout.cc"
  "${_ml_drift}/ml_drift/common/kernels/fully_connected.h"
  "${_ml_drift}/ml_drift/common/kernels/fully_connected.cc")
add_custom_command(
  OUTPUT "${_gen}/build_identifier.cc"
  COMMAND "${Python3_EXECUTABLE}" -I "${_build_identifier_dir}/generate_build_identifier.py"
          --output "${_gen}/build_identifier.cc" ${_build_identifier_inputs}
  DEPENDS ${_build_identifier_inputs}
  COMMENT "build identifier")
list(APPEND _generated "${_gen}/build_identifier.cc")

add_library(litert_webgpu_accelerator SHARED
  ${BARZ_LITERT_SOURCES} ${BARZ_ML_DRIFT_SOURCES} ${_generated})
set_target_properties(litert_webgpu_accelerator PROPERTIES
  OUTPUT_NAME LiteRtWebGpuAccelerator
  # Only LiteRtAcceleratorImpl is exported, by LiteRT's version script (below), as in
  # Google's build; everything else is local to the accelerator.
  LINK_DEPENDS "${_root}/litert/build_common/export_litert_gpu_accelerator_linux.lds")
target_compile_definitions(litert_webgpu_accelerator PRIVATE ${BARZ_DEFINES})
# Sections per function, for --gc-sections below to drop what the accelerator never reaches;
# line tables (-g1), so a crash in it has files and lines (../default.nix keeps them).
target_compile_options(litert_webgpu_accelerator PRIVATE
  -ffunction-sections -fdata-sections -g1)
target_include_directories(litert_webgpu_accelerator BEFORE PRIVATE
  "${_gen}" "${_root}" "${_ml_drift}" "${BARZ_DAWN_DIR}/include")
target_include_directories(litert_webgpu_accelerator PRIVATE ${_generated_dirs})
target_link_libraries(litert_webgpu_accelerator PRIVATE
  tensorflow-lite
  farmhash
  absl::status absl::statusor absl::status_builder absl::die_if_null absl::strings absl::str_format absl::flat_hash_map
  absl::flat_hash_set absl::node_hash_map absl::synchronization absl::time absl::log
  absl::check absl::cleanup absl::span absl::any_invocable absl::hash absl::int128
  flatbuffers::flatbuffers
  "${BARZ_DAWN_DIR}/lib/libwebgpu_dawn.so"
  Threads::Threads ${CMAKE_DL_LIBS})
target_link_options(litert_webgpu_accelerator PRIVATE
  -Wl,--no-undefined
  -Wl,--gc-sections
  "-Wl,--version-script=${_root}/litert/build_common/export_litert_gpu_accelerator_linux.lds")
