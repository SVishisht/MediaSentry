cmake_minimum_required(VERSION 3.20)
project(MediaSentry VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(MEDIASENTRY_BUILD_TESTS "Build the GoogleTest suite" ON)
option(MEDIASENTRY_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ---- Dependencies (never downloaded at configure time) ----------------------
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET libavformat libavcodec libavutil libswscale)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(nlohmann_json REQUIRED)
find_package(Threads REQUIRED)

# ---- Git commit baked into the binary (configure time) ----------------------
set(MEDIASENTRY_GIT_COMMIT "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
  execute_process(
    COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE _ms_git_commit
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE _ms_git_result)
  if(_ms_git_result EQUAL 0 AND _ms_git_commit)
    set(MEDIASENTRY_GIT_COMMIT "${_ms_git_commit}")
  endif()
endif()

function(mediasentry_target_options target)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wshadow)
  if(MEDIASENTRY_SANITIZE)
    target_compile_options(${target} PRIVATE
      -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -O1)
    target_link_options(${target} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()

# ---- Library ----------------------------------------------------------------
set(MEDIASENTRY_SOURCES
  src/core/error.cpp
  src/core/version.cpp
  src/core/config.cpp
  src/io/video_decoder.cpp
  src/io/video_encoder.cpp
  src/io/image_io.cpp
  src/synth/synth.cpp
  src/analysis/feature_extractor.cpp
  src/analysis/feature_table.cpp
  src/analysis/temporal_detector.cpp
  src/analysis/segmenter.cpp
  src/ml/model.cpp
  src/pipeline/pipeline.cpp
  src/pipeline/bench.cpp
  src/report/report.cpp
  src/util/memory_usage.cpp
  src/util/system_info.cpp
)
add_library(mediasentry STATIC ${MEDIASENTRY_SOURCES})
target_include_directories(mediasentry PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# Third-party headers are SYSTEM includes so project warning flags do not apply to them.
target_include_directories(mediasentry SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} ${FFMPEG_INCLUDE_DIRS})
target_link_libraries(mediasentry PUBLIC
  PkgConfig::FFMPEG ${OpenCV_LIBS} nlohmann_json::nlohmann_json Threads::Threads)
set_source_files_properties(src/core/version.cpp PROPERTIES
  COMPILE_DEFINITIONS "MEDIASENTRY_GIT_COMMIT=\"${MEDIASENTRY_GIT_COMMIT}\";MEDIASENTRY_BUILD_TYPE=\"${CMAKE_BUILD_TYPE}\"")
mediasentry_target_options(mediasentry)

# ---- CLI --------------------------------------------------------------------
add_executable(mediasentry_cli apps/mediasentry/main.cpp)
set_target_properties(mediasentry_cli PROPERTIES OUTPUT_NAME mediasentry)
target_link_libraries(mediasentry_cli PRIVATE mediasentry)
mediasentry_target_options(mediasentry_cli)

# ---- Tests ------------------------------------------------------------------
if(MEDIASENTRY_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(mediasentry_tests
    tests/cpp/test_support.cpp
    tests/cpp/test_core.cpp
    tests/cpp/test_features.cpp
    tests/cpp/test_feature_table.cpp
    tests/cpp/test_model.cpp
    tests/cpp/test_media.cpp
    tests/cpp/test_synth.cpp
    tests/cpp/test_temporal.cpp
    tests/cpp/test_pipeline.cpp
    tests/cpp/test_report.cpp
    tests/cpp/test_robustness.cpp
  )
  target_link_libraries(mediasentry_tests PRIVATE mediasentry GTest::gtest GTest::gtest_main)
  target_compile_definitions(mediasentry_tests PRIVATE
    MEDIASENTRY_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    MEDIASENTRY_TEST_MEDIA_DIR="${CMAKE_CURRENT_BINARY_DIR}/test_media")
  mediasentry_target_options(mediasentry_tests)
  if(MEDIASENTRY_SANITIZE)
    # Enables the sanitizer default-option hooks in tests/cpp/test_support.cpp.
    target_compile_definitions(mediasentry_tests PRIVATE MEDIASENTRY_SANITIZE=1)
  endif()
  gtest_discover_tests(mediasentry_tests
    DISCOVERY_TIMEOUT 120
    PROPERTIES TIMEOUT 300
               ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=0")
endif()
