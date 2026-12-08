cmake_minimum_required(VERSION 3.18)
project(guetzli_benchmark_tools NONE)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

# =============================================================================
# Benchmark tool superbuild: the encoders and metrics Guetzli is compared with.
#
#   cmake -S tools/benchmark -B tools/benchmark/build -G Ninja \
#         -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
#   cmake --build tools/benchmark/build
#
# Installs into tools/benchmark/install/bin:
#   cjpegli, ssimulacra2, butteraugli_main   (libjxl, pinned tag)
#   mozjpeg-cjpeg                            (MozJPEG, pinned tag)
#   butteraugli_guetzli                      (google/guetzli's own 2017 butteraugli)
# libjpeg-turbo's cjpeg comes from the main superbuild (external/install/bin).
# None of this is linked into guetzli; it only feeds tools/benchmark/bench.py.
# =============================================================================

include(ExternalProject)

if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/install" CACHE PATH "" FORCE)
endif()
set(EP_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(LIBJXL_TAG  "v0.11.1" CACHE STRING "libjxl git tag (cjpegli, ssimulacra2, butteraugli_main)")
set(MOZJPEG_TAG "v4.1.5"  CACHE STRING "MozJPEG git tag")
set(GUETZLI_UPSTREAM_COMMIT "214f2bb42abf5a577c079d00add5d6cc470620d3"
    CACHE STRING "google/guetzli commit whose vendored butteraugli is built")
set(GUETZLI_EXTERNAL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/../../external/install"
    CACHE PATH "Main dependency superbuild prefix (libpng, libjpeg-turbo, zlib)")
# libjxl on Windows is built with MSVC, not MinGW: MinGW-GCC cannot 32-byte
# align AVX2 stack variables on Win64, and the MinGW-built ssimulacra2 crashed
# at random (0xC0000005) inside Highway code. MSVC is libjxl's own CI target.
if(CMAKE_HOST_WIN32)
  set(LIBJXL_GENERATOR "Visual Studio 17 2022" CACHE STRING "CMake generator for libjxl")
else()
  set(LIBJXL_GENERATOR "${CMAKE_GENERATOR}" CACHE STRING "CMake generator for libjxl")
endif()

set(EP_CMAKE_ARGS
  -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
  -DBUILD_SHARED_LIBS:BOOL=OFF
  -DBUILD_TESTING:BOOL=OFF
  -DCMAKE_POLICY_VERSION_MINIMUM:STRING=3.5
)
foreach(lang C CXX)
  if(CMAKE_${lang}_COMPILER)
    list(APPEND EP_CMAKE_ARGS -DCMAKE_${lang}_COMPILER:FILEPATH=${CMAKE_${lang}_COMPILER})
  endif()
endforeach()
# Static runtime on MinGW so the tools run without DLLs next to them.
if(MINGW OR CMAKE_HOST_WIN32)
  list(APPEND EP_CMAKE_ARGS "-DCMAKE_EXE_LINKER_FLAGS:STRING=-static")
endif()
set(EP_GENERATOR -G "${CMAKE_GENERATOR}")

set(EXE_SUFFIX "")
if(CMAKE_HOST_WIN32)
  set(EXE_SUFFIX ".exe")
endif()

# -----------------------------------------------------------------------------
# libjxl: jpegli encoder + the two metrics (devtools). Third-party libs
# (highway, brotli, skcms, libpng, zlib) come from the recursive submodules.
# -----------------------------------------------------------------------------
set(LIBJXL_ARGS
  -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
  -DBUILD_SHARED_LIBS:BOOL=OFF
  -DBUILD_TESTING:BOOL=OFF
  -DJPEGXL_STATIC:BOOL=ON
  -DCMAKE_POLICY_VERSION_MINIMUM:STRING=3.5
  -DJPEGXL_ENABLE_TOOLS:BOOL=ON
  -DJPEGXL_ENABLE_DEVTOOLS:BOOL=ON
  -DJPEGXL_ENABLE_JPEGLI:BOOL=ON
  -DJPEGXL_ENABLE_BENCHMARK:BOOL=OFF
  -DJPEGXL_ENABLE_EXAMPLES:BOOL=OFF
  -DJPEGXL_ENABLE_MANPAGES:BOOL=OFF
  -DJPEGXL_ENABLE_DOXYGEN:BOOL=OFF
  -DJPEGXL_ENABLE_SJPEG:BOOL=OFF
  -DJPEGXL_ENABLE_OPENEXR:BOOL=OFF
  -DJPEGXL_ENABLE_JNI:BOOL=OFF
  -DJPEGXL_ENABLE_PLUGINS:BOOL=OFF
  -DJPEGXL_ENABLE_VIEWERS:BOOL=OFF
  -DJPEGXL_ENABLE_TCMALLOC:BOOL=OFF
  -DJPEGXL_FORCE_SYSTEM_BROTLI:BOOL=OFF
  -DJPEGXL_FORCE_SYSTEM_HWY:BOOL=OFF
)
set(LIBJXL_TOOLS_DIR "<BINARY_DIR>/tools")
if(LIBJXL_GENERATOR MATCHES "^Visual Studio")
  list(APPEND LIBJXL_ARGS -A x64
    -DJPEGXL_BUNDLE_LIBPNG:BOOL=ON
    "-DCMAKE_MSVC_RUNTIME_LIBRARY:STRING=MultiThreaded")   # static CRT
  set(LIBJXL_TOOLS_DIR "<BINARY_DIR>/tools/${CMAKE_BUILD_TYPE}")
endif()

ExternalProject_Add(ep_libjxl
  GIT_REPOSITORY   https://github.com/libjxl/libjxl.git
  GIT_TAG          ${LIBJXL_TAG}
  GIT_SHALLOW      ON
  GIT_SUBMODULES_RECURSE ON
  CMAKE_GENERATOR  "${LIBJXL_GENERATOR}"
  CMAKE_ARGS       ${LIBJXL_ARGS}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --config ${CMAKE_BUILD_TYPE}
                --target cjpegli ssimulacra2 butteraugli_main
  INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${EP_INSTALL_DIR}/bin
    COMMAND ${CMAKE_COMMAND} -E copy
      ${LIBJXL_TOOLS_DIR}/cjpegli${EXE_SUFFIX}
      ${LIBJXL_TOOLS_DIR}/ssimulacra2${EXE_SUFFIX}
      ${LIBJXL_TOOLS_DIR}/butteraugli_main${EXE_SUFFIX}
      ${EP_INSTALL_DIR}/bin
)

# -----------------------------------------------------------------------------
# MozJPEG: installed as mozjpeg-cjpeg so it can't shadow libjpeg-turbo's cjpeg.
# -----------------------------------------------------------------------------
ExternalProject_Add(ep_mozjpeg
  GIT_REPOSITORY   https://github.com/mozilla/mozjpeg.git
  GIT_TAG          ${MOZJPEG_TAG}
  GIT_SHALLOW      ON
  CMAKE_ARGS ${EP_CMAKE_ARGS}
    -DENABLE_SHARED:BOOL=OFF
    -DENABLE_STATIC:BOOL=ON
    -DPNG_SUPPORTED:BOOL=OFF
    -DWITH_TURBOJPEG:BOOL=OFF
    -DWITH_JAVA:BOOL=OFF
  ${EP_GENERATOR}
  BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target cjpeg-static
  INSTALL_COMMAND ${CMAKE_COMMAND} -E make_directory ${EP_INSTALL_DIR}/bin
    COMMAND ${CMAKE_COMMAND} -E copy
      <BINARY_DIR>/cjpeg-static${EXE_SUFFIX}
      ${EP_INSTALL_DIR}/bin/mozjpeg-cjpeg${EXE_SUFFIX}
)

# -----------------------------------------------------------------------------
# Guetzli's own butteraugli (google/guetzli third_party/butteraugli). Its scale
# differs from libjxl's butteraugli_main; Google's 20-30% claim used this one.
# -----------------------------------------------------------------------------
ExternalProject_Add(ep_butteraugli_guetzli
  GIT_REPOSITORY https://github.com/google/guetzli.git
  GIT_TAG        ${GUETZLI_UPSTREAM_COMMIT}
  PATCH_COMMAND ${CMAKE_COMMAND} -E copy
    ${CMAKE_CURRENT_SOURCE_DIR}/guetzli-butteraugli/CMakeLists.txt <SOURCE_DIR>/CMakeLists.txt
  CMAKE_ARGS ${EP_CMAKE_ARGS}
    -DCMAKE_INSTALL_PREFIX:PATH=${EP_INSTALL_DIR}
    -DCMAKE_PREFIX_PATH:PATH=${GUETZLI_EXTERNAL_PREFIX}
  ${EP_GENERATOR}
)
