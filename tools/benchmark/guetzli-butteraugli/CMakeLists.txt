# Builds google/guetzli's vendored butteraugli_main (the 2017 butteraugli that
# Guetzli itself optimizes for; Google's tools/guetzli-compare.py used it).
# Copied into the guetzli source tree by tools/benchmark/CMakeLists.txt.
cmake_minimum_required(VERSION 3.18)
project(guetzli_butteraugli CXX)

find_path(PNG_INCLUDE png.h REQUIRED)
find_library(PNG_LIB NAMES libpng16.a png16 png REQUIRED)
find_library(JPEG_LIB NAMES libjpeg.a jpeg REQUIRED)
find_library(Z_LIB NAMES libzlibstatic.a libz.a z zlib REQUIRED)

add_executable(butteraugli_guetzli
  third_party/butteraugli/butteraugli/butteraugli.cc
  third_party/butteraugli/butteraugli/butteraugli_main.cc)
target_include_directories(butteraugli_guetzli PRIVATE third_party/butteraugli ${PNG_INCLUDE})
target_link_libraries(butteraugli_guetzli PRIVATE ${PNG_LIB} ${JPEG_LIB} ${Z_LIB})
if(MINGW)
  target_link_options(butteraugli_guetzli PRIVATE -static)
endif()
install(TARGETS butteraugli_guetzli RUNTIME DESTINATION bin)
