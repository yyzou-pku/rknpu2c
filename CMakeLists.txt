cmake_minimum_required(VERSION 3.20)
project(rknpu2c-open LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Protobuf CONFIG QUIET)
if(NOT Protobuf_FOUND)
  find_package(Protobuf REQUIRED)
endif()

find_library(ONNX_LIB NAMES onnx REQUIRED)
find_library(ONNX_PROTO_LIB NAMES onnx_proto)

add_executable(rknpu2c-open
  src/main.cpp
  src/onnx_frontend.cpp
  src/rkt_ml.cpp
  src/rkt_coefs.cpp
  src/rkt_regcmd.cpp
  src/rkt_task.cpp
  src/rkt_rknn_export.cpp
)

target_include_directories(rknpu2c-open PRIVATE src)
target_compile_definitions(rknpu2c-open PRIVATE ONNX_ML=1 ONNX_NAMESPACE=onnx)

target_link_libraries(rknpu2c-open PRIVATE
  ${ONNX_LIB}
  $<$<BOOL:${ONNX_PROTO_LIB}>:${ONNX_PROTO_LIB}>
  protobuf::libprotobuf
  pybind11::embed
  m
)
