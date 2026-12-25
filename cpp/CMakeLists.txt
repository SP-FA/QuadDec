# =============================================================================
#  QuadDec C++/CUDA 训练框架
#
#  构建依赖：
#    * LibTorch >= 2.0（C++17，ABI 需与 torch 包一致）
#    * CUDA Toolkit >= 11.8
#    * OpenMP / zlib（gzip 读取 BPE 词表）
#
#  构建用法（以 trex2 环境为例）：
#    mkdir build && cd build
#    cmake .. \
#      -DCMAKE_PREFIX_PATH=<conda_env>/lib/python3.11/site-packages/torch \
#      -DCMAKE_CUDA_COMPILER=/usr/local/cuda-11.8/bin/nvcc \
#      -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 \
#      -DCMAKE_CUDA_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 \
#      -DCUDAToolkit_INCLUDE_DIR=/usr/local/cuda-11.8/include
#    make -j
# =============================================================================
cmake_minimum_required(VERSION 3.18)
project(QuadDec LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)  # RTX 4090 (sm_89)
endif()

find_package(Torch REQUIRED)
find_package(ZLIB REQUIRED)
find_package(OpenMP REQUIRED)

# ---- CUDA kernels 库（.cu 单独编译）------------------------------------------
add_library(quaddec_kernels STATIC
  kernels/memory_bank_kernels.cu
  kernels/attention_kernels.cu
  kernels/adamw_kernel.cu
)
target_include_directories(quaddec_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(quaddec_kernels PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_libraries(quaddec_kernels PUBLIC ${TORCH_LIBRARIES} ZLIB::ZLIB)

# ---- 主库 --------------------------------------------------------------------
add_library(quaddec STATIC
  src/utils/config.cpp
  src/utils/logger.cpp
  src/utils/run_log.cpp
  src/utils/tensor_utils.cpp
  src/utils/torch_io.cpp
  src/utils/tokenizer.cpp
  src/data/dataset.cpp
  src/data/transform.cpp
  src/data/data_loader.cpp
  src/ops/param_tree.cpp
  src/ops/modules.cpp
  src/ops/attention.cpp
  src/ops/sparse_patch.cpp
  src/ops/memory_bank.cpp
  src/ops/clip.cpp
  src/models/model.cpp
  src/models/core.cpp
  src/models/cspq.cpp
  src/models/model_registry.cpp
  src/criterions/criterions.cpp
  src/distributed/process_group.cpp
  src/training/evaluator.cpp
  src/training/engine.cpp
  src/training/checkpoint.cpp
  src/training/trainer.cpp
  src/training/fused_adamw.cpp
)
target_include_directories(quaddec PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_link_libraries(quaddec PUBLIC
  quaddec_kernels
  ${TORCH_LIBRARIES}
  ZLIB::ZLIB
  OpenMP::OpenMP_CXX
  ${CMAKE_DL_LIBS}
)
target_compile_options(quaddec PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare)

# ---- 可执行文件 --------------------------------------------------------------
add_executable(quaddec_train src/main_train.cpp)
target_link_libraries(quaddec_train PRIVATE quaddec)

add_executable(quaddec_test src/main_test.cpp)
target_link_libraries(quaddec_test PRIVATE quaddec)

add_executable(quaddec_unit_tests tests/unit_tests.cpp)
target_link_libraries(quaddec_unit_tests PRIVATE quaddec)
