cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

add_subdirectory(external/spdlog)

# set the project directory as a macro, so that we can use it in the code
# (datasets/ is looked for there at run time). A wheel for other machines is
# built with it empty: the folder it was built in means nothing elsewhere.
set(JUZHEN_PROJECT_DIR "${CMAKE_SOURCE_DIR}" CACHE STRING "Folder that holds datasets/ at run time")
add_definitions(-DPROJECT_DIR="${JUZHEN_PROJECT_DIR}")

# do you need GPU support?
option(NVIDIA_CUDA "Build with NVIDIA CUDA backend" ON)
option(ROCM_HIP "Build with AMD ROCm/HIP backend (scaffold)" OFF)
option(APPLE_SILICON "Build with Apple Silicon backend" OFF)
option(BLAS_FREE "Build without an external BLAS; CPU gemm/gemv use the handwritten kernels in cpp/cpulinalg.hpp" OFF)
set(ROCM_OFFLOAD_ARCH "" CACHE STRING "ROCm offload architecture, e.g. gfx1151; several with commas, gfx1100,gfx1151")
# Build the Python module in python/ instead of the tests and examples.
option(JUZHEN_PYTHON "Build the Python module instead of the tests and examples" OFF)
set(JUZHEN_BLAS_LIBRARY "" CACHE FILEPATH "Linux and macOS: link this BLAS library instead of the one CMake finds")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT JUZHEN_PYTHON) # only the examples use FTXUI
include(FetchContent)
 
FetchContent_Declare(ftxui
  GIT_REPOSITORY https://github.com/ArthurSonzogni/FTXUI
  GIT_TAG v6.1.9  # Replace with a version, tag, or commit hash
)
 
FetchContent_MakeAvailable(ftxui)
endif()

if(NVIDIA_CUDA)
    message("BUILD WITH CUDA SUPPORT!")
    add_definitions(-DCUDA)

    # Preserve compiler/architecture selected by cluster modules or callers.
    if(UNIX AND NOT DEFINED CMAKE_CUDA_COMPILER
       AND "$ENV{CUDACXX}" STREQUAL ""
       AND EXISTS "/usr/local/cuda-12.6/bin/nvcc")
        set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)
    endif()
    
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
    project(animated_octo_sniffle LANGUAGES CXX CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(MSVC)
        # spdlog's formatting library refuses to compile on Windows unless string
        # literals are UTF-8. MSVC gets /utf-8 for that, but nvcc's own front end
        # reads the files first and has no such switch, so the check is turned
        # off for the files nvcc compiles (MSVC still gets /utf-8 for them).
        add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
        add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:FMT_UNICODE=0>)
    endif()

elseif(ROCM_HIP)
    message("BUILD WITH ROCM/HIP SUPPORT! (scaffold)")
    add_definitions(-DROCM_HIP)
    project(animated_octo_sniffle LANGUAGES CXX)

    # Try to pick up ROCm math/runtime libraries when available.
    find_package(hipblas CONFIG QUIET)
    find_package(rocblas CONFIG QUIET)
    find_package(rocrand CONFIG QUIET)

    set(ROCM_BACKEND_LIBS "")
    if(TARGET hip::hipblas)
        list(APPEND ROCM_BACKEND_LIBS hip::hipblas)
    elseif(TARGET roc::hipblas)
        list(APPEND ROCM_BACKEND_LIBS roc::hipblas)
    endif()
    if(NOT TARGET hip::hipblas AND NOT TARGET roc::hipblas)
        find_library(HIPBLAS_LIBRARY
            NAMES hipblas libhipblas
            HINTS
                ${ROCM_PATH}/lib
                $ENV{ROCM_PATH}/lib
                $ENV{HIP_PATH}/lib
                "C:/Program Files/AMD/ROCm/7.1/lib")
        if(HIPBLAS_LIBRARY)
            list(APPEND ROCM_BACKEND_LIBS ${HIPBLAS_LIBRARY})
        endif()
    endif()
    if(TARGET roc::rocblas)
        list(APPEND ROCM_BACKEND_LIBS roc::rocblas)
    endif()
    if(TARGET roc::rocrand)
        list(APPEND ROCM_BACKEND_LIBS roc::rocrand)
    endif()

elseif(APPLE_SILICON)
    message("BUILD WITH APPLE SILICON SUPPORT! ")
    add_definitions(-DAPPLE_SILICON)
    # Temporary workaround for an MPS GEMM bug near 2 GiB GPU addresses (see
    # cpp/metal/MPSWrapper.mm). Turn it off to check whether macOS has fixed it.
    option(JUZHEN_MPS_GEMM_WORKAROUND "Keep MPS GEMM results away from 2 GiB GPU addresses" ON)
    if(NOT JUZHEN_MPS_GEMM_WORKAROUND)
        add_definitions(-DJUZHEN_MPS_GEMM_WORKAROUND=0)
    endif()
    project(animated_octo_sniffle LANGUAGES CXX OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

    # Define shader source and output
    set(SHADER_SOURCE ${PROJECT_SOURCE_DIR}/cpp/metal/shaders.metal)
    set(SHADER_AIR ${CMAKE_BINARY_DIR}/shaders.air)
    set(SHADER_METALLIB ${CMAKE_BINARY_DIR}/default.metallib)

    # Compile Metal Shader
    add_custom_command(
        OUTPUT ${SHADER_METALLIB}
        COMMAND xcrun -sdk macosx metal -c ${SHADER_SOURCE} -o ${SHADER_AIR}
        COMMAND xcrun -sdk macosx metallib ${SHADER_AIR} -o ${SHADER_METALLIB}
        DEPENDS ${SHADER_SOURCE}
        COMMENT "Compiling Metal shaders to ${SHADER_METALLIB}"
    )

    # Define a target to build the shaders
    add_custom_target(compile_shaders DEPENDS ${SHADER_METALLIB})

else()
    message("BUILD WITH CPU ONLY SUPPORT!")
    project(animated_octo_sniffle LANGUAGES CXX)
endif()

if(BLAS_FREE) # no external BLAS: handwritten kernels, nothing to find or link
    message("BUILD WITHOUT EXTERNAL BLAS (handwritten gemm/gemv)!")
    add_definitions(-DJUZHEN_NO_BLAS)
    # The handwritten kernels promise a fixed accumulation order; fma
    # contraction would break bit-portability across architectures
    # (aarch64 defaults to -ffp-contract=fast). GCC ignores the standard
    # FP_CONTRACT pragma, so pin it here for every compiler.
    if(NOT MSVC)
        add_compile_options(-ffp-contract=off)
    endif()
    set(BLAS_LIBRARIES "")
    set(OpenBLAS_LIBRARIES "")
    set(OpenBLAS_INCLUDE_DIRS "")
elseif(UNIX AND JUZHEN_BLAS_LIBRARY) # this BLAS, e.g. the threaded OpenBLAS for a wheel
    set(BLAS_LIBRARIES "${JUZHEN_BLAS_LIBRARY}")
    message("BLAS given: ${BLAS_LIBRARIES}")
    set(OpenBLAS_INCLUDE_DIRS "external/OpenBLAS/include")
elseif(UNIX) # if we are on linux, look for any BLAS
    find_package(BLAS REQUIRED)
    message("OpenBLAS found: ${OpenBLAS_LIBRARIES}")
    set(OpenBLAS_INCLUDE_DIRS "external/OpenBLAS/include")
else() # if we are on windows, use the provided OpenBLAS library
    set(OpenBLAS_LIBRARIES "${PROJECT_SOURCE_DIR}/external/OpenBLAS/lib/libopenblas.lib")
    set(OpenBLAS_INCLUDE_DIRS "external/OpenBLAS/include")
endif()

if(NVIDIA_CUDA) # add relevant backend implementations for CUDA
    add_library(juzhen cpp/launcher.cu cpp/cumatrix.cu cpp/cukernels.cu)
elseif(ROCM_HIP) # add relevant backend implementations for ROCm/HIP
    add_library(juzhen cpp/launcher.cu cpp/hipmatrix.cpp cpp/hipkernels.cpp)
elseif(APPLE_SILICON) # add relevant backend implementations for Apple Silicon
    add_library(juzhen cpp/launcher.cu cpp/metal/MPSWrapper.mm cpp/mpsmatrix.cpp)
    add_dependencies(juzhen compile_shaders)
else()
    add_library(juzhen cpp/launcher.cu)
endif()

# target_precompile_headers(juzhen PRIVATE cpp/juzhen.hpp)
target_include_directories(juzhen PUBLIC "external/spdlog/include")
target_include_directories(juzhen PUBLIC ${OpenBLAS_INCLUDE_DIRS})
# juzhen calls spdlog itself: link it after juzhen so single-pass linkers (GNU ld) resolve it
target_link_libraries(juzhen spdlog::spdlog)

if(NVIDIA_CUDA) # if we are on GPU, we need to include the cuda headers
    target_include_directories(juzhen PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_options(juzhen PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
    set(CUDA_EXTRA_LIBS CUDA::cudart CUDA::cublas CUDA::curand)

    set(CUDNN_SEARCH_INCLUDE_HINTS
        /usr/local/cuda-12.6/include
        /usr/local/cuda/include
        /usr/include)
    set(CUDNN_SEARCH_LIB_HINTS
        /usr/local/cuda-12.6/lib64
        /usr/local/cuda/lib64
        /usr/lib/x86_64-linux-gnu)

    # Support cuDNN installed via Python package nvidia-cudnn-cu12 in conda.
    if(DEFINED ENV{CONDA_PREFIX})
        file(GLOB _CONDA_CUDNN_INCLUDE_DIRS "$ENV{CONDA_PREFIX}/lib/python*/site-packages/nvidia/cudnn/include")
        file(GLOB _CONDA_CUDNN_LIB_DIRS "$ENV{CONDA_PREFIX}/lib/python*/site-packages/nvidia/cudnn/lib")
        list(APPEND CUDNN_SEARCH_INCLUDE_HINTS ${_CONDA_CUDNN_INCLUDE_DIRS})
        list(APPEND CUDNN_SEARCH_LIB_HINTS ${_CONDA_CUDNN_LIB_DIRS})
    endif()

    find_path(CUDNN_INCLUDE_DIR cudnn.h
        HINTS ${CUDNN_SEARCH_INCLUDE_HINTS})
    find_library(CUDNN_LIBRARY
        NAMES cudnn libcudnn libcudnn.so.9
        HINTS ${CUDNN_SEARCH_LIB_HINTS})

    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
        message(STATUS "Found cuDNN: ${CUDNN_LIBRARY}")
        target_include_directories(juzhen PUBLIC ${CUDNN_INCLUDE_DIR})
        add_definitions(-DCUDNN_AVAILABLE)
        list(APPEND CUDA_EXTRA_LIBS ${CUDNN_LIBRARY})
        get_filename_component(CUDNN_LIB_DIR ${CUDNN_LIBRARY} DIRECTORY)
        set(CMAKE_BUILD_RPATH "${CMAKE_BUILD_RPATH};${CUDNN_LIB_DIR}")
        set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_RPATH};${CUDNN_LIB_DIR}")
    else()
        message(WARNING "cuDNN not found; ConvLayer/demo_cnn_mnist will be disabled.")
    endif()
elseif(ROCM_HIP)
    # Keep launcher.cu in C++ mode for ROCm scaffold builds.
    set_source_files_properties(cpp/launcher.cu PROPERTIES LANGUAGE CXX)
    set_source_files_properties(cpp/hipkernels.cpp PROPERTIES COMPILE_FLAGS "-x hip")
    set_target_properties(juzhen PROPERTIES LINKER_LANGUAGE CXX)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND ROCM_OFFLOAD_ARCH)
        target_compile_options(juzhen PRIVATE "--offload-arch=${ROCM_OFFLOAD_ARCH}")
    endif()
    if(ROCM_BACKEND_LIBS)
        target_link_libraries(juzhen ${ROCM_BACKEND_LIBS})
    endif()
else()
    set_source_files_properties(cpp/launcher.cu PROPERTIES LANGUAGE CXX) # specify cuda files lanaugae to be CXX
    set_target_properties(juzhen PROPERTIES LINKER_LANGUAGE CXX)
endif()

if(JUZHEN_PYTHON)
    add_subdirectory(python)
    return()
endif()

macro(GENERATE_PROJ TARGETNAME FILE)
    # simple test executable
    add_executable(${TARGETNAME} ${FILE})
    # target_precompile_headers(${TARGETNAME} PRIVATE cpp/juzhen.hpp)
    add_dependencies(${TARGETNAME} juzhen)
    target_include_directories(${TARGETNAME} PUBLIC "external/spdlog/include")
    target_include_directories(${TARGETNAME} PUBLIC ${OpenBLAS_INCLUDE_DIRS})

    
    if(NVIDIA_CUDA) # if we are on GPU, we need to link the cuda libraries
        target_include_directories(${TARGETNAME} PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
        if(WIN32)
            target_link_libraries(${TARGETNAME} spdlog::spdlog ${BLAS_LIBRARIES} ${OpenBLAS_LIBRARIES} juzhen ${CUDA_EXTRA_LIBS})
        else()
            target_link_libraries(${TARGETNAME} spdlog::spdlog ${BLAS_LIBRARIES} ${OpenBLAS_LIBRARIES} juzhen ${CUDA_EXTRA_LIBS})
        endif()
        target_compile_options(${TARGETNAME} PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
            $<$<COMPILE_LANGUAGE:CUDA>:--forward-unknown-to-host-compiler>)
    elseif(ROCM_HIP)
        target_link_libraries(${TARGETNAME} spdlog::spdlog ${BLAS_LIBRARIES} ${OpenBLAS_LIBRARIES} juzhen ${ROCM_BACKEND_LIBS})
        set_source_files_properties(${FILE} PROPERTIES LANGUAGE CXX COMPILE_FLAGS "-x hip")
        set_target_properties(${TARGETNAME} PROPERTIES LINKER_LANGUAGE CXX)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND ROCM_OFFLOAD_ARCH)
            target_compile_options(${TARGETNAME} PRIVATE "--offload-arch=${ROCM_OFFLOAD_ARCH}")
        endif()
    elseif(APPLE_SILICON)
        target_link_libraries(${TARGETNAME} spdlog::spdlog ${BLAS_LIBRARIES} "-framework Metal" "-framework Foundation" "-framework MetalPerformanceShaders" juzhen)
        set_source_files_properties(${FILE} PROPERTIES LANGUAGE CXX)
        set_target_properties(${TARGETNAME} PROPERTIES LINKER_LANGUAGE CXX)
    else()
        target_link_libraries(${TARGETNAME} spdlog::spdlog ${BLAS_LIBRARIES} ${OpenBLAS_LIBRARIES} juzhen)
        set_source_files_properties(${FILE} PROPERTIES LANGUAGE CXX)
        set_target_properties(${TARGETNAME} PROPERTIES LINKER_LANGUAGE CXX)

        if(UNIX) # if we are on Unix, we need to specify \the language of the file to be CXX
            target_compile_options(${TARGETNAME} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-x c++>)
        endif()
    endif()

    if(WIN32 AND NOT BLAS_FREE) # if we are on Windows, we need to copy the dll to the build folder
        add_custom_command(TARGET ${TARGETNAME} POST_BUILD # Adds a post-build event to MyTest
            COMMAND ${CMAKE_COMMAND} -E copy_if_different # which executes "cmake - E copy_if_different..."
            "${PROJECT_SOURCE_DIR}/external/OpenBLAS/bin/libopenblas.dll" # <--this is in-file
            $<TARGET_FILE_DIR:${TARGETNAME}>) # <--this is out-file path
    endif()
endmacro()

GENERATE_PROJ(testbasic tests/testbasic.cu)
GENERATE_PROJ(testStackOps tests/testStackOps.cu)
GENERATE_PROJ(testEigen tests/testEigen.cu)
GENERATE_PROJ(testDataLoader tests/testDataLoader.cu)
GENERATE_PROJ(testConvLayers tests/testConvLayers.cu)
GENERATE_PROJ(testUNet tests/testUNet.cu)
GENERATE_PROJ(testUNetLearning tests/testUNetLearning.cu)
GENERATE_PROJ(testDiffusionScore tests/testDiffusionScore.cu)
GENERATE_PROJ(testMPSParity tests/testMPSParity.cu)
GENERATE_PROJ(testMPSStackComputedParity tests/testMPSStackComputedParity.cu)
GENERATE_PROJ(testMPSRandnStability tests/testMPSRandnStability.cu)
GENERATE_PROJ(testMPSRandStability tests/testMPSRandStability.cu)
GENERATE_PROJ(testMPSGemmAddressBoundary tests/testMPSGemmAddressBoundary.cu)
GENERATE_PROJ(testConvBackendParity tests/testConvBackendParity.cu)
GENERATE_PROJ(testRectifiedPathParity tests/testRectifiedPathParity.cu)
GENERATE_PROJ(testRectifiedFlowTinyUNetParity tests/testRectifiedFlowTinyUNetParity.cu)
GENERATE_PROJ(testDiffusionTrajectoryCompare tests/testDiffusionTrajectoryCompare.cu)
GENERATE_PROJ(testCPUConv tests/testCPUConv.cu)
GENERATE_PROJ(testUNetScoreCPU tests/testUNetScoreCPU.cu)
GENERATE_PROJ(testDataLoaderCPU tests/testDataLoaderCPU.cu)
GENERATE_PROJ(testDiffusionTrainIterCPU tests/testDiffusionTrainIterCPU.cu)
GENERATE_PROJ(testTransformer tests/testTransformer.cu)
GENERATE_PROJ(testTransformerParity tests/testTransformerParity.cu)
GENERATE_PROJ(testTransformerRef tests/testTransformerRef.cu)
GENERATE_PROJ(testTransformerTorchDump tests/testTransformerTorchDump.cu)
GENERATE_PROJ(helloworld_nn examples/helloworld_nn.cu)
GENERATE_PROJ(helloworld examples/helloworld.cu)
GENERATE_PROJ(demo examples/demo.cu)
GENERATE_PROJ(knn examples/knn.cu)
GENERATE_PROJ(demo_classification examples/demo_classification.cu)
GENERATE_PROJ(demo_mnist examples/demo_mnist.cu)
GENERATE_PROJ(demo_mnist_web examples/demo_mnist_web.cu)
find_package(Threads REQUIRED)
target_link_libraries(demo_mnist_web Threads::Threads)
GENERATE_PROJ(pagerank examples/pagerank.cu)
GENERATE_PROJ(demo_rectified examples/demo_rectified.cu)
target_link_libraries(demo_rectified ftxui::screen ftxui::dom ftxui::component)
GENERATE_PROJ(demo_zeroflow_web examples/demo_zeroflow_web.cu)
target_link_libraries(demo_zeroflow_web Threads::Threads)
GENERATE_PROJ(demo_gemm examples/demo_gemm.cu)
GENERATE_PROJ(demo_cnn_mnist examples/demo_cnn_mnist.cu)
target_link_libraries(demo_cnn_mnist ftxui::screen ftxui::dom ftxui::component)
GENERATE_PROJ(demo_cnn_rectified examples/demo_cnn_rectified.cu)
GENERATE_PROJ(sample_cnn_rectified examples/sample_cnn_rectified.cu)
if(NVIDIA_CUDA)
    GENERATE_PROJ(demo_tsfm examples/tsfm/demo_tsfm.cu)
endif()
GENERATE_PROJ(demo_transformer examples/demo_transformer.cu)
GENERATE_PROJ(demo_transformer_web examples/demo_transformer_web.cu)
target_link_libraries(demo_transformer_web Threads::Threads)
GENERATE_PROJ(demo_tinystories examples/demo_tinystories.cu)
GENERATE_PROJ(demo_tinystories_web examples/demo_tinystories_web.cu)
target_link_libraries(demo_tinystories_web Threads::Threads)
GENERATE_PROJ(demo_discretediffusion examples/demo_discretediffusion.cu)
GENERATE_PROJ(demo_diffusion_tinystories examples/demo_diffusion_tinystories.cu)
GENERATE_PROJ(demo_discretediffusion_web examples/demo_discretediffusion_web.cu)
target_link_libraries(demo_discretediffusion_web Threads::Threads)
if(WIN32)
    # cpp-httplib uses Winsock; MinGW needs an explicit link dependency.
    foreach(web_target IN ITEMS demo_mnist_web demo_zeroflow_web
            demo_transformer_web demo_tinystories_web demo_discretediffusion_web)
        target_link_libraries(${web_target} ws2_32)
    endforeach()
endif()
GENERATE_PROJ(demo_arithmetic examples/demo_arithmetic.cu)
GENERATE_PROJ(demo_word2vec examples/demo_word2vec.cu)
GENERATE_PROJ(testCNNTrainParity tests/testCNNTrainParity.cu)
GENERATE_PROJ(testRocmDeviceProof tests/testRocmDeviceProof.cu)
GENERATE_PROJ(testRocmOpsSmoke tests/testRocmOpsSmoke.cu)
GENERATE_PROJ(testRocmCpuParity tests/testRocmCpuParity.cu)
GENERATE_PROJ(benchmarkCoreOps tests/benchmarkCoreOps.cu)
GENERATE_PROJ(benchmarkTrainingStep tests/benchmarkTrainingStep.cu)
if(NOT NVIDIA_CUDA AND NOT APPLE_SILICON)
    GENERATE_PROJ(benchmarkCpuGpu tests/benchmarkCpuGpu.cu)
endif()
if(ROCM_HIP)
    GENERATE_PROJ(benchmarkRocmJVP tests/benchmarkRocmJVP.cu)
    GENERATE_PROJ(benchmarkRocmJVPGeneric tests/benchmarkRocmJVP.cu)
    target_compile_definitions(benchmarkRocmJVPGeneric PRIVATE JUZHEN_ROCM_GENERIC_JVP)
    # Same benchmark and timer, with the original attention path for A/B runs.
    GENERATE_PROJ(benchmarkTrainingStepGeneric tests/benchmarkTrainingStep.cu)
    target_compile_definitions(benchmarkTrainingStepGeneric PRIVATE JUZHEN_ROCM_GENERIC_ATTENTION)
endif()
GENERATE_PROJ(testElementwiseReduceTorchDump tests/testElementwiseReduceTorchDump.cu)
GENERATE_PROJ(testCheckpointResume tests/testCheckpointResume.cu)
GENERATE_PROJ(testCpuLinalg tests/testCpuLinalg.cu)
GENERATE_PROJ(testJVP tests/testJVP.cu)
GENERATE_PROJ(testAssignment tests/testAssignment.cu)
GENERATE_PROJ(benchmarkAssignment tests/benchmarkAssignment.cu)

enable_testing()
add_test(NAME assignment_correctness COMMAND testAssignment)
set_tests_properties(assignment_correctness PROPERTIES LABELS "unit;assignment")

add_test(test0 testbasic)
add_test(test1 demo)
add_test(test2 testEigen)
add_test(test3 testDataLoader)
add_test(test4 testConvLayers)
add_test(test5 testUNet)
add_test(test6 testUNetLearning)
add_test(test7 testDiffusionScore)
add_test(test8 testMPSParity)
add_test(test9 testConvBackendParity)
add_test(test10 testRectifiedPathParity)
add_test(test11 testTransformer)
add_test(test12 testTransformerParity)
add_test(test13 testTransformerRef)
# PyTorch cross-check: test14 dumps weights/activations, test15 replays them
# in PyTorch. test15 skips (code 77) when the python side lacks torch/numpy.
add_test(test14 testTransformerTorchDump)
add_test(test15 python3 ${CMAKE_SOURCE_DIR}/tests/testTransformerTorch.py)
set_tests_properties(test14 PROPERTIES FIXTURES_SETUP torch_dump)
set_tests_properties(test15 PROPERTIES FIXTURES_REQUIRED torch_dump SKIP_RETURN_CODE 77)
foreach(case single bidirectional long)
    add_test(NAME transformer_${case}_dump COMMAND testTransformerTorchDump)
    set_tests_properties(transformer_${case}_dump PROPERTIES
        ENVIRONMENT "JUZHEN_TRANSFORMER_CASE=${case}" FIXTURES_SETUP torch_dump_${case})
    add_test(NAME transformer_${case}_compare COMMAND python3
        ${CMAKE_SOURCE_DIR}/tests/testTransformerTorch.py
        ${CMAKE_SOURCE_DIR}/res/transformer_torch_dump_${case}.bin)
    set_tests_properties(transformer_${case}_compare PROPERTIES
        FIXTURES_REQUIRED torch_dump_${case} SKIP_RETURN_CODE 77)
endforeach()
add_test(test16 testMPSStackComputedParity)
add_test(test17 testMPSRandnStability)
add_test(test18 testMPSRandStability)
# MPS GEMM results across a 2 GiB-aligned GPU address (Metal only; skips elsewhere).
add_test(NAME mps_gemm_address_boundary COMMAND testMPSGemmAddressBoundary)
set_tests_properties(mps_gemm_address_boundary PROPERTIES LABELS "unit;metal" SKIP_RETURN_CODE 77 TIMEOUT 300)
add_test(test19 testRectifiedFlowTinyUNetParity)
add_test(test20 testRocmDeviceProof)
add_test(test21 testRocmOpsSmoke)
add_test(test22 testRocmCpuParity)
add_test(test23 testStackOps)
add_test(test24 testDataLoaderCPU)
# CPU-only tests: on CUDA/MPS/ROCm builds they exit 77 (skipped).
# testCNNTrainParity also exits 77 on CPU builds unless JUZHEN_WRITE_CNN_REF=1
# (the CPU path rewrites tests/cnn_train_ref.txt rather than asserting).
add_test(test25 testCPUConv)
add_test(test26 testUNetScoreCPU)
add_test(test27 testDiffusionTrainIterCPU)
add_test(test28 testCNNTrainParity)
set_tests_properties(test25 test26 test27 test28 PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(test28 PROPERTIES ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0")
# word2vec smoke run: tiny config, asserts the loss drops; skips (77) when
# datasets/text8 is absent. Cache path kept out of datasets/ so a real
# trained cache is never clobbered.
add_test(test29 demo_word2vec)
set_tests_properties(test29 PROPERTIES
    ENVIRONMENT "STEPS=1200;VOCAB=5000;BATCH=256;DIM=64;NEG=16;W2V_WEIGHTS=word2vec_smoke.weights;W2V_INTERACTIVE=0"
    SKIP_RETURN_CODE 77)

# Informational microbenchmarks have no brittle hardware-specific threshold.
add_test(NAME benchmark_core_ops COMMAND benchmarkCoreOps)
set_tests_properties(benchmark_core_ops PROPERTIES LABELS "benchmark" TIMEOUT 300)
add_test(NAME benchmark_training_step COMMAND benchmarkTrainingStep)
set_tests_properties(benchmark_training_step PROPERTIES LABELS "benchmark" TIMEOUT 300)
add_test(NAME benchmark_pytorch_compare COMMAND python3
    ${CMAKE_SOURCE_DIR}/tests/benchmarkPytorchCompare.py
    $<TARGET_FILE:benchmarkTrainingStep> $<TARGET_FILE:testTransformerTorchDump>
    ${CMAKE_SOURCE_DIR})
set_tests_properties(benchmark_pytorch_compare PROPERTIES
    LABELS "benchmark;pytorch" SKIP_RETURN_CODE 77 TIMEOUT 300)

add_test(NAME elementwise_reduce_torch_dump COMMAND testElementwiseReduceTorchDump)
add_test(NAME elementwise_reduce_torch_compare COMMAND python3
    ${CMAKE_SOURCE_DIR}/tests/testElementwiseReduceTorch.py
    ${CMAKE_SOURCE_DIR}/res/elementwise_reduce_torch_dump.bin)
set_tests_properties(elementwise_reduce_torch_dump PROPERTIES
    FIXTURES_SETUP elementwise_reduce_dump LABELS "unit;pytorch")
set_tests_properties(elementwise_reduce_torch_compare PROPERTIES
    FIXTURES_REQUIRED elementwise_reduce_dump LABELS "unit;pytorch" SKIP_RETURN_CODE 77)
add_test(NAME checkpoint_resume_consistency COMMAND testCheckpointResume)
set_tests_properties(checkpoint_resume_consistency PROPERTIES LABELS "unit;checkpoint")
add_test(NAME checkpoint_restart_prepare COMMAND testCheckpointResume)
set_tests_properties(checkpoint_restart_prepare PROPERTIES
    ENVIRONMENT "JUZHEN_CHECKPOINT_PHASE=prepare"
    FIXTURES_SETUP checkpoint_restart LABELS "unit;checkpoint")
add_test(NAME checkpoint_restart_resume COMMAND testCheckpointResume)
set_tests_properties(checkpoint_restart_resume PROPERTIES
    ENVIRONMENT "JUZHEN_CHECKPOINT_PHASE=resume"
    FIXTURES_REQUIRED checkpoint_restart LABELS "unit;checkpoint")

# Handwritten gemm/gemv parity: vs a naive double-precision reference always,
# and additionally vs cblas when the build links an external BLAS.
add_test(NAME cpu_linalg COMMAND testCpuLinalg)
set_tests_properties(cpu_linalg PROPERTIES LABELS "unit")

# Forward-mode (JVP) correctness: adjoint consistency vs backprop + finite
# differences on MLP / transformer / CNN+MLP / conv-transpose networks, plus
# CPU/GPU parity of the JVP itself in CUDA, ROCm and Metal builds.
add_test(NAME jvp_correctness COMMAND testJVP)
set_tests_properties(jvp_correctness PROPERTIES LABELS "unit" SKIP_RETURN_CODE 77)

GENERATE_PROJ(testDenseBackward tests/testDenseBackward.cu)
add_test(NAME dense_backward COMMAND testDenseBackward)
set_tests_properties(dense_backward PROPERTIES LABELS "unit;gradient")

# Indexed copy and legacy data-file regression tests.
GENERATE_PROJ(testSecurityIO tests/testSecurityIO.cu)
GENERATE_PROJ(testGather tests/testGather.cu)
add_test(NAME indexed_gather COMMAND testGather)
set_tests_properties(indexed_gather PROPERTIES LABELS "unit;indexing" ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0")
# + - .* ./ on the CPU for every pairing of storage orders.
GENERATE_PROJ(testElementwiseStorage tests/testElementwiseStorage.cu)
add_test(NAME elementwise_storage COMMAND testElementwiseStorage)
set_tests_properties(elementwise_storage PROPERTIES LABELS "unit")
# Device RNG reseeding (CUDA, ROCm, Metal) and logical slice assignment (CUDA, Metal).
GENERATE_PROJ(testCUDAMatrixContracts tests/testCUDAMatrixContracts.cu)
add_test(NAME cuda_rng_reseed COMMAND testCUDAMatrixContracts)
set_tests_properties(cuda_rng_reseed PROPERTIES
    LABELS "unit;cuda;random" SKIP_RETURN_CODE 77 TIMEOUT 120
    ENVIRONMENT "JUZHEN_CUDA_CONTRACT_CASE=seed")
add_test(NAME cuda_slice_assignment COMMAND testCUDAMatrixContracts)
set_tests_properties(cuda_slice_assignment PROPERTIES
    LABELS "unit;cuda;indexing" SKIP_RETURN_CODE 77 TIMEOUT 120
    ENVIRONMENT "JUZHEN_CUDA_CONTRACT_CASE=slice")
# Runtime setup and pool release (all backends).
GENERATE_PROJ(testRuntime tests/testRuntime.cu)
add_test(NAME runtime COMMAND testRuntime)
set_tests_properties(runtime PROPERTIES LABELS "unit;memory" TIMEOUT 60)

set(SECURITY_TEST_OUTPUT "" CACHE PATH "Output directory for file-validation fixtures and results")
if(SECURITY_TEST_OUTPUT)
    add_test(NAME security_io COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/testSecurityIO.py $<TARGET_FILE:testSecurityIO> ${SECURITY_TEST_OUTPUT})
    set_tests_properties(security_io PROPERTIES LABELS "unit;io;security" TIMEOUT 180)
endif()

# Core training API with separate backward and optimizer steps.
GENERATE_PROJ(testTrainingAPI tests/testTrainingAPI.cu)
add_test(NAME training_api COMMAND testTrainingAPI)
set_tests_properties(training_api PROPERTIES
    LABELS "unit;gradient;training" TIMEOUT 180
    ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0")

# Independent references for the legacy layers' gradient-only interfaces.
GENERATE_PROJ(testAllLayerAPI tests/testAllLayerAPI.cu)
add_test(NAME all_layer_training_api COMMAND testAllLayerAPI)
set_tests_properties(all_layer_training_api PROPERTIES
    LABELS "unit;gradient;training;convolution" TIMEOUT 180 SKIP_RETURN_CODE 77
    ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

GENERATE_PROJ(testLossFunctions tests/testLossFunctions.cu)
add_test(NAME loss_functions COMMAND testLossFunctions)
set_tests_properties(loss_functions PROPERTIES
    LABELS "unit;ml;training;loss" TIMEOUT 120
    ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

GENERATE_PROJ(demo_training examples/demo_training.cu)
add_test(NAME training_regression_learning COMMAND demo_training)
set_tests_properties(training_regression_learning PROPERTIES
    LABELS "unit;training" TIMEOUT 180
    ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0")

# Token layers (Embedding, positions, tied output) and class-number losses.
GENERATE_PROJ(testTokenLayers tests/testTokenLayers.cu)
add_test(NAME token_layers COMMAND testTokenLayers)
set_tests_properties(token_layers PROPERTIES
    LABELS "unit;gradient;training;tokens" TIMEOUT 180
    ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")

GENERATE_PROJ(demo_llm_tokens examples/demo_llm_tokens.cu)
add_test(NAME llm_token_learning COMMAND demo_llm_tokens)
set_tests_properties(llm_token_learning PROPERTIES
    LABELS "unit;training;tokens;learning" TIMEOUT 180
    ENVIRONMENT "JUZHEN_LLM_STEPS=200;NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0")

# Independent regression coverage for deterministic convolution selection.
GENERATE_PROJ(testConvDeterministic tests/testConvDeterministic.cu)
add_test(NAME conv_deterministic COMMAND testConvDeterministic)
set_tests_properties(conv_deterministic PROPERTIES LABELS "unit;convolution;deterministic" SKIP_RETURN_CODE 77 TIMEOUT 180 ENVIRONMENT "NVIDIA_TF32_OVERRIDE=0;NVIDIA_TF32=0;OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
set(CONV_DETERMINISTIC_TEST_OUTPUT "" CACHE PATH "External output for convolution restart tests")
set(CONV_DETERMINISTIC_DATA_MOUNT "" CACHE PATH "Required mounted drive for convolution test outputs")
if(CONV_DETERMINISTIC_TEST_OUTPUT)
    set(_CONV_MOUNT_ARGS "")
    if(CONV_DETERMINISTIC_DATA_MOUNT)
        list(APPEND _CONV_MOUNT_ARGS --storage-mount ${CONV_DETERMINISTIC_DATA_MOUNT})
    endif()
    add_test(NAME conv_deterministic_restart COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/testConvDeterministicRestart.py
        --binary $<TARGET_FILE:testConvDeterministic> --output ${CONV_DETERMINISTIC_TEST_OUTPUT} ${_CONV_MOUNT_ARGS})
    set_tests_properties(conv_deterministic_restart PROPERTIES LABELS "unit;convolution;deterministic;checkpoint" TIMEOUT 180 SKIP_RETURN_CODE 77)
    add_test(NAME all_layer_training_api_restart COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/testConvDeterministicRestart.py
        --binary $<TARGET_FILE:testAllLayerAPI> --output ${CONV_DETERMINISTIC_TEST_OUTPUT} ${_CONV_MOUNT_ARGS})
    set_tests_properties(all_layer_training_api_restart PROPERTIES
        LABELS "unit;gradient;training;checkpoint" TIMEOUT 180 SKIP_RETURN_CODE 77)
endif()
