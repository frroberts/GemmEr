cmake_minimum_required(VERSION 3.10)

# Option to choose backend
option(USE_HIP "Use HIP instead of CUDA" OFF)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_CXX_FLAGS "-g")

if(USE_HIP)
    # HIP configuration
    project(gpu_matrix_benchmark LANGUAGES CXX)
    
    # Find HIP package
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(hiprand REQUIRED)
    
    # Define USE_HIP for preprocessor
    add_definitions(-DUSE_HIP)
    
    # Source files
    add_executable(gpu_matrix_benchmark main.cpp)
    
    # Include directories
    target_include_directories(gpu_matrix_benchmark PRIVATE include)
    
    # Link HIP libraries
    target_link_libraries(gpu_matrix_benchmark PRIVATE hip::device hipblas hip::hiprand)
    
    # Set HIP flags
    set_target_properties(gpu_matrix_benchmark PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON)
else()
    # CUDA configuration
    project(gpu_matrix_benchmark LANGUAGES CXX CUDA)
    
    # Set CUDA architecture
    set(CMAKE_CUDA_ARCHITECTURES 90)
    
    # Source files
    add_executable(gpu_matrix_benchmark main.cpp
            portability.h)
    
    # Include directories
    target_include_directories(gpu_matrix_benchmark PRIVATE include)
    
    # Enable CUDA for the source file
    set_source_files_properties(main.cpp PROPERTIES LANGUAGE CUDA)
    
    # Link CUDA libraries
    target_link_libraries(gpu_matrix_benchmark PRIVATE cublas curand)
    
    # Set CUDA flags
    set_target_properties(gpu_matrix_benchmark PROPERTIES
        CUDA_STANDARD 20
        CUDA_STANDARD_REQUIRED ON)
endif()
