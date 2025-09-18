#ifndef GPU_MATRIX_BENCHMARK_PORTABILITY_H
#define GPU_MATRIX_BENCHMARK_PORTABILITY_H

// Portability layer for GPU-specific types (half, bfloat16)
#ifdef USE_HIP
#include <hip/hip_runtime.h>

#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <hiprand/hiprand.h>
#include <hipblas/hipblas.h>

// Map CUDA types to HIP types
#define GPU_ERROR hipError_t
#define GPU_SUCCESS hipSuccess
#define GPU_EVENT_T hipEvent_t

// Map CUDA functions to HIP functions
#define gpuGetErrorString hipGetErrorString
#define gpuMallocManaged hipMallocManaged
#define gpuFree hipFree
#define gpuDeviceSynchronize hipDeviceSynchronize
#define gpuEventCreate hipEventCreate
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuEventDestroy hipEventDestroy

// Map CUDA types to HIP types
typedef hipblasHalf float16;
typedef hip_bfloat16 bfloat16;

// Map CUDA conversion functions to HIP functions
#define float2half __float2half
#define half2float __half2float
#define float2bfloat16 __float2bfloat16
#define bfloat162float __bfloat162float

// Map cuRAND types to hipRAND types
#define GPU_RAND_GENERATOR_T hiprandGenerator_t
#define GPU_RAND_STATUS_T hiprandStatus_t
#define GPU_RAND_STATUS_SUCCESS HIPRAND_STATUS_SUCCESS
#define GPU_RAND_RNG_PSEUDO_DEFAULT HIPRAND_RNG_PSEUDO_DEFAULT

// Map cuRAND functions to hipRAND functions
#define gpuRandCreateGenerator hiprandCreateGenerator
#define gpuRandSetPseudoRandomGeneratorSeed hiprandSetPseudoRandomGeneratorSeed
#define gpuRandGenerateUniform hiprandGenerateUniform
#define gpuRandGenerateUniformDouble hiprandGenerateUniformDouble
#define gpuRandDestroyGenerator hiprandDestroyGenerator

// Map cuBLAS types to hipBLAS types
#define GPU_BLAS_HANDLE_T hipblasHandle_t
#define GPU_BLAS_STATUS_T hipblasStatus_t
#define GPU_BLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define GPU_BLAS_OP_N HIPBLAS_OP_N
#define GPU_BLAS_OP_T HIPBLAS_OP_T
#define GPU_BLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH

// Map cuBLAS functions to hipBLAS functions
#define gpuBlasCreate hipblasCreate
#define gpuBlasDestroy hipblasDestroy
#define gpuBlasSetMathMode hipblasSetMathMode
#define gpuBlasDgemm hipblasDgemm
#define gpuBlasSgemm hipblasSgemm
#define gpuBlasHgemm hipblasHgemm
#define gpuBlasGemmEx hipblasGemmEx

// hipBLAS data types
#define GPU_R_64F HIPBLAS_R_64F
#define GPU_R_32F HIPBLAS_R_32F
#define GPU_R_16F HIPBLAS_R_16F
#define GPU_R_16BF HIPBLAS_R_16BF
#define GPU_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define GPU_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define GPU_COMPUTE_64F HIPBLAS_COMPUTE_64F
#define GPU_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT

#else // Default to CUDA
#include <cuda_runtime.h>

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <curand.h>
#include <cublas_v2.h>

// CUDA types
#define GPU_ERROR cudaError_t
#define GPU_SUCCESS cudaSuccess
#define GPU_EVENT_T cudaEvent_t

// CUDA functions
#define gpuGetErrorString cudaGetErrorString
#define gpuMallocManaged cudaMallocManaged
#define gpuFree cudaFree
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuEventCreate cudaEventCreate
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuEventDestroy cudaEventDestroy

// CUDA types
typedef half float16;
typedef __nv_bfloat16 bfloat16;

// CUDA conversion functions
#define float2half __float2half
#define half2float __half2float
#define float2bfloat16 __float2bfloat16
#define bfloat162float __bfloat162float

// cuRAND types
#define GPU_RAND_GENERATOR_T curandGenerator_t
#define GPU_RAND_STATUS_T curandStatus_t
#define GPU_RAND_STATUS_SUCCESS CURAND_STATUS_SUCCESS
#define GPU_RAND_RNG_PSEUDO_DEFAULT CURAND_RNG_PSEUDO_DEFAULT

// cuRAND functions
#define gpuRandCreateGenerator curandCreateGenerator
#define gpuRandSetPseudoRandomGeneratorSeed curandSetPseudoRandomGeneratorSeed
#define gpuRandGenerateUniform curandGenerateUniform
#define gpuRandGenerateUniformDouble curandGenerateUniformDouble
#define gpuRandDestroyGenerator curandDestroyGenerator

// cuBLAS types
#define GPU_BLAS_HANDLE_T cublasHandle_t
#define GPU_BLAS_STATUS_T cublasStatus_t
#define GPU_BLAS_STATUS_SUCCESS CUBLAS_STATUS_SUCCESS
#define GPU_BLAS_OP_N CUBLAS_OP_N
#define GPU_BLAS_OP_T CUBLAS_OP_T
#define GPU_BLAS_DEFAULT_MATH CUBLAS_DEFAULT_MATH

// cuBLAS data types
#define GPU_R_64F CUDA_R_64F
#define GPU_R_32F CUDA_R_32F
#define GPU_R_16F CUDA_R_16F
#define GPU_R_16BF CUDA_R_16BF
#define GPU_COMPUTE_16F CUBLAS_COMPUTE_16F
#define GPU_COMPUTE_32F CUBLAS_COMPUTE_32F
#define GPU_COMPUTE_64F CUBLAS_COMPUTE_64F
#define GPU_GEMM_DEFAULT CUBLAS_GEMM_DEFAULT

// cuBLAS functions
#define gpuBlasCreate cublasCreate
#define gpuBlasDestroy cublasDestroy
#define gpuBlasSetMathMode cublasSetMathMode
#define gpuBlasDgemm cublasDgemm
#define gpuBlasSgemm cublasSgemm
#define gpuBlasHgemm cublasHgemm
#define gpuBlasGemmEx cublasGemmEx

#endif

// Common helper for error checking
#define GPU_CHECK(ans) { gpuAssert((ans), __FILE__, __LINE__); }

inline void gpuAssert(GPU_ERROR code, const char *file, int line, bool abort = true) {
    if (code != GPU_SUCCESS) {
        fprintf(stderr, "GPUassert: %s %s %d\n", gpuGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// Common helper for error checking
#define GPU_RAND_CHECK(ans) { gpuRandAssert((ans), __FILE__, __LINE__); }

inline void gpuRandAssert(GPU_RAND_STATUS_T code, const char *file, int line, bool abort = true) {
    if (code != GPU_RAND_STATUS_SUCCESS) {
        fprintf(stderr, "GPU RAND assert: %d %s %d\n", code, file, line);
        if (abort) exit(code);
    }
}

// Common helper for error checking
#define GPU_BLAS_CHECK(ans) { gpuBlasAssert((ans), __FILE__, __LINE__); }

inline void gpuBlasAssert(GPU_BLAS_STATUS_T code, const char *file, int line, bool abort = true) {
    if (code != GPU_BLAS_STATUS_SUCCESS) {
        fprintf(stderr, "GPU BLAS assert: %d %s %d\n", code, file, line);
        if (abort) exit(code);
    }
}


#endif //GPU_MATRIX_BENCHMARK_PORTABILITY_H