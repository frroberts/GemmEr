// This code was vibe coded during ADAC17
#include <iostream>
#include <vector>
#include <limits> // For std::numeric_limits
#include <iomanip> // For std::setprecision

// Include our GPU portability layer
#include <algorithm>

#include "portability.h"

enum class MatrixPrecision {
    kFp64,
    kFp32,
    kFp16,
    kBfp16
};

__global__ void convertFloatToX(const float *input, void *output, int numElements, MatrixPrecision targetPrecision) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numElements) {
        switch (targetPrecision) {
            case MatrixPrecision::kFp64:
                static_cast<double *>(output)[idx] = input[idx];
                break;
            case MatrixPrecision::kFp32:
                static_cast<float *>(output)[idx] = input[idx];
                break;
            case MatrixPrecision::kFp16:
                static_cast<float16 *>(output)[idx] = float2half(input[idx]);
                break;
            case MatrixPrecision::kBfp16:
                static_cast<bfloat16 *>(output)[idx] = float2bfloat16(input[idx]);
                break;
        }
    }
}

// Function to print a matrix (partial view)
void printMatrix(void *matrixPtr, int N, MatrixPrecision precision, const char *name) {
    std::cout << "Matrix " << name << " (partial view):" << std::endl;
    for (int i = 0; i < std::min(N, 4); ++i) {
        // Print max 4 rows
        for (int j = 0; j < std::min(N, 4); ++j) {
            // Print max 4 columns
            switch (precision) {
                case MatrixPrecision::kFp64:
                    std::cout << static_cast<double*>(matrixPtr)[i * N + j] << " ";
                    break;
                case MatrixPrecision::kFp32:
                    std::cout << static_cast<float*>(matrixPtr)[i * N + j] << " ";
                    break;
                case MatrixPrecision::kFp16:
                    std::cout << half2float(static_cast<float16*>(matrixPtr)[i * N + j]) << " ";
                    break;
                case MatrixPrecision::kBfp16:
                    std::cout << bfloat162float(static_cast<bfloat16*>(matrixPtr)[i * N + j]) << " ";
                    break;
            }
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

// Function to setup matrices on host and device
void setupMatrices(void *&A, void *&B, void *&C, int N, MatrixPrecision precision) {
    size_t size;

    switch (precision) {
        case MatrixPrecision::kFp64:
            size = N * N * sizeof(double);
            break;
        case MatrixPrecision::kFp32:
            size = N * N * sizeof(float);
            break;
        case MatrixPrecision::kFp16:
            size = N * N * sizeof(half);
            break;
        case MatrixPrecision::kBfp16:
            size = N * N * sizeof(float);
            break;
    }

    // Allocate device memory
    GPU_CHECK(gpuMallocManaged(&A, size));
    GPU_CHECK(gpuMallocManaged(&B, size));
    GPU_CHECK(gpuMallocManaged(&C, size));

    // Use GPU_RAND to initialize A and B directly on the GPU
    GPU_RAND_GENERATOR_T generator;
    GPU_RAND_CHECK(gpuRandCreateGenerator(&generator, GPU_RAND_RNG_PSEUDO_DEFAULT));
    GPU_RAND_CHECK(gpuRandSetPseudoRandomGeneratorSeed(generator, 12345ULL)); // For reproducibility

    float *ATemp;
    float *BTemp;
    GPU_CHECK(gpuMallocManaged((void**)&ATemp, N * N * sizeof(float)));
    GPU_CHECK(gpuMallocManaged((void**)&BTemp, N * N * sizeof(float)));

    GPU_RAND_CHECK(gpuRandGenerateUniform(generator, ATemp, N * N));
    GPU_RAND_CHECK(gpuRandGenerateUniform(generator, BTemp, N * N));

    GPU_RAND_CHECK(gpuRandDestroyGenerator(generator));

    int blockSize = 256; // Example block size
    dim3 dimGrid((N * N + blockSize - 1) / blockSize);

    convertFloatToX<<<dimGrid, blockSize>>>(ATemp, A, N * N, precision);
    convertFloatToX<<<dimGrid, blockSize>>>(BTemp, B, N * N, precision);

    GPU_CHECK(gpuDeviceSynchronize());

    GPU_CHECK(gpuFree(ATemp));
    GPU_CHECK(gpuFree(BTemp));

}

// Function to run benchmark for a given matrix size and number of runs
void runBenchmark(void *A,void *B,void *C, int N, int numIterations, MatrixPrecision precision,
    bool printMatrices, double warmupDurationMinutes, GPU_BLAS_HANDLE_T &blasHandle) {

    GPU_EVENT_T start, stop;
    GPU_CHECK(gpuEventCreate(&start));
    GPU_CHECK(gpuEventCreate(&stop));

    // Vector to store individual run times
    std::vector<float> runTimes;
    runTimes.reserve(numIterations);

    const float alpha_fp32 = 1.0f;
    const float beta_fp32 = 0.0f;
    const double alpha_fp64 = 1.0;
    const double beta_fp64 = 0.0;
    const float16 alpha_fp16 = float2half(1.0f);
    const float16 beta_fp16 = float2half(0.0f);
    const bfloat16 alpha_bfp16 = float2bfloat16(1.0f);
    const bfloat16 beta_bfp16 = float2bfloat16(0.0f);

    // Print matrices before the timing loop if requested
    if (printMatrices) {
        printMatrix(A, N, precision, "A_input");
        printMatrix(B, N, precision, "B_input");
    }

    // Lambda to run the matrix multiplication
    auto doGemm = [&]() {
        switch (precision) {
            case MatrixPrecision::kFp64:
                GPU_BLAS_CHECK(gpuBlasDgemm(blasHandle, GPU_BLAS_OP_N, GPU_BLAS_OP_N,
                    N, N, N,
                    &alpha_fp64,
                    static_cast<double*>(A), N,
                    static_cast<double*>(B), N,
                    &beta_fp64,
                    static_cast<double*>(C), N));
                break;
            case MatrixPrecision::kFp32:
                GPU_BLAS_CHECK(gpuBlasSgemm(blasHandle, GPU_BLAS_OP_N, GPU_BLAS_OP_N,
                    N, N, N,
                    &alpha_fp32,
                    static_cast<float*>(A), N,
                    static_cast<float*>(B), N,
                    &beta_fp32,
                    static_cast<float*>(C), N));
                break;
            case MatrixPrecision::kFp16:
                GPU_BLAS_CHECK(gpuBlasGemmEx(blasHandle, GPU_BLAS_OP_N, GPU_BLAS_OP_N,
                    N, N, N,
                    &alpha_fp16,
                    A, GPU_R_16F, N,
                    B, GPU_R_16F, N,
                    &beta_fp16,
                    C, GPU_R_16F, N,
                    GPU_COMPUTE_16F,
                    GPU_GEMM_DEFAULT));
                break;
                /*
            case MatrixPrecision::kBfp16:
                GPU_BLAS_CHECK(gpuBlasGemmEx(blasHandle, GPU_BLAS_OP_N, GPU_BLAS_OP_N,
                    N, N, N,
                    &alpha_fp32,
                    A, GPU_R_16BF, N,
                    B, GPU_R_16BF, N,
                    &beta_fp32,
                    C, GPU_R_16BF, N,
                    CUBLAS_COMPUTE_32F_FAST_TF32,
                    GPU_GEMM_DEFAULT));
                break;
                */
        }
    };

    GPU_EVENT_T totalStart, totalStop;
    GPU_CHECK(gpuEventCreate(&totalStart));
    GPU_CHECK(gpuEventCreate(&totalStop));


    GPU_CHECK(gpuEventRecord(totalStart));

    // Warm up for N minutes
    while (true) {
        doGemm();

        GPU_CHECK(gpuDeviceSynchronize());

        GPU_CHECK(gpuEventRecord(totalStop));
        GPU_CHECK(gpuEventSynchronize(totalStop));

        float elapsedTotalTime = 0;
        GPU_CHECK(gpuEventElapsedTime(&elapsedTotalTime, totalStart, totalStop));

        if (elapsedTotalTime / 1000.0f >= warmupDurationMinutes * 60.0f) {
            break; // Stop if duration reached
        }
    }


    for (int i = 0; i < numIterations; ++i) {
        GPU_CHECK(gpuEventRecord(start));

        doGemm();

        GPU_CHECK(gpuEventRecord(stop));
        GPU_CHECK(gpuEventSynchronize(stop));

        float milliseconds = 0;
        GPU_CHECK(gpuEventElapsedTime(&milliseconds, start, stop));

        // Store the individual run time
        runTimes.push_back(milliseconds);

    }

    // Print the result matrix after timing if requested
    if (printMatrices) {
        printMatrix(C, N, precision, "C_output");
    }

    // Free device memory
    GPU_CHECK(gpuFree(A));
    GPU_CHECK(gpuFree(B));
    GPU_CHECK(gpuFree(C));

    GPU_CHECK(gpuEventDestroy(start));
    GPU_CHECK(gpuEventDestroy(stop));

    auto [minTimeIter, maxTimeIter] =
        std::minmax_element(runTimes.begin()+1, runTimes.end());

    std::cout << "  Total runs: " << numIterations << std::endl;
    std::cout << "  Min time: " << *minTimeIter << " ms" << std::endl;
    std::cout << "  Max time: " << *maxTimeIter << " ms" << std::endl;

    // Calculate and print FLOPs rate
    double flops_per_gemm = 2.0 * N * N * N; // Approximately 2*N^3 operations for N*N * N*N matrix multiplication
    double flops_rate_gflops = flops_per_gemm / (*minTimeIter / 1000.0) / 1e9; // GFLOP/s
    std::cout << "  Max GFLOP/s: " << flops_rate_gflops << std::endl;
    flops_rate_gflops = flops_per_gemm / (*maxTimeIter / 1000.0) / 1e9; // GFLOP/s
    std::cout << "  Min GFLOP/s: " << flops_rate_gflops << std::endl;

    // Print all individual run times
    std::cout << "  Individual run times (ms):";
    for (size_t i = 0; i < runTimes.size(); ++i) {
        if (i % 10 == 0) std::cout << "\n    ";
        std::cout << std::fixed << std::setprecision(3) << runTimes[i] << " ";
    }
    std::cout << std::endl;

}

int main(int argc, char **argv) {
    bool printMatrices = false;
    int arg_offset = 0;

    // Check for --print-matrices flag
    if (argc > 1 && std::string(argv[1]) == "--print-matrices") {
        printMatrices = true;
        arg_offset = 1;
    }

    if (argc < 5 + arg_offset) {
        std::cerr << "Usage: " << argv[0] << " [--print-matrices] <global_warmup_minutes> <num_iterations> <precision> <matrix_size_1> [matrix_size_2 ...]" <<
                std::endl;
        return 1;
    }

    float globalWarmupMinutes = std::atof(argv[1 + arg_offset]);
    if (globalWarmupMinutes < 0) {
        std::cerr << "Global warm-up duration must be a non-negative number." << std::endl;
        return 1;
    }

    int numIterations = std::atoi(argv[2 + arg_offset]);
    if (numIterations <= 0) {
        std::cerr << "Number of iterations must be a positive integer." << std::endl;
        return 1;
    }

    MatrixPrecision precision;
    std::string precisionStr = argv[3 + arg_offset];
    if (precisionStr == "fp64") {
        precision = MatrixPrecision::kFp64;
    } else if (precisionStr == "fp32") {
        precision = MatrixPrecision::kFp32;
    } else if (precisionStr == "fp16") {
        precision = MatrixPrecision::kFp16;
    } else if (precisionStr == "bf16") {
        precision = MatrixPrecision::kBfp16;
    } else {
        std::cerr << "Invalid precision specified. Use fp64, fp32, fp16, or bf16." << std::endl;
        return 1;
    }

    std::cout << "Benchmarking GPU Matrix Multiplication (N x N) with " << precisionStr << " precision" << std::endl;
    if (printMatrices) {
        std::cout << "Printing input/output matrices (partial view)." << std::endl;
    }
    std::cout << "Global warm-up duration: " << globalWarmupMinutes << " minutes" << std::endl;
    std::cout << "Running each matrix size for: " << numIterations << " iterations" << std::endl;

    GPU_BLAS_HANDLE_T blasHandle;
    GPU_BLAS_CHECK(gpuBlasCreate(&blasHandle));

    void *A, *B, *C;
    setupMatrices(A, B, C, std::atoi(argv[4]), precision);


    for (int i = 4 + arg_offset; i < argc; ++i) {
        int N = std::atoi(argv[i]);
        if (N <= 0) {
            std::cerr << "Matrix size must be a positive integer. Skipping " << argv[i] << std::endl;
            continue;
        }

        std::cout << "Running benchmark for N = " << N << "..." << std::endl;
        runBenchmark(A,B,C,N, numIterations, precision, printMatrices, globalWarmupMinutes, blasHandle);
    }

    GPU_BLAS_CHECK(gpuBlasDestroy(blasHandle));


    return 0;
}
