#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>

// Updated kernel with row_offset and rows_to_process parameters
__global__ void matmulKernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, 
                             int n, int k, int m, int row_offset, int rows_to_process) {
    const unsigned int TILE_SIZE = 32;
    
    // Use 2D shared memory with proper padding to avoid bank conflicts
    __shared__ float As[2][TILE_SIZE][TILE_SIZE+1]; // +1 padding to avoid bank conflicts
    __shared__ float Bs[2][TILE_SIZE][TILE_SIZE+1]; // +1 padding to avoid bank conflicts
    
    // Block and thread indices
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    
    // Global row and column, adjusted for batching
    const int row = by * TILE_SIZE + ty + row_offset;
    const int col = bx * TILE_SIZE + tx;
    
    // Register for accumulation
    float sum = 0.0f;
    
    // Calculate number of tiles needed
    const int numTiles = (k + TILE_SIZE - 1) / TILE_SIZE;
    
    // Prefetch first tile with bounds checking
    int loadIdx = 0;
    if (row < row_offset + rows_to_process && tx < k - 0 * TILE_SIZE) {
        As[loadIdx][ty][tx] = A[(row - row_offset) * k + 0 * TILE_SIZE + tx];
    } else {
        As[loadIdx][ty][tx] = 0.0f;
    }
    
    if (col < m && ty < k - 0 * TILE_SIZE) {
        Bs[loadIdx][ty][tx] = B[(0 * TILE_SIZE + ty) * m + col];
    } else {
        Bs[loadIdx][ty][tx] = 0.0f;
    }
    
    __syncthreads();
    
    // Main loop over tiles with double buffering
    for (int t = 0; t < numTiles; ++t) {
        const int computeIdx = loadIdx;
        const int nextTile = t + 1;
        loadIdx = 1 - loadIdx; // Swap buffer indices
        
        // Prefetch next tile if not the last one
        if (nextTile < numTiles) {
            if (row < row_offset + rows_to_process && tx < k - nextTile * TILE_SIZE) {
                As[loadIdx][ty][tx] = A[(row - row_offset) * k + nextTile * TILE_SIZE + tx];
            } else {
                As[loadIdx][ty][tx] = 0.0f;
            }
            
            if (col < m && ty < k - nextTile * TILE_SIZE) {
                Bs[loadIdx][ty][tx] = B[(nextTile * TILE_SIZE + ty) * m + col];
            } else {
                Bs[loadIdx][ty][tx] = 0.0f;
            }
        }
        
        // __syncthreads();
        
        // Compute using current tile with aggressive unrolling
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; i += 8) {
            // Load 8 elements at once into registers for better ILP
            const float a0 = As[computeIdx][ty][i];
            const float a1 = As[computeIdx][ty][i+1];
            const float a2 = As[computeIdx][ty][i+2];
            const float a3 = As[computeIdx][ty][i+3];
            const float a4 = As[computeIdx][ty][i+4];
            const float a5 = As[computeIdx][ty][i+5];
            const float a6 = As[computeIdx][ty][i+6];
            const float a7 = As[computeIdx][ty][i+7];
            
            const float b0 = Bs[computeIdx][i][tx];
            const float b1 = Bs[computeIdx][i+1][tx];
            const float b2 = Bs[computeIdx][i+2][tx];
            const float b3 = Bs[computeIdx][i+3][tx];
            const float b4 = Bs[computeIdx][i+4][tx];
            const float b5 = Bs[computeIdx][i+5][tx];
            const float b6 = Bs[computeIdx][i+6][tx];
            const float b7 = Bs[computeIdx][i+7][tx];
            
            // Accumulate with single-cycle FMA operations when available
            sum = __fmaf_rn(a0, b0, sum);
            sum = __fmaf_rn(a1, b1, sum);
            sum = __fmaf_rn(a2, b2, sum);
            sum = __fmaf_rn(a3, b3, sum);
            sum = __fmaf_rn(a4, b4, sum);
            sum = __fmaf_rn(a5, b5, sum);
            sum = __fmaf_rn(a6, b6, sum);
            sum = __fmaf_rn(a7, b7, sum);
        }
        
        // We need another sync before loading next tile
        __syncthreads();
    }
    
    // Write result with bounds checking
    if (row < row_offset + rows_to_process && row < n && col < m) {
        C[row * m + col] = sum;
    }
}

namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, 
                       int n, int k, int m) {
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // Set batch size based on available GPU memory
        const int BATCH_SIZE = 1024; // Adjust based on matrix dimensions and GPU memory
        
        // Use pinned memory for faster CPU-GPU transfers
        float *h_A, *h_B, *h_C;
        cudaMallocHost(&h_A, sizeof(float) * BATCH_SIZE * k); // Only allocate for a batch of A
        cudaMallocHost(&h_B, sizeof(float) * k * m);
        cudaMallocHost(&h_C, sizeof(float) * n * m);
        
        // Load entire B matrix
        std::ifstream m2_file(m2_path);
        m2_file.read(reinterpret_cast<char*>(h_B), sizeof(float) * k * m);
        m2_file.close();
        
        // Open A matrix file for reading batches
        std::ifstream m1_file(m1_path, std::ios::binary);
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float) * BATCH_SIZE * k); // Only for a batch of A
        cudaMalloc(&d_B, sizeof(float) * k * m);
        cudaMalloc(&d_C, sizeof(float) * n * m);
        
        // Create CUDA streams for concurrent operations
        cudaStream_t stream1, stream2;
        cudaStreamCreate(&stream1);
        cudaStreamCreate(&stream2);
        
        // Copy entire B matrix to GPU
        cudaMemcpyAsync(d_B, h_B, sizeof(float) * k * m, cudaMemcpyHostToDevice, stream1);
        cudaStreamSynchronize(stream1);
        
        // Configure kernel parameters
        const int TILE_SIZE = 32;
        dim3 threads(TILE_SIZE, TILE_SIZE);
        
        int itr = 0;
        // Process A matrix in batches
        for (int row_offset = 0; row_offset < n; row_offset += BATCH_SIZE) {
            itr++;
            // Calculate rows to process in this batch
            int rows_to_process = std::min(BATCH_SIZE, n - row_offset);
            
            // Read batch of matrix A from file
            m1_file.seekg(sizeof(float) * row_offset * k);
            m1_file.read(reinterpret_cast<char*>(h_A), sizeof(float) * rows_to_process * k);
            
            // Copy batch to GPU
            cudaMemcpyAsync(d_A, h_A, sizeof(float) * rows_to_process * k, cudaMemcpyHostToDevice, stream1);
            cudaStreamSynchronize(stream1);
            
            // Calculate grid dimensions for this batch
            dim3 grid((m + TILE_SIZE - 1) / TILE_SIZE, (rows_to_process + TILE_SIZE - 1) / TILE_SIZE);
            
            // Increase L1 cache / shared memory ratio
            cudaFuncSetCacheConfig(matmulKernel, cudaFuncCachePreferShared);
            
            // Launch kernel for this batch
            if (itr % 2) {
                // Use stream1 for odd iterations
                matmulKernel<<<grid, threads, 0, stream1>>>(d_A, d_B, d_C, n, k, m, row_offset, rows_to_process);
            } else {
                matmulKernel<<<grid, threads, 0, stream2>>>(d_A, d_B, d_C, n, k, m, row_offset, rows_to_process);
            }
        }
        
        // Close A matrix file
        // m1_file.close();
        
        // Copy result back
        cudaStreamSynchronize(stream2);
        cudaStreamSynchronize(stream1);
        cudaMemcpyAsync(h_C, d_C, sizeof(float) * n * m, cudaMemcpyDeviceToHost, stream1);
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C), sizeof(float) * n * m);
        sol_file.close();
        
        // Clean up
        cudaFreeHost(h_A);
        cudaFreeHost(h_B);
        cudaFreeHost(h_C);
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaStreamDestroy(stream1);
        cudaStreamDestroy(stream2);
        
        return sol_path;
    }
}