#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>


// Simple matrix multiplication kernel
__global__ void matmulKernel(const float* __restrict__ A, const float* __restrict__ B, float* C, int n, int k, int m) {
    const unsigned int TILE_SIZE = 32;

    // Double buffer: 2 tiles for A and B, with padding for banking and also double buffering (into shared memory in loop)
    __shared__ float As[2][TILE_SIZE * TILE_SIZE + 100];
    __shared__ float Bs[2][TILE_SIZE * TILE_SIZE + 100];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;

    float sum = 0.0f;

    int numTiles = k / TILE_SIZE;

    // Prefetch first tile
    int loadIdx = 0;
    As[loadIdx][ty * TILE_SIZE + tx] = A[row * k + 0 * TILE_SIZE + tx];
    Bs[loadIdx][ty * TILE_SIZE + tx] = B[(0 * TILE_SIZE + ty) * m + col];
    __syncthreads();

    for (int t = 0; t < numTiles; ++t) {
        int computeIdx = loadIdx;
        int nextTile = t + 1;
        loadIdx = 1 - loadIdx; // swap buffer

        // Prefetch next tile if not last
        if (nextTile < numTiles) {
            As[loadIdx][ty * TILE_SIZE + tx] = A[row * k + nextTile * TILE_SIZE + tx];
            Bs[loadIdx][ty * TILE_SIZE + tx] = B[(nextTile * TILE_SIZE + ty) * m + col];
        }

        // __syncthreads();

        // Compute using current tile
        #pragma unroll 8
        for (int i = 0; i < TILE_SIZE; i += 4) {
            sum += As[computeIdx][ty * TILE_SIZE + i] * Bs[computeIdx][i * TILE_SIZE + tx];
            sum += As[computeIdx][ty * TILE_SIZE + i + 1] * Bs[computeIdx][(i + 1) * TILE_SIZE + tx];
            sum += As[computeIdx][ty * TILE_SIZE + i + 2] * Bs[computeIdx][(i + 2) * TILE_SIZE + tx];
            sum += As[computeIdx][ty * TILE_SIZE + i + 3] * Bs[computeIdx][(i + 3) * TILE_SIZE + tx];
        }

        __syncthreads();
    }

    C[row * m + col] = sum;
}


namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, int n, int k, int m) {
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // For large matrices, choose appropriate chunk size
        const int CHUNK_SIZE = 4096;  // Adjust based on GPU memory availability
        
        // Create 2 sets of pinned memory buffers (ping-pong)
        float *h_A[2], *h_B[2], *h_C[2];
        for (int i = 0; i < 2; i++) {
            cudaMallocHost(&h_A[i], sizeof(float) * CHUNK_SIZE * k);
            cudaMallocHost(&h_B[i], sizeof(float) * k * CHUNK_SIZE);
            cudaMallocHost(&h_C[i], sizeof(float) * CHUNK_SIZE * CHUNK_SIZE);
        }
        
        // GPU memory allocation
        float *d_A[2], *d_B[2], *d_C[2];
        for (int i = 0; i < 2; i++) {
            cudaMalloc(&d_A[i], sizeof(float) * CHUNK_SIZE * k);
            cudaMalloc(&d_B[i], sizeof(float) * k * CHUNK_SIZE);
            cudaMalloc(&d_C[i], sizeof(float) * CHUNK_SIZE * CHUNK_SIZE);
        }
        
        // Create CUDA streams
        cudaStream_t streams[2];
        for (int i = 0; i < 2; i++) {
            cudaStreamCreate(&streams[i]);
        }
        
        // Open input files
        std::ifstream file_A(m1_path, std::ios::binary);
        std::ifstream file_B(m2_path, std::ios::binary);
        
        // Process the matrix in chunks
        for (int row = 0; row < n; row += CHUNK_SIZE) {
            int rows = std::min(CHUNK_SIZE, n - row);
            
            for (int col = 0; col < m; col += CHUNK_SIZE) {
                int cols = std::min(CHUNK_SIZE, m - col);
                
                // Load A chunks (rows of A)
                file_A.seekg(sizeof(float) * row * k);
                file_A.read(reinterpret_cast<char*>(h_A[0]), sizeof(float) * rows * k);
                
                // Load B chunks (cols of B)
                for (int i = 0; i < k; i++) {
                    file_B.seekg(sizeof(float) * (i * m + col));
                    file_B.read(reinterpret_cast<char*>(h_B[0] + i * cols), sizeof(float) * cols);
                }
                
                // Double buffering loop
                int current = 0;
                int next = 1;
                
                // Initial transfer to GPU
                cudaMemcpyAsync(d_A[current], h_A[current], sizeof(float) * rows * k, 
                                cudaMemcpyHostToDevice, streams[current]);
                cudaMemcpyAsync(d_B[current], h_B[current], sizeof(float) * k * cols, 
                                cudaMemcpyHostToDevice, streams[current]);
                
                // Kernel launch config
                const int TILE_SIZE = 32;
                dim3 blockDim(TILE_SIZE, TILE_SIZE);
                dim3 gridDim((cols + TILE_SIZE - 1) / TILE_SIZE, (rows + TILE_SIZE - 1) / TILE_SIZE);
                
                // Launch kernel
                matmulKernel<<<gridDim, blockDim, 0, streams[current]>>>(
                    d_A[current], d_B[current], d_C[current], rows, k, cols);
                
                // Copy result back
                cudaMemcpyAsync(h_C[current], d_C[current], 
                                sizeof(float) * rows * cols, 
                                cudaMemcpyDeviceToHost, streams[current]);
                
                // Wait for completion
                cudaStreamSynchronize(streams[current]);
                
                // Write results to output file
                for (int i = 0; i < rows; i++) {
                    sol_file.seekp(sizeof(float) * ((row + i) * m + col));
                    sol_file.write(reinterpret_cast<char*>(h_C[current] + i * cols), 
                                  sizeof(float) * cols);
                }
            }
        }
        
        // Cleanup
        for (int i = 0; i < 2; i++) {
            cudaFreeHost(h_A[i]);
            cudaFreeHost(h_B[i]);
            cudaFreeHost(h_C[i]);
            cudaFree(d_A[i]);
            cudaFree(d_B[i]);
            cudaFree(d_C[i]);
            cudaStreamDestroy(streams[i]);
        }
        
        return sol_path;
    }
}
