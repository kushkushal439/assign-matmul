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

    // Main loop over tiles
    for (int t = 0; t < numTiles; ++t) {
        int computeIdx = loadIdx;
        int nextTile = t + 1;
        loadIdx = 1 - loadIdx; // swap buffer

        // Prefetch next tile if not last
        if (nextTile < numTiles) {
            int nextTileOffset = nextTile * TILE_SIZE;
            
            if (row < n && nextTileOffset + tx < k) {
                As[loadIdx][ty][tx] = A[row * k + nextTileOffset + tx];
            } else {
                As[loadIdx][ty][tx] = 0.0f;
            }
            
            if (col < m && nextTileOffset + ty < k) {
                Bs[loadIdx][ty][tx] = B[(nextTileOffset + ty) * m + col];
            } else {
                Bs[loadIdx][ty][tx] = 0.0f;
            }
        }

        // Compute using current tile with aggressive unrolling
        #pragma unroll
        for (int i = 0; i < TILE_SIZE; i += 8) {
            // Load 8 elements at once into registers for better ILP
            float a0 = As[computeIdx][ty][i];
            float a1 = As[computeIdx][ty][i+1];
            float a2 = As[computeIdx][ty][i+2];
            float a3 = As[computeIdx][ty][i+3];
            float a4 = As[computeIdx][ty][i+4];
            float a5 = As[computeIdx][ty][i+5];
            float a6 = As[computeIdx][ty][i+6];
            float a7 = As[computeIdx][ty][i+7];
            
            float b0 = Bs[computeIdx][i][tx];
            float b1 = Bs[computeIdx][i+1][tx];
            float b2 = Bs[computeIdx][i+2][tx];
            float b3 = Bs[computeIdx][i+3][tx];
            float b4 = Bs[computeIdx][i+4][tx];
            float b5 = Bs[computeIdx][i+5][tx];
            float b6 = Bs[computeIdx][i+6][tx];
            float b7 = Bs[computeIdx][i+7][tx];
            
            // Accumulate products
            sum += a0 * b0;
            sum += a1 * b1;
            sum += a2 * b2;
            sum += a3 * b3;
            sum += a4 * b4;
            sum += a5 * b5;
            sum += a6 * b6;
            sum += a7 * b7;
        }

        __syncthreads();  // Ensure all computations are done before loading next tile
    }

    C[row * m + col] = sum;
}


namespace solution {
    std::string compute(const std::string &m1_path, const std::string &m2_path, 
                       int n, int k, int m) {
        // Create output file
        std::string sol_path = std::filesystem::temp_directory_path() / "solution.dat";
        std::ofstream sol_file(sol_path, std::ios::binary);
        
        // Load input matrices
        auto h_A = std::make_unique<float[]>(n*k);
        auto h_B = std::make_unique<float[]>(k*m);
        auto h_C = std::make_unique<float[]>(n*m);
        
        std::ifstream(m1_path).read(reinterpret_cast<char*>(h_A.get()), sizeof(float)*n*k);
        std::ifstream(m2_path).read(reinterpret_cast<char*>(h_B.get()), sizeof(float)*k*m);
        
        // GPU memory pointers
        float *d_A, *d_B, *d_C;
        
        // Allocate GPU memory
        cudaMalloc(&d_A, sizeof(float)*n*k);
        cudaMalloc(&d_B, sizeof(float)*k*m);
        cudaMalloc(&d_C, sizeof(float)*n*m);
        
        // Copy data to GPU
        cudaMemcpy(d_A, h_A.get(), sizeof(float)*n*k, cudaMemcpyHostToDevice);
        cudaMemcpy(d_B, h_B.get(), sizeof(float)*k*m, cudaMemcpyHostToDevice);        


        // Launch kernel (basic configuration)

        const int TILE_SIZE = 32;
        dim3 Db(TILE_SIZE, TILE_SIZE);
        dim3 Dg((m + TILE_SIZE - 1) / TILE_SIZE, (n + TILE_SIZE - 1) / TILE_SIZE);
        
        matmulKernel<<< Dg, Db>>>(d_A, d_B, d_C, n, k, m);
        
        // Copy result back
        cudaMemcpy(h_C.get(), d_C, sizeof(float)*n*m, cudaMemcpyDeviceToHost);
        
        // GPU Cleanup
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        
        // Save result
        sol_file.write(reinterpret_cast<const char*>(h_C.get()), sizeof(float)*n*m);
        
        return sol_path;
    }
}
