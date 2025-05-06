#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>


// Simple matrix multiplication kernel
__global__ void matmulKernel(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int n, int k, int m) {
    const unsigned int TILE_SIZE = 32;
    
    // Double buffer: 2 tiles for A and B
    __shared__ float As[2][TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[2][TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    // Each thread now handles a 2x2 block in the output
    int row = by * TILE_SIZE + ty * 2;  // Multiply by 2 due to register blocking
    int col = bx * TILE_SIZE + tx * 2;  // Multiply by 2 due to register blocking
    
    // Register blocking - each thread calculates 2x2 output elements
    float sum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    
    int numTiles = k / TILE_SIZE;
    
    for (int t = 0; t < numTiles; ++t) {
        // Each thread loads 4 elements in a collaborative way
        As[0][ty*2][tx*2] = A[row * k + t * TILE_SIZE + tx*2];
        As[0][ty*2][tx*2+1] = A[row * k + t * TILE_SIZE + tx*2+1];
        As[0][ty*2+1][tx*2] = A[(row+1) * k + t * TILE_SIZE + tx*2];
        As[0][ty*2+1][tx*2+1] = A[(row+1) * k + t * TILE_SIZE + tx*2+1];
        
        Bs[0][ty*2][tx*2] = B[(t * TILE_SIZE + ty*2) * m + col];
        Bs[0][ty*2][tx*2+1] = B[(t * TILE_SIZE + ty*2) * m + col+1];
        Bs[0][ty*2+1][tx*2] = B[(t * TILE_SIZE + ty*2+1) * m + col];
        Bs[0][ty*2+1][tx*2+1] = B[(t * TILE_SIZE + ty*2+1) * m + col+1];
        
        __syncthreads();
        
        // Compute 2x2 output elements
        for (int i = 0; i < TILE_SIZE; ++i) {
            // First row of output
            sum[0][0] += As[0][ty*2][i] * Bs[0][i][tx*2];
            sum[0][1] += As[0][ty*2][i] * Bs[0][i][tx*2+1];
            
            // Second row of output
            sum[1][0] += As[0][ty*2+1][i] * Bs[0][i][tx*2];
            sum[1][1] += As[0][ty*2+1][i] * Bs[0][i][tx*2+1];
        }
        
        __syncthreads();
    }
    
    // Write results
    if (row < n && col < m) C[row * m + col] = sum[0][0];
    if (row < n && col+1 < m) C[row * m + col+1] = sum[0][1];
    if (row+1 < n && col < m) C[(row+1) * m + col] = sum[1][0];
    if (row+1 < n && col+1 < m) C[(row+1) * m + col+1] = sum[1][1];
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
