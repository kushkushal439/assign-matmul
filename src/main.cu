#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <filesystem>
#include <string>
#include <cuda_runtime.h>


// Simple matrix multiplication kernel
// Simple matrix multiplication kernel
__global__ void matmulKernel(const float* A, const float* B, float* C, int n, int k, int m) {
    const unsigned int TILE_SIZE = 32;  // Optimize based on your GPU
    
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    if (row >= n || col >= m) return;
    
    for (int t = 0; t < (k + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        // if (row < n && t * TILE_SIZE + tx < k)
        //     As[ty][tx] = A[row * k + t * TILE_SIZE + tx];
        // else
        //     As[ty][tx] = 0.0f;
            
        // if (t * TILE_SIZE + ty < k && col < m)
        //     Bs[ty][tx] = B[(t * TILE_SIZE + ty) * m + col];
        // else
        //     Bs[ty][tx] = 0.0f;

        As[ty][tx] = A[row * k + t * TILE_SIZE + tx];
        Bs[ty][tx] = B[(t * TILE_SIZE + ty) * m + col];
            
        __syncthreads();

        #pragma unroll 8
        for (int i = 0; i < TILE_SIZE; i += 4) {
            sum += As[ty][i] * Bs[i][tx];
            sum += As[ty][i+1] * Bs[i+1][tx];
            sum += As[ty][i+2] * Bs[i+2][tx];
            sum += As[ty][i+3] * Bs[i+3][tx];
        }
        
        __syncthreads();
    }
    
    C[row * m + col] = sum;
}

__global__ void matmulDoubleBuffered(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int n, int k, int m) {
    const unsigned int TILE_SIZE = 32;
    
    // Double buffering requires two buffers
    __shared__ float As[2][TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[2][TILE_SIZE][TILE_SIZE];
    
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    
    int row = by * TILE_SIZE + ty;
    int col = bx * TILE_SIZE + tx;
    
    float sum = 0.0f;
    
    if (row >= n || col >= m) return;
    
    // Preload first tile into buffer 0
    int t = 0;
    if (t * TILE_SIZE + tx < k) {
        As[0][ty][tx] = A[row * k + t * TILE_SIZE + tx];
    }
    if (t * TILE_SIZE + ty < k) {
        Bs[0][ty][tx] = B[(t * TILE_SIZE + ty) * m + col];
    }
    __syncthreads();
    
    // Main loop with double buffering
    int load_idx = 1;  // Next buffer to load into
    int compute_idx = 0;  // Current buffer to compute from
    
    for (t = 0; t < (k + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        // Load next tile (if it exists) into the other buffer
        if ((t+1) < (k + TILE_SIZE - 1) / TILE_SIZE) {
            if ((t+1) * TILE_SIZE + tx < k) {
                As[load_idx][ty][tx] = A[row * k + (t+1) * TILE_SIZE + tx];
            }
            if ((t+1) * TILE_SIZE + ty < k) {
                Bs[load_idx][ty][tx] = B[((t+1) * TILE_SIZE + ty) * m + col];
            }
        }
        
        // Compute using the current buffer
        #pragma unroll 8
        for (int i = 0; i < TILE_SIZE; i += 4) {
            // Make sure we don't access out of bounds
            if (t * TILE_SIZE + i < k) {
                sum += As[compute_idx][ty][i] * Bs[compute_idx][i][tx];
            }
            if (t * TILE_SIZE + i+1 < k) {
                sum += As[compute_idx][ty][i+1] * Bs[compute_idx][i+1][tx];
            }
            if (t * TILE_SIZE + i+2 < k) {
                sum += As[compute_idx][ty][i+2] * Bs[compute_idx][i+2][tx];
            }
            if (t * TILE_SIZE + i+3 < k) {
                sum += As[compute_idx][ty][i+3] * Bs[compute_idx][i+3][tx];
            }
        }
        
        __syncthreads();
        
        // Swap buffers
        compute_idx = 1 - compute_idx;
        load_idx = 1 - load_idx;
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
