#include <cuda_runtime.h>
#include <cstdio>

#define BLOCK 256

// y = A*x for a row-major M x N matrix: one block per row, threads split the row and reduce in shared memory
__global__ void Gemv(const float* A, const float* x, float* y, int M, int N){
    __shared__ float s[BLOCK];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int j = tid; j < N; j += BLOCK){
        sum += A[row * N + j] * x[j];     // neighbouring threads read neighbouring elements
    }
    s[tid] = sum;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1){
        if (tid < stride){
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0){
        y[row] = s[0];
    }
}

int main(){
    const int M = 2048;
    const int N = 4096;
    size_t bytesA = (size_t)M * N * sizeof(float);

    float* h_A = nullptr;
    float* h_x = nullptr;
    float* h_y = nullptr;
    cudaMallocHost(&h_A, bytesA);
    cudaMallocHost(&h_x, N * sizeof(float));
    cudaMallocHost(&h_y, M * sizeof(float));

    for (int i = 0; i < M * N; i++){
        h_A[i] = 1.0f;
    }
    for (int j = 0; j < N; j++){
        h_x[j] = 2.0f;
    }

    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, bytesA);
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));
    cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);

    Gemv<<<M, BLOCK>>>(d_A, d_x, d_y, M, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_y, d_y, M * sizeof(float), cudaMemcpyDeviceToHost);

    // every entry should be N * 1.0 * 2.0 = 8192
    int bad = 0;
    for (int i = 0; i < M; i++){
        if (h_y[i] != 2.0f * N) bad++;
    }
    printf("y[0] = %.1f (expected %.1f), %d of %d rows wrong\n", h_y[0], 2.0f * N, bad, M);

    cudaFreeHost(h_A);
    cudaFreeHost(h_x);
    cudaFreeHost(h_y);
    cudaFree(d_A);
    cudaFree(d_x);
    cudaFree(d_y);
    return 0;
}
