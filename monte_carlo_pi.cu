#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <cstdio>

#define BLOCK 256

// each thread throws `trials` random points at the unit square and counts hits inside the quarter circle
__global__ void MonteCarlo(unsigned long long* hits, int trials, unsigned long long seed){
    __shared__ unsigned int s[BLOCK];
    int tid = threadIdx.x;
    int id = tid + blockDim.x * blockIdx.x;

    curandState state;
    curand_init(seed, id, 0, &state);

    unsigned int count = 0;
    for (int i = 0; i < trials; i++){
        float x = curand_uniform(&state);
        float y = curand_uniform(&state);
        if (x * x + y * y <= 1.0f) count++;
    }

    s[tid] = count;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1){
        if (tid < stride){
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0){
        atomicAdd(hits, (unsigned long long)s[0]);
    }
}

int main(){
    const int blocks = 256;
    const int trials = 4096;
    unsigned long long total = (unsigned long long)blocks * BLOCK * trials;

    unsigned long long* d_hits;
    cudaMalloc(&d_hits, sizeof(unsigned long long));
    cudaMemset(d_hits, 0, sizeof(unsigned long long));

    MonteCarlo<<<blocks, BLOCK>>>(d_hits, trials, 1234ULL);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    unsigned long long h_hits = 0;
    cudaMemcpy(&h_hits, d_hits, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    double pi = 4.0 * (double)h_hits / (double)total;
    printf("pi ~ %.5f after %llu points (expected 3.14159, error %.5f)\n", pi, total, pi - 3.14159265);

    cudaFree(d_hits);
    return 0;
}
