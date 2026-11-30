#include <cuda_runtime.h>
#include <cstdio>

#define N 512
#define BLOCK 16
#define INF 1000000.0f

// one step of Floyd-Warshall: try to route every pair (i,j) through vertex k
__global__ void FloydStep(float* dist, int k){
    int j = threadIdx.x + blockDim.x * blockIdx.x;
    int i = threadIdx.y + blockDim.y * blockIdx.y;

    if (i < N && j < N){
        float through_k = dist[i * N + k] + dist[k * N + j];
        if (through_k < dist[i * N + j]){
            dist[i * N + j] = through_k;
        }
    }
}

int main(){
    size_t bytes = N * N * sizeof(float);

    // chain graph: edge i -> i+1 with weight 1, everything else unreachable
    float* h_dist = nullptr;
    cudaMallocHost(&h_dist, bytes);
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            if (i == j) h_dist[i * N + j] = 0.0f;
            else if (j == i + 1) h_dist[i * N + j] = 1.0f;
            else h_dist[i * N + j] = INF;
        }
    }

    float* d_dist;
    cudaMalloc(&d_dist, bytes);
    cudaMemcpy(d_dist, h_dist, bytes, cudaMemcpyHostToDevice);

    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK);

    // k must be sequential, so launch one kernel per intermediate vertex
    for (int k = 0; k < N; k++){
        FloydStep<<<grid, block>>>(d_dist, k);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_dist, d_dist, bytes, cudaMemcpyDeviceToHost);
    printf("dist(0, %d) = %.1f (expected %d)\n", N - 1, h_dist[N - 1], N - 1);

    cudaFreeHost(h_dist);
    cudaFree(d_dist);
    return 0;
}
