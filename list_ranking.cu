#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256

// set up: tail has rank 0, every other node is 1 hop from its successor
__global__ void InitRank(const int* next, int* rank, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N) rank[i] = (next[i] < 0) ? 0 : 1;
}

// Wyllie pointer jumping: add the successor's rank, then skip over it
// reads from one buffer and writes to the other so no thread sees a half-updated value
__global__ void Jump(const int* next_in, const int* rank_in, int* next_out, int* rank_out, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;
    int nx = next_in[i];
    if (nx >= 0){
        rank_out[i] = rank_in[i] + rank_in[nx];
        next_out[i] = next_in[nx];
    } else {
        rank_out[i] = rank_in[i];
        next_out[i] = nx;
    }
}

int main(){
    const int N = 1 << 20;
    size_t bytes = N * sizeof(int);

    // random order of nodes; order[k] is the k-th node from the head
    int* order = (int*)malloc(bytes);
    for (int i = 0; i < N; i++) order[i] = i;
    srand(42);
    for (int i = N - 1; i > 0; i--){
        int j = rand() % (i + 1);
        int t = order[i]; order[i] = order[j]; order[j] = t;
    }

    int* h_next = nullptr;
    int* h_rank = nullptr;
    cudaMallocHost(&h_next, bytes);
    cudaMallocHost(&h_rank, bytes);
    for (int k = 0; k < N - 1; k++) h_next[order[k]] = order[k + 1];
    h_next[order[N - 1]] = -1;

    int *d_next[2], *d_rank[2];
    for (int b = 0; b < 2; b++){
        cudaMalloc(&d_next[b], bytes);
        cudaMalloc(&d_rank[b], bytes);
    }
    cudaMemcpy(d_next[0], h_next, bytes, cudaMemcpyHostToDevice);

    int grid = (N + BLOCK - 1) / BLOCK;
    InitRank<<<grid, BLOCK>>>(d_next[0], d_rank[0], N);

    // each round doubles the hop distance, so log2(N) rounds reach the tail
    int cur = 0;
    for (int step = 1; step < N; step <<= 1){
        Jump<<<grid, BLOCK>>>(d_next[cur], d_rank[cur], d_next[1 - cur], d_rank[1 - cur], N);
        cur = 1 - cur;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_rank, d_rank[cur], bytes, cudaMemcpyDeviceToHost);

    // node order[k] should be N-1-k hops from the tail
    int bad = 0;
    for (int k = 0; k < N; k++){
        if (h_rank[order[k]] != N - 1 - k) bad++;
    }
    printf("head rank = %d (expected %d)\n", h_rank[order[0]], N - 1);
    printf("mid rank  = %d (expected %d)\n", h_rank[order[N / 2]], N - 1 - N / 2);
    printf("mismatches = %d (expected 0)\n", bad);

    free(order);
    cudaFreeHost(h_next);
    cudaFreeHost(h_rank);
    for (int b = 0; b < 2; b++){
        cudaFree(d_next[b]);
        cudaFree(d_rank[b]);
    }
    return 0;
}
