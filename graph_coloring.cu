#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256

// cheap integer hash used as a random vertex priority
__host__ __device__ unsigned int Hash(unsigned int x){
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    return x;
}

// Jones-Plassmann round: an uncolored vertex whose priority beats all of its
// uncolored neighbours takes the smallest color none of its neighbours use.
// Two such winners are never adjacent, so they can be colored in parallel.
__global__ void ColorRound(const int* rowPtr, const int* colIdx, int* color, int* remaining, int N){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v >= N || color[v] != -1) return;

    unsigned int pv = Hash(v);
    unsigned long long used = 0;
    bool isMax = true;

    for (int e = rowPtr[v]; e < rowPtr[v + 1]; e++){
        int u = colIdx[e];
        int cu = color[u];
        if (cu == -1){
            unsigned int pu = Hash(u);
            // ties broken by vertex id
            if (pu > pv || (pu == pv && u > v)){
                isMax = false;
                break;
            }
        } else if (cu < 64){
            used |= 1ULL << cu;
        }
    }

    if (isMax){
        color[v] = __ffsll(~used) - 1; // first free color
    } else {
        atomicAdd(remaining, 1);
    }
}

int main(){
    const int N = 1 << 16;
    const int EDGES_PER_VERTEX = 4;
    const int M = N * EDGES_PER_VERTEX;

    // random undirected graph as an edge list
    int* eu = (int*)malloc(M * sizeof(int));
    int* ev = (int*)malloc(M * sizeof(int));
    srand(42);
    for (int i = 0; i < M; i++){
        int u = i / EDGES_PER_VERTEX;
        int v = rand() % N;
        if (v == u) v = (v + 1) % N;
        eu[i] = u;
        ev[i] = v;
    }

    // build CSR with both directions of every edge
    int* h_rowPtr = nullptr;
    int* h_colIdx = nullptr;
    cudaMallocHost(&h_rowPtr, (N + 1) * sizeof(int));
    cudaMallocHost(&h_colIdx, 2 * M * sizeof(int));

    for (int i = 0; i <= N; i++) h_rowPtr[i] = 0;
    for (int i = 0; i < M; i++){
        h_rowPtr[eu[i] + 1]++;
        h_rowPtr[ev[i] + 1]++;
    }
    for (int i = 0; i < N; i++) h_rowPtr[i + 1] += h_rowPtr[i];

    int* fill = (int*)malloc(N * sizeof(int));
    for (int i = 0; i < N; i++) fill[i] = h_rowPtr[i];
    for (int i = 0; i < M; i++){
        h_colIdx[fill[eu[i]]++] = ev[i];
        h_colIdx[fill[ev[i]]++] = eu[i];
    }

    int maxDeg = 0;
    for (int i = 0; i < N; i++){
        int d = h_rowPtr[i + 1] - h_rowPtr[i];
        if (d > maxDeg) maxDeg = d;
    }

    int *d_rowPtr, *d_colIdx, *d_color, *d_remaining;
    cudaMalloc(&d_rowPtr, (N + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, 2 * M * sizeof(int));
    cudaMalloc(&d_color, N * sizeof(int));
    cudaMalloc(&d_remaining, sizeof(int));
    cudaMemcpy(d_rowPtr, h_rowPtr, (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, h_colIdx, 2 * M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_color, 0xff, N * sizeof(int)); // all -1 = uncolored

    int grid = (N + BLOCK - 1) / BLOCK;
    int remaining = N;
    int rounds = 0;
    while (remaining > 0){
        cudaMemset(d_remaining, 0, sizeof(int));
        ColorRound<<<grid, BLOCK>>>(d_rowPtr, d_colIdx, d_color, d_remaining, N);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }
        cudaMemcpy(&remaining, d_remaining, sizeof(int), cudaMemcpyDeviceToHost);
        rounds++;
    }

    int* h_color = (int*)malloc(N * sizeof(int));
    cudaMemcpy(h_color, d_color, N * sizeof(int), cudaMemcpyDeviceToHost);

    // check: every vertex colored, no edge joins two equal colors
    int uncolored = 0, conflicts = 0, numColors = 0;
    for (int v = 0; v < N; v++){
        if (h_color[v] < 0) uncolored++;
        if (h_color[v] + 1 > numColors) numColors = h_color[v] + 1;
        for (int e = h_rowPtr[v]; e < h_rowPtr[v + 1]; e++){
            if (h_color[h_colIdx[e]] == h_color[v]) conflicts++;
        }
    }

    printf("rounds = %d\n", rounds);
    printf("uncolored = %d (expected 0)\n", uncolored);
    printf("conflicts = %d (expected 0)\n", conflicts);
    printf("colors used = %d (expected <= %d = max degree + 1)\n", numColors, maxDeg + 1);

    free(eu);
    free(ev);
    free(fill);
    free(h_color);
    cudaFreeHost(h_rowPtr);
    cudaFreeHost(h_colIdx);
    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_color);
    cudaFree(d_remaining);
    return 0;
}
