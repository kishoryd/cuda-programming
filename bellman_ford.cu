#include <cuda_runtime.h>
#include <cstdio>
#include <climits>
#include <functional>
#include <queue>
#include <vector>

#define BLOCK 256
#define DEG 8
#define INF INT_MAX

// one thread per vertex: relax all outgoing edges of u with atomicMin
__global__ void Relax(const int* rowPtr, const int* colIdx, const int* w,
                      int* dist, int* changed, int N){
    int u = threadIdx.x + blockDim.x * blockIdx.x;
    if (u >= N) return;

    int du = dist[u];
    if (du == INF) return;

    for (int e = rowPtr[u]; e < rowPtr[u + 1]; e++){
        int v = colIdx[e];
        int nd = du + w[e];
        // atomicMin returns the old value, so we know if we improved it
        if (nd < atomicMin(&dist[v], nd)){
            *changed = 1;
        }
    }
}

int main(){
    const int N = 1 << 16;
    const int E = N * DEG;

    // build a random directed graph in CSR form; edge 0 of each vertex is u -> u+1
    std::vector<int> rowPtr(N + 1), colIdx(E), w(E);
    unsigned int seed = 12345;
    for (int u = 0; u < N; u++){
        rowPtr[u] = u * DEG;
        for (int k = 0; k < DEG; k++){
            seed = seed * 1103515245u + 12345u;
            int e = u * DEG + k;
            colIdx[e] = (k == 0) ? (u + 1) % N : (int)((seed >> 8) % N);
            w[e] = (k == 0) ? 100 : 1 + (int)((seed >> 4) % 20);
        }
    }
    rowPtr[N] = E;

    int *d_rowPtr, *d_colIdx, *d_w, *d_dist, *d_changed;
    cudaMalloc(&d_rowPtr, (N + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, E * sizeof(int));
    cudaMalloc(&d_w, E * sizeof(int));
    cudaMalloc(&d_dist, N * sizeof(int));
    cudaMalloc(&d_changed, sizeof(int));
    cudaMemcpy(d_rowPtr, rowPtr.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), E * sizeof(int), cudaMemcpyHostToDevice);

    // source is vertex 0
    std::vector<int> h_dist(N, INF);
    h_dist[0] = 0;
    cudaMemcpy(d_dist, h_dist.data(), N * sizeof(int), cudaMemcpyHostToDevice);

    // keep relaxing until no distance changes (at most N-1 rounds)
    int grid = (N + BLOCK - 1) / BLOCK;
    int iters = 0;
    int h_changed = 1;
    while (h_changed && iters < N - 1){
        cudaMemset(d_changed, 0, sizeof(int));
        Relax<<<grid, BLOCK>>>(d_rowPtr, d_colIdx, d_w, d_dist, d_changed, N);
        cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
        iters++;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_dist.data(), d_dist, N * sizeof(int), cudaMemcpyDeviceToHost);

    // CPU reference: Dijkstra with a min-heap
    std::vector<int> ref(N, INF);
    ref[0] = 0;
    std::priority_queue<std::pair<int,int>, std::vector<std::pair<int,int>>,
                        std::greater<std::pair<int,int>>> pq;
    pq.push({0, 0});
    while (!pq.empty()){
        int d = pq.top().first, u = pq.top().second;
        pq.pop();
        if (d > ref[u]) continue;
        for (int e = rowPtr[u]; e < rowPtr[u + 1]; e++){
            int v = colIdx[e];
            if (d + w[e] < ref[v]){
                ref[v] = d + w[e];
                pq.push({ref[v], v});
            }
        }
    }

    long long sum = 0, refSum = 0;
    int mismatches = 0;
    for (int i = 0; i < N; i++){
        sum += h_dist[i];
        refSum += ref[i];
        if (h_dist[i] != ref[i]) mismatches++;
    }
    printf("rounds = %d\n", iters);
    printf("dist sum = %lld (expected %lld)\n", sum, refSum);
    printf("dist[%d] = %d (expected %d)\n", N - 1, h_dist[N - 1], ref[N - 1]);
    printf("mismatches = %d (expected 0)\n", mismatches);

    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_w);
    cudaFree(d_dist);
    cudaFree(d_changed);
    return 0;
}
