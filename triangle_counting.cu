#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define BLOCK 256

// one thread per edge (u,v) with u < v: count common forward neighbours w > v
// adjacency lists hold only larger neighbours and are sorted, so each triangle u<v<w is found once
__global__ void CountTriangles(const int* rowPtr, const int* colIdx, const int* edgeSrc,
                               int E, unsigned long long* count){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= E) return;

    int u = edgeSrc[e];
    int v = colIdx[e];

    // merge-style intersection of two sorted lists
    int a = rowPtr[u], aEnd = rowPtr[u + 1];
    int b = rowPtr[v], bEnd = rowPtr[v + 1];
    unsigned long long local = 0;
    while (a < aEnd && b < bEnd){
        int x = colIdx[a];
        int y = colIdx[b];
        if (x == y){ local++; a++; b++; }
        else if (x < y) a++;
        else b++;
    }

    if (local > 0){
        atomicAdd(count, local);
    }
}

int main(){
    const int N = 2048;          // vertices
    const int P = 40;            // edge probability in units of 1/1000

    // random undirected graph, stored as forward (u < v) CSR with sorted columns
    srand(42);
    std::vector<int> rowPtr(N + 1, 0), colIdx, edgeSrc;
    for (int u = 0; u < N; u++){
        rowPtr[u] = colIdx.size();
        for (int v = u + 1; v < N; v++){
            if (rand() % 1000 < P){
                colIdx.push_back(v);
                edgeSrc.push_back(u);
            }
        }
    }
    rowPtr[N] = colIdx.size();
    int E = colIdx.size();

    // CPU reference with the same intersection rule
    unsigned long long expected = 0;
    for (int e = 0; e < E; e++){
        int u = edgeSrc[e], v = colIdx[e];
        int a = rowPtr[u], b = rowPtr[v];
        while (a < rowPtr[u + 1] && b < rowPtr[v + 1]){
            if (colIdx[a] == colIdx[b]){ expected++; a++; b++; }
            else if (colIdx[a] < colIdx[b]) a++;
            else b++;
        }
    }

    int *d_rowPtr, *d_colIdx, *d_edgeSrc;
    unsigned long long* d_count;
    cudaMalloc(&d_rowPtr, (N + 1) * sizeof(int));
    cudaMalloc(&d_colIdx, E * sizeof(int));
    cudaMalloc(&d_edgeSrc, E * sizeof(int));
    cudaMalloc(&d_count, sizeof(unsigned long long));
    cudaMemcpy(d_rowPtr, rowPtr.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_colIdx, colIdx.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edgeSrc, edgeSrc.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_count, 0, sizeof(unsigned long long));

    int grid = (E + BLOCK - 1) / BLOCK;
    CountTriangles<<<grid, BLOCK>>>(d_rowPtr, d_colIdx, d_edgeSrc, E, d_count);
    cudaDeviceSynchronize();

    unsigned long long h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    printf("vertices = %d, edges = %d\n", N, E);
    printf("triangles = %llu (expected %llu)\n", h_count, expected);

    cudaFree(d_rowPtr);
    cudaFree(d_colIdx);
    cudaFree(d_edgeSrc);
    cudaFree(d_count);
    return 0;
}
