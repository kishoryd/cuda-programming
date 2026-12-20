#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define BLOCK 256
#define NONE 0xffffffffffffffffULL

// reset each component's cheapest-edge slot
__global__ void ResetBest(unsigned long long* best, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N) best[i] = NONE;
}

// every edge offers itself to both endpoint components; key = (weight, edge id) so ties break uniquely
__global__ void FindCheapest(const int* eu, const int* ev, const int* ew, const int* comp,
                             unsigned long long* best, int M){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= M) return;
    int cu = comp[eu[e]];
    int cv = comp[ev[e]];
    if (cu == cv) return;
    unsigned long long key = ((unsigned long long)ew[e] << 32) | (unsigned int)e;
    atomicMin(&best[cu], key);
    atomicMin(&best[cv], key);
}

// each root hooks onto the component across its cheapest edge
// two roots that picked the same edge form a 2-cycle: the smaller id stays root, edge counted once
__global__ void Hook(const int* eu, const int* ev, const int* ew, const int* comp,
                     const unsigned long long* best, int* next,
                     unsigned long long* total, int* added, int N){
    int c = threadIdx.x + blockDim.x * blockIdx.x;
    if (c >= N || comp[c] != c || best[c] == NONE) return;

    int e = (int)(best[c] & 0xffffffffULL);
    int cu = comp[eu[e]];
    int other = (cu == c) ? comp[ev[e]] : cu;
    bool mutual = (best[other] == best[c]);

    if (mutual && c < other){
        next[c] = c;
    } else {
        next[c] = other;
    }
    if (!mutual || c < other){
        atomicAdd(total, (unsigned long long)ew[e]);
        atomicAdd(added, 1);
    }
}

// pointer jumping: follow next[] until reaching a self-pointing root
__global__ void Compress(int* next, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;
    int p = next[i];
    while (next[p] != p) p = next[p];
    next[i] = p;
}

// cpu reference: kruskal with union-find
int Find(std::vector<int>& p, int x){
    while (p[x] != x){
        p[x] = p[p[x]];
        x = p[x];
    }
    return x;
}

int main(){
    const int N = 1 << 16;
    const int M = 4 * N;

    // ring keeps the graph connected, the rest are random edges
    std::vector<int> h_u(M), h_v(M), h_w(M);
    srand(42);
    for (int e = 0; e < M; e++){
        if (e < N){
            h_u[e] = e;
            h_v[e] = (e + 1) % N;
        } else {
            h_u[e] = rand() % N;
            h_v[e] = rand() % N;
        }
        h_w[e] = 1 + rand() % 1000;
    }

    std::vector<int> h_comp(N);
    for (int i = 0; i < N; i++) h_comp[i] = i;

    int *d_u, *d_v, *d_w, *d_comp, *d_next, *d_added;
    unsigned long long *d_best, *d_total;
    cudaMalloc(&d_u, M * sizeof(int));
    cudaMalloc(&d_v, M * sizeof(int));
    cudaMalloc(&d_w, M * sizeof(int));
    cudaMalloc(&d_comp, N * sizeof(int));
    cudaMalloc(&d_next, N * sizeof(int));
    cudaMalloc(&d_added, sizeof(int));
    cudaMalloc(&d_best, N * sizeof(unsigned long long));
    cudaMalloc(&d_total, sizeof(unsigned long long));

    cudaMemcpy(d_u, h_u.data(), M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, h_comp.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_total, 0, sizeof(unsigned long long));

    int gridN = (N + BLOCK - 1) / BLOCK;
    int gridM = (M + BLOCK - 1) / BLOCK;

    // each round at least halves the number of components
    int rounds = 0;
    int mstEdges = 0;
    while (true){
        cudaMemset(d_added, 0, sizeof(int));
        cudaMemcpy(d_next, d_comp, N * sizeof(int), cudaMemcpyDeviceToDevice);

        ResetBest<<<gridN, BLOCK>>>(d_best, N);
        FindCheapest<<<gridM, BLOCK>>>(d_u, d_v, d_w, d_comp, d_best, M);
        Hook<<<gridN, BLOCK>>>(d_u, d_v, d_w, d_comp, d_best, d_next, d_total, d_added, N);
        Compress<<<gridN, BLOCK>>>(d_next, N);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }

        int h_added = 0;
        cudaMemcpy(&h_added, d_added, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_added == 0) break;
        mstEdges += h_added;
        rounds++;
        cudaMemcpy(d_comp, d_next, N * sizeof(int), cudaMemcpyDeviceToDevice);
    }

    unsigned long long h_total = 0;
    cudaMemcpy(&h_total, d_total, sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    // kruskal on the cpu, sorting by the same (weight, edge id) key
    std::vector<int> order(M);
    for (int e = 0; e < M; e++) order[e] = e;
    std::sort(order.begin(), order.end(), [&](int a, int b){
        return h_w[a] != h_w[b] ? h_w[a] < h_w[b] : a < b;
    });
    std::vector<int> parent(N);
    for (int i = 0; i < N; i++) parent[i] = i;
    unsigned long long expected = 0;
    int expectedEdges = 0;
    for (int k = 0; k < M; k++){
        int e = order[k];
        int a = Find(parent, h_u[e]);
        int b = Find(parent, h_v[e]);
        if (a != b){
            parent[a] = b;
            expected += h_w[e];
            expectedEdges++;
        }
    }

    printf("rounds = %d\n", rounds);
    printf("mst edges = %d (expected %d)\n", mstEdges, expectedEdges);
    printf("mst weight = %llu (expected %llu)\n", h_total, expected);

    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_w);
    cudaFree(d_comp);
    cudaFree(d_next);
    cudaFree(d_added);
    cudaFree(d_best);
    cudaFree(d_total);
    return 0;
}
