#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256

// follow parent pointers up to the root (parents always point to smaller ids)
__device__ int FindRoot(const int* parent, int x){
    while (parent[x] != x){
        x = parent[x];
    }
    return x;
}

// each edge links the root of the larger component under the root of the smaller one
__global__ void Hook(const int* eu, const int* ev, int* parent, int E, int* changed){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= E) return;

    int ru = FindRoot(parent, eu[e]);
    int rv = FindRoot(parent, ev[e]);
    if (ru != rv){
        int hi = max(ru, rv);
        int lo = min(ru, rv);
        atomicMin(&parent[hi], lo);
        *changed = 1;
    }
}

// pointer jumping: point every vertex straight at its root
__global__ void Compress(int* parent, int N){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v < N){
        parent[v] = FindRoot(parent, v);
    }
}

// count vertices that are their own root
__global__ void CountRoots(const int* parent, int N, int* count){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v < N && parent[v] == v){
        atomicAdd(count, 1);
    }
}

int main(){
    const int N = 1 << 20;
    const int K = 1000;   // vertex v belongs to component v % K

    // chain edges v -- v+K, plus random shortcut edges inside the same component
    int chainE = N - K;
    int extraE = N / 4;
    int E = chainE + extraE;

    int* h_u = (int*)malloc(E * sizeof(int));
    int* h_v = (int*)malloc(E * sizeof(int));
    int e = 0;
    for (int v = 0; v + K < N; v++){
        h_u[e] = v + K;
        h_v[e] = v;
        e++;
    }
    srand(1);
    for (int i = 0; i < extraE; i++){
        int a = rand() % N;
        int steps = rand() % ((N - 1 - a) / K + 1);
        h_u[e] = a;
        h_v[e] = a + steps * K;
        e++;
    }

    int *d_u, *d_v, *d_parent, *d_changed, *d_count;
    cudaMalloc(&d_u, E * sizeof(int));
    cudaMalloc(&d_v, E * sizeof(int));
    cudaMalloc(&d_parent, N * sizeof(int));
    cudaMalloc(&d_changed, sizeof(int));
    cudaMalloc(&d_count, sizeof(int));
    cudaMemcpy(d_u, h_u, E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, E * sizeof(int), cudaMemcpyHostToDevice);

    // every vertex starts as its own root
    int* h_parent = (int*)malloc(N * sizeof(int));
    for (int v = 0; v < N; v++){
        h_parent[v] = v;
    }
    cudaMemcpy(d_parent, h_parent, N * sizeof(int), cudaMemcpyHostToDevice);

    int gridE = (E + BLOCK - 1) / BLOCK;
    int gridN = (N + BLOCK - 1) / BLOCK;

    // hook and compress until no edge joins two different roots
    int iters = 0;
    int h_changed = 1;
    while (h_changed){
        cudaMemset(d_changed, 0, sizeof(int));
        Hook<<<gridE, BLOCK>>>(d_u, d_v, d_parent, E, d_changed);
        Compress<<<gridN, BLOCK>>>(d_parent, N);
        cudaMemcpy(&h_changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
        iters++;
    }

    cudaMemset(d_count, 0, sizeof(int));
    CountRoots<<<gridN, BLOCK>>>(d_parent, N, d_count);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    int h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_parent, d_parent, N * sizeof(int), cudaMemcpyDeviceToHost);

    // the smallest id in component c is c itself, so every label should be v % K
    int wrong = 0;
    for (int v = 0; v < N; v++){
        if (h_parent[v] != v % K) wrong++;
    }

    printf("components = %d (expected %d), iterations = %d\n", h_count, K, iters);
    printf("wrong labels = %d (expected 0)\n", wrong);

    free(h_u);
    free(h_v);
    free(h_parent);
    cudaFree(d_u);
    cudaFree(d_v);
    cudaFree(d_parent);
    cudaFree(d_changed);
    cudaFree(d_count);
    return 0;
}
