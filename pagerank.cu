#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>

#define BLOCK 256
#define DAMP 0.85f
#define ITERS 50

// pull-based PageRank: each thread gathers rank from the nodes that link to it
// in_ptr/in_idx is the CSR of incoming edges, out_deg is the out-degree of each node
__global__ void PageRankStep(const int* in_ptr, const int* in_idx, const int* out_deg,
                             const float* r_old, float* r_new, int N){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v < N){
        float sum = 0.0f;
        for (int e = in_ptr[v]; e < in_ptr[v + 1]; e++){
            int u = in_idx[e];
            sum += r_old[u] / out_deg[u];
        }
        r_new[v] = (1.0f - DAMP) / N + DAMP * sum;
    }
}

int main(){
    const int N = 1 << 16;

    // node i links to i+1 and to (7i+3) mod N (if that is a different node)
    std::vector<int> src, dst;
    std::vector<int> out_deg(N, 0);
    for (int i = 0; i < N; i++){
        int a = (i + 1) % N;
        int b = (int)((7LL * i + 3) % N);
        src.push_back(i); dst.push_back(a); out_deg[i]++;
        if (b != a && b != i){
            src.push_back(i); dst.push_back(b); out_deg[i]++;
        }
    }
    int E = (int)src.size();

    // build incoming-edge CSR by counting
    std::vector<int> in_ptr(N + 1, 0), in_idx(E);
    for (int e = 0; e < E; e++) in_ptr[dst[e] + 1]++;
    for (int v = 0; v < N; v++) in_ptr[v + 1] += in_ptr[v];
    std::vector<int> fill(in_ptr.begin(), in_ptr.end() - 1);
    for (int e = 0; e < E; e++) in_idx[fill[dst[e]]++] = src[e];

    float* h_r = nullptr;
    cudaMallocHost(&h_r, N * sizeof(float));
    for (int i = 0; i < N; i++) h_r[i] = 1.0f / N;

    int *d_ptr, *d_idx, *d_deg;
    float *d_r0, *d_r1;
    cudaMalloc(&d_ptr, (N + 1) * sizeof(int));
    cudaMalloc(&d_idx, E * sizeof(int));
    cudaMalloc(&d_deg, N * sizeof(int));
    cudaMalloc(&d_r0, N * sizeof(float));
    cudaMalloc(&d_r1, N * sizeof(float));
    cudaMemcpy(d_ptr, in_ptr.data(), (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, in_idx.data(), E * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_deg, out_deg.data(), N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_r0, h_r, N * sizeof(float), cudaMemcpyHostToDevice);

    // power iteration, ping-pong between two rank buffers
    int grid = (N + BLOCK - 1) / BLOCK;
    for (int it = 0; it < ITERS; it++){
        PageRankStep<<<grid, BLOCK>>>(d_ptr, d_idx, d_deg, d_r0, d_r1, N);
        float* t = d_r0; d_r0 = d_r1; d_r1 = t;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_r, d_r0, N * sizeof(float), cudaMemcpyDeviceToHost);

    // CPU reference with the same iteration count
    std::vector<float> c0(N, 1.0f / N), c1(N);
    for (int it = 0; it < ITERS; it++){
        for (int v = 0; v < N; v++){
            float sum = 0.0f;
            for (int e = in_ptr[v]; e < in_ptr[v + 1]; e++){
                int u = in_idx[e];
                sum += c0[u] / out_deg[u];
            }
            c1[v] = (1.0f - DAMP) / N + DAMP * sum;
        }
        c0.swap(c1);
    }

    double total = 0.0;
    float max_diff = 0.0f;
    int best = 0;
    for (int v = 0; v < N; v++){
        total += h_r[v];
        max_diff = fmaxf(max_diff, fabsf(h_r[v] - c0[v]));
        if (h_r[v] > h_r[best]) best = v;
    }

    printf("top node %d rank = %e (expected %e)\n", best, h_r[best], c0[best]);
    printf("rank sum = %.6f (expected 1.000000)\n", total);
    printf("max |gpu - cpu| = %e (expected ~0)\n", max_diff);

    cudaFreeHost(h_r);
    cudaFree(d_ptr);
    cudaFree(d_idx);
    cudaFree(d_deg);
    cudaFree(d_r0);
    cudaFree(d_r1);
    return 0;
}
