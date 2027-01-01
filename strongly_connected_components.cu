#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#define BLOCK 256

// Strongly connected components of a directed graph (trim + coloring).
// Each round:
//   1. trim:     a vertex with no live in-edge or no live out-edge is its own SCC
//   2. color:    push the largest vertex id forward along edges until stable
//   3. backward: from each root (color[v] == v) walk edges in reverse inside its color
//   4. everything reached backward is the SCC of that root, remove it
// scc[v] < 0 means v is still live. The final label is the largest id in the SCC.

// mark which live vertices have a live in-edge and a live out-edge
__global__ void FindDegrees(const int* src, const int* dst, const int* scc,
                            int* hasIn, int* hasOut, int E){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= E) return;

    int u = src[e];
    int v = dst[e];
    if (u != v && scc[u] < 0 && scc[v] < 0){
        hasOut[u] = 1;
        hasIn[v] = 1;
    }
}

__global__ void Trim(int* scc, const int* hasIn, const int* hasOut, int* changed, int V){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v >= V) return;

    if (scc[v] < 0 && (!hasIn[v] || !hasOut[v])){
        scc[v] = v;
        *changed = 1;
    }
}

__global__ void InitColor(int* color, int V){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v < V) color[v] = v;
}

// color[v] becomes the largest live id that can reach v
__global__ void PushColor(const int* src, const int* dst, const int* scc,
                          int* color, int* changed, int E){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= E) return;

    int u = src[e];
    int v = dst[e];
    if (scc[u] >= 0 || scc[v] >= 0) return;

    int c = color[u];
    if (c > color[v]){
        atomicMax(&color[v], c);
        *changed = 1;
    }
}

__global__ void InitMark(const int* scc, const int* color, int* mark, int V){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v < V) mark[v] = (scc[v] < 0 && color[v] == v) ? 1 : 0;
}

// u can reach the root if it has an edge to a marked vertex of the same color
__global__ void PullMark(const int* src, const int* dst, const int* scc, const int* color,
                         int* mark, int* changed, int E){
    int e = threadIdx.x + blockDim.x * blockIdx.x;
    if (e >= E) return;

    int u = src[e];
    int v = dst[e];
    if (scc[u] >= 0 || scc[v] >= 0) return;

    if (color[u] == color[v] && mark[v] && !mark[u]){
        mark[u] = 1;
        *changed = 1;
    }
}

// store the finished SCCs and count the vertices that are still live
__global__ void Commit(int* scc, const int* color, const int* mark, int* live, int V){
    int v = threadIdx.x + blockDim.x * blockIdx.x;
    if (v >= V || scc[v] >= 0) return;

    if (mark[v]) scc[v] = color[v];
    else         atomicAdd(live, 1);
}

int main(){
    const int K = 2000;       // number of planted SCCs
    const int MAX_SIZE = 32;  // largest planted SCC
    srand(42);

    // component k owns the slots start[k] .. start[k+1]-1
    std::vector<int> start(K + 1, 0);
    for (int k = 0; k < K; k++){
        start[k + 1] = start[k] + 1 + rand() % MAX_SIZE;
    }
    const int V = start[K];

    // shuffle the vertex ids so that labels say nothing about the structure
    std::vector<int> id(V);
    for (int i = 0; i < V; i++) id[i] = i;
    for (int i = V - 1; i > 0; i--) std::swap(id[i], id[rand() % (i + 1)]);

    std::vector<int> src, dst, expected(V);
    for (int k = 0; k < K; k++){
        int size = start[k + 1] - start[k];
        int largest = 0;
        for (int i = 0; i < size; i++){
            int v = id[start[k] + i];
            if (v > largest) largest = v;
            // a cycle makes the component strongly connected
            if (size > 1){
                src.push_back(v);
                dst.push_back(id[start[k] + (i + 1) % size]);
            }
        }
        for (int i = 0; i < size; i++) expected[id[start[k] + i]] = largest;
    }
    // edges between components only go from lower k to higher k, so no SCCs merge
    for (int i = 0; i < 2 * V; i++){
        int a = rand() % K;
        int b = rand() % K;
        if (a == b) continue;
        if (a > b) std::swap(a, b);
        src.push_back(id[start[a] + rand() % (start[a + 1] - start[a])]);
        dst.push_back(id[start[b] + rand() % (start[b + 1] - start[b])]);
    }
    const int E = (int)src.size();

    size_t vbytes = V * sizeof(int);
    size_t ebytes = E * sizeof(int);

    int *d_src, *d_dst, *d_scc, *d_color, *d_mark, *d_in, *d_out, *d_flag;
    cudaMalloc(&d_src, ebytes);
    cudaMalloc(&d_dst, ebytes);
    cudaMalloc(&d_scc, vbytes);
    cudaMalloc(&d_color, vbytes);
    cudaMalloc(&d_mark, vbytes);
    cudaMalloc(&d_in, vbytes);
    cudaMalloc(&d_out, vbytes);
    cudaMalloc(&d_flag, sizeof(int));
    cudaMemcpy(d_src, src.data(), ebytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst, dst.data(), ebytes, cudaMemcpyHostToDevice);
    cudaMemset(d_scc, 0xFF, vbytes);   // all -1: every vertex is live

    int vgrid = (V + BLOCK - 1) / BLOCK;
    int egrid = (E + BLOCK - 1) / BLOCK;

    int live = V;
    int rounds = 0;
    while (live > 0){
        int changed = 1;

        // removing one vertex can expose another, so trim until nothing changes
        while (changed){
            cudaMemset(d_flag, 0, sizeof(int));
            cudaMemset(d_in, 0, vbytes);
            cudaMemset(d_out, 0, vbytes);
            FindDegrees<<<egrid, BLOCK>>>(d_src, d_dst, d_scc, d_in, d_out, E);
            Trim<<<vgrid, BLOCK>>>(d_scc, d_in, d_out, d_flag, V);
            cudaMemcpy(&changed, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
        }

        InitColor<<<vgrid, BLOCK>>>(d_color, V);
        changed = 1;
        while (changed){
            cudaMemset(d_flag, 0, sizeof(int));
            PushColor<<<egrid, BLOCK>>>(d_src, d_dst, d_scc, d_color, d_flag, E);
            cudaMemcpy(&changed, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
        }

        InitMark<<<vgrid, BLOCK>>>(d_scc, d_color, d_mark, V);
        changed = 1;
        while (changed){
            cudaMemset(d_flag, 0, sizeof(int));
            PullMark<<<egrid, BLOCK>>>(d_src, d_dst, d_scc, d_color, d_mark, d_flag, E);
            cudaMemcpy(&changed, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
        }

        cudaMemset(d_flag, 0, sizeof(int));
        Commit<<<vgrid, BLOCK>>>(d_scc, d_color, d_mark, d_flag, V);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }
        cudaMemcpy(&live, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
        rounds++;
    }

    std::vector<int> scc(V);
    cudaMemcpy(scc.data(), d_scc, vbytes, cudaMemcpyDeviceToHost);

    // each SCC has exactly one vertex labelled with its own id
    int count = 0;
    int wrong = 0;
    for (int v = 0; v < V; v++){
        if (scc[v] == v) count++;
        if (scc[v] != expected[v]) wrong++;
    }
    printf("vertices = %d, edges = %d, rounds = %d\n", V, E, rounds);
    printf("SCC count = %d (expected %d)\n", count, K);
    printf("wrong labels = %d (expected 0)\n", wrong);

    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_scc);
    cudaFree(d_color);
    cudaFree(d_mark);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_flag);
    return 0;
}
