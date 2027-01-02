#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define BLOCK 256
#define NV 1024   // vertices, small enough to keep one search in shared memory

// Brandes' algorithm: BC(v) = how many shortest paths between other pairs pass through v
// one block handles one source, its threads share the vertices of that search
__global__ void Betweenness(const int* rowPtr, const int* col, double* bc){
    __shared__ int dist[NV];
    __shared__ double sigma[NV];   // number of shortest paths from the source
    __shared__ double delta[NV];   // dependency of the source on each vertex

    int tid = threadIdx.x;
    int src = blockIdx.x;

    for (int v = tid; v < NV; v += BLOCK){
        dist[v] = (v == src) ? 0 : -1;
        sigma[v] = (v == src) ? 1.0 : 0.0;
        delta[v] = 0.0;
    }
    __syncthreads();

    // forward: BFS level by level, each new vertex pulls path counts from its parents
    int level = 0;
    while (true){
        int changed = 0;
        for (int v = tid; v < NV; v += BLOCK){
            if (dist[v] != -1) continue;
            double paths = 0.0;
            for (int e = rowPtr[v]; e < rowPtr[v + 1]; e++){
                if (dist[col[e]] == level) paths += sigma[col[e]];
            }
            if (paths > 0.0){
                sigma[v] = paths;
                dist[v] = level + 1;
                changed = 1;
            }
        }
        // barrier that also tells every thread if anyone found a new vertex
        if (!__syncthreads_or(changed)) break;
        level++;
    }

    // backward: from the deepest level up, each vertex pulls from its children
    for (int l = level - 1; l > 0; l--){
        for (int v = tid; v < NV; v += BLOCK){
            if (dist[v] != l) continue;
            double sum = 0.0;
            for (int e = rowPtr[v]; e < rowPtr[v + 1]; e++){
                int w = col[e];
                if (dist[w] == l + 1) sum += sigma[v] / sigma[w] * (1.0 + delta[w]);
            }
            delta[v] = sum;
        }
        __syncthreads();
    }

    // all blocks add into the same array; half because each pair is seen from both ends
    for (int v = tid; v < NV; v += BLOCK){
        if (delta[v] > 0.0) atomicAdd(&bc[v], 0.5 * delta[v]);
    }
}

// serial version with a queue, used as the expected result
void BetweennessCPU(const int* rowPtr, const int* col, double* bc){
    std::vector<int> dist(NV), order(NV);
    std::vector<double> sigma(NV), delta(NV);

    for (int v = 0; v < NV; v++) bc[v] = 0.0;

    for (int s = 0; s < NV; s++){
        std::fill(dist.begin(), dist.end(), -1);
        std::fill(sigma.begin(), sigma.end(), 0.0);
        std::fill(delta.begin(), delta.end(), 0.0);

        int head = 0, tail = 0;
        order[tail++] = s;
        dist[s] = 0;
        sigma[s] = 1.0;
        while (head < tail){
            int v = order[head++];
            for (int e = rowPtr[v]; e < rowPtr[v + 1]; e++){
                int w = col[e];
                if (dist[w] == -1){
                    dist[w] = dist[v] + 1;
                    order[tail++] = w;
                }
                if (dist[w] == dist[v] + 1) sigma[w] += sigma[v];
            }
        }

        // visit in reverse BFS order and push the dependency to the parents
        for (int i = tail - 1; i > 0; i--){
            int w = order[i];
            for (int e = rowPtr[w]; e < rowPtr[w + 1]; e++){
                int v = col[e];
                if (dist[v] == dist[w] - 1) delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w]);
            }
            bc[w] += 0.5 * delta[w];
        }
    }
}

int main(){
    // undirected graph: a ring (keeps it connected) plus random shortcuts
    std::vector<std::vector<int>> adj(NV);
    for (int v = 0; v < NV; v++){
        int w = (v + 1) % NV;
        adj[v].push_back(w);
        adj[w].push_back(v);
    }
    srand(42);
    for (int i = 0; i < NV / 2; i++){
        int a = rand() % NV;
        int b = rand() % NV;
        if (a == b || std::find(adj[a].begin(), adj[a].end(), b) != adj[a].end()) continue;
        adj[a].push_back(b);
        adj[b].push_back(a);
    }

    // pack into CSR
    std::vector<int> h_rowPtr(NV + 1, 0), h_col;
    for (int v = 0; v < NV; v++){
        h_col.insert(h_col.end(), adj[v].begin(), adj[v].end());
        h_rowPtr[v + 1] = (int)h_col.size();
    }

    int *d_rowPtr, *d_col;
    double* d_bc;
    cudaMalloc(&d_rowPtr, (NV + 1) * sizeof(int));
    cudaMalloc(&d_col, h_col.size() * sizeof(int));
    cudaMalloc(&d_bc, NV * sizeof(double));
    cudaMemcpy(d_rowPtr, h_rowPtr.data(), (NV + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col, h_col.data(), h_col.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_bc, 0, NV * sizeof(double));

    // one block per source vertex
    Betweenness<<<NV, BLOCK>>>(d_rowPtr, d_col, d_bc);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    std::vector<double> h_bc(NV), ref(NV);
    cudaMemcpy(h_bc.data(), d_bc, NV * sizeof(double), cudaMemcpyDeviceToHost);
    BetweennessCPU(h_rowPtr.data(), h_col.data(), ref.data());

    // the sum order differs between GPU and CPU, so compare with a small tolerance
    int wrong = 0;
    for (int v = 0; v < NV; v++){
        if (!(fabs(h_bc[v] - ref[v]) <= 1e-9 * (1.0 + ref[v]))) wrong++;
    }

    int top = (int)(std::max_element(ref.begin(), ref.end()) - ref.begin());
    printf("vertices = %d, directed edges = %d\n", NV, (int)h_col.size());
    printf("most central vertex %d: bc = %.4f (expected %.4f)\n", top, h_bc[top], ref[top]);
    printf("wrong vertices = %d (expected 0)\n", wrong);

    cudaFree(d_rowPtr);
    cudaFree(d_col);
    cudaFree(d_bc);
    return 0;
}
