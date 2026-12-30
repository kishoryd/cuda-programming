#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256
#define W 128
#define H 128
#define N (W * H)
#define TOP (N + 2)     // height meaning "cannot reach the sink"
#define SMOOTH 40       // capacity between neighbouring pixels
#define STEPS 32        // push/relabel steps per launch

// Image segmentation as a max-flow / min-cut problem (push-relabel).
// Every pixel is a node. Bright pixels are fed by the source, dark pixels
// drain into the sink, and neighbours are joined by SMOOTH edges.
// Directions: 0 left, 1 right, 2 up, 3 down, so d ^ 1 is the reverse edge.
// cap[d * N + u] is the residual capacity from u to its neighbour in direction d.

__host__ __device__ int Neighbour(int u, int d){
    if (d == 0) return u - 1;
    if (d == 1) return u + 1;
    if (d == 2) return u - W;
    return u + W;
}

// height = distance to the sink in the residual graph, one relaxation pass
__global__ void GlobalRelabel(const int* cap, const int* sink, int* height, int* changed){
    int u = threadIdx.x + blockDim.x * blockIdx.x;
    if (u >= N) return;

    const volatile int* vh = height;
    int best = vh[u];
    if (sink[u] > 0) best = 1;
    for (int d = 0; d < 4; d++){
        // border edges have zero capacity, so v is always inside the image
        if (cap[d * N + u] > 0){
            int hv = vh[Neighbour(u, d)] + 1;
            if (hv < best) best = hv;
        }
    }
    if (best < vh[u]){
        height[u] = best;
        *changed = 1;
    }
}

// lock-free push-relabel: only u lowers its own excess and outgoing capacity,
// other threads can only raise them, so the amount pushed is always available
__global__ void PushRelabel(int* cap, int* sink, int* excess, int* height, int* active){
    int u = threadIdx.x + blockDim.x * blockIdx.x;
    if (u >= N) return;

    const volatile int* vcap = cap;
    const volatile int* ve = excess;
    volatile int* vh = height;

    if (ve[u] > 0 && vh[u] < TOP) *active = 1;

    for (int step = 0; step < STEPS; step++){
        int e = ve[u];
        int h = vh[u];
        if (e <= 0 || h >= TOP) continue;

        // the sink has height 0, so drain into it first
        if (sink[u] > 0){
            int f = min(e, sink[u]);
            sink[u] -= f;
            atomicSub(&excess[u], f);
            continue;
        }

        // lowest neighbour that still has residual capacity
        int low = TOP, dir = -1;
        for (int d = 0; d < 4; d++){
            if (vcap[d * N + u] > 0){
                int hv = vh[Neighbour(u, d)];
                if (hv < low){
                    low = hv;
                    dir = d;
                }
            }
        }

        if (dir >= 0 && h > low){
            // push downhill
            int v = Neighbour(u, dir);
            int f = min(e, vcap[dir * N + u]);
            atomicSub(&cap[dir * N + u], f);
            atomicAdd(&cap[(dir ^ 1) * N + v], f);
            atomicSub(&excess[u], f);
            atomicAdd(&excess[v], f);
        } else {
            // relabel: climb just above the lowest neighbour
            vh[u] = min(low + 1, TOP);
        }
    }
}

int main(){
    size_t bytes = N * sizeof(int);

    int *h_cap, *h_source, *h_sink, *h_left, *h_height, *h_truth;
    cudaMallocHost(&h_cap, 4 * bytes);
    cudaMallocHost(&h_source, bytes);
    cudaMallocHost(&h_sink, bytes);
    cudaMallocHost(&h_left, bytes);
    cudaMallocHost(&h_height, bytes);
    cudaMallocHost(&h_truth, bytes);

    // a bright disc on a dark background, buried in noise
    srand(42);
    for (int y = 0; y < H; y++){
        for (int x = 0; x < W; x++){
            int u = y * W + x;
            int dx = x - W / 2, dy = y - H / 2;
            h_truth[u] = (dx * dx + dy * dy < 40 * 40) ? 1 : 0;
            int pixel = (h_truth[u] ? 160 : 96) + rand() % 161 - 80;

            h_source[u] = pixel > 128 ? pixel - 128 : 0;
            h_sink[u]   = pixel < 128 ? 128 - pixel : 0;

            h_cap[0 * N + u] = x > 0     ? SMOOTH : 0;
            h_cap[1 * N + u] = x < W - 1 ? SMOOTH : 0;
            h_cap[2 * N + u] = y > 0     ? SMOOTH : 0;
            h_cap[3 * N + u] = y < H - 1 ? SMOOTH : 0;
        }
    }

    int *d_cap, *d_sink, *d_excess, *d_height, *d_flag;
    cudaMalloc(&d_cap, 4 * bytes);
    cudaMalloc(&d_sink, bytes);
    cudaMalloc(&d_excess, bytes);
    cudaMalloc(&d_height, bytes);
    cudaMalloc(&d_flag, sizeof(int));
    cudaMemcpy(d_cap, h_cap, 4 * bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sink, h_sink, bytes, cudaMemcpyHostToDevice);
    // the source edges start saturated, so their capacity becomes excess
    cudaMemcpy(d_excess, h_source, bytes, cudaMemcpyHostToDevice);

    for (int u = 0; u < N; u++){
        h_left[u] = TOP;
    }

    int grid = (N + BLOCK - 1) / BLOCK;
    int rounds = 0;
    int flag = 1;
    while (true){
        // exact heights: start at TOP and relax until nothing changes
        cudaMemcpy(d_height, h_left, bytes, cudaMemcpyHostToDevice);
        flag = 1;
        while (flag){
            cudaMemset(d_flag, 0, sizeof(int));
            GlobalRelabel<<<grid, BLOCK>>>(d_cap, d_sink, d_height, d_flag);

            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess){
                printf("Kernel launch error: %s \n", cudaGetErrorString(err));
                return 1;
            }
            if (cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        }

        cudaMemset(d_flag, 0, sizeof(int));
        PushRelabel<<<grid, BLOCK>>>(d_cap, d_sink, d_excess, d_height, d_flag);
        if (cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;

        // no excess can reach the sink any more: the flow is maximal
        if (!flag) break;
        rounds++;
    }

    cudaMemcpy(h_left, d_sink, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_height, d_height, bytes, cudaMemcpyDeviceToHost);

    // flow = how much of the sink capacity was used
    // cut  = original capacity of all edges from the source side to the sink side
    // pixels that cannot reach the sink (height TOP) are on the source side
    long long flow = 0, cut = 0;
    int wrongThreshold = 0, wrongCut = 0;
    for (int u = 0; u < N; u++){
        int fg = h_height[u] >= TOP;
        flow += h_sink[u] - h_left[u];
        cut += fg ? h_sink[u] : h_source[u];
        for (int d = 0; d < 4; d++){
            if (fg && h_cap[d * N + u] > 0 && h_height[Neighbour(u, d)] < TOP){
                cut += h_cap[d * N + u];
            }
        }
        wrongThreshold += (h_source[u] > 0) != h_truth[u];
        wrongCut += fg != h_truth[u];
    }

    // max-flow min-cut theorem: the two values must be equal
    printf("push-relabel rounds = %d\n", rounds);
    printf("max flow = %lld (expected min cut %lld)\n", flow, cut);
    printf("wrong pixels = %d (expected far fewer than plain threshold: %d)\n", wrongCut, wrongThreshold);
    printf("%s\n", (flow == cut && wrongCut < wrongThreshold) ? "PASS" : "FAIL");

    cudaFreeHost(h_cap);
    cudaFreeHost(h_source);
    cudaFreeHost(h_sink);
    cudaFreeHost(h_left);
    cudaFreeHost(h_height);
    cudaFreeHost(h_truth);
    cudaFree(d_cap);
    cudaFree(d_sink);
    cudaFree(d_excess);
    cudaFree(d_height);
    cudaFree(d_flag);
    return 0;
}
