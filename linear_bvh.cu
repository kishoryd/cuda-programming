#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256
#define STACK 64

// Linear BVH over 3D points: sort by Morton code, build the whole tree in
// parallel (Karras 2012), fit boxes bottom-up, then count neighbors in a radius.
// nodes 0..N-2 are internal (0 is the root), nodes N-1..2N-2 are the leaves

struct Box{
    int lo[3];
    int hi[3];
};

// spread 10 bits so there are two zero bits between each
__device__ unsigned int spreadBits(unsigned int v){
    v = (v | (v << 16)) & 0x030000FF;
    v = (v | (v << 8))  & 0x0300F00F;
    v = (v | (v << 4))  & 0x030C30C3;
    v = (v | (v << 2))  & 0x09249249;
    return v;
}

__global__ void MortonCodes(const int3* pts, unsigned int* codes, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N){
        codes[i] = (spreadBits(pts[i].x) << 2) | (spreadBits(pts[i].y) << 1) | spreadBits(pts[i].z);
    }
}

// length of the common prefix of keys i and j, the index breaks ties
__device__ int prefixLen(const unsigned int* codes, int i, int j, int N){
    if (j < 0 || j >= N) return -1;
    if (codes[i] == codes[j]) return 32 + __clz(i ^ j);
    return __clz(codes[i] ^ codes[j]);
}

// each internal node finds its key range and split point on its own
__global__ void BuildTree(const unsigned int* codes, int* left, int* right, int* parent, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N - 1) return;

    // the range grows toward the neighbor with the longer common prefix
    int d = (prefixLen(codes, i, i + 1, N) > prefixLen(codes, i, i - 1, N)) ? 1 : -1;
    int minLen = prefixLen(codes, i, i - d, N);

    // upper bound on the range length, then binary search for the other end
    int maxL = 2;
    while (prefixLen(codes, i, i + maxL * d, N) > minLen){
        maxL *= 2;
    }
    int len = 0;
    for (int t = maxL / 2; t > 0; t /= 2){
        if (prefixLen(codes, i, i + (len + t) * d, N) > minLen){
            len += t;
        }
    }
    int j = i + len * d;

    // binary search for the split: last key sharing more than the node prefix
    int nodeLen = prefixLen(codes, i, j, N);
    int s = 0;
    int t = len;
    do {
        t = (t + 1) / 2;
        if (prefixLen(codes, i, i + (s + t) * d, N) > nodeLen){
            s += t;
        }
    } while (t > 1);
    int split = i + s * d + min(d, 0);

    // a child covering a single key is a leaf
    int l = (min(i, j) == split) ? N - 1 + split : split;
    int r = (max(i, j) == split + 1) ? N - 1 + split + 1 : split + 1;
    left[i] = l;
    right[i] = r;
    parent[l] = i;
    parent[r] = i;
    if (i == 0){
        parent[0] = -1;
    }
}

// climb from every leaf, the second child to arrive at a node merges the boxes
// volatile: the sibling box may have been written by a thread in another block
__global__ void FitBoxes(const int3* pts, const int* left, const int* right, const int* parent,
                         volatile Box* boxes, int* visits, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;

    int node = N - 1 + i;
    int p[3] = {pts[i].x, pts[i].y, pts[i].z};
    for (int k = 0; k < 3; k++){
        boxes[node].lo[k] = p[k];
        boxes[node].hi[k] = p[k];
    }

    node = parent[node];
    while (node != -1){
        // make our box visible before announcing the visit
        __threadfence();
        if (atomicAdd(&visits[node], 1) == 0) return;
        __threadfence();

        int l = left[node];
        int r = right[node];
        for (int k = 0; k < 3; k++){
            int lo1 = boxes[l].lo[k], lo2 = boxes[r].lo[k];
            int hi1 = boxes[l].hi[k], hi2 = boxes[r].hi[k];
            boxes[node].lo[k] = min(lo1, lo2);
            boxes[node].hi[k] = max(hi1, hi2);
        }
        node = parent[node];
    }
}

// squared distance from a point to a box, 0 if the point is inside
__device__ int boxDist2(int3 p, const Box& b){
    int dx = max(max(b.lo[0] - p.x, p.x - b.hi[0]), 0);
    int dy = max(max(b.lo[1] - p.y, p.y - b.hi[1]), 0);
    int dz = max(max(b.lo[2] - p.z, p.z - b.hi[2]), 0);
    return dx * dx + dy * dy + dz * dz;
}

// walk the tree with a small stack, skipping boxes outside the radius
__global__ void CountNeighbors(const int3* pts, const int* left, const int* right,
                               const Box* boxes, int* counts, int radius, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;

    int3 p = pts[i];
    int stack[STACK];
    int top = 0;
    int count = 0;
    stack[top++] = 0;

    while (top > 0){
        int node = stack[--top];
        if (boxDist2(p, boxes[node]) > radius * radius) continue;
        if (node >= N - 1){
            count++;    // a leaf box is the point itself
        } else {
            stack[top++] = left[node];
            stack[top++] = right[node];
        }
    }
    counts[i] = count;
}

int main(){
    const int N = 1 << 14;
    const int radius = 64;

    int3* h_pts = nullptr;
    int* h_counts = nullptr;
    cudaMallocHost(&h_pts, N * sizeof(int3));
    cudaMallocHost(&h_counts, N * sizeof(int));

    // integer coordinates in [0, 1024) keep every distance exact
    srand(42);
    for (int i = 0; i < N; i++){
        h_pts[i].x = rand() % 1024;
        h_pts[i].y = rand() % 1024;
        h_pts[i].z = rand() % 1024;
    }

    int3* d_pts;
    unsigned int* d_codes;
    int *d_left, *d_right, *d_parent, *d_visits, *d_counts;
    Box* d_boxes;
    cudaMalloc(&d_pts, N * sizeof(int3));
    cudaMalloc(&d_codes, N * sizeof(unsigned int));
    cudaMalloc(&d_left, (N - 1) * sizeof(int));
    cudaMalloc(&d_right, (N - 1) * sizeof(int));
    cudaMalloc(&d_parent, (2 * N - 1) * sizeof(int));
    cudaMalloc(&d_visits, (N - 1) * sizeof(int));
    cudaMalloc(&d_counts, N * sizeof(int));
    cudaMalloc(&d_boxes, (2 * N - 1) * sizeof(Box));
    cudaMemcpy(d_pts, h_pts, N * sizeof(int3), cudaMemcpyHostToDevice);
    cudaMemset(d_visits, 0, (N - 1) * sizeof(int));

    int grid = (N + BLOCK - 1) / BLOCK;
    MortonCodes<<<grid, BLOCK>>>(d_pts, d_codes, N);

    // order the points along the Morton curve
    thrust::device_ptr<unsigned int> keys(d_codes);
    thrust::device_ptr<int3> vals(d_pts);
    thrust::sort_by_key(keys, keys + N, vals);

    BuildTree<<<grid, BLOCK>>>(d_codes, d_left, d_right, d_parent, N);
    FitBoxes<<<grid, BLOCK>>>(d_pts, d_left, d_right, d_parent, d_boxes, d_visits, N);
    CountNeighbors<<<grid, BLOCK>>>(d_pts, d_left, d_right, d_boxes, d_counts, radius, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    // copy the sorted points back so they line up with the counts
    cudaMemcpy(h_pts, d_pts, N * sizeof(int3), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_counts, d_counts, N * sizeof(int), cudaMemcpyDeviceToHost);

    // brute force check on the CPU, each point counts itself too
    long long total = 0, expected = 0;
    int wrong = 0;
    for (int i = 0; i < N; i++){
        int count = 0;
        for (int j = 0; j < N; j++){
            int dx = h_pts[i].x - h_pts[j].x;
            int dy = h_pts[i].y - h_pts[j].y;
            int dz = h_pts[i].z - h_pts[j].z;
            if (dx * dx + dy * dy + dz * dz <= radius * radius) count++;
        }
        total += h_counts[i];
        expected += count;
        if (h_counts[i] != count) wrong++;
    }
    printf("neighbor pairs = %lld (expected %lld)\n", total, expected);
    printf("wrong counts = %d (expected 0)\n", wrong);

    cudaFreeHost(h_pts);
    cudaFreeHost(h_counts);
    cudaFree(d_pts);
    cudaFree(d_codes);
    cudaFree(d_left);
    cudaFree(d_right);
    cudaFree(d_parent);
    cudaFree(d_visits);
    cudaFree(d_counts);
    cudaFree(d_boxes);
    return 0;
}
