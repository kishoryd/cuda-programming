#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define BLOCK 256
#define EMPTY 0xffffffffu

// murmur3 finalizer: spreads nearby keys across the table
__device__ unsigned int Hash(unsigned int k){
    k ^= k >> 16;
    k *= 0x85ebca6b;
    k ^= k >> 13;
    k *= 0xc2b2ae35;
    k ^= k >> 16;
    return k;
}

// open addressing with linear probing; atomicCAS claims an empty slot
__global__ void Insert(unsigned int* tKeys, unsigned int* tVals, int cap,
                       const unsigned int* keys, const unsigned int* vals, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;

    unsigned int k = keys[i];
    unsigned int slot = Hash(k) & (cap - 1);
    while (true){
        unsigned int prev = atomicCAS(&tKeys[slot], EMPTY, k);
        if (prev == EMPTY || prev == k){
            tVals[slot] = vals[i];
            return;
        }
        slot = (slot + 1) & (cap - 1);
    }
}

// probe until the key or an empty slot is hit; EMPTY value means not found
__global__ void Lookup(const unsigned int* tKeys, const unsigned int* tVals, int cap,
                       const unsigned int* queries, unsigned int* out, int Q){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= Q) return;

    unsigned int k = queries[i];
    unsigned int slot = Hash(k) & (cap - 1);
    while (true){
        unsigned int cur = tKeys[slot];
        if (cur == k){ out[i] = tVals[slot]; return; }
        if (cur == EMPTY){ out[i] = EMPTY; return; }
        slot = (slot + 1) & (cap - 1);
    }
}

int main(){
    const int N = 1 << 20;        // keys inserted
    const int cap = 1 << 21;      // power of two, load factor 0.5
    const int Q = 2 * N;          // half the queries hit, half miss

    // unique keys 0..N-1 shuffled; value = 3*key + 1
    srand(42);
    std::vector<unsigned int> h_keys(N), h_vals(N);
    for (int i = 0; i < N; i++) h_keys[i] = i;
    for (int i = N - 1; i > 0; i--){
        int j = rand() % (i + 1);
        unsigned int t = h_keys[i]; h_keys[i] = h_keys[j]; h_keys[j] = t;
    }
    for (int i = 0; i < N; i++) h_vals[i] = 3 * h_keys[i] + 1;

    // queries: every inserted key plus N keys that were never inserted
    std::vector<unsigned int> h_q(Q);
    for (int i = 0; i < N; i++){
        h_q[i] = h_keys[i];
        h_q[N + i] = N + i;
    }

    unsigned int *d_tKeys, *d_tVals, *d_keys, *d_vals, *d_q, *d_out;
    cudaMalloc(&d_tKeys, cap * sizeof(unsigned int));
    cudaMalloc(&d_tVals, cap * sizeof(unsigned int));
    cudaMalloc(&d_keys, N * sizeof(unsigned int));
    cudaMalloc(&d_vals, N * sizeof(unsigned int));
    cudaMalloc(&d_q, Q * sizeof(unsigned int));
    cudaMalloc(&d_out, Q * sizeof(unsigned int));

    cudaMemset(d_tKeys, 0xff, cap * sizeof(unsigned int));   // all slots EMPTY
    cudaMemcpy(d_keys, h_keys.data(), N * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vals, h_vals.data(), N * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), Q * sizeof(unsigned int), cudaMemcpyHostToDevice);

    Insert<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_tKeys, d_tVals, cap, d_keys, d_vals, N);
    Lookup<<<(Q + BLOCK - 1) / BLOCK, BLOCK>>>(d_tKeys, d_tVals, cap, d_q, d_out, Q);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    std::vector<unsigned int> h_out(Q);
    cudaMemcpy(h_out.data(), d_out, Q * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    // hits must return 3*key+1, misses must return EMPTY
    int found = 0, missing = 0, wrong = 0;
    for (int i = 0; i < Q; i++){
        if (h_out[i] == EMPTY) missing++;
        else {
            found++;
            if (h_out[i] != 3 * h_q[i] + 1) wrong++;
        }
    }
    printf("found = %d (expected %d)\n", found, N);
    printf("missing = %d (expected %d)\n", missing, N);
    printf("wrong values = %d (expected 0)\n", wrong);

    cudaFree(d_tKeys);
    cudaFree(d_tVals);
    cudaFree(d_keys);
    cudaFree(d_vals);
    cudaFree(d_q);
    cudaFree(d_out);
    return 0;
}
