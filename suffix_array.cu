#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <cstdio>
#include <cstdlib>

// Suffix array by prefix doubling, then parallel substring search with it.
// sa[j] = start of the j-th smallest suffix of the text.
// If all suffixes are ranked by their first k characters, then the pair
// (rank[i], rank[i+k]) ranks suffix i by its first 2k characters, so each
// round is one radix sort and the sorted length doubles.

#define BLOCK 256
#define M 8                       // pattern length
#define PATTERNS (1 << (2 * M))   // every possible pattern over 4 letters

typedef unsigned long long ull;

// pack both ranks into one 64-bit key; 0 = past the end, which sorts first
__global__ void MakeKeys(const int* rank, ull* key, int* sa, int k, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < N){
        unsigned int second = (i + k < N) ? rank[i + k] + 1 : 0;
        key[i] = ((ull)rank[i] << 32) | second;
        sa[i] = i;
    }
}

// 1 where a sorted key differs from the one before it
__global__ void MarkHeads(const ull* key, int* head, int N){
    int j = threadIdx.x + blockDim.x * blockIdx.x;

    if (j < N){
        head[j] = (j > 0 && key[j] != key[j - 1]) ? 1 : 0;
    }
}

// send the new ranks from sorted order back to text order
__global__ void ScatterRanks(const int* sa, const int* sorted_rank, int* rank, int N){
    int j = threadIdx.x + blockDim.x * blockIdx.x;

    if (j < N){
        rank[sa[j]] = sorted_rank[j];
    }
}

// compare the suffix at pos with pattern p, 2 bits per letter, first letter on top
__device__ int Compare(const char* text, int pos, int p, int N){
    for (int m = 0; m < M; m++){
        if (pos + m >= N) return -1;      // suffix ran out, so it is smaller
        int a = text[pos + m];
        int b = (p >> (2 * (M - 1 - m))) & 3;
        if (a != b) return a < b ? -1 : 1;
    }
    return 0;
}

// suffixes starting with p are contiguous in sa, two binary searches find the range
__global__ void CountMatches(const char* text, const int* sa, int* count, int N){
    int p = threadIdx.x + blockDim.x * blockIdx.x;

    if (p < PATTERNS){
        // first suffix >= p
        int lo = 0, hi = N;
        while (lo < hi){
            int mid = lo + (hi - lo) / 2;
            if (Compare(text, sa[mid], p, N) < 0) lo = mid + 1;
            else hi = mid;
        }
        int first = lo;

        // first suffix past the ones that start with p
        hi = N;
        while (lo < hi){
            int mid = lo + (hi - lo) / 2;
            if (Compare(text, sa[mid], p, N) <= 0) lo = mid + 1;
            else hi = mid;
        }
        count[p] = lo - first;
    }
}

int main(){
    const int N = 1 << 20;
    const int REPEAT = 5000;
    int grid = (N + BLOCK - 1) / BLOCK;

    char* h_text = nullptr;
    int *h_rank = nullptr, *h_sa = nullptr, *h_count = nullptr;
    cudaMallocHost(&h_text, N);
    cudaMallocHost(&h_rank, N * sizeof(int));
    cudaMallocHost(&h_sa, N * sizeof(int));
    cudaMallocHost(&h_count, PATTERNS * sizeof(int));

    // random text over the letters 0..3, like DNA
    srand(42);
    for (int i = 0; i < N; i++){
        h_text[i] = (char)((rand() >> 8) & 3);
    }
    // plant a long repeat so that short prefixes cannot separate all suffixes
    for (int i = 0; i < REPEAT; i++){
        h_text[600000 + i] = h_text[100000 + i];
    }
    // the first ranking is by one character
    for (int i = 0; i < N; i++){
        h_rank[i] = h_text[i];
    }

    char* d_text;
    int *d_rank, *d_sa, *d_head, *d_count;
    ull* d_key;
    cudaMalloc(&d_text, N);
    cudaMalloc(&d_rank, N * sizeof(int));
    cudaMalloc(&d_sa, N * sizeof(int));
    cudaMalloc(&d_head, N * sizeof(int));
    cudaMalloc(&d_count, PATTERNS * sizeof(int));
    cudaMalloc(&d_key, N * sizeof(ull));
    cudaMemcpy(d_text, h_text, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rank, h_rank, N * sizeof(int), cudaMemcpyHostToDevice);

    int sorted_len = 1;
    int distinct = 0;
    while (distinct < N){
        MakeKeys<<<grid, BLOCK>>>(d_rank, d_key, d_sa, sorted_len, N);
        thrust::sort_by_key(thrust::device, d_key, d_key + N, d_sa);

        // running count of heads = dense rank, equal keys share a rank
        MarkHeads<<<grid, BLOCK>>>(d_key, d_head, N);
        thrust::inclusive_scan(thrust::device, d_head, d_head + N, d_head);
        ScatterRanks<<<grid, BLOCK>>>(d_sa, d_head, d_rank, N);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }

        // done once every suffix has its own rank
        cudaMemcpy(&distinct, d_head + N - 1, sizeof(int), cudaMemcpyDeviceToHost);
        distinct++;
        sorted_len *= 2;
        printf("sorted by %4d characters: %7d distinct ranks\n", sorted_len, distinct);
    }

    // the planted repeat needs the first power of two above its length
    int expected_len = 1;
    while (expected_len <= REPEAT) expected_len *= 2;
    printf("final prefix length = %d (expected %d)\n", sorted_len, expected_len);

    CountMatches<<<(PATTERNS + BLOCK - 1) / BLOCK, BLOCK>>>(d_text, d_sa, d_count, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_sa, d_sa, N * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_count, d_count, PATTERNS * sizeof(int), cudaMemcpyDeviceToHost);

    // check 1: sa is a permutation, so its inverse fills every slot once
    int bad_perm = 0;
    for (int i = 0; i < N; i++) h_rank[i] = -1;
    for (int j = 0; j < N; j++){
        int s = h_sa[j];
        if (s < 0 || s >= N || h_rank[s] != -1) bad_perm++;
        else h_rank[s] = j;
    }
    printf("permutation errors = %d (expected 0)\n", bad_perm);
    if (bad_perm > 0) return 1;

    // check 2: neighbors are in order. Compare the first letters, and on a tie
    // the rest of both suffixes, whose order the inverse already gives
    int bad_order = 0;
    for (int j = 1; j < N; j++){
        int a = h_sa[j - 1], b = h_sa[j];
        int rest_a = (a + 1 < N) ? h_rank[a + 1] : -1;
        int rest_b = (b + 1 < N) ? h_rank[b + 1] : -1;
        bool ok = h_text[a] < h_text[b] || (h_text[a] == h_text[b] && rest_a < rest_b);
        if (!ok) bad_order++;
    }
    printf("order errors = %d (expected 0)\n", bad_order);

    // check 3: count every pattern by sliding a window over the text
    int* expected = new int[PATTERNS]();
    int window = 0;
    for (int i = 0; i < N; i++){
        window = ((window << 2) | h_text[i]) & (PATTERNS - 1);
        if (i >= M - 1) expected[window]++;
    }
    int bad_count = 0;
    long long total = 0;
    for (int p = 0; p < PATTERNS; p++){
        if (h_count[p] != expected[p]) bad_count++;
        total += h_count[p];
    }
    printf("total matches = %lld (expected %d)\n", total, N - M + 1);
    printf("wrong pattern counts = %d (expected 0)\n", bad_count);

    delete[] expected;
    cudaFreeHost(h_text);
    cudaFreeHost(h_rank);
    cudaFreeHost(h_sa);
    cudaFreeHost(h_count);
    cudaFree(d_text);
    cudaFree(d_rank);
    cudaFree(d_sa);
    cudaFree(d_head);
    cudaFree(d_count);
    cudaFree(d_key);
    return 0;
}
