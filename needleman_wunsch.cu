#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 1024
#define MATCH 1
#define MISMATCH -1
#define GAP -1

// global alignment score matrix H of size (N+1) x (M+1)
// cells on the same anti-diagonal (i + j = d) are independent, so one block
// sweeps the diagonals in order and syncs between them (wavefront)
__global__ void NeedlemanWunsch(const char* a, const char* b, int* H, int N, int M){
    int W = M + 1;
    for (int d = 2; d <= N + M; d++){
        for (int i = threadIdx.x + 1; i <= N; i += blockDim.x){
            int j = d - i;
            if (j >= 1 && j <= M){
                int diag = H[(i - 1) * W + (j - 1)] + (a[i - 1] == b[j - 1] ? MATCH : MISMATCH);
                int up   = H[(i - 1) * W + j] + GAP;
                int left = H[i * W + (j - 1)] + GAP;
                int best = diag > up ? diag : up;
                H[i * W + j] = best > left ? best : left;
            }
        }
        __syncthreads();
    }
}

int main(){
    const int N = 2048;
    const int M = 1800;
    const char bases[4] = {'A', 'C', 'G', 'T'};

    // b is a with some substitutions and deletions, so the alignment is non-trivial
    char* h_a = (char*)malloc(N);
    char* h_b = (char*)malloc(M);
    srand(1);
    for (int i = 0; i < N; i++){
        h_a[i] = bases[rand() % 4];
    }
    int k = 0;
    for (int i = 0; i < N && k < M; i++){
        int r = rand() % 10;
        if (r == 0) continue;                       // deletion
        h_b[k++] = (r == 1) ? bases[rand() % 4] : h_a[i]; // substitution or copy
    }
    while (k < M) h_b[k++] = bases[rand() % 4];

    int W = M + 1;
    size_t hbytes = (size_t)(N + 1) * W * sizeof(int);
    int* h_H = (int*)malloc(hbytes);
    int* ref = (int*)malloc(hbytes);

    // first row and column: aligning against gaps
    for (int i = 0; i <= N; i++) h_H[i * W] = i * GAP;
    for (int j = 0; j <= M; j++) h_H[j] = j * GAP;

    char *d_a, *d_b;
    int* d_H;
    cudaMalloc(&d_a, N);
    cudaMalloc(&d_b, M);
    cudaMalloc(&d_H, hbytes);
    cudaMemcpy(d_a, h_a, N, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, M, cudaMemcpyHostToDevice);
    cudaMemcpy(d_H, h_H, hbytes, cudaMemcpyHostToDevice);

    NeedlemanWunsch<<<1, BLOCK>>>(d_a, d_b, d_H, N, M);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_H, d_H, hbytes, cudaMemcpyDeviceToHost);

    // CPU reference, row by row
    for (int i = 0; i <= N; i++) ref[i * W] = i * GAP;
    for (int j = 0; j <= M; j++) ref[j] = j * GAP;
    for (int i = 1; i <= N; i++){
        for (int j = 1; j <= M; j++){
            int diag = ref[(i - 1) * W + (j - 1)] + (h_a[i - 1] == h_b[j - 1] ? MATCH : MISMATCH);
            int up   = ref[(i - 1) * W + j] + GAP;
            int left = ref[i * W + (j - 1)] + GAP;
            int best = diag > up ? diag : up;
            ref[i * W + j] = best > left ? best : left;
        }
    }

    int wrong = 0;
    for (int i = 0; i < (N + 1) * W; i++){
        if (h_H[i] != ref[i]) wrong++;
    }

    printf("alignment score = %d (expected %d)\n", h_H[N * W + M], ref[N * W + M]);
    printf("mismatched cells = %d (expected 0)\n", wrong);

    free(h_a);
    free(h_b);
    free(h_H);
    free(ref);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_H);
    return 0;
}
