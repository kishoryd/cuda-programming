#include <cuda_runtime.h>
#include <cstdio>

#define TILE 16

// step k, part 1: divide the column below the pivot by the pivot -> column k of L
__global__ void ScaleColumn(float* A, int N, int k){
    int i = k + 1 + threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N){
        A[i * N + k] /= A[k * N + k];
    }
}

// step k, part 2: rank-1 update of the trailing (N-k-1) x (N-k-1) block
__global__ void UpdateTrailing(float* A, int N, int k){
    int col = k + 1 + threadIdx.x + blockDim.x * blockIdx.x;
    int row = k + 1 + threadIdx.y + blockDim.y * blockIdx.y;
    if (row < N && col < N){
        A[row * N + col] -= A[row * N + k] * A[k * N + col];
    }
}

int main(){
    const int N = 512;
    size_t bytes = (size_t)N * N * sizeof(float);

    // A[i][j] = min(i,j)+1 is L*U with L = unit lower of ones and U = upper of ones,
    // so in-place LU (no pivoting) should leave every entry equal to 1
    float* h_A = nullptr;
    cudaMallocHost(&h_A, bytes);
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            h_A[i * N + j] = (float)((i < j ? i : j) + 1);
        }
    }

    float* d_A;
    cudaMalloc(&d_A, bytes);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);

    // right-looking LU: one column per step, launches on the same stream run in order
    for (int k = 0; k < N - 1; k++){
        int rest = N - k - 1;
        ScaleColumn<<<(rest + 255) / 256, 256>>>(d_A, N, k);

        dim3 block(TILE, TILE);
        dim3 grid((rest + TILE - 1) / TILE, (rest + TILE - 1) / TILE);
        UpdateTrailing<<<grid, block>>>(d_A, N, k);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_A, d_A, bytes, cudaMemcpyDeviceToHost);

    // strict lower part holds L, upper part (with diagonal) holds U; all should be 1
    int bad = 0;
    double det = 1.0;
    for (int i = 0; i < N; i++){
        det *= h_A[i * N + i];
        for (int j = 0; j < N; j++){
            if (h_A[i * N + j] != 1.0f) bad++;
        }
    }
    printf("U[N-1][N-1] = %.1f (expected 1.0), det = %.1f (expected 1.0), %d of %d entries wrong\n",
           h_A[(N - 1) * N + N - 1], det, bad, N * N);

    cudaFreeHost(h_A);
    cudaFree(d_A);
    return 0;
}
