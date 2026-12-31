#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define BLOCK 256
#define MAX_DEPS 4

// Solve L * x = b where L is sparse, lower triangular and stored in CSR.
// Row i needs x[j] for every off-diagonal column j, so rows are not independent.
// level[i] = length of the longest dependency chain below row i.
// Rows in the same level never depend on each other and can be solved in parallel.

// one relaxation pass: level[i] = 1 + max(level of the rows it depends on)
// levels only grow, so reading a neighbour's old value just costs another pass
__global__ void RelaxLevels(const int* rowPtr, const int* col, int* level, int* changed, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i >= N) return;

    int best = 0;
    // the diagonal is the last entry of each row, skip it
    for (int k = rowPtr[i]; k < rowPtr[i + 1] - 1; k++){
        int l = level[col[k]] + 1;
        if (l > best) best = l;
    }

    if (best > level[i]){
        level[i] = best;
        *changed = 1;
    }
}

// solve all rows of one level, everything they need was solved in earlier levels
__global__ void SolveLevel(const int* rowPtr, const int* col, const float* val,
                           const float* b, float* x, const int* rows, int count){
    int t = threadIdx.x + blockDim.x * blockIdx.x;
    if (t >= count) return;

    int i = rows[t];
    int diag = rowPtr[i + 1] - 1;

    float sum = b[i];
    for (int k = rowPtr[i]; k < diag; k++){
        sum -= val[k] * x[col[k]];
    }
    x[i] = sum / val[diag];
}

int main(){
    const int N = 1 << 16;
    const int maxNnz = N * (MAX_DEPS + 1);

    int *h_rowPtr, *h_col, *h_level, *h_rows;
    float *h_val, *h_b, *h_x;
    cudaMallocHost(&h_rowPtr, (N + 1) * sizeof(int));
    cudaMallocHost(&h_col, maxNnz * sizeof(int));
    cudaMallocHost(&h_val, maxNnz * sizeof(float));
    cudaMallocHost(&h_level, N * sizeof(int));
    cudaMallocHost(&h_rows, N * sizeof(int));
    cudaMallocHost(&h_b, N * sizeof(float));
    cudaMallocHost(&h_x, N * sizeof(float));

    // random matrix: up to MAX_DEPS off-diagonals per row, diagonal = 4
    // b is built from the known solution x[i] = i % 10 + 1
    // all values are small integers, so the float result is exact
    srand(42);
    int nnz = 0;
    int* refLevel = new int[N];
    int refLevels = 0;
    for (int i = 0; i < N; i++){
        h_rowPtr[i] = nnz;
        refLevel[i] = 0;
        float rhs = 0.0f;

        int deps = rand() % (MAX_DEPS + 1);
        for (int d = 0; d < deps && i > 0; d++){
            int j = rand() % i;

            bool seen = false;
            for (int k = h_rowPtr[i]; k < nnz; k++){
                if (h_col[k] == j) seen = true;
            }
            if (seen) continue;

            h_col[nnz] = j;
            h_val[nnz] = (float)(rand() % 3 + 1);
            rhs += h_val[nnz] * (j % 10 + 1);
            nnz++;

            // sequential levels, used to check the GPU analysis
            if (refLevel[j] + 1 > refLevel[i]) refLevel[i] = refLevel[j] + 1;
        }

        h_col[nnz] = i;
        h_val[nnz] = 4.0f;
        rhs += 4.0f * (i % 10 + 1);
        nnz++;

        h_b[i] = rhs;
        if (refLevel[i] + 1 > refLevels) refLevels = refLevel[i] + 1;
    }
    h_rowPtr[N] = nnz;

    int *d_rowPtr, *d_col, *d_level, *d_rows, *d_changed;
    float *d_val, *d_b, *d_x;
    cudaMalloc(&d_rowPtr, (N + 1) * sizeof(int));
    cudaMalloc(&d_col, nnz * sizeof(int));
    cudaMalloc(&d_val, nnz * sizeof(float));
    cudaMalloc(&d_level, N * sizeof(int));
    cudaMalloc(&d_rows, N * sizeof(int));
    cudaMalloc(&d_changed, sizeof(int));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_x, N * sizeof(float));

    cudaMemcpy(d_rowPtr, h_rowPtr, (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col, h_col, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_val, nnz * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_level, 0, N * sizeof(int));
    cudaMemset(d_x, 0, N * sizeof(float));

    // phase 1, analysis: repeat until no level changes
    int grid = (N + BLOCK - 1) / BLOCK;
    int changed = 1;
    while (changed){
        cudaMemset(d_changed, 0, sizeof(int));
        RelaxLevels<<<grid, BLOCK>>>(d_rowPtr, d_col, d_level, d_changed, N);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }
        cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost);
    }
    cudaMemcpy(h_level, d_level, N * sizeof(int), cudaMemcpyDeviceToHost);

    // group the rows by level with a counting sort
    int levels = 0;
    for (int i = 0; i < N; i++){
        if (h_level[i] + 1 > levels) levels = h_level[i] + 1;
    }
    int* start = new int[levels + 1]();
    int* next = new int[levels];
    for (int i = 0; i < N; i++) start[h_level[i] + 1]++;
    for (int l = 0; l < levels; l++) start[l + 1] += start[l];
    for (int l = 0; l < levels; l++) next[l] = start[l];
    for (int i = 0; i < N; i++) h_rows[next[h_level[i]]++] = i;
    cudaMemcpy(d_rows, h_rows, N * sizeof(int), cudaMemcpyHostToDevice);

    // phase 2, solve: one launch per level
    // kernels in the same stream run in order, so each level sees the previous ones
    for (int l = 0; l < levels; l++){
        int count = start[l + 1] - start[l];
        SolveLevel<<<(count + BLOCK - 1) / BLOCK, BLOCK>>>(d_rowPtr, d_col, d_val, d_b, d_x,
                                                          d_rows + start[l], count);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_x, d_x, N * sizeof(float), cudaMemcpyDeviceToHost);

    int correct = 0;
    for (int i = 0; i < N; i++){
        if (h_x[i] == (float)(i % 10 + 1)) correct++;
    }
    printf("rows = %d, nonzeros = %d\n", N, nnz);
    printf("levels = %d (expected %d)\n", levels, refLevels);
    printf("x[%d] = %.1f (expected %.1f)\n", N - 1, h_x[N - 1], (float)((N - 1) % 10 + 1));
    printf("correct rows = %d (expected %d)\n", correct, N);

    delete[] refLevel;
    delete[] start;
    delete[] next;
    cudaFreeHost(h_rowPtr);
    cudaFreeHost(h_col);
    cudaFreeHost(h_val);
    cudaFreeHost(h_level);
    cudaFreeHost(h_rows);
    cudaFreeHost(h_b);
    cudaFreeHost(h_x);
    cudaFree(d_rowPtr);
    cudaFree(d_col);
    cudaFree(d_val);
    cudaFree(d_level);
    cudaFree(d_rows);
    cudaFree(d_changed);
    cudaFree(d_b);
    cudaFree(d_x);
    return 0;
}
