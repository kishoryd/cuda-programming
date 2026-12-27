#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

// All eigenvalues and eigenvectors of a symmetric matrix with parallel Jacobi.
// One rotation J of columns/rows (p,q) makes A[p][q] zero: A <- J^T * A * J.
// Pairs that share no index can be rotated together, so a round handles N/2
// pairs at once and N-1 rounds (one sweep) visit every pair exactly once.
// After a few sweeps A is diagonal and holds the eigenvalues, and the product
// of all rotations V holds the eigenvectors in its columns.

#define BLOCK 64
#define TILE 16

// pair k of a round, like a round-robin tournament: player N-1 meets player "round",
// all others are paired so that p + q = 2 * round (mod N-1). N must be even
__device__ void GetPair(int k, int round, int N, int* p, int* q){
    *p = (round + k) % (N - 1);
    *q = (k == 0) ? N - 1 : (round - k + N - 1) % (N - 1);
}

// cosine and sine of the angle that zeroes A[p][q], one thread per pair
__global__ void ComputeAngles(const double* A, double* c, double* s, int round, int N){
    int k = threadIdx.x + blockDim.x * blockIdx.x;

    if (k < N / 2){
        int p, q;
        GetPair(k, round, N, &p, &q);
        double apq = A[p * N + q];

        c[k] = 1.0;
        s[k] = 0.0;
        if (fabs(apq) > 1e-30){
            // t = tan(angle), the smaller root of t^2 + 2*tau*t - 1 = 0
            double tau = (A[q * N + q] - A[p * N + p]) / (2.0 * apq);
            double t = 1.0 / (fabs(tau) + sqrt(1.0 + tau * tau));
            if (tau < 0.0) t = -t;
            c[k] = 1.0 / sqrt(1.0 + t * t);
            s[k] = t * c[k];
        }
    }
}

// M <- M * J, each thread mixes two entries of one row (x = pair, y = row)
__global__ void RotateColumns(double* M, const double* c, const double* s, int round, int N){
    int k = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;

    if (k < N / 2 && row < N){
        int p, q;
        GetPair(k, round, N, &p, &q);
        double mp = M[row * N + p];
        double mq = M[row * N + q];
        M[row * N + p] = c[k] * mp - s[k] * mq;
        M[row * N + q] = s[k] * mp + c[k] * mq;
    }
}

// M <- J^T * M, each thread mixes two entries of one column (x = column, y = pair)
__global__ void RotateRows(double* M, const double* c, const double* s, int round, int N){
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int k = threadIdx.y + blockDim.y * blockIdx.y;

    if (k < N / 2 && col < N){
        int p, q;
        GetPair(k, round, N, &p, &q);
        double mp = M[p * N + col];
        double mq = M[q * N + col];
        M[p * N + col] = c[k] * mp - s[k] * mq;
        M[q * N + col] = s[k] * mp + c[k] * mq;
    }
}

// sum of squares off the diagonal, one thread per row
__global__ void OffDiagonal(const double* A, double* off, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < N){
        double sum = 0.0;
        for (int j = 0; j < N; j++){
            if (j != i) sum += A[i * N + j] * A[i * N + j];
        }
        atomicAdd(off, sum);
    }
}

int main(){
    const int N = 128;
    size_t bytes = (size_t)N * N * sizeof(double);

    double *h_A = nullptr, *h_D = nullptr, *h_V = nullptr;
    cudaMallocHost(&h_A, bytes);
    cudaMallocHost(&h_D, bytes);
    cudaMallocHost(&h_V, bytes);

    // A = Q * diag(1..N) * Q with the reflection Q = I - 2/N * (all ones), written out.
    // Q is orthogonal, so A is dense but its eigenvalues are exactly 1, 2, ..., N
    for (int i = 0; i < N; i++){
        for (int j = 0; j < N; j++){
            double a = 2.0 / N * (N + 1 - (i + 1) - (j + 1));
            h_A[i * N + j] = (i == j) ? a + (i + 1) : a;
            h_V[i * N + j] = (i == j) ? 1.0 : 0.0;     // V starts as identity
        }
    }

    double *d_A, *d_V, *d_c, *d_s, *d_off;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_V, bytes);
    cudaMalloc(&d_c, N / 2 * sizeof(double));
    cudaMalloc(&d_s, N / 2 * sizeof(double));
    cudaMalloc(&d_off, sizeof(double));
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 col_grid((N / 2 + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    dim3 row_grid((N + TILE - 1) / TILE, (N / 2 + TILE - 1) / TILE);

    // later rotations refill some zeros, but the off-diagonal part keeps shrinking
    double off = 1.0;
    int sweeps = 0;
    while (off > 1e-20 && sweeps < 30){
        for (int round = 0; round < N - 1; round++){
            ComputeAngles<<<(N / 2 + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_c, d_s, round, N);
            RotateColumns<<<col_grid, block>>>(d_A, d_c, d_s, round, N);
            RotateRows<<<row_grid, block>>>(d_A, d_c, d_s, round, N);
            RotateColumns<<<col_grid, block>>>(d_V, d_c, d_s, round, N);
        }
        sweeps++;

        cudaMemset(d_off, 0, sizeof(double));
        OffDiagonal<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_A, d_off, N);
        cudaMemcpy(&off, d_off, sizeof(double), cudaMemcpyDeviceToHost);
        printf("sweep %d: off-diagonal sum of squares = %.3e\n", sweeps, off);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_D, d_A, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_V, d_V, bytes, cudaMemcpyDeviceToHost);

    // eigenvector check with the original A: A*v must equal lambda*v for every column v of V
    double lambda[N];
    double max_residual = 0.0;
    for (int k = 0; k < N; k++){
        lambda[k] = h_D[k * N + k];
        for (int i = 0; i < N; i++){
            double Av = 0.0;
            for (int j = 0; j < N; j++){
                Av += h_A[i * N + j] * h_V[j * N + k];
            }
            max_residual = std::max(max_residual, std::fabs(Av - lambda[k] * h_V[i * N + k]));
        }
    }

    // eigenvalue check: they come out in any order, sorted they are 1, 2, ..., N
    std::sort(lambda, lambda + N);
    int bad = 0;
    for (int k = 0; k < N; k++){
        if (std::fabs(lambda[k] - (k + 1)) > 1e-9) bad++;
    }

    printf("smallest eigenvalue = %.10f (expected %.10f)\n", lambda[0], 1.0);
    printf("largest eigenvalue = %.10f (expected %.10f)\n", lambda[N - 1], (double)N);
    printf("wrong eigenvalues = %d of %d (expected 0)\n", bad, N);
    printf("max |A*v - lambda*v| = %.3e (expected below 1e-9)\n", max_residual);

    cudaFreeHost(h_A);
    cudaFreeHost(h_D);
    cudaFreeHost(h_V);
    cudaFree(d_A);
    cudaFree(d_V);
    cudaFree(d_c);
    cudaFree(d_s);
    cudaFree(d_off);
    return 0;
}
