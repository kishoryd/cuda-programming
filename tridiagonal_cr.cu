#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#define N 512          // equations per system (power of two)
#define SYSTEMS 1024   // independent systems, one block each

// solves a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i] with cyclic reduction,
// one block per system, one thread per equation, everything in shared memory
__global__ void CyclicReduction(const float* A, const float* B, const float* C,
                                const float* D, float* X){
    __shared__ float a[N], b[N], c[N], d[N], x[N];

    int tid = threadIdx.x;
    int base = blockIdx.x * N;

    a[tid] = A[base + tid];
    b[tid] = B[base + tid];
    c[tid] = C[base + tid];
    d[tid] = D[base + tid];
    __syncthreads();

    // forward reduction: each step eliminates every other remaining unknown,
    // so equation i ends up coupled only to i-2*stride and i+2*stride
    int stride = 1;
    for (; stride < N / 2; stride *= 2){
        if (tid < N / (2 * stride)){
            int i = 2 * stride * (tid + 1) - 1;
            float k1 = a[i] / b[i - stride];
            float bi = b[i] - c[i - stride] * k1;
            float di = d[i] - d[i - stride] * k1;
            float ai = -a[i - stride] * k1;
            float ci = 0.0f;
            if (i + stride < N){
                float k2 = c[i] / b[i + stride];
                bi -= a[i + stride] * k2;
                di -= d[i + stride] * k2;
                ci = -c[i + stride] * k2;
            }
            a[i] = ai; b[i] = bi; c[i] = ci; d[i] = di;
        }
        __syncthreads();
    }

    // two equations left (N/2-1 and N-1): solve the 2x2 directly
    if (tid == 0){
        int i1 = stride - 1, i2 = 2 * stride - 1;
        float det = b[i1] * b[i2] - c[i1] * a[i2];
        x[i1] = (b[i2] * d[i1] - c[i1] * d[i2]) / det;
        x[i2] = (b[i1] * d[i2] - d[i1] * a[i2]) / det;
    }
    __syncthreads();

    // back substitution: fill in the unknowns eliminated at each level
    for (stride /= 2; stride > 0; stride /= 2){
        if (tid < N / (2 * stride)){
            int i = stride * (2 * tid + 1) - 1;
            float left = (i - stride >= 0) ? a[i] * x[i - stride] : 0.0f;
            x[i] = (d[i] - left - c[i] * x[i + stride]) / b[i];
        }
        __syncthreads();
    }

    X[base + tid] = x[tid];
}

int main(){
    const int total = N * SYSTEMS;
    size_t bytes = total * sizeof(float);

    float *h_a, *h_b, *h_c, *h_d, *h_x;
    cudaMallocHost(&h_a, bytes);
    cudaMallocHost(&h_b, bytes);
    cudaMallocHost(&h_c, bytes);
    cudaMallocHost(&h_d, bytes);
    cudaMallocHost(&h_x, bytes);

    // matrix tridiag(-1, 4, -1); right-hand side built so system s has x[i] = s+1
    for (int s = 0; s < SYSTEMS; s++){
        for (int i = 0; i < N; i++){
            int k = s * N + i;
            h_a[k] = (i == 0) ? 0.0f : -1.0f;
            h_b[k] = 4.0f;
            h_c[k] = (i == N - 1) ? 0.0f : -1.0f;
            h_d[k] = (h_a[k] + h_b[k] + h_c[k]) * (s + 1);
        }
    }

    float *d_a, *d_b, *d_c, *d_d, *d_x;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);
    cudaMalloc(&d_d, bytes);
    cudaMalloc(&d_x, bytes);
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_c, h_c, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, h_d, bytes, cudaMemcpyHostToDevice);

    CyclicReduction<<<SYSTEMS, N>>>(d_a, d_b, d_c, d_d, d_x);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_x, d_x, bytes, cudaMemcpyDeviceToHost);

    // relative error against the known solution
    float maxErr = 0.0f;
    for (int s = 0; s < SYSTEMS; s++){
        for (int i = 0; i < N; i++){
            float e = fabsf(h_x[s * N + i] - (s + 1)) / (s + 1);
            if (e > maxErr) maxErr = e;
        }
    }
    int s = SYSTEMS - 1;
    printf("x[system %d][%d] = %.4f (expected %.4f)\n", s, N / 2, h_x[s * N + N / 2], (float)(s + 1));
    printf("max relative error = %e (expected < 1e-5)\n", maxErr);

    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);
    cudaFreeHost(h_d);
    cudaFreeHost(h_x);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFree(d_d);
    cudaFree(d_x);
    return 0;
}
