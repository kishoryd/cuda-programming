#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#define BLOCK 256

// y = A*x where A is tridiagonal: 4 on the diagonal, -1 on both neighbours
__global__ void TriMatVec(const float* x, float* y, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N){
        float v = 4.0f * x[i];
        if (i > 0)     v -= x[i - 1];
        if (i < N - 1) v -= x[i + 1];
        y[i] = v;
    }
}

// *out += dot(a, b), one shared-memory tree reduction per block
__global__ void Dot(const float* a, const float* b, float* out, int N){
    __shared__ float s[BLOCK];
    int tid = threadIdx.x;
    int i = tid + blockDim.x * blockIdx.x;

    s[tid] = (i < N) ? a[i] * b[i] : 0.0f;
    __syncthreads();

    for (int stride = BLOCK / 2; stride > 0; stride >>= 1){
        if (tid < stride){
            s[tid] += s[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0){
        atomicAdd(out, s[0]);
    }
}

// x += alpha*p, r -= alpha*Ap
__global__ void UpdateXR(float* x, float* r, const float* p, const float* Ap, float alpha, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N){
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
    }
}

// p = r + beta*p
__global__ void UpdateP(float* p, const float* r, float beta, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N){
        p[i] = r[i] + beta * p[i];
    }
}

// runs the Dot kernel and copies the scalar back to the host
float DeviceDot(const float* a, const float* b, float* d_tmp, int N, int grid){
    cudaMemset(d_tmp, 0, sizeof(float));
    Dot<<<grid, BLOCK>>>(a, b, d_tmp, N);
    float h = 0.0f;
    cudaMemcpy(&h, d_tmp, sizeof(float), cudaMemcpyDeviceToHost);
    return h;
}

int main(){
    const int N = 1 << 20;
    const int maxIter = 200;
    const float tol = 1e-4f;
    size_t bytes = N * sizeof(float);
    int grid = (N + BLOCK - 1) / BLOCK;

    // known solution: all ones
    float* h_x = nullptr;
    cudaMallocHost(&h_x, bytes);
    for (int i = 0; i < N; i++){
        h_x[i] = 1.0f;
    }

    float *d_xtrue, *d_b, *d_x, *d_r, *d_p, *d_Ap, *d_tmp;
    cudaMalloc(&d_xtrue, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_x, bytes);
    cudaMalloc(&d_r, bytes);
    cudaMalloc(&d_p, bytes);
    cudaMalloc(&d_Ap, bytes);
    cudaMalloc(&d_tmp, sizeof(float));

    // build right-hand side b = A * x_true
    cudaMemcpy(d_xtrue, h_x, bytes, cudaMemcpyHostToDevice);
    TriMatVec<<<grid, BLOCK>>>(d_xtrue, d_b, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }

    // x = 0, r = b, p = r
    cudaMemset(d_x, 0, bytes);
    cudaMemcpy(d_r, d_b, bytes, cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_p, d_b, bytes, cudaMemcpyDeviceToDevice);

    float rr = DeviceDot(d_r, d_r, d_tmp, N, grid);
    float rr0 = rr;
    int iter = 0;

    // standard CG loop; scalars come back to the host each step
    while (iter < maxIter && sqrtf(rr / rr0) > tol){
        TriMatVec<<<grid, BLOCK>>>(d_p, d_Ap, N);
        float pAp = DeviceDot(d_p, d_Ap, d_tmp, N, grid);
        float alpha = rr / pAp;

        UpdateXR<<<grid, BLOCK>>>(d_x, d_r, d_p, d_Ap, alpha, N);
        float rrNew = DeviceDot(d_r, d_r, d_tmp, N, grid);

        UpdateP<<<grid, BLOCK>>>(d_p, d_r, rrNew / rr, N);
        rr = rrNew;
        iter++;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_x, d_x, bytes, cudaMemcpyDeviceToHost);

    float maxErr = 0.0f;
    for (int i = 0; i < N; i++){
        maxErr = fmaxf(maxErr, fabsf(h_x[i] - 1.0f));
    }

    printf("CG converged in %d iterations, relative residual = %e\n", iter, sqrtf(rr / rr0));
    printf("x[0] = %f, x[N/2] = %f (expected 1.000000)\n", h_x[0], h_x[N / 2]);
    printf("max |x - 1| = %e (expected < 1e-3)\n", maxErr);

    cudaFreeHost(h_x);
    cudaFree(d_xtrue);
    cudaFree(d_b);
    cudaFree(d_x);
    cudaFree(d_r);
    cudaFree(d_p);
    cudaFree(d_Ap);
    cudaFree(d_tmp);
    return 0;
}
