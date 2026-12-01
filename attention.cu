#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#define T 128   // sequence length (== block size)
#define D 64    // head dimension

// one block per query row: scores -> softmax -> weighted sum of V
__global__ void Attention(const float* Q, const float* K, const float* V, float* O){
    __shared__ float p[T];
    __shared__ float red[T];

    int row = blockIdx.x;
    int j = threadIdx.x;

    // score of this query against key j
    float s = 0.0f;
    for (int d = 0; d < D; d++){
        s += Q[row * D + d] * K[j * D + d];
    }
    s *= rsqrtf((float)D);

    // block max for a stable softmax
    red[j] = s;
    __syncthreads();
    for (int stride = T / 2; stride > 0; stride >>= 1){
        if (j < stride) red[j] = fmaxf(red[j], red[j + stride]);
        __syncthreads();
    }
    float m = red[0];
    __syncthreads();

    p[j] = expf(s - m);
    red[j] = p[j];
    __syncthreads();

    // block sum of the exponentials
    for (int stride = T / 2; stride > 0; stride >>= 1){
        if (j < stride) red[j] += red[j + stride];
        __syncthreads();
    }
    float sum = red[0];

    // first D threads each produce one output element
    if (j < D){
        float acc = 0.0f;
        for (int k = 0; k < T; k++){
            acc += p[k] * V[k * D + j];
        }
        O[row * D + j] = acc / sum;
    }
}

int main(){
    size_t bytes = T * D * sizeof(float);

    float *h_q = new float[T * D];
    float *h_k = new float[T * D];
    float *h_v = new float[T * D];
    float *h_o = new float[T * D];
    for (int i = 0; i < T * D; i++){
        h_q[i] = sinf(0.01f * i);
        h_k[i] = cosf(0.02f * i);
        h_v[i] = (i % 7) * 0.1f;
    }

    float *d_q, *d_k, *d_v, *d_o;
    cudaMalloc(&d_q, bytes);
    cudaMalloc(&d_k, bytes);
    cudaMalloc(&d_v, bytes);
    cudaMalloc(&d_o, bytes);
    cudaMemcpy(d_q, h_q, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v, bytes, cudaMemcpyHostToDevice);

    Attention<<<T, T>>>(d_q, d_k, d_v, d_o);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h_o, d_o, bytes, cudaMemcpyDeviceToHost);

    // CPU reference
    double gpu_sum = 0.0, cpu_sum = 0.0;
    for (int r = 0; r < T; r++){
        double sc[T], mx = -1e30, den = 0.0;
        for (int j = 0; j < T; j++){
            double s = 0.0;
            for (int d = 0; d < D; d++) s += (double)h_q[r * D + d] * h_k[j * D + d];
            sc[j] = s / sqrt((double)D);
            if (sc[j] > mx) mx = sc[j];
        }
        for (int j = 0; j < T; j++){
            sc[j] = exp(sc[j] - mx);
            den += sc[j];
        }
        for (int d = 0; d < D; d++){
            double acc = 0.0;
            for (int j = 0; j < T; j++) acc += sc[j] * h_v[j * D + d];
            cpu_sum += acc / den;
            gpu_sum += h_o[r * D + d];
        }
    }
    printf("sum = %.4f (expected %.4f)\n", gpu_sum, cpu_sum);

    delete[] h_q;
    delete[] h_k;
    delete[] h_v;
    delete[] h_o;
    cudaFree(d_q);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_o);
    return 0;
}
