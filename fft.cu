#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#define N 1024
#define LOG_N 10
#define TONE 37

// radix-2 FFT of N points done by one block in shared memory
__global__ void FFT(const float* in, float2* out){
    __shared__ float2 s[N];

    int tid = threadIdx.x;

    // load in bit-reversed order so the butterflies work in place
    for (int i = tid; i < N; i += blockDim.x){
        int r = __brev(i) >> (32 - LOG_N);
        s[r] = make_float2(in[i], 0.0f);
    }
    __syncthreads();

    // each stage merges pairs of half-size transforms
    for (int len = 2; len <= N; len <<= 1){
        int half = len / 2;
        for (int t = tid; t < N / 2; t += blockDim.x){
            int j = t % half;
            int i = (t / half) * len + j;

            float ang = -2.0f * M_PI * j / len;
            float wr = cosf(ang);
            float wi = sinf(ang);

            float2 u = s[i];
            float2 v = s[i + half];
            float2 tw = make_float2(v.x * wr - v.y * wi, v.x * wi + v.y * wr);

            s[i] = make_float2(u.x + tw.x, u.y + tw.y);
            s[i + half] = make_float2(u.x - tw.x, u.y - tw.y);
        }
        __syncthreads();
    }

    for (int i = tid; i < N; i += blockDim.x){
        out[i] = s[i];
    }
}

int main(){
    float* h_in = new float[N];
    float2* h_out = new float2[N];

    // a pure cosine with TONE cycles over the window
    for (int i = 0; i < N; i++){
        h_in[i] = cosf(2.0f * M_PI * TONE * i / N);
    }

    float* d_in;
    float2* d_out;
    cudaMalloc(&d_in, N * sizeof(float));
    cudaMalloc(&d_out, N * sizeof(float2));
    cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice);

    FFT<<<1, 256>>>(d_in, d_out);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, N * sizeof(float2), cudaMemcpyDeviceToHost);

    // find the strongest bin in the first half of the spectrum
    int peak = 0;
    float best = 0.0f;
    for (int k = 0; k < N / 2; k++){
        float mag = sqrtf(h_out[k].x * h_out[k].x + h_out[k].y * h_out[k].y);
        if (mag > best){
            best = mag;
            peak = k;
        }
    }
    printf("peak bin = %d (expected %d)\n", peak, TONE);
    printf("peak magnitude = %.1f (expected %.1f)\n", best, N / 2.0f);

    delete[] h_in;
    delete[] h_out;
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
