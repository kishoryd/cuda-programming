#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

#define BLOCK 256
#define SOFT 0.01f

// each thread computes the gravity force on one body from all other bodies
// bodies are loaded tile by tile into shared memory and reused by the whole block
__global__ void NBodyForce(const float4* pos, float3* force, int N){
    __shared__ float4 tile[BLOCK];

    int tid = threadIdx.x;
    int i = tid + blockDim.x * blockIdx.x;

    float4 pi = (i < N) ? pos[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int base = 0; base < N; base += BLOCK){
        int j = base + tid;
        tile[tid] = (j < N) ? pos[j] : make_float4(0.f, 0.f, 0.f, 0.f);  // mass 0 pads the tail
        __syncthreads();

        for (int k = 0; k < BLOCK; k++){
            float4 pj = tile[k];
            float dx = pj.x - pi.x;
            float dy = pj.y - pi.y;
            float dz = pj.z - pi.z;
            float r2 = dx * dx + dy * dy + dz * dz + SOFT;
            float inv = rsqrtf(r2);
            float s = pi.w * pj.w * inv * inv * inv;
            fx += dx * s;
            fy += dy * s;
            fz += dz * s;
        }
        __syncthreads();
    }

    if (i < N){
        force[i] = make_float3(fx, fy, fz);
    }
}

int main(){
    const int N = 4096;

    float4* h_pos = new float4[N];
    float3* h_force = new float3[N];
    for (int i = 0; i < N; i++){
        // deterministic pseudo-random positions in [0,1), mass in [1,2)
        h_pos[i] = make_float4((i * 37 % 101) / 101.0f,
                               (i * 53 % 103) / 103.0f,
                               (i * 71 % 107) / 107.0f,
                               1.0f + (i % 7) / 7.0f);
    }

    float4* d_pos;
    float3* d_force;
    cudaMalloc(&d_pos, N * sizeof(float4));
    cudaMalloc(&d_force, N * sizeof(float3));
    cudaMemcpy(d_pos, h_pos, N * sizeof(float4), cudaMemcpyHostToDevice);

    int grid = (N + BLOCK - 1) / BLOCK;
    NBodyForce<<<grid, BLOCK>>>(d_pos, d_force, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(h_force, d_force, N * sizeof(float3), cudaMemcpyDeviceToHost);

    // check 1: force on body 0 against a CPU reference (double precision)
    double rx = 0, ry = 0, rz = 0;
    for (int j = 0; j < N; j++){
        double dx = h_pos[j].x - h_pos[0].x;
        double dy = h_pos[j].y - h_pos[0].y;
        double dz = h_pos[j].z - h_pos[0].z;
        double r2 = dx * dx + dy * dy + dz * dz + SOFT;
        double s = (double)h_pos[0].w * h_pos[j].w / (r2 * sqrt(r2));
        rx += dx * s; ry += dy * s; rz += dz * s;
    }
    printf("force[0].x = %.4f (expected %.4f)\n", h_force[0].x, rx);

    // check 2: Newton's third law, all forces cancel so the total is ~0
    double tx = 0, ty = 0, tz = 0;
    for (int i = 0; i < N; i++){
        tx += h_force[i].x; ty += h_force[i].y; tz += h_force[i].z;
    }
    printf("net force = (%.2f, %.2f, %.2f) (expected ~0)\n", tx, ty, tz);

    delete[] h_pos;
    delete[] h_force;
    cudaFree(d_pos);
    cudaFree(d_force);
    return 0;
}
