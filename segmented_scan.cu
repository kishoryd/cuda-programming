#include <cuda_runtime.h>
#include <cstdio>

#define BLOCK 256

// per-block inclusive segmented scan (Hillis-Steele); flag=1 marks a segment head
__global__ void BlockSegScan(const float* in, const int* flags, float* out, int* seen,
                             float* blockSum, int* blockFlag, int N){
    __shared__ float s_val[BLOCK];
    __shared__ int s_flag[BLOCK];

    int tid = threadIdx.x;
    int i = tid + blockDim.x * blockIdx.x;

    s_val[tid] = (i < N) ? in[i] : 0.0f;
    s_flag[tid] = (i < N) ? flags[i] : 0;
    __syncthreads();

    for (int offset = 1; offset < BLOCK; offset <<= 1){
        float v = s_val[tid];
        int f = s_flag[tid];
        if (tid >= offset){
            // only pull from the left if no head has been seen yet
            if (!f) v += s_val[tid - offset];
            f |= s_flag[tid - offset];
        }
        __syncthreads();
        s_val[tid] = v;
        s_flag[tid] = f;
        __syncthreads();
    }

    if (i < N){
        out[i] = s_val[tid];
        seen[i] = s_flag[tid];
    }
    if (tid == BLOCK - 1){
        blockSum[blockIdx.x] = s_val[tid];
        blockFlag[blockIdx.x] = s_flag[tid];
    }
}

// serial segmented scan of block totals -> carry into each block
__global__ void BlockCarries(const float* blockSum, const int* blockFlag, float* carryIn, int numBlocks){
    float carry = 0.0f;
    for (int b = 0; b < numBlocks; b++){
        carryIn[b] = carry;
        carry = blockFlag[b] ? blockSum[b] : carry + blockSum[b];
    }
}

// add carry to elements that come before the first head in their block
__global__ void AddCarry(float* out, const int* seen, const float* carryIn, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if (i < N && !seen[i]){
        out[i] += carryIn[blockIdx.x];
    }
}

int main(){
    const int N = 1 << 20;
    const int SEG = 1000; // segment length, deliberately not a multiple of BLOCK
    size_t fbytes = N * sizeof(float);
    size_t ibytes = N * sizeof(int);

    float* h_in = nullptr;
    int* h_flags = nullptr;
    float* h_out = nullptr;
    cudaMallocHost(&h_in, fbytes);
    cudaMallocHost(&h_flags, ibytes);
    cudaMallocHost(&h_out, fbytes);
    for (int i = 0; i < N; i++){
        h_in[i] = 1.0f;
        h_flags[i] = (i % SEG == 0) ? 1 : 0;
    }

    int grid = (N + BLOCK - 1) / BLOCK;

    float *d_in, *d_out, *d_blockSum, *d_carryIn;
    int *d_flags, *d_seen, *d_blockFlag;
    cudaMalloc(&d_in, fbytes);
    cudaMalloc(&d_out, fbytes);
    cudaMalloc(&d_flags, ibytes);
    cudaMalloc(&d_seen, ibytes);
    cudaMalloc(&d_blockSum, grid * sizeof(float));
    cudaMalloc(&d_blockFlag, grid * sizeof(int));
    cudaMalloc(&d_carryIn, grid * sizeof(float));
    cudaMemcpy(d_in, h_in, fbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_flags, h_flags, ibytes, cudaMemcpyHostToDevice);

    BlockSegScan<<<grid, BLOCK>>>(d_in, d_flags, d_out, d_seen, d_blockSum, d_blockFlag, N);
    BlockCarries<<<1, 1>>>(d_blockSum, d_blockFlag, d_carryIn, grid);
    AddCarry<<<grid, BLOCK>>>(d_out, d_seen, d_carryIn, N);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, fbytes, cudaMemcpyDeviceToHost);

    // with all-ones input, element i should equal its position in the segment + 1
    int mismatches = 0;
    for (int i = 0; i < N; i++){
        if (h_out[i] != (float)(i % SEG + 1)) mismatches++;
    }
    printf("out[%d] = %.1f (expected %d)\n", N - 1, h_out[N - 1], (N - 1) % SEG + 1);
    printf("mismatches = %d (expected 0)\n", mismatches);

    cudaFreeHost(h_in);
    cudaFreeHost(h_flags);
    cudaFreeHost(h_out);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_flags);
    cudaFree(d_seen);
    cudaFree(d_blockSum);
    cudaFree(d_blockFlag);
    cudaFree(d_carryIn);
    return 0;
}
