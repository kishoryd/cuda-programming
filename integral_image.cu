#include <cuda_runtime.h>
#include <cstdio>

#define W 1024
#define H 1024

// one block per row: Hillis-Steele inclusive scan in shared memory
__global__ void RowScan(const int* in, int* out){
    __shared__ int buf[2][W];

    int row = blockIdx.x;
    int x = threadIdx.x;
    int cur = 0;

    buf[cur][x] = in[row * W + x];
    __syncthreads();

    // each step adds the value 'offset' to the left, ping-ponging buffers
    for (int offset = 1; offset < W; offset <<= 1){
        int v = buf[cur][x];
        if (x >= offset){
            v += buf[cur][x - offset];
        }
        buf[cur ^ 1][x] = v;
        cur ^= 1;
        __syncthreads();
    }

    out[row * W + x] = buf[cur][x];
}

// one thread per column: running sum down the rows (coalesced across threads)
__global__ void ColumnScan(int* data){
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    if (x >= W) return;

    int sum = 0;
    for (int y = 0; y < H; y++){
        sum += data[y * W + x];
        data[y * W + x] = sum;
    }
}

int main(){
    size_t bytes = W * H * sizeof(int);

    int* h_img = nullptr;
    int* h_sat = nullptr;
    int* h_ref = nullptr;
    cudaMallocHost(&h_img, bytes);
    cudaMallocHost(&h_sat, bytes);
    cudaMallocHost(&h_ref, bytes);

    for (int y = 0; y < H; y++){
        for (int x = 0; x < W; x++){
            h_img[y * W + x] = (x + 2 * y) % 4;
        }
    }

    // CPU reference: sat[y][x] = img[y][x] + sat[y-1][x] + sat[y][x-1] - sat[y-1][x-1]
    for (int y = 0; y < H; y++){
        for (int x = 0; x < W; x++){
            int v = h_img[y * W + x];
            if (y > 0) v += h_ref[(y - 1) * W + x];
            if (x > 0) v += h_ref[y * W + x - 1];
            if (x > 0 && y > 0) v -= h_ref[(y - 1) * W + x - 1];
            h_ref[y * W + x] = v;
        }
    }

    int *d_img, *d_sat;
    cudaMalloc(&d_img, bytes);
    cudaMalloc(&d_sat, bytes);
    cudaMemcpy(d_img, h_img, bytes, cudaMemcpyHostToDevice);

    RowScan<<<H, W>>>(d_img, d_sat);
    ColumnScan<<<(W + 255) / 256, 256>>>(d_sat);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_sat, d_sat, bytes, cudaMemcpyDeviceToHost);

    int mismatches = 0;
    for (int i = 0; i < W * H; i++){
        if (h_sat[i] != h_ref[i]) mismatches++;
    }

    // box sum of a sub-rectangle from four corner lookups
    int x0 = 100, y0 = 200, x1 = 611, y1 = 711;
    int box = h_sat[y1 * W + x1] - h_sat[(y0 - 1) * W + x1]
            - h_sat[y1 * W + x0 - 1] + h_sat[(y0 - 1) * W + x0 - 1];
    int box_ref = 0;
    for (int y = y0; y <= y1; y++){
        for (int x = x0; x <= x1; x++){
            box_ref += h_img[y * W + x];
        }
    }

    printf("total = %d (expected %d)\n", h_sat[W * H - 1], h_ref[W * H - 1]);
    printf("box sum = %d (expected %d)\n", box, box_ref);
    printf("mismatches = %d (expected 0)\n", mismatches);

    cudaFreeHost(h_img);
    cudaFreeHost(h_sat);
    cudaFreeHost(h_ref);
    cudaFree(d_img);
    cudaFree(d_sat);
    return 0;
}
