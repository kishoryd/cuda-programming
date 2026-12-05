#include <cuda_runtime.h>
#include <cstdio>

#define W 64
#define H 64

// one generation of Conway's Game of Life on a wrap-around grid
__global__ void Step(const unsigned char* in, unsigned char* out){
    int x = threadIdx.x + blockDim.x * blockIdx.x;
    int y = threadIdx.y + blockDim.y * blockIdx.y;

    if (x < W && y < H){
        int alive = 0;
        for (int dy = -1; dy <= 1; dy++){
            for (int dx = -1; dx <= 1; dx++){
                if (dx == 0 && dy == 0) continue;
                int nx = (x + dx + W) % W;
                int ny = (y + dy + H) % H;
                alive += in[ny * W + nx];
            }
        }
        unsigned char self = in[y * W + x];
        out[y * W + x] = (alive == 3 || (self && alive == 2)) ? 1 : 0;
    }
}

int main(){
    const int generations = 100;
    size_t bytes = W * H;

    unsigned char h_grid[W * H] = {0};
    // a glider in the top-left corner: it moves one cell diagonally every 4 generations
    h_grid[0 * W + 1] = 1;
    h_grid[1 * W + 2] = 1;
    h_grid[2 * W + 0] = 1;
    h_grid[2 * W + 1] = 1;
    h_grid[2 * W + 2] = 1;

    unsigned char *d_a, *d_b;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMemcpy(d_a, h_grid, bytes, cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((W + 15) / 16, (H + 15) / 16);
    for (int g = 0; g < generations; g++){
        Step<<<grid, block>>>(d_a, d_b);
        unsigned char* t = d_a; d_a = d_b; d_b = t;   // swap the two buffers
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_grid, d_a, bytes, cudaMemcpyDeviceToHost);

    // after 100 generations the glider has moved 25 cells down and right
    int count = 0;
    int ok = 1;
    for (int y = 0; y < H; y++){
        for (int x = 0; x < W; x++){
            count += h_grid[y * W + x];
        }
    }
    const int expected[5][2] = {{25, 26}, {26, 27}, {27, 25}, {27, 26}, {27, 27}};   // {row, col}
    for (int i = 0; i < 5; i++){
        if (!h_grid[expected[i][0] * W + expected[i][1]]) ok = 0;
    }
    printf("%d live cells (expected 5), glider at expected position: %s\n", count, ok ? "yes" : "no");

    cudaFree(d_a);
    cudaFree(d_b);
    return 0;
}
