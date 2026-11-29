#include <cuda_runtime.h>
#include <cstdio>

#define BLOCK 256
#define VT 8   // output elements merged by each thread

// find how many elements of A come before output position diag (binary search on the merge path)
__device__ int MergePathSearch(const int* A, int na, const int* B, int nb, int diag){
    int lo = max(0, diag - nb);
    int hi = min(diag, na);
    while (lo < hi){
        int mid = (lo + hi) / 2;
        if (A[mid] <= B[diag - 1 - mid]) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// each thread finds its start on the merge path, then merges VT items serially
__global__ void MergeKernel(const int* A, int na, const int* B, int nb, int* out){
    int t = threadIdx.x + blockDim.x * blockIdx.x;
    int total = na + nb;
    int diag = t * VT;
    if (diag >= total) return;

    int i = MergePathSearch(A, na, B, nb, diag);
    int j = diag - i;
    int end = min(diag + VT, total);

    for (int k = diag; k < end; k++){
        if (i < na && (j >= nb || A[i] <= B[j])) out[k] = A[i++];
        else out[k] = B[j++];
    }
}

int main(){
    const int na = 1 << 20;
    const int nb = 1 << 20;
    const int total = na + nb;

    int* h_a = new int[na];
    int* h_b = new int[nb];
    int* h_out = new int[total];
    // A holds even numbers, B holds odd numbers, so the merge is 0..total-1
    for (int i = 0; i < na; i++) h_a[i] = 2 * i;
    for (int i = 0; i < nb; i++) h_b[i] = 2 * i + 1;

    int *d_a, *d_b, *d_out;
    cudaMalloc(&d_a, na * sizeof(int));
    cudaMalloc(&d_b, nb * sizeof(int));
    cudaMalloc(&d_out, total * sizeof(int));
    cudaMemcpy(d_a, h_a, na * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, nb * sizeof(int), cudaMemcpyHostToDevice);

    int threads = (total + VT - 1) / VT;
    int grid = (threads + BLOCK - 1) / BLOCK;
    MergeKernel<<<grid, BLOCK>>>(d_a, na, d_b, nb, d_out);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, total * sizeof(int), cudaMemcpyDeviceToHost);

    // out[k] should equal k
    int wrong = 0;
    for (int k = 0; k < total; k++){
        if (h_out[k] != k) wrong++;
    }
    printf("wrong elements = %d (expected 0)\n", wrong);

    delete[] h_a;
    delete[] h_b;
    delete[] h_out;
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_out);
    return 0;
}
