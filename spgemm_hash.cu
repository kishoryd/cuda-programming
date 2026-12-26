#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <cstdio>
#include <cstdlib>

// Sparse matrix-matrix multiply C = A * A, all matrices in CSR format.
// Row i of C is the sum of A[i][j] * (row j of A) over the nonzeros of row i.
// The size of C is not known in advance, so every row gets its own small hash
// table (column -> running sum). The used slots are then packed into CSR.

#define BLOCK 256
#define EMPTY -1

// table size for each row: a power of two above its number of products
__global__ void TableSizes(const int* row_ptr, const int* col, int* size, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i < N){
        int products = 0;
        for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++){
            products += row_ptr[col[p] + 1] - row_ptr[col[p]];
        }
        int s = 1;
        while (s <= products) s <<= 1;
        size[i] = s;
    }
}

// one thread per nonzero of A, so a long row is shared by many threads
__global__ void Accumulate(const int* row_ptr, const int* row, const int* col, const float* val,
                           const int* table_ptr, int* key, float* sum, int nnz){
    int p = threadIdx.x + blockDim.x * blockIdx.x;

    if (p < nnz){
        int i = row[p];
        int j = col[p];
        int base = table_ptr[i];
        unsigned int mask = table_ptr[i + 1] - base - 1;

        for (int q = row_ptr[j]; q < row_ptr[j + 1]; q++){
            int c = col[q];
            unsigned int h = ((unsigned int)c * 2654435761u) & mask;

            // claim an empty slot or find the one that already holds column c
            while (true){
                int old = atomicCAS(&key[base + h], EMPTY, c);
                if (old == EMPTY || old == c) break;
                h = (h + 1) & mask;
            }
            atomicAdd(&sum[base + h], val[p] * val[q]);
        }
    }
}

// 1 for every used slot
__global__ void MarkUsed(const int* key, int* pos, int slots){
    int s = threadIdx.x + blockDim.x * blockIdx.x;

    if (s < slots){
        pos[s] = (key[s] != EMPTY) ? 1 : 0;
    }
}

// row i of C starts where the first slot of its table lands after packing
__global__ void RowPointers(const int* table_ptr, const int* pos, int* c_ptr, int N){
    int i = threadIdx.x + blockDim.x * blockIdx.x;

    if (i <= N){
        c_ptr[i] = pos[table_ptr[i]];
    }
}

// move the used slots to the front, columns inside a row stay in hash order
__global__ void Pack(const int* key, const float* sum, const int* pos,
                     int* c_col, float* c_val, int slots){
    int s = threadIdx.x + blockDim.x * blockIdx.x;

    if (s < slots && key[s] != EMPTY){
        c_col[pos[s]] = key[s];
        c_val[pos[s]] = sum[s];
    }
}

int main(){
    const int N = 1 << 15;

    // most rows are short, every 1024th row is long
    int* h_row_ptr = nullptr;
    cudaMallocHost(&h_row_ptr, (N + 1) * sizeof(int));
    srand(42);
    h_row_ptr[0] = 0;
    for (int i = 0; i < N; i++){
        int len = (i % 1024 == 0) ? 512 : 1 + rand() % 16;
        h_row_ptr[i + 1] = h_row_ptr[i] + len;
    }
    int nnz = h_row_ptr[N];

    int *h_row = nullptr, *h_col = nullptr;
    float* h_val = nullptr;
    cudaMallocHost(&h_row, nnz * sizeof(int));
    cudaMallocHost(&h_col, nnz * sizeof(int));
    cudaMallocHost(&h_val, nnz * sizeof(float));

    // columns near the diagonal, an odd stride keeps them distinct in a row
    // small integer values, so float sums are exact in any order
    for (int i = 0; i < N; i++){
        int start = i + rand() % 64;
        int stride = 1 + 2 * (rand() % 4);
        for (int p = h_row_ptr[i]; p < h_row_ptr[i + 1]; p++){
            h_row[p] = i;
            h_col[p] = (start + (p - h_row_ptr[i]) * stride) % N;
            h_val[p] = (float)(1 + rand() % 9);
        }
    }

    int *d_row_ptr, *d_row, *d_col, *d_table_ptr, *d_c_ptr;
    float* d_val;
    cudaMalloc(&d_row_ptr, (N + 1) * sizeof(int));
    cudaMalloc(&d_row, nnz * sizeof(int));
    cudaMalloc(&d_col, nnz * sizeof(int));
    cudaMalloc(&d_val, nnz * sizeof(float));
    cudaMalloc(&d_table_ptr, (N + 1) * sizeof(int));
    cudaMalloc(&d_c_ptr, (N + 1) * sizeof(int));
    cudaMemcpy(d_row_ptr, h_row_ptr, (N + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row, h_row, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col, h_col, nnz * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_val, nnz * sizeof(float), cudaMemcpyHostToDevice);

    // step 1: size the tables, the scan turns sizes into start offsets
    cudaMemset(d_table_ptr, 0, (N + 1) * sizeof(int));
    TableSizes<<<(N + BLOCK - 1) / BLOCK, BLOCK>>>(d_row_ptr, d_col, d_table_ptr, N);
    thrust::exclusive_scan(thrust::device, d_table_ptr, d_table_ptr + N + 1, d_table_ptr);

    int slots = 0;
    cudaMemcpy(&slots, d_table_ptr + N, sizeof(int), cudaMemcpyDeviceToHost);

    int *d_key, *d_pos;
    float* d_sum;
    cudaMalloc(&d_key, slots * sizeof(int));
    cudaMalloc(&d_sum, slots * sizeof(float));
    cudaMalloc(&d_pos, (slots + 1) * sizeof(int));
    cudaMemset(d_key, 0xFF, slots * sizeof(int));     // all bytes 0xFF = EMPTY
    cudaMemset(d_sum, 0, slots * sizeof(float));
    cudaMemset(d_pos, 0, (slots + 1) * sizeof(int));

    // step 2: add up all products in the tables
    int slot_grid = (slots + BLOCK - 1) / BLOCK;
    Accumulate<<<(nnz + BLOCK - 1) / BLOCK, BLOCK>>>(d_row_ptr, d_row, d_col, d_val,
                                                     d_table_ptr, d_key, d_sum, nnz);

    // step 3: number the used slots, the last entry is the nonzero count of C
    MarkUsed<<<slot_grid, BLOCK>>>(d_key, d_pos, slots);
    thrust::exclusive_scan(thrust::device, d_pos, d_pos + slots + 1, d_pos);

    int c_nnz = 0;
    cudaMemcpy(&c_nnz, d_pos + slots, sizeof(int), cudaMemcpyDeviceToHost);

    // step 4: pack the tables into CSR
    int* d_c_col;
    float* d_c_val;
    cudaMalloc(&d_c_col, c_nnz * sizeof(int));
    cudaMalloc(&d_c_val, c_nnz * sizeof(float));
    RowPointers<<<(N + 1 + BLOCK - 1) / BLOCK, BLOCK>>>(d_table_ptr, d_pos, d_c_ptr, N);
    Pack<<<slot_grid, BLOCK>>>(d_key, d_sum, d_pos, d_c_col, d_c_val, slots);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess){
        printf("Kernel launch error: %s \n", cudaGetErrorString(err));
        return 1;
    }
    cudaDeviceSynchronize();

    int *h_c_ptr = nullptr, *h_c_col = nullptr;
    float* h_c_val = nullptr;
    cudaMallocHost(&h_c_ptr, (N + 1) * sizeof(int));
    cudaMallocHost(&h_c_col, c_nnz * sizeof(int));
    cudaMallocHost(&h_c_val, c_nnz * sizeof(float));
    cudaMemcpy(h_c_ptr, d_c_ptr, (N + 1) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_c_col, d_c_col, c_nnz * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_c_val, d_c_val, c_nnz * sizeof(float), cudaMemcpyDeviceToHost);

    // same product on the CPU, one dense row at a time
    float* dense = new float[N]();
    bool* used = new bool[N]();
    long long products = 0;
    int expected_nnz = 0, bad_rows = 0, bad_values = 0;
    for (int i = 0; i < N; i++){
        int row_nnz = 0;
        for (int p = h_row_ptr[i]; p < h_row_ptr[i + 1]; p++){
            int j = h_col[p];
            for (int q = h_row_ptr[j]; q < h_row_ptr[j + 1]; q++){
                int c = h_col[q];
                if (!used[c]){
                    used[c] = true;
                    row_nnz++;
                }
                dense[c] += h_val[p] * h_val[q];
                products++;
            }
        }
        expected_nnz += row_nnz;
        if (h_c_ptr[i + 1] - h_c_ptr[i] != row_nnz) bad_rows++;

        // each column must be expected, appear once and hold the right sum
        for (int k = h_c_ptr[i]; k < h_c_ptr[i + 1]; k++){
            int c = h_c_col[k];
            if (!used[c] || h_c_val[k] != dense[c]) bad_values++;
            used[c] = false;
        }

        // clear the dense row for the next one
        for (int p = h_row_ptr[i]; p < h_row_ptr[i + 1]; p++){
            int j = h_col[p];
            for (int q = h_row_ptr[j]; q < h_row_ptr[j + 1]; q++){
                used[h_col[q]] = false;
                dense[h_col[q]] = 0.0f;
            }
        }
    }

    printf("A: %d x %d with %d nonzeros, %lld products, %d hash slots\n", N, N, nnz, products, slots);
    printf("nonzeros in C = %d (expected %d)\n", c_nnz, expected_nnz);
    printf("wrong row lengths = %d (expected 0)\n", bad_rows);
    printf("wrong entries = %d (expected 0)\n", bad_values);

    delete[] dense;
    delete[] used;
    cudaFreeHost(h_row_ptr);
    cudaFreeHost(h_row);
    cudaFreeHost(h_col);
    cudaFreeHost(h_val);
    cudaFreeHost(h_c_ptr);
    cudaFreeHost(h_c_col);
    cudaFreeHost(h_c_val);
    cudaFree(d_row_ptr);
    cudaFree(d_row);
    cudaFree(d_col);
    cudaFree(d_val);
    cudaFree(d_table_ptr);
    cudaFree(d_c_ptr);
    cudaFree(d_key);
    cudaFree(d_sum);
    cudaFree(d_pos);
    cudaFree(d_c_col);
    cudaFree(d_c_val);
    return 0;
}
