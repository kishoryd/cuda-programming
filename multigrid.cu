#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>

// Geometric multigrid for the 2D Poisson equation -(u_xx + u_yy) = f on the
// unit square with u = 0 on the boundary.
// A smoother kills high-frequency error quickly but low-frequency error slowly.
// On a coarser grid low frequencies become high ones, so each V-cycle walks
// down a pyramid of grids and back up again.
// Level l has n cells per side, so (n+1) x (n+1) points including the boundary.

#define LEVELS 10

// red-black Gauss-Seidel: points of one color only read the other color,
// so updating in place has no races
__global__ void Smooth(double* u, const double* f, int n, double h2, int color){
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int w = n + 1;

    if (row > 0 && row < n && col > 0 && col < n && ((row + col) & 1) == color){
        int i = row * w + col;
        u[i] = 0.25 * (h2 * f[i] + u[i - 1] + u[i + 1] + u[i - w] + u[i + w]);
    }
}

// r = f - A*u
__global__ void Residual(const double* u, const double* f, double* r, int n, double h2){
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int w = n + 1;

    if (row > 0 && row < n && col > 0 && col < n){
        int i = row * w + col;
        r[i] = f[i] - (4.0 * u[i] - u[i - 1] - u[i + 1] - u[i - w] - u[i + w]) / h2;
    }
}

// fine residual -> coarse right-hand side, weights 1/16 * [1 2 1; 2 4 2; 1 2 1]
__global__ void Restrict(const double* r, double* fc, int nc){
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int w = 2 * nc + 1;

    if (row > 0 && row < nc && col > 0 && col < nc){
        int i = 2 * row * w + 2 * col;
        double edges   = r[i - 1] + r[i + 1] + r[i - w] + r[i + w];
        double corners = r[i - w - 1] + r[i - w + 1] + r[i + w - 1] + r[i + w + 1];
        fc[row * (nc + 1) + col] = (4.0 * r[i] + 2.0 * edges + corners) / 16.0;
    }
}

// add the coarse correction to the fine solution with bilinear interpolation
__global__ void Prolong(const double* uc, double* u, int n){
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    int wc = n / 2 + 1;

    if (row > 0 && row < n && col > 0 && col < n){
        // even index: both neighbors are the same coarse point
        // odd index: the two coarse points on either side
        int r0 = row / 2, r1 = r0 + (row & 1);
        int c0 = col / 2, c1 = c0 + (col & 1);
        u[row * (n + 1) + col] += 0.25 * (uc[r0 * wc + c0] + uc[r0 * wc + c1] +
                                          uc[r1 * wc + c0] + uc[r1 * wc + c1]);
    }
}

dim3 GridFor(int n){
    return dim3((n + 1 + 31) / 32, (n + 1 + 31) / 32);
}

void SmoothSweeps(double* u, const double* f, int n, double h2, int sweeps){
    dim3 block(32, 32);
    for (int s = 0; s < sweeps; s++){
        Smooth<<<GridFor(n), block>>>(u, f, n, h2, 0);
        Smooth<<<GridFor(n), block>>>(u, f, n, h2, 1);
    }
}

int main(){
    const int N = 1 << LEVELS;      // 1024 cells on the finest grid, 2 on the coarsest
    const int CYCLES = 12;
    const double PI = 3.14159265358979323846;
    const int points = (N + 1) * (N + 1);
    size_t bytes = points * sizeof(double);
    dim3 block(32, 32);

    double *h_f = nullptr, *h_out = nullptr;
    cudaMallocHost(&h_f, bytes);
    cudaMallocHost(&h_out, bytes);

    // f chosen so the exact solution is u = sin(pi x) * sin(pi y)
    double h = 1.0 / N;
    for (int i = 0; i <= N; i++){
        for (int j = 0; j <= N; j++){
            h_f[i * (N + 1) + j] = 2.0 * PI * PI * sin(PI * i * h) * sin(PI * j * h);
        }
    }

    // one u, f, r per level; zero fill also sets the boundary values
    double *d_u[LEVELS], *d_f[LEVELS], *d_r[LEVELS];
    int n[LEVELS];
    double h2[LEVELS];
    size_t lvl_bytes[LEVELS];
    for (int l = 0; l < LEVELS; l++){
        n[l] = N >> l;
        h2[l] = 1.0 / ((double)n[l] * n[l]);
        lvl_bytes[l] = (size_t)(n[l] + 1) * (n[l] + 1) * sizeof(double);
        cudaMalloc(&d_u[l], lvl_bytes[l]);
        cudaMalloc(&d_f[l], lvl_bytes[l]);
        cudaMalloc(&d_r[l], lvl_bytes[l]);
        cudaMemset(d_u[l], 0, lvl_bytes[l]);
        cudaMemset(d_f[l], 0, lvl_bytes[l]);
        cudaMemset(d_r[l], 0, lvl_bytes[l]);
    }
    cudaMemcpy(d_f[0], h_f, bytes, cudaMemcpyHostToDevice);

    for (int c = 0; c < CYCLES; c++){
        // down: smooth, then hand the residual to the next coarser grid
        for (int l = 0; l < LEVELS - 1; l++){
            SmoothSweeps(d_u[l], d_f[l], n[l], h2[l], 2);
            Residual<<<GridFor(n[l]), block>>>(d_u[l], d_f[l], d_r[l], n[l], h2[l]);
            Restrict<<<GridFor(n[l + 1]), block>>>(d_r[l], d_f[l + 1], n[l + 1]);
            // the coarse grid solves for a correction, so it starts from zero
            cudaMemset(d_u[l + 1], 0, lvl_bytes[l + 1]);
        }

        // coarsest grid has a single interior point, one sweep solves it exactly
        SmoothSweeps(d_u[LEVELS - 1], d_f[LEVELS - 1], n[LEVELS - 1], h2[LEVELS - 1], 1);

        // up: add the correction, then smooth out the interpolation error
        for (int l = LEVELS - 2; l >= 0; l--){
            Prolong<<<GridFor(n[l]), block>>>(d_u[l + 1], d_u[l], n[l]);
            SmoothSweeps(d_u[l], d_f[l], n[l], h2[l], 2);
        }

        Residual<<<GridFor(N), block>>>(d_u[0], d_f[0], d_r[0], N, h2[0]);

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess){
            printf("Kernel launch error: %s \n", cudaGetErrorString(err));
            return 1;
        }
        cudaDeviceSynchronize();

        // should drop by a roughly constant factor until it hits rounding error
        cudaMemcpy(h_out, d_r[0], bytes, cudaMemcpyDeviceToHost);
        double res = 0.0;
        for (int i = 0; i < points; i++){
            res = fmax(res, fabs(h_out[i]));
        }
        printf("cycle %2d: max residual = %.3e\n", c + 1, res);
    }

    // compare with the exact solution of the differential equation
    cudaMemcpy(h_out, d_u[0], bytes, cudaMemcpyDeviceToHost);
    double max_err = 0.0;
    for (int i = 0; i <= N; i++){
        for (int j = 0; j <= N; j++){
            double exact = sin(PI * i * h) * sin(PI * j * h);
            max_err = fmax(max_err, fabs(h_out[i * (N + 1) + j] - exact));
        }
    }

    // sin*sin is an eigenvector of the 5-point stencil with eigenvalue lambda,
    // so the error of a fully converged solve is known in closed form
    double s = sin(0.5 * PI * h);
    double lambda = 8.0 * s * s / (h * h);
    double expected = 2.0 * PI * PI / lambda - 1.0;
    printf("center u  = %.9f (expected %.9f)\n", h_out[(N / 2) * (N + 1) + N / 2], 1.0 + expected);
    printf("max error = %.3e (expected %.3e)\n", max_err, expected);

    for (int l = 0; l < LEVELS; l++){
        cudaFree(d_u[l]);
        cudaFree(d_f[l]);
        cudaFree(d_r[l]);
    }
    cudaFreeHost(h_f);
    cudaFreeHost(h_out);
    return 0;
}
