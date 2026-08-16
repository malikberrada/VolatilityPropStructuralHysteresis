#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <mutex>

static void seterr(char* err, std::size_t cap, const char* msg) {
    if (!err || cap == 0) return;
    std::snprintf(err, cap, "%s", msg ? msg : "unknown CUDA error");
}

#define CUDA_OK(call) do { cudaError_t _e=(call); if(_e!=cudaSuccess){ seterr(err,errcap,cudaGetErrorString(_e)); rc=1; goto cleanup; } } while(0)
#define CUBLAS_OK(call) do { cublasStatus_t _s=(call); if(_s!=CUBLAS_STATUS_SUCCESS){ seterr(err,errcap,"cuBLAS call failed"); rc=2; goto cleanup; } } while(0)
#define CUSOLVER_OK(call) do { cusolverStatus_t _s=(call); if(_s!=CUSOLVER_STATUS_SUCCESS){ seterr(err,errcap,"cuSOLVER call failed"); rc=3; goto cleanup; } } while(0)

__global__ void rs_kernel(const float* o, const float* h, const float* l, const float* c, float* y, std::int64_t n) {
    std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float oi=o[i], hi=h[i], li=l[i], ci=c[i];
    if (!(oi>0.f && hi>0.f && li>0.f && ci>0.f) || !isfinite(oi) || !isfinite(hi) || !isfinite(li) || !isfinite(ci)) {
        y[i] = nanf(""); return;
    }
    float a=logf(hi/oi), b=logf(hi/ci), d=logf(li/oi), e=logf(li/ci);
    y[i] = sqrtf(fmaxf(a*b + d*e, 0.f));
}

__global__ void add_diag(float* G, int n, float lambda) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) G[i + i*n] += lambda; // column-major diagonal
}

extern "C" int vpsh_cuda_device_count() {
    int n=0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) { cudaGetLastError(); return 0; }
    return n;
}

extern "C" int vpsh_rs_cuda(const float* ho, const float* hh, const float* hl, const float* hc,
                              float* hy, std::int64_t n, char* err, std::size_t errcap) {
    int rc=0; float *o=nullptr,*h=nullptr,*l=nullptr,*c=nullptr,*y=nullptr;
    const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
    CUDA_OK(cudaMalloc(&o,bytes)); CUDA_OK(cudaMalloc(&h,bytes)); CUDA_OK(cudaMalloc(&l,bytes)); CUDA_OK(cudaMalloc(&c,bytes)); CUDA_OK(cudaMalloc(&y,bytes));
    CUDA_OK(cudaMemcpy(o,ho,bytes,cudaMemcpyHostToDevice)); CUDA_OK(cudaMemcpy(h,hh,bytes,cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(l,hl,bytes,cudaMemcpyHostToDevice)); CUDA_OK(cudaMemcpy(c,hc,bytes,cudaMemcpyHostToDevice));
    rs_kernel<<<static_cast<unsigned>((n+255)/256),256>>>(o,h,l,c,y,n);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpy(hy,y,bytes,cudaMemcpyDeviceToHost));
cleanup:
    if(o)cudaFree(o); if(h)cudaFree(h); if(l)cudaFree(l); if(c)cudaFree(c); if(y)cudaFree(y);
    return rc;
}

struct RidgeWorkspace {
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    float *X = nullptr, *Y = nullptr, *G = nullptr, *R = nullptr, *work = nullptr;
    int* devInfo = nullptr;
    std::size_t xcap = 0, ncap = 0, workcap = 0;
    std::mutex mutex;

    int init(char* err, std::size_t errcap) {
        if (!blas && cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) { seterr(err,errcap,"cuBLAS handle creation failed"); return 2; }
        if (!solver && cusolverDnCreate(&solver) != CUSOLVER_STATUS_SUCCESS) { seterr(err,errcap,"cuSOLVER handle creation failed"); return 3; }
        if (!devInfo && cudaMalloc(&devInfo,sizeof(int)) != cudaSuccess) { seterr(err,errcap,"cudaMalloc devInfo failed"); return 1; }
        return 0;
    }

    int ensure(std::size_t xbytes, std::size_t nbytes, char* err, std::size_t errcap) {
        if (xbytes > xcap) {
            if (X) cudaFree(X); if (Y) cudaFree(Y); X=Y=nullptr;
            if (cudaMalloc(&X,xbytes)!=cudaSuccess || cudaMalloc(&Y,xbytes)!=cudaSuccess) { seterr(err,errcap,"cudaMalloc X/Y failed"); return 1; }
            xcap=xbytes;
        }
        if (nbytes > ncap) {
            if (G) cudaFree(G); if (R) cudaFree(R); G=R=nullptr;
            if (cudaMalloc(&G,nbytes)!=cudaSuccess || cudaMalloc(&R,nbytes)!=cudaSuccess) { seterr(err,errcap,"cudaMalloc G/R failed"); return 1; }
            ncap=nbytes;
        }
        return 0;
    }

    int ensure_work(std::size_t bytes, char* err, std::size_t errcap) {
        if (bytes > workcap) {
            if (work) cudaFree(work); work=nullptr;
            if (cudaMalloc(&work,bytes)!=cudaSuccess) { seterr(err,errcap,"cudaMalloc solver workspace failed"); return 1; }
            workcap=bytes;
        }
        return 0;
    }
};

static RidgeWorkspace& ridge_ws() {
    static RidgeWorkspace ws;
    return ws;
}

extern "C" int vpsh_ridge_cuda(const float* hX, const float* hY, int W, int N, float lambda,
                                 float* hA, char* err, std::size_t errcap) {
    auto& ws=ridge_ws();
    std::lock_guard<std::mutex> lock(ws.mutex);
    int rc=ws.init(err,errcap); if(rc) return rc;
    const std::size_t xbytes=static_cast<std::size_t>(W)*N*sizeof(float);
    const std::size_t nbytes=static_cast<std::size_t>(N)*N*sizeof(float);
    rc=ws.ensure(xbytes,nbytes,err,errcap); if(rc) return rc;
    cudaError_t ce;
    ce=cudaMemcpy(ws.X,hX,xbytes,cudaMemcpyHostToDevice); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    ce=cudaMemcpy(ws.Y,hY,xbytes,cudaMemcpyHostToDevice); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    const float one=1.f,zero=0.f;

    // C-order W x N arrays are interpreted as column-major N x W matrices = X^T and Y^T.
    if(cublasSgemm(ws.blas,CUBLAS_OP_N,CUBLAS_OP_T,N,N,W,&one,ws.X,N,ws.X,N,&zero,ws.G,N)!=CUBLAS_STATUS_SUCCESS){seterr(err,errcap,"cuBLAS X'X failed");return 2;}
    add_diag<<<(N+255)/256,256>>>(ws.G,N,lambda);
    ce=cudaGetLastError(); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    if(cublasSgemm(ws.blas,CUBLAS_OP_N,CUBLAS_OP_T,N,N,W,&one,ws.X,N,ws.Y,N,&zero,ws.R,N)!=CUBLAS_STATUS_SUCCESS){seterr(err,errcap,"cuBLAS X'Y failed");return 2;}

    int lwork=0,info=0;
    if(cusolverDnSpotrf_bufferSize(ws.solver,CUBLAS_FILL_MODE_LOWER,N,ws.G,N,&lwork)!=CUSOLVER_STATUS_SUCCESS){seterr(err,errcap,"cuSOLVER buffer-size failed");return 3;}
    rc=ws.ensure_work(static_cast<std::size_t>(lwork)*sizeof(float),err,errcap); if(rc) return rc;
    if(cusolverDnSpotrf(ws.solver,CUBLAS_FILL_MODE_LOWER,N,ws.G,N,ws.work,lwork,ws.devInfo)!=CUSOLVER_STATUS_SUCCESS){seterr(err,errcap,"cuSOLVER Cholesky failed");return 3;}
    ce=cudaMemcpy(&info,ws.devInfo,sizeof(int),cudaMemcpyDeviceToHost); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    if(info!=0){seterr(err,errcap,"Cholesky factorization failed; increase ridge lambda");return 4;}
    if(cusolverDnSpotrs(ws.solver,CUBLAS_FILL_MODE_LOWER,N,N,ws.G,N,ws.R,N,ws.devInfo)!=CUSOLVER_STATUS_SUCCESS){seterr(err,errcap,"cuSOLVER solve failed");return 3;}
    ce=cudaMemcpy(&info,ws.devInfo,sizeof(int),cudaMemcpyDeviceToHost); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    if(info!=0){seterr(err,errcap,"Cholesky solve failed");return 5;}
    ce=cudaMemcpy(hA,ws.R,nbytes,cudaMemcpyDeviceToHost); if(ce!=cudaSuccess){seterr(err,errcap,cudaGetErrorString(ce));return 1;}
    return 0;
}

