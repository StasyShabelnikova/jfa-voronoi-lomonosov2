#include "jfa_common.hpp"
#include <cuda_runtime.h>
#include <utility>

#define CUDA_CHECK(call) do { \
    cudaError_t err=(call); \
    if (err!=cudaSuccess) { \
        std::fprintf(stderr,"CUDA error at %s:%d: %s: %s\n", \
            __FILE__,__LINE__,#call,cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while(0)

__device__ __forceinline__ unsigned long long device_dist2(int x,int y,Site s) {
    long long dx=(long long)x-s.x,dy=(long long)y-s.y;
    return (unsigned long long)(dx*dx+dy*dy);
}

__global__ void clear_labels(int* labels,int n_pixels) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if (p<n_pixels) labels[p]=-1;
}

__global__ void install_sites(int* labels,const Site* sites,int n,int k) {
    int s=blockIdx.x*blockDim.x+threadIdx.x;
    if (s<k) {
        Site p=sites[s];
        labels[p.y*n+p.x]=s; // all sites have unique positions
    }
}

__global__ void jump_flood(const int* src,int* dst,const Site* sites,
                           int n,int step) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    int n_pixels=n*n;
    if (p>=n_pixels) return;
    int x=p%n,y=p/n;
    int best=src[p];
    unsigned long long bd=best>=0?device_dist2(x,y,sites[best]):~0ULL;
    for (int dy=-1;dy<=1;dy++) for (int dx=-1;dx<=1;dx++) {
        int xx=x+dx*step,yy=y+dy*step;
        if (xx<0 || yy<0 || xx>=n || yy>=n) continue;
        int cand=src[yy*n+xx];
        if (cand<0) continue;
        unsigned long long d=device_dist2(x,y,sites[cand]);
        if (d<bd || (d==bd && (best<0 || cand<best))) {
            bd=d;
            best=cand;
        }
    }
    dst[p]=best;
}

int main(int argc,char**argv) {
    Options o;
    if (!read_options(argc,argv,o)) return 1;
    int device_count=0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count<1) {
        std::fprintf(stderr,"No CUDA devices available\n");return 1;
    }
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
    if (o.block>prop.maxThreadsPerBlock || o.block%32!=0) {
        std::fprintf(stderr,"--block must be a multiple of 32 and <= %d\n",
                     prop.maxThreadsPerBlock);
        return 1;
    }
    const size_t pixels=(size_t)o.n*o.n;
    const size_t label_bytes=pixels*sizeof(int);
    const size_t site_bytes=(size_t)o.site_count*sizeof(Site);
    const int grid=(int)((pixels+o.block-1)/o.block);
    const int site_grid=(o.site_count+o.block-1)/o.block;
    const std::vector<Site> sites=generate_sites(o.n,o.site_count,o.seed);
    CUDA_CHECK(cudaFree(0)); // initialize CUDA context before timing
    cudaEvent_t compute_begin,compute_end;
    CUDA_CHECK(cudaEventCreate(&compute_begin));
    CUDA_CHECK(cudaEventCreate(&compute_end));

    const auto wall_begin=std::chrono::steady_clock::now();
    std::vector<int> host_labels(pixels);
    Site *d_sites=NULL;
    int *a=NULL,*b=NULL;
    CUDA_CHECK(cudaMalloc((void**)&d_sites,site_bytes));
    CUDA_CHECK(cudaMalloc((void**)&a,label_bytes));
    CUDA_CHECK(cudaMalloc((void**)&b,label_bytes));
    CUDA_CHECK(cudaMemcpy(d_sites,sites.data(),site_bytes,cudaMemcpyHostToDevice));
    clear_labels<<<grid,o.block>>>(a,(int)pixels);
    CUDA_CHECK(cudaGetLastError());
    install_sites<<<site_grid,o.block>>>(a,d_sites,o.n,o.site_count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(compute_begin));
    int passes=0;
    for (int step=initial_step(o.n);step>=1;step/=2) {
        jump_flood<<<grid,o.block>>>(a,b,d_sites,o.n,step);
        CUDA_CHECK(cudaGetLastError());
        std::swap(a,b);
        passes++;
    }
    CUDA_CHECK(cudaEventRecord(compute_end));
    CUDA_CHECK(cudaEventSynchronize(compute_end));
    float compute_ms_float=0;
    CUDA_CHECK(cudaEventElapsedTime(&compute_ms_float,compute_begin,compute_end));
    CUDA_CHECK(cudaMemcpy(host_labels.data(),a,label_bytes,cudaMemcpyDeviceToHost));
    const auto wall_end=std::chrono::steady_clock::now();

    const double compute_ms=compute_ms_float;
    const double total_ms=std::chrono::duration<double,std::milli>(wall_end-wall_begin).count();
    Verification v=verify_labels(host_labels,sites,o.n,o.verify!=0);
    unsigned long long checksum=hash_labels(host_labels);
    if (!o.output.empty() && !save_ppm(o.output,host_labels,o.n)) {
        std::fprintf(stderr,"Could not write image %s\n",o.output.c_str());return 3;
    }
    std::printf("GPU: %s (compute %d.%d)\n",prop.name,prop.major,prop.minor);
    std::printf("GPU JFA: N=%d sites=%d seed=%u block=%d passes=%d\n",
                o.n,o.site_count,o.seed,o.block,passes);
    std::printf("Compute_ms=%.6f Total_ms=%.6f Reference_ms=%.6f "
                "Mismatches=%lld Invalid=%lld Checksum=%llu\n",
                compute_ms,total_ms,v.reference_ms,v.mismatches,v.invalid,checksum);
    std::printf("RESULT,gpu,%d,%d,%u,0,%d,%d,%.6f,%.6f,%.6f,%lld,%lld,%llu\n",
                o.n,o.site_count,o.seed,o.block,passes,
                compute_ms,total_ms,v.reference_ms,v.mismatches,v.invalid,checksum);
    CUDA_CHECK(cudaEventDestroy(compute_begin));
    CUDA_CHECK(cudaEventDestroy(compute_end));
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(d_sites));
    return v.invalid?2:0;
}
