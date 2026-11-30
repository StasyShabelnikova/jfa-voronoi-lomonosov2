#include "jfa_common.hpp"
#include <omp.h>
#include <utility>

int main(int argc,char**argv) {
    Options o;
    if (!read_options(argc,argv,o)) return 1;
    omp_set_dynamic(0);
    std::vector<Site> sites=generate_sites(o.n,o.site_count,o.seed);
    const size_t pixels=(size_t)o.n*o.n;
    const auto wall_begin=std::chrono::steady_clock::now();
    std::vector<int> a(pixels,-1), b(pixels,-1);
    for (int i=0;i<o.site_count;i++) {
        const Site s=sites[(size_t)i];
        a[(size_t)s.y*o.n+s.x]=i;
    }
    const auto compute_begin=std::chrono::steady_clock::now();
    int passes=0;
    for (int step=initial_step(o.n);step>=1;step/=2) {
        #pragma omp parallel for schedule(static) num_threads(o.threads)
        for (int p=0;p<(int)pixels;p++) {
            int x=p%o.n, y=p/o.n;
            int best=a[(size_t)p];
            unsigned long long bd=best>=0?
                distance_squared(x,y,sites[(size_t)best]):ULLONG_MAX;
            for (int dy=-1;dy<=1;dy++) for (int dx=-1;dx<=1;dx++) {
                int xx=x+dx*step,yy=y+dy*step;
                if (xx<0 || yy<0 || xx>=o.n || yy>=o.n) continue;
                int cand=a[(size_t)yy*o.n+xx];
                if (cand<0) continue;
                unsigned long long d=distance_squared(x,y,sites[(size_t)cand]);
                if (d<bd || (d==bd && (best<0 || cand<best))) {
                    bd=d; best=cand;
                }
            }
            b[(size_t)p]=best;
        }
        a.swap(b);
        passes++;
    }
    const auto compute_end=std::chrono::steady_clock::now();
    const auto wall_end=compute_end;
    double compute_ms=std::chrono::duration<double,std::milli>(compute_end-compute_begin).count();
    double total_ms=std::chrono::duration<double,std::milli>(wall_end-wall_begin).count();
    Verification v=verify_labels(a,sites,o.n,o.verify!=0);
    unsigned long long checksum=hash_labels(a);
    if (!o.output.empty() && !save_ppm(o.output,a,o.n)) {
        std::fprintf(stderr,"Could not write image %s\n",o.output.c_str());return 3;
    }
    std::printf("CPU JFA: N=%d sites=%d seed=%u threads=%d passes=%d\n",
                o.n,o.site_count,o.seed,o.threads,passes);
    std::printf("Compute_ms=%.6f Total_ms=%.6f Reference_ms=%.6f "
                "Mismatches=%lld Invalid=%lld Checksum=%llu\n",
                compute_ms,total_ms,v.reference_ms,v.mismatches,v.invalid,checksum);
    // CSV: backend,N,sites,seed,threads,block,passes,compute_ms,total_ms,reference_ms,mismatches,invalid,hash
    std::printf("RESULT,cpu,%d,%d,%u,%d,0,%d,%.6f,%.6f,%.6f,%lld,%lld,%llu\n",
                o.n,o.site_count,o.seed,o.threads,passes,
                compute_ms,total_ms,v.reference_ms,v.mismatches,v.invalid,checksum);
    return v.invalid?2:0;
}
