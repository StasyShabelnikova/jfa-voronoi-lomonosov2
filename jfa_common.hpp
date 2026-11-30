#ifndef JFA_COMMON_HPP
#define JFA_COMMON_HPP

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

struct Site { int x; int y; };

struct Options {
    int n;
    int site_count;
    int threads;
    int block;
    int verify;
    unsigned int seed;
    std::string output;
    Options(): n(0), site_count(0), threads(1), block(256),
               verify(0), seed(42), output("") {}
};

inline bool parse_int(const char* s, int minimum, int maximum, int &out) {
    if (!s || !*s) return false;
    errno = 0;
    char *end = NULL;
    long v = std::strtol(s, &end, 10);
    if (errno || *end || v < minimum || v > maximum) return false;
    out = (int)v;
    return true;
}

inline bool parse_seed(const char* s, unsigned int &out) {
    if (!s || !*s || *s == '-') return false;
    errno = 0;
    char *end = NULL;
    unsigned long v = std::strtoul(s, &end, 10);
    if (errno || *end || v > UINT_MAX) return false;
    out = (unsigned int)v;
    return true;
}

inline void usage(const char *prog) {
    std::fprintf(stderr,
      "Usage: %s N SITES [--seed NUMBER] [--verify 0|1] "
      "[--threads NUMBER] [--block NUMBER] [--output FILE.ppm]\n"
      "N: 2..8192; SITES: 1..N*N; default seed=42.\n",prog);
}

inline bool read_options(int argc, char**argv, Options &o) {
    if (argc < 3) { usage(argv[0]); return false; }
    if (!parse_int(argv[1],2,8192,o.n)) { usage(argv[0]); return false; }
    if (!parse_int(argv[2],1,o.n*o.n,o.site_count)) {
        usage(argv[0]); return false;
    }
    for (int i=3;i<argc;i++) {
        std::string key=argv[i];
        if (i+1>=argc) { usage(argv[0]); return false; }
        const char* val=argv[++i];
        if (key=="--seed") {
            if (!parse_seed(val,o.seed)) return false;
        } else if (key=="--threads") {
            if (!parse_int(val,1,256,o.threads)) return false;
        } else if (key=="--block") {
            if (!parse_int(val,1,1024,o.block)) return false;
        } else if (key=="--verify") {
            if (!parse_int(val,0,1,o.verify)) return false;
        } else if (key=="--output") {
            o.output=val;
            if (o.output.empty()) return false;
        } else {
            usage(argv[0]); return false;
        }
    }
    return true;
}

inline std::vector<Site> generate_sites(int n,int k,unsigned int seed) {
    std::mt19937 rng(seed);
    std::vector<int> cells((size_t)n*n);
    for (size_t i=0;i<cells.size();++i) cells[i]=(int)i;
    for (int i=0;i<k;i++) {
        std::uniform_int_distribution<int> distribution(i,(int)cells.size()-1);
        int j=distribution(rng);
        std::swap(cells[i],cells[j]);
    }
    std::vector<Site> sites((size_t)k);
    for (int i=0;i<k;i++) {
        sites[(size_t)i]=Site{cells[(size_t)i]%n,cells[(size_t)i]/n};
    }
    return sites;
}

inline unsigned long long distance_squared(int x,int y,const Site &s) {
    long long dx=(long long)x-s.x, dy=(long long)y-s.y;
    return (unsigned long long)(dx*dx+dy*dy);
}

struct Verification {
    double reference_ms;
    long long mismatches;
    long long invalid;
    Verification():reference_ms(-1.0),mismatches(-1),invalid(0) {}
};

inline Verification verify_labels(const std::vector<int>& labels,
                                   const std::vector<Site>& sites, int n,
                                   bool compute_exact) {
    Verification result;
    int k=(int)sites.size();
    for (size_t p=0;p<labels.size();p++) {
        if (labels[p]<0 || labels[p]>=k) ++result.invalid;
    }
    if (!compute_exact) return result;
    auto begin=std::chrono::steady_clock::now();
    result.mismatches=0;
    for (int y=0;y<n;y++) for (int x=0;x<n;x++) {
        unsigned long long best_distance=ULLONG_MAX;
        int best_site=-1;
        for (int i=0;i<k;i++) {
            unsigned long long d=distance_squared(x,y,sites[(size_t)i]);
            if (d<best_distance || (d==best_distance && i<best_site)) {
                best_distance=d;
                best_site=i;
            }
        }
        if (labels[(size_t)y*n+x]!=best_site) ++result.mismatches;
    }
    auto end=std::chrono::steady_clock::now();
    result.reference_ms=std::chrono::duration<double,std::milli>(end-begin).count();
    return result;
}

inline unsigned long long hash_labels(const std::vector<int>& labels) {
    uint64_t h=14695981039346656037ULL;
    for (size_t i=0;i<labels.size();i++) {
        uint32_t v=(uint32_t)(labels[i]+1);
        for (int b=0;b<4;b++) {
            h^=(uint8_t)((v>>(8*b))&255);
            h*=1099511628211ULL;
        }
    }
    return (unsigned long long)h;
}

inline bool save_ppm(const std::string& path,
                     const std::vector<int>& labels, int n) {
    std::ofstream f(path.c_str(),std::ios::binary);
    if (!f) return false;
    f << "P6\n" << n << " " << n << "\n255\n";
    for (size_t p=0;p<labels.size();p++) {
        unsigned int z=(unsigned int)(labels[p]+1)*2654435761u;
        unsigned char rgb[3]={
            (unsigned char)(55+(z&191)),
            (unsigned char)(55+((z>>8)&191)),
            (unsigned char)(55+((z>>16)&191))
        };
        if (labels[p]<0) rgb[0]=rgb[1]=rgb[2]=0;
        f.write((const char*)rgb,3);
    }
    return (bool)f;
}

inline int initial_step(int n) {
    int step=1;
    while (step<n) step*=2;
    return step/2;
}

inline int pass_count(int n) {
    int count=0;
    for (int step=initial_step(n);step>=1;step/=2) count++;
    return count;
}

#endif
