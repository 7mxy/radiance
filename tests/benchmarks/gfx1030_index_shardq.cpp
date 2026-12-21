// Independent synthetic E4M3/UE8M0 index-score fixture for observed TP4 score runs.
#include "gfx1030_fixture.h"
#include "rad_plugin.h"
#include "rad_kv_fp8.h"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <random>
#include <limits>

constexpr int Step=2048, Run=256, Heads=32, Dim=128, Slot=144, Pitch=450561;
float bf(float x) { return rad_bf16_to_f32(rad_f32_to_bf16(x)); }
RadParam floating(const char* key,double v) { RadParam p{}; p.key=key;p.kind=RAD_P_F64;p.dval=v;return p; }
RadTensor lin(void* data,uint32_t dtype,int64_t n) {
    RadTensor t{};t.data=data;t.dtype=dtype;t.rank=1;t.shape[0]=n;t.stride[0]=1;return t;
}
RadTensor cache(void* data,int64_t n,int ratio) {
    RadTensor t{};t.data=data;t.dtype=RAD_F8E4M3;t.rank=4;
    t.shape[0]=n;t.shape[1]=1;t.shape[2]=ratio;t.shape[3]=Slot/ratio;
    t.stride[0]=Slot;t.stride[1]=Slot;t.stride[2]=Slot/ratio;t.stride[3]=1;return t;
}

struct Operands {
    int width, ratio, part;
    std::vector<uint16_t> q,w;
    std::vector<uint8_t> k;
    std::vector<int32_t> bt,pos;
    std::array<int32_t,2> cu{0,Step};
    Operands(int width_,int ratio_,int part_,bool missing)
        :width(width_),ratio(ratio_),part(part_),q(size_t(Step)*Heads*Dim),w(Step*Heads),
         k(size_t(width)*Slot),bt(width),pos(Step) {
        std::mt19937 rng(0x413276u);
        for(auto& x:q) x=rad_f32_to_bf16((int(rng()%1025)-512)/256.f);
        for(auto& x:w) x=rad_f32_to_bf16((int(rng()%1025)-512)/512.f);
        for(int j=0;j<width;++j) {
            auto* row=k.data()+size_t(j)*Slot;
            for(int d=0;d<Dim;++d) {uint8_t b=(uint8_t)rng();row[d]=(b&0x7f)==0x7f ? uint8_t(0) : b;}
            for(int d=0;d<4;++d) row[Dim+d]=uint8_t(116+rng()%7);
        }
        std::iota(bt.begin(),bt.end(),0);std::shuffle(bt.begin(),bt.end(),rng);
        if(missing) for(int j=3;j<width;j+=67) bt[j]=-1;
        int p0=std::max(0,(width-1024)*ratio-Step);
        for(int i=0;i<Step;++i)pos[i]=p0+i;
    }
    float oracle(int row,int col,int hb=8) const {
        const int m=part*Run+row, reach=(pos[m]+1)/ratio;
        if(col>=reach || bt[col]<0) return -std::numeric_limits<float>::infinity();
        const uint8_t* kp=k.data()+size_t(bt[col])*Slot;
        float total=0;
        constexpr float wscale=1.0f/64.0f; // sqrt(32*128) exactly 64
        for(int base=0;base<Heads;base+=hb) {
            float dots[16]={};
            // Same per-output d order, independently compute an 8-head or 16-head schedule.
            for(int d=0;d<Dim;++d) {
                const float value=rad_kvf_value(RAD_KVF_E4M3_UE8M0_32,kp,Dim,d);
                for(int h=0;h<hb;++h)
                    dots[h]=std::fmaf(rad_bf16_to_f32(q[(size_t(m)*Heads+base+h)*Dim+d]),value,dots[h]);
            }
            for(int h=0;h<hb;++h) {
                float dot=bf(dots[h]);float wh=bf(rad_bf16_to_f32(w[m*Heads+base+h])*wscale);
                total=total+bf((dot<0?0:dot)*wh);
            }
        }
        return bf(total);
    }
};
void verify_cpu(const Operands& o,const std::vector<float>* got=nullptr) {
    int samples=0,nonzero=0;
    for(int r:{0,1,7,8,127,128,254,255}) {
        const int reach=(o.pos[o.part*Run+r]+1)/o.ratio;
        for(int c:{0,3,7,31,32,67,127,o.width/2,o.width-1,reach-1,reach,reach+1}) {
            if(c<0 || c>=o.width)continue;
            const float a=o.oracle(r,c,8),b=o.oracle(r,c,16);
            require(rad_kvf_bits(a)==rad_kvf_bits(b),"grouped-head CPU schedule mismatch");
            if(got)require(rad_kvf_bits(a)==rad_kvf_bits((*got)[size_t(r)*o.width+c]),"GPU score differs from CPU oracle");
            ++samples;nonzero+=std::isfinite(a)&&a!=0.0f;
        }
    }
    require(nonzero>0,"nontrivial score samples absent");
    std::cerr<<"oracle: width="<<o.width<<" ratio="<<o.ratio<<" part="<<o.part<<" samples="<<samples<<" finite_nonzero="<<nonzero<<'\n';
}
/* Score+selection identical to the original sealed row: one full run and four
 * contiguous virtual-rank subruns. Only the raw I32 all-gather is represented by
 * concatenating exact local results on the host; actual collective is covered by
 * architecture graph tests and the production router uses this same byte gather. */
int main(int argc,char** argv) {
    try {
        require(argc==2 || argc==3,"usage: shardq_fixture control.so [--dispatch-only]");
        const bool trace=argc==3;
        require(!trace || std::string(argv[2])=="--dispatch-only","unknown option");
        hip_ok(hipSetDevice(0),"set device"); Plugin plugin(argv[1]);
        const auto* score=plugin.find("ds41_index_score_d128_bf16");
        const auto* topk=plugin.find("ds41_index_topk");
        hipStream_t stream; hip_ok(hipStreamCreate(&stream),"stream");
        constexpr int K=512, Block=8;
        std::cout<<std::setprecision(9);
        for (auto [width,ratio]:std::array<std::pair<int,int>,5>{{{4097,1},{8193,1},{32769,1},{8193,2},{16385,2}}}) {
            for (int part:{0,7}) {
                const Operands o(width,ratio,part,true);
                Device dq(o.q.size()*2),dw(o.w.size()*2),dk(o.k.size()),db(o.bt.size()*4),dp(o.pos.size()*4),dc(o.cu.size()*4),ds(size_t(Run)*Pitch*4),sel(size_t(Run)*K*4);
                dq.upload(o.q.data(),o.q.size()*2);dw.upload(o.w.data(),o.w.size()*2);dk.upload(o.k.data(),o.k.size());db.upload(o.bt.data(),o.bt.size()*4);dp.upload(o.pos.data(),o.pos.size()*4);dc.upload(o.cu.data(),o.cu.size()*4);
                const int keep_words=((width+Block-1)/Block+31)/32;
                std::vector<uint32_t> keep(size_t(Run)*keep_words);
                std::mt19937 rng(0x32f1601u);for(auto& w:keep)w=rng();
                Device mask(keep.size()*4);mask.upload(keep.data(),keep.size()*4);
                std::array st{tensor(dq.p,RAD_BF16,Step,Heads*Dim),tensor(dw.p,RAD_BF16,Step,Heads),cache(dk.p,width,ratio),tensor(db.p,RAD_I32,1,width),lin(dp.p,RAD_I32,Step),lin(dc.p,RAD_I32,2),tensor(ds.p,RAD_F32,Run,width)};
                st[6].stride[0]=Pitch;
                std::array sp{integer("M",Run),integer("heads",Heads),integer("dim",Dim),integer("ratio",ratio),integer("width",width),floating("wscale",1.0/64.0),string("dtype","bf16"),integer("row_part",part),string("key_format","e4m3_ue8m0_32")};
                auto sa=arguments(st,sp);
                std::array kt{st[6],RadTensor{},lin(static_cast<int32_t*>(dp.p)+part*Run,RAD_I32,Run),tensor(sel.p,RAD_I32,Run,K)};
                std::array kp{integer("M",Run),integer("width",width),integer("topk",K),integer("ratio",ratio),integer("block",Block)};
                auto ka=arguments(kt,kp);
                std::vector<float> full_score(size_t(Run)*width),sharded_score(full_score.size());
                std::vector<int32_t> full_ids(size_t(Run)*K),sharded_ids(full_ids.size());
                for (bool masked:{false,true}) {
                    auto issue=[&](int rank) {
                        const int rows=rank<0?Run:Run/4;
                        const int first=rank<0?0:rank*rows;
                        const int rowpart=rank<0?part:part*4+rank;
                        st[6].shape[0]=rows;sp[0]=integer("M",rows);sp[7]=integer("row_part",rowpart);
                        kt[0]=st[6];kt[1]=masked?tensor(static_cast<uint32_t*>(mask.p)+size_t(first)*keep_words,RAD_I32,rows,keep_words):RadTensor{};
                        kt[2]=lin(static_cast<int32_t*>(dp.p)+part*Run+first,RAD_I32,rows);kt[3].shape[0]=rows;kp[0]=integer("M",rows);
                        call(score,sa,stream);call(topk,ka,stream);
                    };
                    auto parity=[&](int rank,float* f,int32_t* ids) {
                        const int rows=rank<0?Run:Run/4;
                        hip_ok(hipMemset(ds.p,0xa5,size_t(Run)*Pitch*4),"score sentinel");
                        hip_ok(hipMemset(sel.p,0xa5,size_t(Run)*K*4),"selection sentinel");
                        issue(rank); hip_ok(hipStreamSynchronize(stream),"parity sync");
                        hip_ok(hipMemcpy2D(f,size_t(width)*4,ds.p,size_t(Pitch)*4,size_t(width)*4,rows,hipMemcpyDeviceToHost),"copy score");
                        hip_ok(hipMemcpy(ids,sel.p,size_t(rows)*K*4,hipMemcpyDeviceToHost),"copy selection");
                        for (int r:{0,rows-1}) {
                            uint32_t a=0;hip_ok(hipMemcpy(&a,static_cast<uint32_t*>(ds.p)+size_t(r)*Pitch+width,4,hipMemcpyDeviceToHost),"score padding");require(a==0xa5a5a5a5u,"padding changed");
                        }
                        if(rank>=0){uint32_t a=0;hip_ok(hipMemcpy(&a,static_cast<uint32_t*>(sel.p)+size_t(rows)*K,4,hipMemcpyDeviceToHost),"selection padding");require(a==0xa5a5a5a5u,"selection outside shard changed");}
                    };
                    parity(-1,full_score.data(),full_ids.data());verify_cpu(o,&full_score);
                    for(int rank=0;rank<4;++rank)parity(rank,sharded_score.data()+size_t(rank*Run/4)*width,sharded_ids.data()+size_t(rank*Run/4)*K);
                    require(std::memcmp(full_score.data(),sharded_score.data(),full_score.size()*4)==0,"full F32 score mismatch");
                    require(full_ids==sharded_ids,"full I32 top-k mismatch");
                    std::vector<uint32_t> keep_after(keep.size());hip_ok(hipMemcpy(keep_after.data(),mask.p,keep.size()*4,hipMemcpyDeviceToHost),"keep check");require(keep_after==keep,"candidate mask changed");
                    std::cout<<width<<','<<ratio<<','<<part<<','<<masked<<",score-and-topk-exact";
                    if(trace){std::cout<<",dispatch-only"<<std::endl;continue;}
                    for(int rank=-1;rank<4;++rank){
                        for(int r=0;r<2;++r)issue(rank);
                        hipEvent_t e0,e1;hip_ok(hipEventCreate(&e0),"event start");hip_ok(hipEventCreate(&e1),"event end");
                        for(int rep=0;rep<3;++rep){constexpr int it=6;hip_ok(hipEventRecord(e0,stream),"start");for(int r=0;r<it;++r)issue(rank);hip_ok(hipEventRecord(e1,stream),"end");hip_ok(hipEventSynchronize(e1),"wait");float ms=0;hip_ok(hipEventElapsedTime(&ms,e0,e1),"elapsed");std::cout<<','<<ms*1000.0/it;}
                        hip_ok(hipEventDestroy(e0),"destroy");hip_ok(hipEventDestroy(e1),"destroy");
                    }
                    std::cout<<std::endl;
                }
            }
        }
        hip_ok(hipStreamDestroy(stream),"destroy stream");return 0;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
