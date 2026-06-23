/*
 * Подключение к AFL++:
 *   AFL_CUSTOM_MUTATOR_LIBRARY=./regmut.so AFL_CUSTOM_MUTATOR_ONLY=1 \
 *   afl-fuzz -i corpus -o out -- ./target @@
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NUM_OPS        8
#define WINDOW         50
#define LR             0.02
#define NUM_FEAT       5
#define DEFAULT_MAXIN  4096
#define BETA           4.0
#define POS_WEIGHT     8.0
#define PAIR_SHRINK    5.0

typedef enum {
    OP_BITFLIP=0, OP_BYTEFLIP=1, OP_ARITH=2, OP_INTERESTING=3,
    OP_DELETE=4, OP_INSERT=5, OP_OVERWRITE=6, OP_CROSSOVER=7,
} op_id_t;

static const char *op_names[NUM_OPS] = {
    "bitflip","byteflip","arith","interesting","delete","insert","overwrite","crossover"
};

typedef struct {
    uint8_t  win[WINDOW];
    int      win_head, win_count, win_sum;
    uint64_t total_apps, total_succ;
    uint64_t last_success_iter;
    int      ever_succeeded;
    uint64_t edges_found;
} op_stats_t;

typedef struct {
    uint64_t apps[NUM_OPS][NUM_OPS];
    uint64_t succ[NUM_OPS][NUM_OPS];
} pair_stats_t;

typedef struct { double w[NUM_FEAT + 1]; } lr_model_t;

typedef struct {
    op_stats_t   stats[NUM_OPS];
    pair_stats_t pair;
    lr_model_t   model;
    uint64_t total_edges;
    int    prev_op, op_before_prev;
    double prev_x[NUM_FEAT+1];
    double prev_ypred;
    int    pending, got_success;
    int    last_applied_op;
    uint64_t rng;
    uint8_t *out_buf;
    size_t   out_cap, max_input;
    FILE    *log_fp;
    uint64_t iter;
} mut_state_t;

static uint64_t rng_next(mut_state_t *s){ s->rng^=s->rng<<13; s->rng^=s->rng>>7; s->rng^=s->rng<<17; return s->rng; }
static uint64_t rng_range(mut_state_t *s, uint64_t n){ return n ? rng_next(s)%n : 0; }
static double   rng_double(mut_state_t *s){ return (double)(rng_next(s)>>11)/(double)(1ULL<<53); }

static double marginal_rate(mut_state_t *s, int op){
    op_stats_t *st=&s->stats[op];
    if(st->total_apps==0) return 0.5;
    return (double)st->total_succ/(double)st->total_apps;
}

static void compute_features(mut_state_t *s, int op, int prev, double x[NUM_FEAT+1]){
    op_stats_t *st=&s->stats[op];
    x[0]=1.0;
    x[1]=(st->win_count==0)?0.5:(double)st->win_sum/st->win_count;
    x[2]=marginal_rate(s,op);
    if(!st->ever_succeeded){ x[3]=0.5; }
    else { double age=(double)(s->iter - st->last_success_iter); x[3]=exp(-age/200.0); }
    if(prev<0){ x[4]=x[2]; }
    else {
        double a=PAIR_SHRINK, marg=marginal_rate(s,op);
        double ap=(double)s->pair.apps[prev][op], su=(double)s->pair.succ[prev][op];
        x[4]=(su + a*marg)/(ap + a);
    }
    double cost_eff=(st->total_apps==0)?0.0:(double)st->edges_found/st->total_apps;
    x[5]=cost_eff;
}

static double sigmoidf(double z){ if(z>30) return 1.0; if(z<-30) return 0.0; return 1.0/(1.0+exp(-z)); }
static double lr_logit(lr_model_t *m, double x[NUM_FEAT+1]){
    double z=0.0; for(int i=0;i<=NUM_FEAT;i++) z+=m->w[i]*x[i]; return z;
}
static void lr_update(lr_model_t *m, double x[NUM_FEAT+1], int y){
    double p=sigmoidf(lr_logit(m,x));
    double w=y?POS_WEIGHT:1.0, g=w*(p-(double)y);
    for(int i=0;i<=NUM_FEAT;i++){
        m->w[i]-=LR*g*x[i];
        if(m->w[i]> 20.0) m->w[i]= 20.0;
        if(m->w[i]<-20.0) m->w[i]=-20.0;
    }
}

static int select_op(mut_state_t *s, int prev){
    double score[NUM_OPS], x[NUM_FEAT+1], max_s=-1e9;
    for(int i=0;i<NUM_OPS;i++){
        compute_features(s,i,prev,x);
        score[i]=BETA*lr_logit(&s->model,x);
        if(score[i]>max_s) max_s=score[i];
    }
    double exps[NUM_OPS], total=0.0;
    for(int i=0;i<NUM_OPS;i++){ exps[i]=exp(score[i]-max_s); total+=exps[i]; }
    double r=rng_double(s)*total, cum=0.0;
    for(int i=0;i<NUM_OPS;i++){ cum+=exps[i]; if(r<=cum) return i; }
    return NUM_OPS-1;
}

static void close_iteration(mut_state_t *s, int op, int prev, double x[NUM_FEAT+1], int success){
    op_stats_t *st=&s->stats[op];
    if(st->win_count==WINDOW) st->win_sum-=st->win[st->win_head];
    st->win[st->win_head]=(uint8_t)success; st->win_sum+=success;
    st->win_head=(st->win_head+1)%WINDOW; if(st->win_count<WINDOW) st->win_count++;
    st->total_apps++;
    if(success){ st->total_succ++; st->edges_found++; st->last_success_iter=s->iter; st->ever_succeeded=1; s->total_edges++; }
    if(prev>=0){ s->pair.apps[prev][op]++; if(success) s->pair.succ[prev][op]++; }
    lr_update(&s->model, x, success);
}

static const int8_t  iv8[]  = { -128,-1,0,1,16,32,64,100,127 };
static const int16_t iv16[] = { -32768,-129,128,255,256,512,1000,1024,4096,32767 };
static const int32_t iv32[] = { (int32_t)0x80000000,-100663046,-32769,32768,65535,65536,100663045,0x7fffffff };

static uint8_t *ensure_buf(mut_state_t *s, size_t need){
    if(need>s->out_cap){ s->out_buf=realloc(s->out_buf,need); s->out_cap=need; } return s->out_buf;
}

static size_t op_bitflip(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len) return 0;
    *out=ensure_buf(s,len); memcpy(*out,buf,len);
    int n=1+(int)rng_range(s,4);
    for(int i=0;i<n;i++) (*out)[rng_range(s,len)]^=(uint8_t)(1<<rng_range(s,8));
    return len;
}
static size_t op_byteflip(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len) return 0;
    *out=ensure_buf(s,len); memcpy(*out,buf,len);
    int n=1+(int)rng_range(s,4);
    for(int i=0;i<n;i++) (*out)[rng_range(s,len)]^=0xFF;
    return len;
}
static size_t op_arith(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len) return 0;
    *out=ensure_buf(s,len); memcpy(*out,buf,len);
    size_t pos=rng_range(s,len); int d=(int)(1+rng_range(s,35)); if(rng_range(s,2)) d=-d;
    (*out)[pos]=(uint8_t)((int)(*out)[pos]+d); return len;
}
static size_t op_interesting(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len) return 0;
    *out=ensure_buf(s,len); memcpy(*out,buf,len);
    int g=1<<(int)rng_range(s,3); if((size_t)g>len) g=1;
    size_t pos=rng_range(s,len-(size_t)g+1);
    if(g==1) (*out)[pos]=(uint8_t)iv8[rng_range(s,sizeof iv8)];
    else if(g==2){ uint16_t v=(uint16_t)iv16[rng_range(s,sizeof iv16/sizeof *iv16)]; memcpy(*out+pos,&v,2); }
    else { uint32_t v=(uint32_t)iv32[rng_range(s,sizeof iv32/sizeof *iv32)]; memcpy(*out+pos,&v,4); }
    return len;
}
static size_t op_delete(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(len<2) return 0;
    size_t start=rng_range(s,len-1), dlen=1+rng_range(s,len-start);
    if(dlen>=len) dlen=len-1;
    size_t nlen=len-dlen;
    *out=ensure_buf(s,nlen);
    memcpy(*out,buf,start);
    memcpy(*out+start,buf+start+dlen,len-start-dlen);
    return nlen;
}
static size_t op_insert(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len||len>=s->max_input-32) return 0;
    size_t ilen=1+rng_range(s,32), nlen=len+ilen;
    if(nlen>s->max_input) return 0;
    size_t pos=rng_range(s,len+1);
    *out=ensure_buf(s,nlen);
    memcpy(*out,buf,pos);
    for(size_t i=0;i<ilen;i++) (*out)[pos+i]=(uint8_t)rng_range(s,256);
    memcpy(*out+pos+ilen,buf+pos,len-pos);
    return nlen;
}
static size_t op_overwrite(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    (void)add;(void)addlen; if(!len) return 0;
    *out=ensure_buf(s,len); memcpy(*out,buf,len);
    size_t start=rng_range(s,len), olen=1+rng_range(s,len-start);
    for(size_t i=0;i<olen;i++) (*out)[start+i]=(uint8_t)rng_range(s,256);
    return len;
}
static size_t op_crossover(mut_state_t *s, const uint8_t *buf, size_t len, const uint8_t *add, size_t addlen, uint8_t **out){
    if(!add||addlen<2||len<2) return op_overwrite(s,buf,len,add,addlen,out);
    size_t p1=rng_range(s,len);
    size_t a0=rng_range(s,addlen);
    size_t a1=a0+rng_range(s,addlen-a0);
    size_t midlen=a1-a0;
    size_t nlen=p1+midlen+(len-p1);
    if(nlen>s->max_input){ midlen=0; nlen=len; }
    *out=ensure_buf(s,nlen?nlen:1);
    size_t o=0;
    memcpy(*out+o,buf,p1); o+=p1;
    memcpy(*out+o,add+a0,midlen); o+=midlen;
    memcpy(*out+o,buf+p1,len-p1); o+=(len-p1);
    return o;
}

typedef size_t (*op_fn)(mut_state_t *, const uint8_t *, size_t, const uint8_t *, size_t, uint8_t **);
static op_fn op_table[NUM_OPS] = {
    op_bitflip, op_byteflip, op_arith, op_interesting,
    op_delete,  op_insert,   op_overwrite, op_crossover
};

void *afl_custom_init(void *afl, unsigned int seed){
    (void)afl;
    mut_state_t *s=calloc(1,sizeof(mut_state_t)); if(!s) return NULL;
    s->rng=seed?(uint64_t)seed:(uint64_t)time(NULL);
    for(int i=0;i<20;i++) rng_next(s);
    for(int i=0;i<=NUM_FEAT;i++) s->model.w[i]=0.0;
    s->prev_op=-1; s->op_before_prev=-1; s->last_applied_op=-1;
    s->pending=0; s->got_success=0;
    const char *e=getenv("REGMUT_MAX_INPUT");
    s->max_input=e?(size_t)atol(e):DEFAULT_MAXIN;
    if(s->max_input<64) s->max_input=64;
    s->out_cap=4096; s->out_buf=malloc(s->out_cap);
    const char *lp=getenv("REGMUT_LOG"); if(!lp) lp="regmut.csv";
    s->log_fp=fopen(lp,"w");
    if(s->log_fp){
        fprintf(s->log_fp,"iter,op,prev_op,x1,x2,x3,x4,x5,p,success,w0,w1,w2,w3,w4,w5\n");
        fflush(s->log_fp);
    }
    fprintf(stderr,"[regmut] init: %d ops, window=%d, lr=%.3f, beta=%.1f, pos_w=%.1f, max_input=%zu\n",
            NUM_OPS,WINDOW,LR,BETA,POS_WEIGHT,s->max_input);
    return s;
}

size_t afl_custom_fuzz(void *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf, size_t add_buf_size, size_t max_size){
    mut_state_t *s=(mut_state_t*)data;
    s->iter++;
    if(s->pending){
        int success=s->got_success;
        double p=sigmoidf(lr_logit(&s->model,s->prev_x));
        close_iteration(s,s->prev_op,s->op_before_prev,s->prev_x,success);
        if(s->log_fp){
            fprintf(s->log_fp,"%lu,%s,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                s->iter-1, op_names[s->prev_op],
                s->op_before_prev>=0?op_names[s->op_before_prev]:"none",
                s->prev_x[1],s->prev_x[2],s->prev_x[3],s->prev_x[4],s->prev_x[5],
                p, success,
                s->model.w[0],s->model.w[1],s->model.w[2],s->model.w[3],s->model.w[4],s->model.w[5]);
            if(s->iter%100==0) fflush(s->log_fp);
        }
        s->pending=0; s->got_success=0;
    }
    int prev=s->last_applied_op;
    int op=select_op(s,prev);
    compute_features(s,op,prev,s->prev_x);
    s->prev_ypred=sigmoidf(lr_logit(&s->model,s->prev_x));
    uint8_t *mut=NULL;
    size_t mlen=op_table[op](s,buf,buf_size,add_buf,add_buf_size,&mut);
    if(!mlen||!mut){
        op=OP_BYTEFLIP;
        compute_features(s,op,prev,s->prev_x);
        s->prev_ypred=sigmoidf(lr_logit(&s->model,s->prev_x));
        mlen=op_byteflip(s,buf,buf_size,add_buf,add_buf_size,&mut);
    }
    if(!mlen){ *out_buf=buf; return buf_size; }
    if(mlen>max_size) mlen=max_size;
    if(mlen>s->max_input) mlen=s->max_input;
    s->op_before_prev=prev;
    s->prev_op=op;
    s->last_applied_op=op;
    s->pending=1;
    *out_buf=mut;
    return mlen;
}

void afl_custom_queue_new_entry(void *data, const uint8_t *fn_new, const uint8_t *fn_orig){
    (void)fn_new;(void)fn_orig;
    mut_state_t *s=(mut_state_t*)data;
    if(s->pending) s->got_success=1;
}

void afl_custom_deinit(void *data){
    mut_state_t *s=(mut_state_t*)data;
    fprintf(stderr,"\n[regmut] === итог после %lu итераций ===\n",s->iter);
    fprintf(stderr,"[regmut] веса: bias=%.3f x1=%.3f x2=%.3f x3=%.3f x4=%.3f x5=%.3f\n",
            s->model.w[0],s->model.w[1],s->model.w[2],s->model.w[3],s->model.w[4],s->model.w[5]);
    fprintf(stderr,"[regmut] %-12s %8s %8s %7s %8s\n","Operator","Applied","Success","Rate%","Edges");
    for(int i=0;i<NUM_OPS;i++){
        op_stats_t *st=&s->stats[i];
        double r=st->total_apps?100.0*st->total_succ/st->total_apps:0.0;
        fprintf(stderr,"[regmut] %-12s %8lu %8lu %6.2f%% %8lu\n",
                op_names[i],st->total_apps,st->total_succ,r,st->edges_found);
    }
    fprintf(stderr,"[regmut] === взаимодействие пар (lift = пара/маргинал) ===\n");
    for(int i=0;i<NUM_OPS;i++)
      for(int j=0;j<NUM_OPS;j++){
        uint64_t ap=s->pair.apps[i][j];
        if(ap<30) continue;
        double pr=(double)s->pair.succ[i][j]/ap, mg=marginal_rate(s,j);
        if(mg<=1e-9) continue;
        double lift=pr/mg;
        if(lift>=1.5||lift<=0.67)
            fprintf(stderr,"[regmut]   %s -> %-11s lift=%.2f (n=%lu)\n",op_names[i],op_names[j],lift,ap);
      }
    if(s->log_fp){ fflush(s->log_fp); fclose(s->log_fp); }
    free(s->out_buf);
    free(s);
}
