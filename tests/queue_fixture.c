/* Offline queue stress test. All objects, bitmaps and timestamps below
 * are fixtures. No Slurm installation, network or process creation. */
#define _GNU_SOURCE
#include <assert.h>
#include <sys/types.h>
#include <errno.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#ifdef NDEBUG
#error assert must be enabled
#endif
typedef struct { char *name,*comment; int index,down,drain,run_job_cnt,comp_job_cnt; } node_record_t;
typedef struct { uint64_t *node_bitmap; } partition_t;
typedef struct {
    uint64_t *req_node_bitmap;unsigned min_nodes;char *req_nodes;
} job_details_t;
typedef struct {
    job_details_t *details; int pending;unsigned priority;
    uint32_t job_id,node_cnt,user_id;
    int running;
    char *comment,*name;
    uint64_t *node_bitmap;
    partition_t *part_ptr;
} job_record_t;
typedef struct { char *name,*req_nodes,*dependency,*comment; int min_nodes; unsigned priority; } job_desc_msg_t;
typedef struct { char *comment,*node_names; } update_node_msg_t;
typedef char hostlist_t;
#define hostlist_create(s) strdup(s)
#define hostlist_count(h) 1
#define hostlist_destroy(h) free(h)
static char *hostlist_shift(char *h) { if(!h[0])return NULL;char *v=strdup(h);h[0]=0;return v; }
#define xstrcmp(a,b) strcmp((a),(b))
#define IS_NODE_DOWN(n) ((n)->down)
#define IS_NODE_DRAIN(n) ((n)->drain)
#define IS_NODE_COMPLETING(n) ((n)->comp_job_cnt)
#define IS_NODE_IDLE(n) (!(n)->run_job_cnt)
#define MAX(a,b) ((a)>(b)?(a):(b))
#define IS_JOB_PENDING(j) ((j)->pending)
#define IS_JOB_RUNNING(j) ((j)->running)
#define SLURM_SUCCESS 0
#define MIN(a,b) ((a)<(b)?(a):(b))
#define bit_test(b,i) ((*(b)>>(i))&1ULL)
#define bit_alloc(n) calloc(1,sizeof(uint64_t))
#define bit_set(b,i) (*(b)|=(1ULL<<(i)))
#define bit_set_count(b) __builtin_popcountll(*(b))
#define xfree(p) do{free(p);(p)=NULL;}while(0)
static char *xstrdup_printf(const char *fmt,...){
    char *s=NULL;va_list ap;va_start(ap,fmt);int rc=vasprintf(&s,fmt,ap);va_end(ap);
    assert(rc>=0);return s;
}
static void info(const char *fmt,...) { (void)fmt; }
static struct { const char *cluster_name; } slurm_conf={"ccldpilot"};
static time_t last_node_update,last_job_update;
static int node_record_count=12;
static node_record_t nodes[12],*node_record_table_ptr[12];
static job_record_t jobs[64];
static uint64_t bitmap=4095,*idle_node_bitmap=&bitmap,*avail_node_bitmap=&bitmap;
static partition_t part={&bitmap};
static node_record_t *find_node_record(const char *name){
    for(int i=0;i<12;i++)if(!strcmp(name,nodes[i].name))return &nodes[i];
    return NULL;
}
static job_record_t *find_job_record(unsigned id){return id && id<=64 ? &jobs[id-1]:NULL;}
static uint64_t t;
static int fake_clock(int type,struct timespec *ts){
    (void)type;*ts=(struct timespec){.tv_sec=t/1000,.tv_nsec=(t%1000)*1000000};return 0;
}
static unsigned simulated_releases;
static void queue_job_scheduler(void) {simulated_releases++;}
typedef int list_itr_t;
static int job_list=0;
static list_itr_t *list_iterator_create(int list){
    (void)list; static int it;it=0;return &it;
}
static job_record_t *list_next(list_itr_t *it){
    return *it<64?&jobs[(*it)++]:NULL;
}
static void list_iterator_destroy(list_itr_t *it){(void)it;}
static void _release_job(job_record_t *job,uid_t uid){
    assert(job->user_id==uid);job->priority=1;
}

#define getuid() 16402
#define clock_gettime(a,b) fake_clock(a,b)
#include "../metastack/ccld_async.inc"
#undef getuid
#undef clock_gettime
static void command(int idx,char *msg) {
    update_node_msg_t request={msg,nodes[idx].name};
    assert(ccld_node_command(&request)==0);
}
static void check_slots(void){
    unsigned held=0;
    for(int i=0;i<64;i++){
        sop_req_t *r=&sop.queue[i];
        if(r->stage!=SOP_OFFER) continue;
        unsigned bit=1<<r->slot->index;
        assert(!(held&bit));held|=bit;
        assert(sop.health[r->slot->index]==SOP_LEASED);
    }
    for(int i=0;i<12;i++)assert(((held>>i)&1)==(sop.health[i]==SOP_LEASED));
}
/* Offer feasibility over every labelled arrival order. These offers are
 * counted at admission only, before any lease expiry or real handoff. */
static void order_tests(void) {
    static int order[][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    unsigned counts[5]={0};
    for(unsigned j=0;j<5;j++) {
        unsigned cap=j==4?2:j,guard=j==4?0:MIN(j,2);
        for(int perm=0;perm<6;perm++){
            char quota[8];
            snprintf(quota,sizeof(quota),"%u",cap);
            setenv("SOP_RESERVED",quota,1);
            snprintf(quota,sizeof(quota),"%u",guard);
            setenv("SOP_PROTECT",quota,1);
            for(int i=0;i<(int)cap;i++){command(i,"SOP2:CHECK");command(i,"SOP2:PASS");}
            uint64_t live=3;
            for(int step=0;step<3;step++){
                int id=order[perm][step];
                jobs[id]=(job_record_t){.job_id=id+1,.node_cnt=2,.part_ptr=&part,
                                       .node_bitmap=&live,.running=1};
                char msg[48];
                snprintf(msg,sizeof(msg),"SOP2:%016x:%d:1",id,id!=0);
                t+=190;
                assert(_sop_intent(&jobs[id],msg)==0);
                check_slots();
            }
            if(_sop_parent(2)->stage==SOP_OFFER && _sop_parent(3)->stage==SOP_OFFER)counts[j]++;
            for(int i=0;i<3;i++) {free(jobs[i].comment);jobs[i]=(job_record_t){0};}
            for(int i=0;i<12;i++){free(nodes[i].comment);nodes[i].comment=NULL;}
            memset(&sop,0,sizeof(sop));t=0;
        }
    }
    assert(!counts[0] && !counts[1] && counts[2]==6 && counts[3]==6 && counts[4]==2);
    printf("PASS offline permutations covering both mandatory intents: protected K=0/1/2/3: %u/%u/%u/%u out of 6; unprotected K=2: %u out of 6\n",
           counts[0],counts[1],counts[2],counts[3],counts[4]);
}

static void trial(int mode){
    char *policy=mode==6?"local":"joint";
    setenv("SOP_POLICY",policy,1);
    setenv("SOP_RESERVED","1",1);
    setenv("SOP_PROTECT",mode==5?"1":"0",1);
    uint64_t live=6,need=1;
    job_details_t req_b={.min_nodes=1,.req_node_bitmap=&need};
    jobs[0]=(job_record_t){.job_id=1,.node_cnt=2,.part_ptr=&part,.node_bitmap=&live,.running=1};
    jobs[1]=(job_record_t){.job_id=2,.part_ptr=&part,.details=&req_b,.pending=1,
                .comment=mode==1?"WORK3:198000:3277:4":"WORK3:198000:3277:10000"};
    command(0,"SOP2:CHECK");
    if(mode==2 || mode==7 || mode==9) command(0,"SOP2:REVIEW:700");
    else if(mode==3) command(0,"SOP2:REVIEW:7100");
    else command(0,"SOP2:PASS");
    if(mode==2 || mode==3 || mode==7 || mode==9)jobs[1].pending=0;
    char msg[120];snprintf(msg,sizeof(msg),"SOP3:000000000000abcd:%u:1:18000:66000:99000:3277:150:2900",mode==4);
    if(mode==8)need=2; /* Job needs a different node. */
    assert(_sop_intent(&jobs[0],msg)==0);
    assert(_sop_intent(&jobs[0],msg)==0 && sop.count==1);
    sop_req_t *r=_sop_parent(1);
    assert(_sop_intent(&jobs[0],"SOP3:000000000000abcd:0:1:18000:66000:99000:3277:150:2910")!=0);
    if(mode==2 || mode==7 || mode==9){
        assert(r->stage==SOP_WAIT);
        t=mode==7?3000:800;
        if(mode==9)command(0,"SOP2:FAIL");else command(0,"SOP2:PASS");
    }
    if(mode==0 || mode==3 || mode==5 || mode==7 || mode==9)assert(r->stage==SOP_DECLINED);
    else assert(r->stage==SOP_OFFER);
    assert(jobs[1].priority==(mode==0));
    assert(simulated_releases==(mode==0));
    simulated_releases=0;
    free(jobs[0].comment);free(nodes[0].comment);nodes[0].comment=NULL;
    memset(jobs,0,sizeof(jobs));memset(&sop,0,sizeof(sop));t=0;
}

static void reserve_tests(void) {
    setenv("SOP_POLICY","dynamic",1);
    setenv("SOP_RESERVED","3",1);
    setenv("SOP_PROTECT","0",1);
    assert(_rs_target(2,10000,true)==2 && _rs_target(2,5000,true)==1);
    assert(_rs_target(2,400,true)==0 && _rs_target(2,0,false)==2);
    for(unsigned n=1;n<=12;n++) {
        unsigned last=0;
        for(unsigned d=0;d<=50000;d+=97){
            unsigned k=_rs_target(n,d,true);
            assert(last<=k && k<=n);last=k;
        }
    }
    job_desc_msg_t req={.min_nodes=1,.priority=0,.comment="WORK4"};
    assert(_sop_admit(&req));
    req.priority=1;
    assert(!_sop_admit(&req));
    uint64_t live=7;
    job_details_t opt={.min_nodes=1};
    for(int i=0;i<2;i++){
        jobs[i]=(job_record_t){.job_id=i+1,.node_cnt=3,.part_ptr=&part,
                                 .node_bitmap=&live,.running=1,.user_id=16402};
        assert(!_sop_intent(&jobs[i],"SOP3:RISK:1"));
        assert(!_sop_intent(&jobs[i],"SOP3:RISK:1"));
        assert(_sop_intent(&jobs[i],"SOP3:RISK:0")==EINVAL);
    }
    assert(sop.registered==2);
    command(0,"SOP2:CHECK");command(0,"SOP2:PASS");
    command(1,"SOP2:CHECK");command(1,"SOP2:REVIEW:10000");
    jobs[2]=(job_record_t){.job_id=3,.pending=1,.part_ptr=&part,.details=&opt,
                            .comment="WORK4",.user_id=16402};
    t=7000;ccld_async_tick();
    assert(!jobs[2].priority && sop.health[0]==SOP_READY);
    t=9400;ccld_async_tick();
    assert(jobs[2].priority==1 && *opt.req_node_bitmap==1 && sop.health[0]==SOP_LENT);
    live=3;
    assert(!_sop_intent(&jobs[0],"SOP3:000000000000abcd:1:1:20000:58000:89000:3277:150:2000"));
    assert(sop.queue[0].stage==SOP_WAIT);
    t=10500;ccld_async_tick();
    assert(sop.queue[0].stage==SOP_WAIT && sop.health[0]==SOP_LENT);
    command(1,"SOP2:PASS");
    assert(sop.queue[0].stage==SOP_OFFER && sop.queue[0].slot==&nodes[1]);
    assert(simulated_releases==1 && sop.health[0]==SOP_LENT);
    free(opt.req_nodes);free(opt.req_node_bitmap);free(jobs[0].comment);
    xfree(nodes[0].comment);xfree(nodes[1].comment);
    t=simulated_releases=0;memset(jobs,0,sizeof(jobs));memset(&sop,0,sizeof(sop));
    puts("PASS reserve risk, threshold, duplicate registration, held queue, no recall, late review, hard priority");
}

int main(void){
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_RESERVED","12",1);
    setenv("SOP_PROTECT","10",1);
    uint64_t membership[64];
    for(int i=0;i<12;i++){
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i);
        node_record_table_ptr[i]=&nodes[i];
    }
    reserve_tests();
    for(int m=0;m<10;m++)trial(m);
    puts("PASS 10 goodput arbitration fixtures");
    order_tests();
    setenv("SOP_RESERVED","12",1);setenv("SOP_PROTECT","10",1);
    for(int i=0;i<12;i++){command(i,"SOP2:CHECK"); command(i,"SOP2:PASS");}
    for(int i=0;i<64;i++){
        membership[i]=3;
        jobs[i]=(job_record_t){.job_id=i+1,.node_cnt=2,.part_ptr=&part,
                              .node_bitmap=&membership[i],.running=1};
        char msg[48];snprintf(msg,sizeof(msg),"SOP2:%016x:%d:1",i,i%2);
        t+=17+i%7;
        assert(_sop_intent(&jobs[i],msg)==0);
        assert(_sop_intent(&jobs[i],msg)==0);
        assert(sop.count==(unsigned)i+1);
        check_slots();
    }
    int offers=0,waiting=0,declined=0;
    for(int i=0;i<64;i++){
        offers+=sop.queue[i].stage==SOP_OFFER;
        waiting+=sop.queue[i].stage==SOP_WAIT;
        declined+=sop.queue[i].stage==SOP_DECLINED;
    }
    assert(offers==12 && waiting==22 && declined==30);
    assert(sop.queue[0].stage==SOP_OFFER && sop.queue[2].stage==SOP_OFFER);
    /* Twelve unused leases are reassigned to older blocked jobs. */
    t=2550;ccld_async_tick();check_slots();
    assert(sop.queue[21].stage==SOP_OFFER && sop.queue[43].stage==SOP_OFFER);
    assert(sop.queue[45].stage==SOP_WAIT);
    t=8000;ccld_async_tick();check_slots();
    for(int i=0;i<64;i++) {
        assert(sop.queue[i].stage==SOP_DECLINED);
        free(jobs[i].comment);
    }
    for(int i=0;i<12;i++) {
        assert(sop.health[i]==SOP_READY);free(nodes[i].comment);free(nodes[i].name);
    }
    puts("PASS offline fixture: 64 unique + 64 repeats, 12 simultaneous offers, 22 queued, 30 optional declines, 12 reassigned, 0 leaked");
    return 0;
}
