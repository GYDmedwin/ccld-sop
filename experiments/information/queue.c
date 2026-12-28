/* Offline only. The fixture includes the unmodified MetaStack dispatch code. */
#define main old_main
#include "queue_fixture.c"
#undef main

/* Same 12-second score can hide different rates of decay. */
static void fixed_window(void)
{
    sop_req_t a = {.priced=100, .remaining=120, .full_us=100000,
                   .small_us=200000, .cold=2000};
    sop_req_t b = a;
    b.small_us = 300000;
    b.cold = 4000;
    unsigned ordinary;
    assert(_work("WORK5:400000:1200:100",&ordinary) && ordinary==27);
    assert(_gain(&a,100)==40 && _gain(&b,100)==40);
    assert(_gain(&a,3100)==25 && _gain(&b,3100)==30);
    assert(_gain(&a,3100)<ordinary && _gain(&b,3100)>ordinary);
}

/* Same score AND decay rate, but a different response to a shorter horizon. */
static void shorter_window(void)
{
    setenv("SOP_NEXT_READY","1",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=i>=2;
        node_record_table_ptr[i]=nodes+i;
    }
    jobs[0]=(job_record_t){.job_id=1,.part_ptr=&part};
    jobs[1]=(job_record_t){.job_id=2,.part_ptr=&part,.comment="WORK5:90000:3000:120"};
    sop.health[0]=SOP_READY;
    sop.health[1]=SOP_CHECKING;
    review_until[1]=2100;
    sop_req_t a = {.jid=1, .priced=100, .until=30100, .remaining=120,
                   .full_us=100000, .small_us=200000, .cold=2000};
    sop_req_t b = a;
    b.full_us=80000;
    b.cold=4000;
    unsigned work, later;
    assert(_work(jobs[1].comment,&work) && work==100);
    assert(_work_for(jobs[1].comment,&later,10000) && later==77);
    assert(_gain(&a,100)==40 && _gain(&b,100)==40);
    assert(_gain(&a,2100)==30 && _gain(&b,2100)==30);
    assert(_gain_for(&a,2100,10000)==20 && _gain_for(&b,2100,10000)==15);
    assert(!_move_first(nodes,&a,jobs+1,100,40,work));
    assert( _move_first(nodes,&b,jobs+1,100,40,work));
}

int main(void)
{
    assert(JOINT_MS==12000);
    fixed_window();
    shorter_window();
    sop_req_t r = {.priced=100};
    unsigned initial;
    int fields;
    while ((fields=scanf("%u%u%u%u%u%u",&r.remaining,&r.redo,&r.full_us,
                         &r.small_us,&r.cold,&initial))!=EOF) {
        assert(fields==6 && r.full_us>0 && r.full_us<r.small_us);
        for (unsigned ms=0;ms<=JOINT_MS;ms++) {
            unsigned elapsed=ms*1000/r.small_us;
            unsigned projected=initial>elapsed ? initial-elapsed : 0;
            assert(_gain(&r,r.priced+ms)==projected);
        }
        puts("ok");
    }
    return 0;
}
