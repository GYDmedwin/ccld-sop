/* Real private controller, synthetic Slurm objects and monotonic clock. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

#define A "aaaaaaaaaaaaaaaa"
#define B "bbbbbbbbbbbbbbbb"
#define NODELIST "v0002:v[0001-0002]"
#define NEED "SOP3:NEED:" B ":90000:v0004"

/* An unexpected NEED arrives after native delivery. Neither the OFFER lease
 * nor the elapsed handoff is evidence that a node is ready again. */
static void late_need(sop_req_t *move)
{
    assert(move->stage==SOP_OFFER && move->slot==nodes+2);
    *jobs[0].node_bitmap=7;
    jobs[0].node_cnt=3;
    jobs[0].nodes="v[0001-0003]";
    nodes[2].run_job_cnt=1;
    _sop_delivered(move);
    t+=5000;
    assert(!_sop_intent(jobs+1,NEED));
    sop_req_t *hard=_sop_parent(2);
    assert(hard->stage==SOP_WAIT && move->stage==SOP_GRANTED);
    t+=40480-5000;
    ccld_async_tick();
    assert(!_sop_intent(jobs,"ACK2:" A));
    *jobs[0].node_bitmap=5;
    jobs[0].node_cnt=2;
    jobs[0].nodes="v[0001,0003]";
    nodes[1].run_job_cnt=0;
    ccld_async_tick();
    assert(sop.health[1]==SOP_SUSPECT && sop.health[2]==SOP_VERIFIED);
    command(1,"SOP2:CHECK");
    t+=2000;
    assert(!_sop_intent(jobs+1,NEED));
    assert(hard->stage==SOP_WAIT && sop.count==2);
    command(1,"SOP2:PASS");
    assert(hard->stage==SOP_OFFER && hard->slot==nodes+1);
    printf("wait=%llu\n",(unsigned long long)(t-hard->created));
}

int main(int argc,char **argv)
{
    assert(argc==3);
    const char *mode=argv[1];
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_RESERVED","1",1);
    setenv("SOP_PROTECT",!strcmp(mode,"guard")?"1":"0",1);
    setenv("SOP_NEXT_READY","2",1);
    for (int k=0;k<node_record_count;k++) {
        nodes[k].index=k;
        nodes[k].name=xstrdup_printf("v%04d",k+1);
        nodes[k].run_job_cnt=(k<2 || k==3);
        node_record_table_ptr[k]=nodes+k;
    }
    t=100;
    uint64_t bits=3,other=8;
    partition_t urgent={&bitmap,3},ordinary={&bitmap,1};
    jobs[0]=(job_record_t){.job_id=1,.running=1,.user_id=16402,.node_cnt=2,
        .nodes="v[0001-0002]",.node_bitmap=&bits,.part_ptr=&urgent};
    jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=1,.user_id=16402,
        .part_ptr=&ordinary,.node_bitmap=&other,.nodes="v0004"};
    command(2,"SOP2:CHECK");
    int rc=_sop_intent(jobs,argv[2]);
    if (!strcmp(mode,"invalid")) {
        assert(rc==EINVAL && !sop.count);
        puts("invalid");
        return 0;
    }
    assert(!rc && sop.count==1);
    sop_req_t *r=_sop_parent(1);
    assert(r->stage==SOP_WAIT);
    job_details_t pending={.min_nodes=1};
    if (!strcmp(mode,"ordinary") || !strcmp(mode,"other_partition")) {
        jobs[2]=(job_record_t){.job_id=3,.part_ptr=&ordinary,.pending=1,.user_id=16402,
            .details=&pending,.comment="WORK5:100000:1000:100"};
        if (!strcmp(mode,"other_partition")) ordinary.node_bitmap=&other;
    }
    if (!strcmp(mode,"bound"))
        registrations[registrations_n++]=(standby_t){.owner=2,.spare=nodes+2,.consent=3};
    if (!strcmp(mode,"peer"))
        assert(!_sop_intent(jobs+1,"SOP3:MOVE2:" B ":60000:89:448:0:"
            "40000:155000:1000:37000:156000:900:v0004:v0004"));
    if (!strcmp(mode,"uncertain") || !strcmp(mode,"stale_peer")) {
        assert(!_sop_intent(jobs+1,"SOP3:MOVE2:" B ":60000:89:448:0:"
            "40000:155000:60000:37000:156000:53000:v0004:v0004"));
        if (!strcmp(mode,"stale_peer")) t+=500;
    }
    if (!strcmp(mode,"hard")) assert(!_sop_intent(jobs+1,NEED));
    if (!strcmp(mode,"expire")) t=r->until;
    if (!strcmp(mode,"replay")) {
        t+=10524;
        assert(!_sop_intent(jobs,argv[2]));
        assert(_sop_intent(jobs,"SOP3:MOVE:" A ":60000:90:447:0:"
            "37089:155332:62834:" NODELIST)==EINVAL);
        assert(r->priced==100 && r->until==60100);
    }
    if (!strcmp(mode,"refresh")) {
        t+=1000;
        assert(!_sop_intent(jobs,"SOP3:MOVE2:" A ":60000:95:442:0:"
            "37089:155332:62834:37035:155376:52000:" NODELIST));
        assert(r->priced==t && r->until==60100 && r->typical_pause_ms==52000);
        assert(_sop_intent(jobs,argv[2])==EINVAL);
        t+=400;
    }
    command(2,"SOP2:PASS");
    if (!strcmp(mode,"late_need")) {
        late_need(r);
        return 0;
    }
    if (!strcmp(mode,"cancel")) {
        assert(r->stage==SOP_OFFER);
        assert(!_sop_intent(jobs,"SOP3:CANCEL:" A));
        assert(sop.health[2]==SOP_READY && r->stage==SOP_DECLINED);
    }
    if (r->stage==SOP_OFFER) puts("A");
    else if (_sop_parent(2) && _sop_parent(2)->stage==SOP_OFFER) puts("B");
    else if (sop.health[2]==SOP_LENT && borrower[2]==3) puts("ordinary");
    else {
        assert(sop.health[2]==SOP_READY);
        puts(r->stage==SOP_DECLINED?"closed":"held");
    }
    return 0;
}
