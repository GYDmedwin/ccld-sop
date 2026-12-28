/* A move requiring a longer pause than the short-window comparison. */
#define main archived_queue_main
#include "queue_fixture.c"
#undef main

int main(int argc,char **argv)
{
    assert(argc==2);
    const char *mode=argv[1];
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_RESERVED","1",1);
    setenv("SOP_PROTECT",!strcmp(mode,"guard")?"1":"0",1);
    for (int k=0;k<node_record_count;k++) {
        nodes[k].index=k;
        nodes[k].name=xstrdup_printf("v%04d",k+1);
        nodes[k].run_job_cnt=(k<2 || k==3);
        node_record_table_ptr[k]=nodes+k;
    }
    t=100;
    uint64_t bits=3,other=8;
    jobs[0]=(job_record_t){.job_id=1,.running=1,.user_id=16402,.node_cnt=2,
        .nodes="v[0001-0002]",.node_bitmap=&bits,.part_ptr=&part};
    command(2,"SOP2:CHECK");
    /* Stay 120 s. Move 60 s + 40 s, or 60 s + 60 s with replay. */
    unsigned replay=!strcmp(mode,"replay")?400:0;
    char cmd[160];
    snprintf(cmd,sizeof(cmd),"SOP3:MOVE:aaaaaaaaaaaaaaaa:60000:500:800:%u:50000:150000:60000:v0002:v[0001-0002]",replay);
    assert(!_sop_intent(jobs,cmd));
    sop_req_t *r=_sop_parent(1);
    assert(r && r->stage==SOP_WAIT && _gain(r,t)==0);
    if (!strcmp(mode,"two") || !strcmp(mode,"urgent")) {
        jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=1,.user_id=16402,
            .part_ptr=&part,.node_bitmap=&other,.nodes="v0004"};
        assert(!_sop_intent(jobs+1,!strcmp(mode,"two")?
            "SOP3:MOVE:bbbbbbbbbbbbbbbb:60000:500:800:0:50000:150000:60000:v0004:v0004":
            "SOP3:NEED:bbbbbbbbbbbbbbbb:60000:v0004"));
    }
    job_details_t pending={.min_nodes=1};
    if (!strcmp(mode,"ordinary"))
        jobs[1]=(job_record_t){.job_id=2,.part_ptr=&part,.pending=1,.user_id=16402,
            .comment="WORK5:100000:1000:50",.details=&pending};
    if (!strcmp(mode,"late")) t+=20000;
    if (!strcmp(mode,"timely")) t+=19999;
    if (!strcmp(mode,"expired")) t+=60000;
    command(2,"SOP2:PASS");
    if (r->stage==SOP_OFFER) {
        assert(r->slot==nodes+2 && _gain(r,t)==0);
        if (!strcmp(mode,"lease")) {
            t+=SOP_LEASE_MS;
            ccld_async_tick();
            assert(r->stage==SOP_DECLINED && sop.health[2]==SOP_READY);
            puts("expired");
            return 0;
        }
        /* A slow restart following native delivery must survive lease expiry. */
        bits=7;
        jobs[0].nodes="v[0001-0003]";
        jobs[0].node_cnt=3;
        nodes[2].run_job_cnt=1;
        _sop_delivered(r);
        t+=75000;
        ccld_async_tick();
        assert(r->stage==SOP_GRANTED);
        assert(!_sop_intent(jobs,"ACK2:aaaaaaaaaaaaaaaa"));
        assert(sop.health[2]==SOP_VERIFIED && sop.health[1]==SOP_IN_USE);
        bits=5;
        jobs[0].nodes="v[0001,0003]";
        jobs[0].node_cnt=2;
        nodes[1].run_job_cnt=0;
        ccld_async_tick();
        assert(sop.health[1]==SOP_SUSPECT);
        command(1,"SOP2:CHECK");
        command(1,"SOP2:PASS");
        assert(sop.health[1]==SOP_READY && sop.health[2]==SOP_VERIFIED);
        puts("moved");
    } else if (sop.health[2]==SOP_LENT) puts("ordinary");
    else if (_sop_parent(2) && _sop_parent(2)->stage==SOP_OFFER) puts("urgent");
    else if (r->stage==SOP_DECLINED) puts("expired");
    else {
        assert(sop.health[2]==SOP_READY && r->stage==SOP_WAIT);
        puts("held");
    }
    return 0;
}
