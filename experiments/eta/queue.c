/* Compile the actual scheduler with fake native objects and a controlled clock. */
#define main old_main
#include "queue_fixture.c"
#undef main

int main(int argc, char **argv)
{
    assert(argc==2);
    const char *mode=argv[1];
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
    setenv("SOP_NEXT_READY",!strcmp(mode,"off")?"0":"1",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=i>=2;
        node_record_table_ptr[i]=nodes+i;
    }
    t=100;
    if (!strcmp(mode,"history") || !strcmp(mode,"overdue") || !strcmp(mode,"override")) {
        sop.health[1]=SOP_VERIFIED;
        _sop_set(nodes+1,SOP_SUSPECT,0,"released_needs_check");
        command(1,"SOP2:CHECK");
        t+=4000;
        command(1,"SOP2:PASS");
        assert(last_return_ms==4000 && !returned_at[1]);
        sop.health[1]=SOP_VERIFIED;
        _sop_set(nodes+1,SOP_SUSPECT,0,"released_needs_check");
    }
    if (strcmp(mode,"history")) {
        command(1,"SOP2:CHECK");
        if (!strcmp(mode,"override")) command(1,"SOP2:REVIEW:1000");
        else if (strcmp(mode,"unknown")) command(1,"SOP2:REVIEW:4000");
    }
    if (!strcmp(mode,"overdue")) t+=4100;
    if (!strcmp(mode,"fail")) command(1,"SOP2:FAIL");
    if (!strcmp(mode,"expired_history")) {
        sop.health[1]=SOP_VERIFIED;
        _sop_set(nodes+1,SOP_SUSPECT,0,"released_needs_check");
        last_return_ms=4000;
        t+=4100;
    }
    if (!strcmp(mode,"drain")) nodes[1].drain=1;
    uint64_t mask=12;
    jobs[0]=(job_record_t){.job_id=1,.running=1,.user_id=16402,.node_cnt=2,
        .part_ptr=&part,.node_bitmap=&mask,.nodes="v[0003-0004]"};
    job_details_t d={.min_nodes=1};
    jobs[1]=(job_record_t){.job_id=2,.pending=1,.user_id=16402,.part_ptr=&part,
        .comment="WORK5:86000:3100:108",.details=&d};
    if (!strcmp(mode,"restricted")) {
        registrations[registrations_n++]=(standby_t){.owner=1,.spare=nodes+1,.consent=2,.borrower=2};
    }
    const char *move="SOP3:MOVE:1234567890abcdef:30000:192:168:0:45000:157000:3600:v0004:v[0003-0004]";
    assert(!_sop_intent(jobs,move));
    sop_req_t *r=_sop_parent(1);
    assert(_gain(r,t)==92 && _gain_for(r,t+4000,8000)==22);
    if (!strcmp(mode,"deadline")) r->until=t+3500;
    if (!strcmp(mode,"hard")) {
        uint64_t other=48;
        jobs[2]=(job_record_t){.job_id=3,.node_cnt=2,.part_ptr=&part,.user_id=16402,
            .node_bitmap=&other,.running=1,.nodes="v[0005-0006]"};
        assert(!_sop_intent(jobs+2,"SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v[0005-0006]"));
        command(0,"SOP2:CHECK");
        command(0,"SOP2:PASS");
        assert(_sop_parent(3)->slot==nodes && _sop_parent(3)->stage==SOP_OFFER);
        assert(!simulated_releases && r->stage==SOP_WAIT);
        puts("hard");return 0;
    }
    command(0,"SOP2:CHECK");
    command(0,"SOP2:PASS");
    assert(sop.health[1]!=SOP_READY && sop.health[1]!=SOP_LEASED && sop.health[1]!=SOP_LENT);
    if (r->stage==SOP_OFFER) {
        assert(r->slot==nodes && !simulated_releases);
        puts("move");
    } else {
        assert(r->stage==SOP_WAIT && simulated_releases==1 && sop.health[0]==SOP_LENT);
        puts("ordinary");
    }
}
