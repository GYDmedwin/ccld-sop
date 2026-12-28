/* Synthetic clock and Slurm objects, production request and dispatch paths. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

#define MODE(s) (!strcmp(mode,(s)))
#define A "aaaaaaaaaaaaaaaa"
#define B "bbbbbbbbbbbbbbbb"
#define C "cccccccccccccccc"
#define MOVE "SOP3:MOVE2:" A ":60000:89:448:0:37089:155332:62834:37035:155376:42493:v0002:v[0001-0002]"

int main(int argc,char **argv)
{
    assert(argc==3);
    const char *mode=argv[1];
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","adaptive",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT",MODE("fixed")?"1":"0",1);
    setenv("SOP_WINDOW_MS",MODE("expired_history")?"1000":"65000",1);
    if (!strcmp(argv[2],"default")) unsetenv("SOP_COVER_MS");
    else setenv("SOP_COVER_MS",argv[2],1);
    for (int k=0;k<node_record_count;k++) {
        nodes[k].index=k;
        nodes[k].name=xstrdup_printf("v%04d",k+1);
        nodes[k].run_job_cnt=(k<2 || k==3 || k==5);
        node_record_table_ptr[k]=nodes+k;
    }
    t=100;
    uint64_t bits=3,other=8,third=32,domain=bitmap;
    partition_t limited={&domain,0};
    jobs[0]=(job_record_t){.job_id=1,.running=1,.user_id=16402,.node_cnt=2,
        .nodes="v[0001-0002]",.node_bitmap=&bits,.part_ptr=&part};
    jobs[1]=(job_record_t){.job_id=2,.running=1,.user_id=16402,.node_cnt=1,
        .nodes="v0004",.node_bitmap=&other,.part_ptr=&part};
    jobs[2]=(job_record_t){.job_id=3,.running=1,.user_id=16402,.node_cnt=1,
        .nodes="v0006",.node_bitmap=&third,.part_ptr=&limited};
    assert(!_sop_intent(jobs+1,"SOP3:RISK:1111111111111111:1:0:none:v0004"));
    if (!MODE("cold")) {
        /* A cancelled request leaves a historical observation only. */
        assert(!_sop_intent(jobs+1,"SOP3:NEED:1111111111111112:60000:v0004"));
        assert(!_sop_intent(jobs+1,"SOP3:CANCEL:1111111111111112"));
        assert(!live.open && pressure.count==1 && sop.guard==1);
    }
    if (MODE("incompatible") || MODE("current_incompatible")) {
        domain&=~(1ULL<<(MODE("incompatible")?4:2));
        assert(!_sop_intent(jobs+2,"SOP3:RISK:2222222222222222:1:0:none:v0006"));
    }
    command(2,"SOP2:CHECK");
    command(4,"SOP2:CHECK");
    if (!MODE("unknown"))
        command(4,MODE("slow") || MODE("rolling")?"SOP2:REVIEW:5001":"SOP2:REVIEW:5000");
    if (MODE("expired_history")) t+=1001;
    if (MODE("overdue")) t+=5000;
    if (MODE("failed")) command(4,"SOP2:FAIL");
    if (MODE("new_round")) {
        command(4,"SOP2:FAIL");
        command(4,"SOP2:CHECK");
    }
    if (MODE("bound")) registrations[registrations_n++]=(standby_t){
        .owner=3,.spare=nodes+4,.consent=1,.allow_hard=true};
    if (MODE("swapped")) sop.queue[sop.count++]=(sop_req_t){
        .jid=3,.source=nodes+9,.slot=nodes+4,.stage=SOP_ACK};
    if (MODE("referral")) sop.referral[4][0]='a';
    if (MODE("busy")) nodes[4].run_job_cnt=1;
    if (MODE("drain")) nodes[4].drain=1;
    if (MODE("peer"))
        assert(!_sop_intent(jobs+2,"SOP3:MOVE2:" C ":60000:89:448:0:"
            "37089:155332:62834:37035:155376:42493:v0006:v0006"));
    if (MODE("hard") || MODE("hard_elsewhere")) {
        if (MODE("hard_elsewhere")) domain=third;
        assert(!_sop_intent(jobs+2,"SOP3:NEED:" C ":60000:v0006"));
    }
    job_details_t pending={.min_nodes=1};
    if (MODE("ordinary"))
        jobs[3]=(job_record_t){.job_id=4,.pending=1,.user_id=16402,.part_ptr=&part,
            .details=&pending,.comment="WORK5:100000:1000:100"};
    assert(!_sop_intent(jobs,MODE("legacy")?
        "SOP3:MOVE:" A ":60000:89:448:0:37089:155332:40000:v0002:v[0001-0002]":MOVE));
    sop_req_t *r=_sop_parent(1);
    assert(r->stage==SOP_WAIT);
    command(2,"SOP2:PASS");
    if (MODE("rolling")) {
        assert(r->stage==SOP_WAIT);
        t++;
        ccld_async_tick();
    }
    if (MODE("hard")) {
        assert(_sop_parent(3)->stage==SOP_OFFER && _sop_parent(3)->slot==nodes+2);
        assert(r->stage==SOP_WAIT);
        puts("hard");
    } else if (r->stage==SOP_OFFER) {
        assert(sop.guard==1 && r->slot==nodes+2 && sop.health[2]==SOP_LEASED);
        if (MODE("delay") || MODE("check_failure")) {
            bits=7;
            jobs[0].nodes="v[0001-0003]";
            jobs[0].node_cnt=3;
            nodes[2].run_job_cnt=1;
            _sop_delivered(r);
            t+=2000;
            assert(!_sop_intent(jobs+1,"SOP3:NEED:" B ":90000:v0004"));
            sop_req_t *hard=_sop_parent(2);
            t+=4000; /* The forecast passed. A real result is still absent. */
            ccld_async_tick();
            assert(hard->stage==SOP_WAIT && sop.health[4]==SOP_CHECKING);
            if (MODE("check_failure")) {
                command(4,"SOP2:FAIL");
                assert(hard->stage==SOP_WAIT && sop.health[4]==SOP_QUARANTINED);
                puts("quarantined");
            } else {
                command(4,"SOP2:PASS");
                assert(hard->stage==SOP_OFFER && hard->slot==nodes+4);
                assert(t-hard->created==4000 && live.open==1);
                puts("rechecked");
            }
        } else puts("move");
    } else {
        assert(r->stage==SOP_WAIT && sop.health[2]==SOP_READY);
        puts("held");
    }
    return 0;
}
