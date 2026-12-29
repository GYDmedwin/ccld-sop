/* Exercise real request handlers with the private synthetic Slurm API. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

#define A "aaaaaaaaaaaaaaaa"
#define B "bbbbbbbbbbbbbbbb"
#define C "cccccccccccccccc"
#define BID(key,delay,names) "SOP3:MOVE2:" key ":60000:89:448:0:37089:155332:" delay ":37035:155376:42493:" names
#define ONE "v0002:v[0001-0002]"
#define TWO "v0005:v[0004-0005]"
#define CASE(s) (!strcmp(mode,s))

int main(int argc,char **argv)
{
    assert(argc==2);
    const char *mode=argv[1];
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    bool risk=!strncmp(mode,"risk",4);
    setenv("SOP_POLICY",risk?"adaptive":"unified",1);
    if (risk) setenv("SOP_WINDOW_MS","65000",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT",(risk || CASE("guard"))?"1":"0",1);
    setenv("SOP_NEXT_READY","2",1);
    t=100;
    uint64_t a=3,b=24,domain=bitmap;
    partition_t first={&bitmap,1},second={&domain,3};
    for (int i=0;i<node_record_count;i++) {
        node_record_table_ptr[i]=nodes+i;
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=bit_test(&a,i)||bit_test(&b,i);
    }
    jobs[0]=(job_record_t){.job_id=1,.user_id=16402,.running=1,.node_cnt=2,
        .nodes="v[0001-0002]",.node_bitmap=&a,.part_ptr=&first};
    jobs[1]=(job_record_t){.job_id=2,.user_id=16402,.running=1,.node_cnt=2,
        .nodes="v[0004-0005]",.node_bitmap=&b,.part_ptr=&second};
    command(2,"SOP2:CHECK");
    if (risk) {
        domain&=~(1ULL<<5);
        assert(!_sop_intent(jobs+1,"SOP3:RISK:" C ":1:0:none:v[0004-0005]"));
        command(5,"SOP2:CHECK");
        command(2,"SOP2:PASS");
        if (!CASE("risk_checking")) command(5,"SOP2:PASS");
        if (CASE("risk_reversed")) domain^=(1ULL<<5)|(1ULL<<2);
        if (CASE("risk_move")) {
            assert(!_sop_intent(jobs,BID(A,"48000",ONE)));
            assert(_sop_parent(1)->slot==nodes+5);
        } else {
            job_details_t d={.min_nodes=1};
            jobs[2]=(job_record_t){.job_id=3,.pending=1,.user_id=16402,
                .part_ptr=&first,.details=&d,.comment="WORK5:80000:2000:99"};
            ccld_async_tick();
            if (CASE("risk_checking")) assert(!d.req_nodes);
            else assert(d.req_nodes && !strcmp(d.req_nodes, CASE("risk_reversed")?"v0003":"v0006"));
        }
        assert(!_sop_intent(jobs+1,"SOP3:NEED:" B ":60000:v[0004-0005]"));
        assert(_sop_parent(2)->stage==SOP_OFFER);
        puts(_sop_parent(2)->slot->name);
        return 0;
    }
    if (!strncmp(mode,"hard",4)) {
        if (CASE("hard_tie")) second.priority_tier=1;
        if (CASE("hard_partition")) domain&=~(1ULL<<2);
        assert(!_sop_intent(jobs,"SOP3:NEED:" A ":60000:v[0001-0002]"));
        t++;
        assert(!_sop_intent(jobs+1,"SOP3:NEED:" B ":60000:v[0004-0005]"));
        if (CASE("hard_changed")) first.priority_tier=4;
        command(2,"SOP2:PASS");
        check_slots();
        assert((_sop_parent(1)->stage==SOP_OFFER)!=(_sop_parent(2)->stage==SOP_OFFER));
        puts(_sop_parent(2)->stage==SOP_OFFER?"second":"first");
        return 0;
    }
    if (CASE("repeat")) {
        assert(!_sop_intent(jobs,BID(A,"48000",ONE)));
        command(2,"SOP2:PASS");
        assert(_sop_parent(1)->slot==nodes+2);
        a=7; jobs[0].nodes="v[0001-0003]"; nodes[2].run_job_cnt=1;
        _sop_delivered(_sop_parent(1));
        assert(!_can_depart(jobs,nodes+2));
        assert(!_sop_intent(jobs,"ACK2:" A));
        a=5; jobs[0].nodes="v[0001,0003]"; nodes[1].run_job_cnt=0;
        ccld_async_tick();
        command(1,"SOP2:CHECK");
        command(1,"SOP2:PASS");
        assert(_can_depart(jobs,nodes+2) && !_can_depart(jobs+1,nodes+2));
        nodes[2].run_job_cnt=2;
        assert(!_can_depart(jobs,nodes+2));
        nodes[2].run_job_cnt=1;
        assert(!_sop_intent(jobs,BID(C,"48000","v0003:v[0001,0003]")));
        sop_req_t *r=_sop_parent(1);
        assert(r->stage==SOP_OFFER && r->slot==nodes+1);
        a=7; jobs[0].nodes="v[0001-0003]"; nodes[1].run_job_cnt=1;
        _sop_delivered(r);
        assert(_sop_intent(jobs,"ACK2:" A)==EINVAL);
        assert(!_sop_intent(jobs,"ACK2:" C));
        assert(sop.health[2]==SOP_IN_USE && !_can_depart(jobs,nodes+2));
        a=3; jobs[0].nodes="v[0001-0002]"; nodes[2].run_job_cnt=0;
        ccld_async_tick();
        assert(sop.health[2]==SOP_SUSPECT);
        command(2,"SOP2:CHECK");
        command(2,"SOP2:PASS");
        assert(sop.health[2]==SOP_READY && sop.health[1]==SOP_VERIFIED);
        puts("verified");
        return 0;
    }
    command(5,"SOP2:CHECK");
    if (CASE("partial")) domain&=~(1ULL<<5);
    assert(!_sop_intent(jobs,CASE("positive")?BID(A,"48000",ONE):BID(A,"62834",ONE)));
    assert(!_sop_intent(jobs+1,CASE("positive")?BID(B,"48000",TWO):BID(B,"62834",TWO)));
    command(2,"SOP2:PASS");
    assert(_gain(_sop_parent(1),t)==0 && _gain(_sop_parent(2),t)==0);
    assert(sop.health[2]==SOP_READY);
    command(5,CASE("failed")?"SOP2:FAIL":"SOP2:PASS");
    ccld_async_tick();
    check_slots();
    printf("%u\n",(unsigned)(_sop_parent(1)->stage==SOP_OFFER)
        +(unsigned)(_sop_parent(2)->stage==SOP_OFFER));
}
