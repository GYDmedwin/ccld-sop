/* Same controller implementation, fake native objects and deterministic time. */
#define main previous_main
#include "queue_fixture.c"
#undef main

int main(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_RESERVED","3",1);
    setenv("SOP_PROTECT","1",1);
    for (int k=0;k<node_record_count;k++) {
        nodes[k].index=k;
        nodes[k].name=xstrdup_printf("v%04d",k+1);
        nodes[k].run_job_cnt=(k>=2);
        node_record_table_ptr[k]=&nodes[k];
    }
    uint64_t a=12,c=48;
    jobs[0]=(job_record_t){.job_id=1,.running=1,.node_cnt=2,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&a,.nodes="v[0003-0004]"};
    jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=2,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&c,.nodes="v[0005-0006]"};
    job_details_t d={.min_nodes=1};
    jobs[2]=(job_record_t){.job_id=3,.part_ptr=&part,.pending=1,.user_id=16402,
        .comment="WORK5:80000:2000:99",.details=&d};
    const char *move="SOP3:MOVE:1234567890abcdef:30000:80:480:0:40000:160000:3000:v0004:v[0003-0004]";
    assert(!_sop_intent(jobs,move));
    assert(!_sop_intent(jobs,move) && sop.count==1);
    assert(_sop_intent(jobs,"SOP3:NEED:1234567890abcdef:30000:v[0003-0004]")==EINVAL);
    assert(_gain(_sop_parent(1),t)==150); /* 225 vs 75, beats 99 */
    t=1600;
    assert(_gain(_sop_parent(1),t)==140); /* replay ten more */
    assert(!_sop_intent(jobs,"SOP3:MOVE:1234567890abcdef:30000:90:470:2:40000:160000:3000:v0004:v[0003-0004]"));
    assert(_gain(_sop_parent(1),t)==148 && _sop_parent(1)->until==30000);
    assert(_sop_intent(jobs,move)==EINVAL);
    command(0,"SOP2:CHECK");
    command(0,"SOP2:PASS");
    assert(sop.health[0]==SOP_READY && !simulated_releases);
    assert(!_sop_intent(jobs+1,"SOP3:NEED:3333333333333333:20000:v[0005-0006]"));
    assert(_sop_parent(2)->stage==SOP_OFFER && sop.health[0]==SOP_LEASED);
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    /* No permanent reduction of the guard for a past hard allocation. */
    assert(sop.health[1]==SOP_READY && _sop_parent(1)->stage==SOP_WAIT);
    sop.guard=0;
    ccld_async_tick();
    assert(_sop_parent(1)->stage==SOP_OFFER && _sop_parent(1)->slot==nodes+1);
    assert(!_sop_intent(jobs,"SOP3:CANCEL:1234567890abcdef"));
    assert(sop.health[1]==SOP_LENT && simulated_releases==1);
    ccld_async_tick();
    assert(sop.health[1]==SOP_LENT); /* released but still pending */
    jobs[2].pending=0;
    jobs[2].running=1;
    nodes[1].run_job_cnt=1;
    ccld_async_tick();
    assert(sop.health[1]==SOP_LENT);
    jobs[2].running=0;
    nodes[1].run_job_cnt=0;
    nodes[1].comp_job_cnt=1;
    ccld_async_tick();
    assert(sop.health[1]==SOP_LENT);
    nodes[1].comp_job_cnt=0;
    ccld_async_tick();
    assert(sop.health[1]==SOP_SUSPECT);
    assert(!_sop_intent(jobs,"SOP3:MOVE:1234567890abcdee:30000:99:461:3:40000:160000:3000:v0004:v[0003-0004]"));
    command(1,"SOP2:CHECK");
    command(1,"SOP2:FAIL");
    assert(sop.health[1]==SOP_QUARANTINED && _sop_parent(1)->stage==SOP_WAIT);
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(_sop_parent(1)->stage==SOP_OFFER);
    nodes[1].run_job_cnt=1;
    assert(_sop_intent(jobs,"SOP3:CANCEL:1234567890abcdee")==EBUSY);
    a|=2;
    _sop_delivered(_sop_parent(1));
    assert(_sop_intent(jobs,"SOP3:CANCEL:1234567890abcdee")==EBUSY);
    a&=~2;
    nodes[1].run_job_cnt=0;
    assert(!_sop_intent(jobs,"SOP3:CANCEL:1234567890abcdee"));
    assert(sop.health[1]==SOP_SUSPECT && sop.health[3]==SOP_NORMAL);
    assert(!_sop_intent(jobs,"SOP3:MOVE:1234567890abcded:30000:104:456:0:40000:160000:3000:v0004:v[0003-0004]"));
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(_sop_parent(1)->stage==SOP_OFFER);
    nodes[1].run_job_cnt=1;
    a|=2;
    _sop_delivered(_sop_parent(1));
    assert(!_sop_intent(jobs,"ACK2:1234567890abcded"));
    assert(sop.health[3]==SOP_IN_USE && sop.health[1]==SOP_VERIFIED);
    ccld_async_tick();
    assert(sop.health[3]==SOP_IN_USE);
    a&=~8;
    nodes[3].run_job_cnt=0;
    ccld_async_tick();
    assert(sop.health[3]==SOP_SUSPECT);
    puts("PASS: guard, repricing, priority, cancellation, recheck, shrink");
    return 0;
}
