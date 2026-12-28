/* Exercise the native handlers with the existing deterministic Slurm fixture. */
#define main old_main
#include "queue_fixture.c"
#undef main
int main(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","adaptive",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
    setenv("SOP_WINDOW_MS","1000",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i!=1);
        node_record_table_ptr[i]=nodes+i;
    }
    uint64_t a=12,c=112;
    jobs[0]=(job_record_t){.job_id=1,.running=1,.node_cnt=2,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&a,.nodes="v[0003-0004]"};
    jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=3,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&c,.nodes="v[0005-0007]"};
    assert(!_sop_intent(jobs,"SOP3:RISK:1111111111111111:1:0:none:v[0003-0004]"));
    assert(!_sop_intent(jobs+1,"SOP3:RISK:2222222222222222:1:1:v0007:v[0005-0007]"));
    assert(_pressure_report("1:9900:150")==EINVAL && sop.guard==2);
    assert(!_sop_intent(jobs,"SOP3:ASK:8888888888888888:0:v[0003-0004]"));
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(!live.open && !pressure.count);
    t=50;
    const char *request="SOP3:NEED:4444444444444444:30000:v[0003-0004]";
    assert(!_sop_intent(jobs,request) && !_sop_intent(jobs,request));
    assert(pressure.count==1 && live.open==1 && pressure.target==1);
    assert(_sop_parent(1)->slot==nodes+1 && !live.events[0].slot);
    nodes[1].run_job_cnt=1;
    a|=2;
    _sop_delivered(_sop_parent(1));
    assert(!_sop_intent(jobs,"ACK2:4444444444444444"));
    assert(live.events[0].slot==nodes+1 && live.open==1);
    /* Expiration removes the observation, not the missing capacity. */
    t=1050;
    ccld_async_tick();
    assert(pressure.count==1);
    t++;
    ccld_async_tick();
    assert(!pressure.count && live.open==1 && sop.guard==2);
    c=96; jobs[1].nodes="v[0006-0007]";
    const char *take="SOP3:TAKE:2222222222222222:dddddddddddddddd:v[0006-0007]";
    assert(_sop_intent(jobs+1,"SOP3:LOCAL:2222222222222222")==EINVAL);
    assert(_sop_intent(jobs+1,"SOP3:TAKE:3333333333333333:dddddddddddddddd:v[0006-0007]")==EINVAL);
    assert(_sop_intent(jobs+1,"SOP3:TAKE:2222222222222222:dddddddddddddddd:v[0005-0007]")==EINVAL);
    nodes[6].drain=1;
    assert(_sop_intent(jobs+1,take)==EINVAL);
    nodes[6].drain=0;
    assert(!_sop_intent(jobs+1,take) && !_sop_intent(jobs+1,take));
    assert(_sop_intent(jobs+1,"SOP3:TAKE:2222222222222222:cccccccccccccccc:v[0006-0007]")==EINVAL);
    assert(_sop_intent(jobs+1,"SOP3:NEED:dddddddddddddddd:30000:v[0006-0007]")==EBUSY);
    assert(!_sop_intent(jobs+1,"SOP3:LOCAL:2222222222222222"));
    assert(pressure.target==2 && live.open==2 && pressure.count==1);
    nodes[1].run_job_cnt=0;
    ccld_async_tick();
    command(1,"SOP2:CHECK");
    command(1,"SOP2:REVIEW:500");
    command(1,"SOP2:FAIL");
    assert(live.open==2 && sop.health[1]==SOP_QUARANTINED);
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(live.open==1 && !live.events[0].open && live.events[1].open);
    update_node_msg_t replay={"SOP2:PASS",nodes[1].name};
    assert(ccld_node_command(&replay)==EINVAL);
    command(1,"SOP2:SUSPECT");
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(live.open==1 && pressure.target==2);
    nodes[6].run_job_cnt=0;
    ccld_async_tick();
    command(6,"SOP2:CHECK");
    command(6,"SOP2:PASS");
    assert(!live.open && pressure.target==2);
    command(1,"SOP2:SUSPECT");
    command(6,"SOP2:SUSPECT");
    t=2050;
    assert(!_sop_intent(jobs,"SOP3:NEED:ffffffffffffffff:10:v[0003-0004]"));
    assert(live.open==1 && pressure.count==2 && pressure.target==2);
    t=2061;
    ccld_async_tick();
    assert(_sop_parent(1)->stage==SOP_DECLINED);
    assert(!live.open && pressure.count==1 && pressure.target==1);
    puts("PASS: cold start, idempotency, consent, aging, timeout, review and actual replenishment");
    return 0;
}
