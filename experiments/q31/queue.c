/* Exercise the actual included controller code using the archived fake clock. */
#define main archived_queue_main
#include "queue_fixture.c"
#undef main

int main(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","fixed0",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        node_record_table_ptr[i]=nodes+i;
        nodes[i].run_job_cnt=(i>=2);
    }
    uint64_t a=0x1c, b=0x1e0;
    jobs[0]=(job_record_t){.job_id=1,.running=1,.node_cnt=3,.user_id=16402,
                           .part_ptr=&part,.node_bitmap=&a,.nodes="v[0003-0005]"};
    jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=4,.user_id=16402,
                           .part_ptr=&part,.node_bitmap=&b,.nodes="v[0006-0009]"};
    const char *ask="SOP3:ASK:0000000000000001:0:v[0003-0005]";
    const char *need="SOP3:NEED:0000000000000002:20000:v[0006-0009]";
    const char *again="SOP3:NEED:0000000000000003:20000:v[0006-0009]";
    command(0,"SOP2:CHECK");
    command(0,"SOP2:FAIL");
    command(1,"SOP2:CHECK");
    command(1,"SOP2:REVIEW:5000");
    t=100;
    assert(!_sop_intent(jobs,ask));
    assert(!strcmp(jobs[0].comment,"QUOTE:0000000000000001:v0002:4900"));
    t=5010;
    assert(!_sop_intent(jobs,ask));
    assert(!strcmp(jobs[0].comment,"QUOTE:0000000000000001:none:unknown"));
    command(1,"SOP2:PASS");
    for (int i=0;i<100;i++) assert(!_sop_intent(jobs,ask));
    assert(!strcmp(jobs[0].comment,"QUOTE:0000000000000001:v0002:0"));
    assert(!sop.count && sop.health[1]==SOP_READY);
    jobs[1].restart_cnt=1;
    assert(_sop_intent(jobs+1,need)==EINVAL);
    jobs[1].restart_cnt=0;
    assert(_sop_intent(jobs+1,"SOP3:NEED:0000000000000002:20000:v[0006-0008,0010]")==EINVAL);
    assert(!_sop_intent(jobs+1,need));
    assert(!_sop_intent(jobs+1,need) && sop.count==1);
    assert(_sop_intent(jobs+1,again)==EBUSY);
    assert(_sop_parent(2)->stage==SOP_OFFER && _sop_parent(2)->slot==nodes+1);
    assert(!_sop_intent(jobs,ask));
    assert(!strcmp(jobs[0].comment,"QUOTE:0000000000000001:none:unknown"));
    t+=SOP_LEASE_MS;
    ccld_async_tick();
    assert(_sop_parent(2)->stage==SOP_DECLINED);
    command(1,"SOP2:SUSPECT");
    command(1,"SOP2:CHECK");
    assert(!_sop_intent(jobs+1,again));
    assert(_sop_parent(2)->stage==SOP_WAIT);
    assert(_sop_intent(jobs+1,need)==EINVAL);
    command(1,"SOP2:PASS");
    assert(_sop_parent(2)->stage==SOP_OFFER);
    jobs[1].nodes="v[0006-0008,0010]";
    ccld_async_tick();
    assert(_sop_parent(2)->stage==SOP_DECLINED && sop.health[1]==SOP_READY);
    puts("PASS: nonbinding quotes, ETA expiry, duplicate, lease, recheck, membership");
    return 0;
}
