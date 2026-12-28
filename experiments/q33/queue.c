#define main old_main
#include "queue_fixture.c"
#undef main

int main(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","standby",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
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
    job_details_t d={.min_nodes=1};
    jobs[2]=(job_record_t){.job_id=3,.part_ptr=&part,.pending=1,.user_id=16402,
        .comment="WORK5:80000:2000:99",.details=&d};
    ccld_async_tick();
    assert(!_sop_intent(jobs,"SOP3:RISK:1111111111111111:1:0:none:v[0003-0004]"));
    assert(!_sop_intent(jobs+1,"SOP3:RISK:2222222222222222:1:1:v0007:v[0005-0007]"));
    assert(sop.guard==1 && !_registration(2)->asked);
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(_registration(2)->asked==3 && !jobs[2].priority);
    const char *yes="SOP3:GIVE:2222222222222222:v0007:3:v[0005-0007]";
    assert(_sop_intent(jobs+1,"SOP3:GIVE:3333333333333333:v0007:3:v[0005-0007]")==EINVAL);
    /* Cover disappears between proposal and owner reply. */
    command(1,"SOP2:SUSPECT");
    assert(!_sop_intent(jobs+1,yes));
    assert(!_registration(2)->consent && !_registration(2)->asked);
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(!_sop_intent(jobs+1,yes) && _registration(2)->consent==3);
    assert(_sop_intent(jobs+1,"SOP3:LOCAL:2222222222222222")==EINVAL);
    ccld_async_tick();
    assert(!jobs[2].priority && sop.health[6]==SOP_IN_USE);
    c=48; jobs[1].nodes="v[0005-0006]";
    nodes[6].run_job_cnt=0; nodes[6].comp_job_cnt=1;
    ccld_async_tick();
    assert(sop.health[6]==SOP_IN_USE);
    nodes[6].comp_job_cnt=0;
    ccld_async_tick();
    assert(sop.health[6]==SOP_SUSPECT);
    command(6,"SOP2:CHECK");
    assert(!jobs[2].priority);
    /* Even with v0002 free, the consented loan must be v0007. */
    command(6,"SOP2:PASS");
    assert(_registration(2)->borrower==3 && sop.health[6]==SOP_LENT);
    assert(sop.health[1]==SOP_READY);
    assert(!_sop_intent(jobs+1,"SOP3:NEED:4444444444444444:30000:v[0005-0006]"));
    assert(_sop_parent(2)->slot==nodes+1 && sop.health[1]==SOP_LEASED);
    nodes[1].run_job_cnt=1;
    c|=2;
    _sop_delivered(_sop_parent(2));
    assert(!_registration(2)->settled);
    assert(!_sop_intent(jobs+1,"ACK2:4444444444444444"));
    assert(_registration(2)->settled);
    puts("PASS: consent, changed cover, freeze, native release, alternative, proof");
    return 0;
}
