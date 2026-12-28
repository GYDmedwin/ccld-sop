/* Each process runs one synthetic locked dispatch against the native adapter.
 * This harness never loads the research-only FCFS or arrival field. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

int main(int argc, char **argv)
{
    assert(argc==2);
    const char *mode=argv[1];
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_NEXT_READY","2",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    for (int i=0;i<node_record_count;i++) {
        node_record_table_ptr[i]=&nodes[i];
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i>1);
    }
    t=1000000;
    uint64_t running=12,second=48,other=2;
    partition_t active={&bitmap,2},standard={&bitmap,1},urgent={&bitmap,3};
    job_details_t d={.min_nodes=1},e={.min_nodes=1};
    jobs[0]=(job_record_t){.job_id=1,.part_ptr=&active,.running=1,.node_cnt=2,
        .user_id=16402,.node_bitmap=&running,.nodes="v[0003-0004]"};
    jobs[1]=(job_record_t){.job_id=2,.part_ptr=&standard,.pending=1,.user_id=16402,
        .details=&d,.comment="WORK5:86000:3100:108"};
    jobs[2]=(job_record_t){.job_id=3,.part_ptr=&urgent,.pending=1,.user_id=16402,
        .details=&e,.comment="WORK5:86000:3100:108"};
    jobs[3]=(job_record_t){.job_id=4,.part_ptr=&standard,.running=1,.node_cnt=2,
        .user_id=16402,.node_bitmap=&second,.nodes="v[0005-0006]"};
    sop.health[0]=SOP_READY;
    sop.health[1]=SOP_CHECKING;
    review_until[1]=t+14000;
    last_return_ms=4000;
    sop.count=1;
    sop.queue[0]=(sop_req_t){.jid=1,.stage=SOP_WAIT,.source=nodes+3,.priced=t,
        .created=t,.until=t+30000,.remaining=168,.full_us=45000,
        .small_us=157000,.cold=3600};
    if (!strcmp(mode,"binding"))
        registrations[registrations_n++]=(standby_t){.owner=4,.spare=nodes,.consent=2};
    if (!strcmp(mode,"guard")) sop.guard=1;
    if (!strcmp(mode,"drain")) nodes[0].drain=1;
    if (!strcmp(mode,"mismatch")) urgent.node_bitmap=&other;
    if (!strcmp(mode,"earliest")) {
        standard.priority_tier=3;
        jobs[1].priority=jobs[2].priority=0;
    }
    if (!strcmp(mode,"short") || !strcmp(mode,"long")) {
        urgent.priority_tier=2;
        if (!strcmp(mode,"short")) review_until[1]=t+3000;
    }
    if (!strcmp(mode,"two")) sop.health[1]=SOP_READY;
    if (!strcmp(mode,"refresh")) {
        unsigned value;
        assert(_ordinary(nodes,&value,0)==jobs+2);
        urgent.priority_tier=0;
    }
    if (!strcmp(mode,"hard") || !strcmp(mode,"parents")) {
        sop.count=2;
        sop.queue[1]=sop.queue[0];
        sop.queue[1].jid=4;
        sop.queue[1].source=nodes+5;
        if (!strcmp(mode,"hard")) {
            sop.queue[1].source=NULL;
            sop.queue[1].minimum=1;
        } else {
            jobs[2].pending=0;
            partition_t *p=jobs[3].part_ptr=&urgent;
            assert(p->priority_tier>active.priority_tier);
            sop.queue[1].cold=5500;
            assert(_gain(sop.queue+1,t)<_gain(sop.queue,t));
        }
    }
    ccld_async_tick();
    unsigned grants=0;
    for (int k=0;k<2;k++) {
        if (sop.health[k]==SOP_LEASED) {
            for (unsigned j=0;j<sop.count;j++)
                if (sop.queue[j].slot==nodes+k && sop.queue[j].stage==SOP_OFFER) {
                    printf("%u",sop.queue[j].jid);
                    grants++;
                }
        } else if (sop.health[k]==SOP_LENT) {
            printf("%u",borrower[k]);
            grants++;
        }
    }
    assert(grants<=2);
    puts("");
}
