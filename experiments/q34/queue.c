/* Run the same in-controller snapshot parser and percentile calculation.
 * Optional stdin carries chronological historical histograms for cross-checks. */
#define main old_main
#include "queue_fixture.c"
#undef main
int main(int argc, char **argv)
{
    (void)argv;
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","adaptive",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i!=1);
        node_record_table_ptr[i]=nodes+i;
    }
    if (argc>1) {
        char line[2048];
        while (fgets(line,sizeof(line),stdin)) {
            line[strcspn(line,"\n")]=0;
            command(1,line);
            printf("%u %u %u\n",pressure.revision,pressure.count,pressure.target);
        }
        return 0;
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
    command(1,"SOP2:CHECK");
    command(1,"SOP2:PASS");
    assert(sop.guard==2 && !jobs[2].priority && !_registration(2)->asked);
    command(1,"SOP2:PRESSURE:1:9900:0");
    assert(!pressure.count && !_registration(2)->asked);
    command(1,"SOP2:PRESSURE:2:9900:19,1");
    assert(pressure.target==2 && sop.guard==1 && !_registration(2)->asked);
    assert(_standby_floor(_registration(2))==2);
    command(1,"SOP2:PRESSURE:3:9900:19");
    assert(pressure.target==1 && _registration(2)->asked==3);
    assert(_pressure_report("2:9900:19")==EINVAL);
    assert(_pressure_report("3:9900:19,1")==EINVAL);
    assert(_pressure_report("4:9900:1,")==EINVAL);
    assert(_pressure_report("4:0:19")==EINVAL);
    assert(_pressure_report("4:9900:1,-1")==EINVAL);
    assert(_pressure_report("4:9900:1,9X")==EINVAL);
    assert(pressure.revision==3 && pressure.target==1);
    /* Demand rises after YIELD but before the CM's GIVE. */
    command(1,"SOP2:PRESSURE:4:9900:19,1");
    const char *yes="SOP3:GIVE:2222222222222222:v0007:3:v[0005-0007]";
    assert(!_sop_intent(jobs+1,yes));
    assert(!_registration(2)->consent && !_registration(2)->asked);
    command(1,"SOP2:PRESSURE:5:9900:99,1");
    assert(pressure.target==1 && !_sop_intent(jobs+1,yes));
    c=48; jobs[1].nodes="v[0005-0006]";
    nodes[6].run_job_cnt=0;
    ccld_async_tick();
    /* A release is still not a dispatch. Protect the second unit on PASS. */
    command(1,"SOP2:PRESSURE:6:9900:98,2");
    command(6,"SOP2:CHECK");
    command(6,"SOP2:PASS");
    assert(!jobs[2].priority && sop.guard==2 && sop.health[6]==SOP_READY);
    command(1,"SOP2:PRESSURE:7:9900:19");
    assert(jobs[2].priority && sop.health[6]==SOP_LENT && sop.guard==1);
    command(1,"SOP2:PRESSURE:8:9900:1,0,5");
    assert(pressure.target==3 && sop.guard==2 && sop.health[6]==SOP_LENT);
    assert(!_sop_intent(jobs,"SOP3:NEED:4444444444444444:30000:v[0003-0004]"));
    assert(_sop_parent(1)->slot==nodes+1);
    puts("PASS: no evidence, quantile, stale reports, refusal, pre-dispatch rise, live loan");
    return 0;
}
