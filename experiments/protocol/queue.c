/* Offline real controller handlers, synthetic Slurm API and clock. */
#define main archived_queue_main
#include "queue_fixture.c"
#undef main

static uint64_t members;
static const char *boolean(bool b) { return b ? "true" : "false"; }

/* Independent cases. Only node 0 can become available. */
static void reset_case(const char *policy)
{
    setenv("SOP_POLICY",policy,1);
    for (unsigned i=0; i<sop.count; ++i) xfree(sop.queue[i].membership);
    memset(&sop,0,sizeof(sop));
    memset(&live,0,sizeof(live));
    memset(&pressure,0,sizeof(pressure));
    review_until[0]=returned_at[0]=last_return_ms=0;
    xfree(nodes[0].comment);
    nodes[0].run_job_cnt=0;
    members=6;
    xfree(jobs[0].comment);
    jobs[0]=(job_record_t){.job_id=1,.running=1,.node_cnt=2,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&members,.nodes="v[0002-0003]"};
    t=100;
    ccld_async_tick();
}

static bool receive(unsigned long long round, const char *signal)
{
    char wire[100];
    snprintf(wire,sizeof(wire),"SOP2:RESULT:%llu:%s",round,signal);
    update_node_msg_t msg={.comment=wire,.node_names=nodes[0].name};
    return ccld_node_command(&msg)==SLURM_SUCCESS;
}

static unsigned long long inspect(void)
{
    unsigned long long round;
    command(0,"SOP2:CHECK");
    assert(sscanf(nodes[0].comment,"SOP2/CHECKING/%llu",&round)==1 && round);
    return round;
}

static void inspection(const char *name, const char *delayed)
{
    reset_case("adaptive");
    unsigned long long first=inspect();
    assert(receive(first,"PASS"));
    assert(sop.health[0]==SOP_READY);

    /* Simulate a native handoff and release. The controller tracks one unit
     * of consumed protection until it receives the next successful check. */
    t=200;
    assert(!_sop_intent(jobs,"SOP3:NEED:1234567890abcdef:30000:v[0002-0003]"));
    sop_req_t *r=_sop_parent(1);
    assert(r->stage==SOP_OFFER && r->slot==nodes);
    nodes[0].run_job_cnt=1;
    members|=1;
    jobs[0].nodes="v[0001-0003]";
    jobs[0].node_cnt=3;
    _sop_delivered(r);
    assert(!_sop_intent(jobs,"ACK2:1234567890abcdef"));
    t=1000;
    jobs[0].running=0;
    nodes[0].run_job_cnt=0;
    ccld_async_tick();
    assert(sop.health[0]==SOP_SUSPECT && live.open==1);

    unsigned long long generation=inspect();
    assert(first!=generation && receive(generation,"REVIEW:750"));
    t=1100;
    bool late=delayed && receive(first,delayed);
    update_node_msg_t raw={"SOP2:PASS",nodes[0].name};
    assert(ccld_node_command(&raw)==EINVAL);
    assert(!late && review_until[0]==1750 && sop.health[0]==SOP_CHECKING);
    const char *after=sop_states[sop.health[0]];
    unsigned outstanding=live.open;
    assert(outstanding==1);
    t=1750;
    ccld_async_tick();
    assert(sop.health[0]==SOP_CHECKING);
    bool current=receive(generation,"PASS");
    assert(current && sop.health[0]==SOP_READY && !live.open);
    assert(!receive(generation,"PASS") && !receive(generation,"FAIL"));
    assert(last_return_ms==750);
    printf("{\"case\":\"%s\",\"late_accepted\":%s,\"after_late\":\"%s\","
           "\"open_after_late\":%u,\"current_accepted\":%s,\"final\":\"%s\","
           "\"open_final\":%u,\"observed_return_ms\":%llu}\n",
           name,delayed?boolean(late):"null",after,outstanding,boolean(current),
           sop_states[sop.health[0]],live.open,(unsigned long long)last_return_ms);
}

static void move(void)
{
    reset_case("unified");
    const char *initial="SOP3:MOVE:abcdef0123456789:30000:80:480:0:40000:160000:3000:v0003:v[0002-0003]";
    const char *newer="SOP3:MOVE:abcdef0123456789:30000:90:470:2:40000:160000:3000:v0003:v[0002-0003]";
    const char *same="SOP3:MOVE:abcdef0123456789:30000:90:470:0:40000:160000:3000:v0003:v[0002-0003]";
    assert(!_sop_intent(jobs,initial));
    sop_req_t *r=_sop_parent(1);
    assert(r->stage==SOP_WAIT && r->progress==80 && _gain(r,t)==150);
    uint64_t deadline=r->until;
    t+=1600;
    assert(_gain(r,t)==140);
    assert(!_sop_intent(jobs,newer));
    assert(r->progress==90 && r->priced==t && r->remaining==470 && r->redo==2);
    assert(_gain(r,t)==148 && r->until==deadline);
    uint64_t priced=r->priced;
    t+=320;
    assert(!_sop_intent(jobs,newer));
    assert(!_sop_intent(jobs,same)); /* newer checkpoint, same update */
    assert(_sop_intent(jobs,newer)==EINVAL); /* old checkpoint arrived late */
    assert(!_sop_intent(jobs,same));
    bool rejected=_sop_intent(jobs,initial)==EINVAL;
    assert(rejected && sop.count==1 && r->stage==SOP_WAIT && r->progress==90);
    assert(r->priced==priced && r->redo==0 && _gain(r,t)==148);
    assert(r->until==deadline && deadline==30100 && r->horizon==30000);

    /* Only an OFFER changes the waiting deadline to an idle lease. */
    command(0,"SOP2:CHECK");
    command(0,"SOP2:PASS");
    assert(r->stage==SOP_OFFER && r->until==t+SOP_LEASE_MS);
    job_desc_msg_t claim={.name="claim-abcdef0123456789",.dependency="expand:1",
        .req_nodes=nodes[0].name,.min_nodes=1};
    assert(_sop_admit(&claim)); /* eligibility check only, no actual donor */
    assert(!_sop_intent(jobs,"SOP3:CANCEL:abcdef0123456789"));
    assert(!_sop_intent(jobs,"SOP3:CANCEL:abcdef0123456789"));
    bool admitted=_sop_admit(&claim);
    assert(!admitted && r->stage==SOP_DECLINED && sop.health[0]==SOP_READY);
    printf("{\"case\":\"move\",\"progress\":%u,\"old_rejected\":%s,"
           "\"priced_ms\":%llu,\"waiting_deadline_ms\":%llu,\"gain_after_duplicate\":%u,"
           "\"late_claim_admitted\":%s,\"final\":\"%s\"}\n",
           r->progress,boolean(rejected),(unsigned long long)priced,
           (unsigned long long)deadline,_gain(r,t),boolean(admitted),sop_states[sop.health[0]]);
}

/* At a later update, the latest usable checkpoint may have regressed.
 * A delayed report from the older step still cannot overwrite that price. */
static void next_step(void)
{
    reset_case("unified");
    const char *old="SOP3:MOVE:abcdef0123456789:30000:90:470:0:40000:160000:3000:v0003:v[0002-0003]";
    const char *fresh="SOP3:MOVE:abcdef0123456789:30000:91:469:3:40000:160000:3000:v0003:v[0002-0003]";
    assert(!_sop_intent(jobs,old));
    sop_req_t *r=_sop_parent(1);
    uint64_t until=r->until;
    t+=300;
    assert(!_sop_intent(jobs,fresh));
    assert(_sop_intent(jobs,old)==EINVAL);
    assert(r->progress==91 && r->redo==3 && r->priced==t && r->until==until);
}

int main(int argc, char **argv)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_RESERVED","1",1);
    setenv("SOP_PROTECT","0",1);
    setenv("SOP_WINDOW_MS","65000",1);
    for (int i=0; i<node_record_count; ++i) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=i!=0;
        node_record_table_ptr[i]=nodes+i;
    }
    if (argc==2 && !strcmp(argv[1],"inspector")) {
        reset_case("adaptive");
        char wire[128];
        while (fgets(wire,sizeof(wire),stdin)) {
            wire[strcspn(wire,"\n")]=0;
            update_node_msg_t msg={wire,nodes[0].name};
            int code=ccld_node_command(&msg);
            printf("%d %s\n",code,nodes[0].comment?nodes[0].comment:"none");
            fflush(stdout);
        }
        return 0;
    }
    inspection("serial",NULL);
    inspection("late_pass","PASS");
    inspection("late_fail","FAIL");
    inspection("late_review","REVIEW:1");
    move();
    next_step();
    return 0;
}
