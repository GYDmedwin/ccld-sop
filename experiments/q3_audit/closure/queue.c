/* Local review at q3.3-online-v1. Use the same test doubles and actual
 * controller handlers as Q3.2 and Q3.3. Never talk to a Slurm daemon. */
#define main old_main
#include "queue_fixture.c"
#undef main

static uint64_t masks[6];
static job_details_t ordinary[6];

static void running(unsigned id, uint64_t mask, char *members)
{
    masks[id-1]=mask;
    jobs[id-1]=(job_record_t){.job_id=id,.running=1,
        .node_cnt=bit_set_count(&mask),.user_id=16402,.part_ptr=&part,
        .node_bitmap=&masks[id-1],.nodes=members};
}
static void pending(unsigned id)
{
    ordinary[id-1].min_nodes=1;
    jobs[id-1]=(job_record_t){.job_id=id,.part_ptr=&part,.pending=1,.user_id=16402,
        .comment="WORK5:80000:2000:99",.details=&ordinary[id-1]};
}

static void setup(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","adaptive",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","0",1);
    setenv("SOP_WINDOW_MS","65000",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i!=11);
        node_record_table_ptr[i]=nodes+i;
    }
    running(1,12,"v[0003-0004]");  /* A can still train */
    running(2,112,"v[0005-0007]"); /* C holds v0007 */
    running(4,384,"v[0008-0009]"); /* H has no standby */
    running(5,1536,"v[0010-0011]");
    ccld_async_tick();
    assert(!_sop_intent(jobs+1,"SOP3:RISK:2222222222222222:1:1:v0007:v[0005-0007]"));
    assert(!_sop_intent(jobs+3,"SOP3:RISK:4444444444444444:1:0:none:v[0008-0009]"));
    command(11,"SOP2:CHECK");
    command(11,"SOP2:PASS");
    /* Warm the online estimator using one genuine handler sequence. */
    t=200;
    assert(!_sop_intent(jobs+4,"SOP3:NEED:5555555555555555:30000:v[0010-0011]"));
    assert(_sop_parent(5)->slot==nodes+11);
    nodes[11].run_job_cnt=1;
    masks[4]|=(1ULL<<11);
    _sop_delivered(_sop_parent(5));
    assert(!_sop_intent(jobs+4,"ACK2:5555555555555555"));
    jobs[4].running=0;
    nodes[11].run_job_cnt=0;
    t=2000;
    ccld_async_tick();
    command(11,"SOP2:CHECK");
    command(11,"SOP2:PASS");
    assert(!live.open && pressure.count==1 && pressure.target==1);
    assert(sop.guard==1 && sop.health[11]==SOP_READY);
    pending(3); /* ordinary B */
    ccld_async_tick();
    assert(_registration(2)->asked==3 && !jobs[2].priority);
}

int main(int argc,char **argv)
{
    assert(argc==2);
    const char *which=argv[1];
    setup();
    if (!strcmp(which,"unconfirmed")) {
        /* H needs one replacement. Model a successful native handoff but
         * withhold the training ACK, keeping the allocation RUNNING. */
        assert(!_sop_intent(jobs+3,"SOP3:NEED:6666666666666666:30000:v[0008-0009]"));
        sop_req_t *request=_sop_parent(4);
        assert(request->stage==SOP_OFFER && request->slot==nodes+11);
        nodes[11].run_job_cnt=1;
        masks[3]|=(1ULL<<11);
        jobs[3].nodes="v[0008-0009,0012]";
        jobs[3].node_cnt=3;
        _sop_delivered(request);
        t+=90000;
        ccld_async_tick();
        int rc=_sop_intent(jobs+3,"SOP3:NEED:9999999999999999:30000:v[0008-0009,0012]");
        printf("case=%s elapsed_ms=90000 granted=%d in_use=%d open=%u new_request_busy=%d\n",
            which,request->stage==SOP_GRANTED,sop.health[11]==SOP_IN_USE,
            live.open,rc==EBUSY);
        jobs[3].running=0;
        nodes[11].run_job_cnt=0;
        ccld_async_tick();
        assert(request->stage==SOP_DECLINED && sop.health[11]==SOP_SUSPECT && live.open);
        command(11,"SOP2:CHECK");
        command(11,"SOP2:PASS");
        assert(!live.open && sop.health[11]==SOP_READY);
        return 0;
    }
    if (!strcmp(which,"mailbox")) {
        assert(!strncmp(jobs[1].comment,"YIELD:",6));
        int rc=_sop_intent(jobs+1,"SOP3:ASK:7777777777777777:0:v[0005-0007]");
        ccld_async_tick();
        printf("case=%s ask_rc=%d proposed_peer=%u visible=%s\n",
            which,rc,_registration(2)->asked,jobs[1].comment);
        return 0;
    }
    assert(!_sop_intent(jobs+1,"SOP3:GIVE:2222222222222222:v0007:3:v[0005-0007]"));
    standby_t *owner=_registration(2);
    assert(owner->consent==3);
    masks[1]=48;
    jobs[1].nodes="v[0005-0006]";
    jobs[1].node_cnt=2;
    nodes[6].run_job_cnt=0;
    ccld_async_tick();
    command(6,"SOP2:CHECK");
    if (!strcmp(which,"move")) {
        /* Same work amounts as the pre-existing Q3.2 fixture. */
        assert(!_sop_intent(jobs,
            "SOP3:MOVE:1234567890abcdef:30000:80:480:0:40000:160000:3000:v0004:v[0003-0004]"));
    } else if (!strcmp(which,"withdrawn")) {
        jobs[2].pending=0;
        pending(6); /* ordinary D */
    } else if (!strcmp(which,"hard")) {
        assert(!_sop_intent(jobs+3,"SOP3:NEED:6666666666666666:30000:v[0008-0009]"));
        assert(_sop_parent(4)->slot==nodes+11);
        assert(!_sop_intent(jobs+1,"SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v[0005-0006]"));
        command(6,"SOP2:PASS");
        sop_req_t *req=_sop_parent(2);
        assert(req->stage==SOP_OFFER && req->slot==nodes+6);
        nodes[6].run_job_cnt=1;
        masks[1]|=64;
        _sop_delivered(req);
        assert(owner->borrower==2 && !jobs[2].priority && !owner->settled);
        assert(!_sop_intent(jobs+1,"ACK2:aaaaaaaaaaaaaaaa"));
        assert(owner->settled);
        puts("case=hard approved=3 actual=2 settled=1");
        return 0;
    } else assert(!strcmp(which,"normal"));
    t+=750;
    command(6,"SOP2:PASS");
    sop_req_t *a=_sop_parent(1);
    bool offer=a && a->stage==SOP_OFFER && a->slot==nodes+6;
    job_desc_msg_t claim={.name="claim-1234567890abcdef",.req_nodes="v0007",
        .dependency="expand:1",.min_nodes=1};
    int admitted=offer && _sop_admit(&claim);
    if (!strcmp(which,"withdrawn")) {
        assert(owner->withdrawn && !strncmp(jobs[1].comment,"WITHDRAWN:",10));
        assert(!borrower[6] && (!jobs[5].priority || borrower[11]==6));
    }
    if (!strcmp(which,"move")) {
        assert(a && a->stage==SOP_WAIT && !_eligible(nodes+6,1,0));
        /* Even a stale offer must not authorize the wrong native claim. */
        a->stage=SOP_OFFER;
        a->slot=nodes+6;
        a->until=t+1000;
        sop.health[6]=SOP_LEASED;
        assert(!_sop_admit(&claim));
    }
    printf("case=%s approved=%u slot=v0007 ordinary_release=%u move_offer=%u "
           "move_admission=%d owner_ledger=%u\n",which,owner->consent,
           borrower[6],offer?1:0,admitted,owner->borrower);
    return 0;
}
