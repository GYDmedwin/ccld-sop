/* Drive the private controller with a fixed synthetic Slurm API only. */
#define main archived_queue_main
#include "queue_fixture.c"
#undef main

static uint64_t bits=3;
static void reset(void)
{
    setenv("CCLD_LOOPBACK_ONLY","1",1);
    setenv("CCLD_ARBITRATION","isolated-async-v2",1);
    setenv("SOP_POLICY","adaptive",1);
    setenv("SOP_RESERVED","2",1);
    setenv("SOP_PROTECT","1",1);
    setenv("SOP_WINDOW_MS","65000",1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i<2);
        node_record_table_ptr[i]=nodes+i;
    }
    jobs[0]=(job_record_t){.job_id=1,.running=1,.user_id=16402,.node_cnt=2,
           .nodes="v[0001-0002]",.node_bitmap=&bits,.part_ptr=&part};
    t=100;
    ccld_async_tick();
}
static int node_cmd(int k, char *op)
{
    update_node_msg_t cmd={op,nodes[k].name};
    return ccld_node_command(&cmd);
}

static void referral(void)
{
    job_record_t *j=jobs;
    j->comment=xstrdup_printf("QUEUED:unrelated:none");
    char text[256];
    while (fgets(text,sizeof(text),stdin)) {
        text[strcspn(text,"\n")]=0;
        int rc=0;
        if (!strcmp(text,"release")) {
            bits=1;
            j->node_cnt=1;
            j->nodes="v0001";
            nodes[1].run_job_cnt=0;
        } else if (!strncmp(text,"SOP3:",5)) rc=_sop_intent(j,text);
        else if (strcmp(text,"read")) rc=node_cmd(1,text);
        assert(!strcmp(j->comment,"QUEUED:unrelated:none"));
        assert(sop.health[1]!=SOP_READY && !live.open);
        printf("%d %s %d\n",rc,nodes[1].comment?nodes[1].comment:"none",
            nodes[1].run_job_cnt);
        fflush(stdout);
    }
}

static void abort_minimum(void)
{
    job_record_t *j=jobs;
    assert(!_sop_intent(j,"SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v[0001-0002]"));
    assert(live.open==1 && _sop_parent(1)->stage==SOP_WAIT);
    assert(!_sop_intent(j,"SOP3:CANCEL:aaaaaaaaaaaaaaaa") && !live.open);
    command(2,"SOP2:CHECK");
    command(2,"SOP2:PASS");
    assert(!_sop_intent(j,"SOP3:NEED:bbbbbbbbbbbbbbbb:30000:v[0001-0002]"));
    sop_req_t *r=_sop_parent(1);
    assert(r->slot==nodes+2 && r->stage==SOP_OFFER && live.open==1);
    r->stage=SOP_MERGING;
    assert(_sop_intent(j,"SOP3:CANCEL:bbbbbbbbbbbbbbbb")==EBUSY);
    bits=7;
    j->nodes="v[0001-0003]";
    nodes[2].run_job_cnt=1;
    _sop_delivered(r);
    assert(_sop_intent(j,"SOP3:CANCEL:bbbbbbbbbbbbbbbb")==EBUSY);
    bits=3;
    j->nodes="v[0001-0002]";
    nodes[2].run_job_cnt=0;
    assert(!_sop_intent(j,"SOP3:CANCEL:bbbbbbbbbbbbbbbb"));
    assert(r->stage==SOP_DECLINED && live.open==1 && sop.health[2]==SOP_SUSPECT);
    command(2,"SOP2:CHECK");
    command(2,"SOP2:PASS");
    assert(!live.open);
}
/* Use a spare, confirm the job, then bind the new layout. Both consumed
 * units must remain open until real returns, independent of registration. */
static void renew(void)
{
    job_record_t *j=jobs;
    bits=7;
    j->node_cnt=3;
    j->nodes="v[0001-0003]";
    nodes[2].run_job_cnt=1;
    assert(!_sop_intent(j,"SOP3:RISK:1111111111111111:1:0:v0003:v[0001-0003]"));
    assert(!_sop_intent(j,"SOP3:COVER:1111111111111111"));
    assert(!strncmp(j->comment,"PRIVATE:",8));
    bits=6;
    j->node_cnt=2;
    j->nodes="v[0002-0003]";
    assert(!_sop_intent(j,"SOP3:TAKE:1111111111111111:5555555555555555:v[0002-0003]"));
    const char *next="SOP3:RENEW:1111111111111111:2222222222222222:1:0:none:v[0002-0003]";
    assert(_sop_intent(j,next)==EINVAL);
    assert(!_sop_intent(j,"SOP3:LOCAL:1111111111111111"));
    assert(!_sop_intent(j,next));
    assert(_sop_intent(j,next)==EINVAL);
    assert(_sop_intent(j,"SOP3:COVER:1111111111111111")==EINVAL);
    assert(!_sop_intent(j,"SOP3:COVER:2222222222222222"));
    assert(!strcmp(j->comment,"PENDING:2222222222222222:none:0"));
    assert(live.open==1 && _exposure(NULL)==1);
    bits=4;
    j->node_cnt=1;
    j->nodes="v0003";
    command(3,"SOP2:CHECK");
    command(3,"SOP2:PASS");
    assert(!_sop_intent(j,"SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v0003"));
    assert(_sop_parent(1)->slot==nodes+3 && live.open==2);
    assert(_sop_intent(j,"SOP3:COVER:2222222222222222")==EINVAL);
    bits=12;
    j->node_cnt=2;
    j->nodes="v[0003-0004]";
    nodes[3].run_job_cnt=1;
    _sop_delivered(_sop_parent(1));
    assert(!_sop_intent(j,"ACK2:aaaaaaaaaaaaaaaa"));
    assert(live.open==2);
    /* A third already assigned, eligible node can reinstate private cover. */
    bits=28;
    j->node_cnt=3;
    j->nodes="v[0003-0005]";
    const char *extra="SOP3:RENEW:2222222222222222:3333333333333333:1:0:v0005:v[0003-0005]";
    assert(_sop_intent(j,extra)==EINVAL);
    nodes[4].run_job_cnt=1;
    assert(!_sop_intent(j,extra));
    assert(!_sop_intent(j,"SOP3:COVER:3333333333333333"));
    assert(!strncmp(j->comment,"PRIVATE:",8) && !_exposure(NULL));
    assert(live.open==2 && !strcmp(live.events[0].nonce,"5555555555555555"));
}

static void consent(bool broad)
{
    job_record_t *j=jobs;
    uint64_t other=8, urgent=16;
    nodes[3].run_job_cnt=nodes[4].run_job_cnt=1;
    jobs[1]=(job_record_t){.job_id=2,.running=1,.node_cnt=1,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&other,.nodes="v0004"};
    jobs[3]=(job_record_t){.job_id=4,.running=1,.node_cnt=1,.user_id=16402,
        .part_ptr=&part,.node_bitmap=&urgent,.nodes="v0005"};
    job_details_t d={.min_nodes=1};
    jobs[2]=(job_record_t){.job_id=3,.part_ptr=&part,.pending=1,.user_id=16402,
        .comment="WORK5:80000:2000:99",.details=&d};
    assert(!_sop_intent(j,"SOP3:RISK:1111111111111111:1:1:v0002:v[0001-0002]"));
    assert(!_sop_intent(jobs+1,"SOP3:RISK:2222222222222222:1:0:none:v0004"));
    command(2,"SOP2:CHECK");
    command(2,"SOP2:PASS");
    assert(_registration(1)->asked==3);
    assert(!_sop_intent(j,broad?"SOP3:GIVE_HARD:1111111111111111:v0002:3:v[0001-0002]":
                        "SOP3:GIVE:1111111111111111:v0002:3:v[0001-0002]"));
    bits=1;
    j->node_cnt=1;
    j->nodes="v0001";
    nodes[1].run_job_cnt=0;
    ccld_async_tick();
    command(1,"SOP2:CHECK");
    assert(!_sop_intent(jobs+3,"SOP3:NEED:4444444444444444:30000:v0005"));
    assert(_sop_parent(4)->slot==nodes+2);
    assert(!_sop_intent(jobs+1,"SOP3:NEED:aaaaaaaaaaaaaaaa:30000:v0004"));
    command(1,"SOP2:PASS");
    assert(_eligible(nodes+1,1,1) && _eligible(nodes+1,2,1)==broad);
    if (broad) {
        assert(_sop_parent(2)->slot==nodes+1);
        nodes[1].run_job_cnt=1;
        other|=2;
        _sop_delivered(_sop_parent(2));
    } else {
        assert(_sop_parent(2)->stage==SOP_WAIT && !_public_unit(nodes+1));
        assert(!_sop_intent(j,"SOP3:NEED:bbbbbbbbbbbbbbbb:30000:v0001"));
        assert(_sop_parent(1)->slot==nodes+1);
        bits=3;
        j->node_cnt=2;
        j->nodes="v[0001-0002]";
        nodes[1].run_job_cnt=1;
        _sop_delivered(_sop_parent(1));
        assert(!_sop_intent(j,"ACK2:bbbbbbbbbbbbbbbb"));
    }
    assert(!_sop_intent(j,"SOP3:COVER:1111111111111111"));
    assert(!strcmp(j->comment,broad?"PENDING:1111111111111111:v0002:2":
                                     "PENDING:1111111111111111:v0002:1"));
}

/* No live Slurm RPC and no outbound messages. Capture the controller's call
 * to the real job notification boundary, independently of its work mailbox. */
static void impacts(void)
{
    job_record_t *j=jobs;
    char msg[1024];
    while (fgets(msg,sizeof(msg),stdin)) {
        msg[strcspn(msg,"\n")]='\0';
        int rc=0;
        if (!strcmp(msg,"foreign")) {
            xfree(j->system_comment);
            j->system_comment=xstrdup_printf("reserved");
        } else if (!strcmp(msg,"requeue")) {
            j->restart_cnt++;
        } else if (!strcmp(msg,"offer")) {
            command(2,"SOP2:CHECK");
            command(2,"SOP2:PASS");
        } else {
            rc=_sop_intent(j,msg);
        }
        assert(bits==3 && j->node_cnt==2);
        printf("%d|%u|%u|%u|%s|%s|%s\n",rc,pilot_notifications,pilot_recipient,
               sop.count,j->comment?j->comment:"-",j->system_comment?j->system_comment:"-",
               pilot_notice);
        fflush(stdout);
    }
}

#include "worker_cycle.inc"

int main(int argc,char **argv)
{
    assert(argc==2);
    reset();
    if (!strcmp(argv[1],"review")) referral();
    else if (!strcmp(argv[1],"cycle")) worker_cycle();
    else if (!strcmp(argv[1],"impacts")) impacts();
    else if (!strcmp(argv[1],"abort")) abort_minimum();
    else if (!strcmp(argv[1],"renew")) renew();
    else if (!strcmp(argv[1],"named")) consent(false);
    else if (!strcmp(argv[1],"hard")) consent(true);
    else return 2;
    return 0;
}
