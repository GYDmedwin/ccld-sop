/* Controlled sensitivity only. Replay price inputs in the real receiver.
 * The synthetic host under inspection must never become a grant. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

int main(int argc, char **argv)
{
    assert(argc==2);
    const char *mode=argv[1];
    setenv("SOP_POLICY","unified",1);
    setenv("SOP_NEXT_READY",mode,1);
    for (int i=0;i<node_record_count;i++) {
        nodes[i].index=i;
        nodes[i].name=xstrdup_printf("v%04d",i+1);
        nodes[i].run_job_cnt=(i>1);
        node_record_table_ptr[i]=nodes+i;
    }
    uint64_t members=12;
    jobs[0]=(job_record_t){.job_id=1,.part_ptr=&part,.running=1,.node_cnt=2,
        .user_id=16402,.node_bitmap=&members,.nodes="v[0003-0004]"};
    job_details_t details={.min_nodes=1};
    jobs[1]=(job_record_t){.job_id=2,.part_ptr=&part,.pending=1,.user_id=16402,
        .details=&details};
    /* Each line is an independent pending contest. Only the forecast changes.
     * No time advance, review or override can authorize host 1. */
    unsigned left,redo,fast,slow,pause,age,us,boot,cap,cycle,review,life,deny;
    t=1000000;
    while (scanf("%u%u%u%u%u%u%u%u%u%u%u%u%u",
                &left,&redo,&fast,&slow,&pause,&age,&us,&boot,&cap,
                &cycle,&review,&life,&deny)==13) {
        assert(life && age<t && left && fast && slow>fast && cap && us && deny<=4);
        char comment[96];
        snprintf(comment,sizeof(comment),"WORK5:%u:%u:%u",us,boot,cap);
        jobs[1].comment=comment;
        jobs[1].priority=0;
        details=(job_details_t){.min_nodes=1};
        sop.health[0]=SOP_READY;
        sop.health[1]=review?SOP_CHECKING:SOP_NORMAL;
        nodes[1].drain=deny==1;
        nodes[3].down=deny==2;
        review_until[1]=review?t+review:0;
        last_return_ms=cycle;
        registrations_n=0;
        if (deny==3 || deny==4)
            registrations[registrations_n++]=(standby_t){
                .owner=1,.spare=nodes+(deny==3?1:0),.consent=2,.borrower=deny==3?2:0};
        sop_req_t *r=sop.queue;
        sop.count=1;
        *r=(sop_req_t){.jid=1,.stage=SOP_WAIT,.source=nodes+3,.priced=t-age,
            .until=t+life,.remaining=left,.redo=redo,.full_us=fast,
            .small_us=slow,.cold=pause};
        unsigned work=0;
        assert(_work(comment,&work));
        bool win=_move_first(nodes,r,jobs+1,t,_gain(r,t),work);
        if (deny!=4) {
            simulated_releases=0;
            _joint_dispatch(t);
            assert(sop.health[1]==(review?SOP_CHECKING:SOP_NORMAL));
            assert(win?(r->stage==SOP_OFFER && r->slot==nodes && !simulated_releases):
                (r->stage==SOP_WAIT && simulated_releases==1 && sop.health[0]==SOP_LENT));
            free(details.req_nodes);
            free(details.req_node_bitmap);
        }
        puts(win?"A":"D");
    }
    assert(feof(stdin));
    return 0;
}
