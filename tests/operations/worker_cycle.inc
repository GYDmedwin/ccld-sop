/* Exercise the real controller through RecoveryChannel. Only native Slurm
 * allocations, the donor's epilog and the site clock are fixtures here. */
static void worker_cycle(void)
{
    job_record_t *j=jobs, *donor=jobs+1;
    uint64_t extra=4, peer=8;
    char msg[1024], name[64];
    while (fgets(msg,sizeof(msg),stdin)) {
        msg[strcspn(msg,"\n")]=0;
        int rc=0;
        if (!strncmp(msg,"peer ",5)) {
            jobs[2]=(job_record_t){.job_id=3,.running=1,.user_id=j->user_id,.node_cnt=1,
                       .nodes="v0004",.node_bitmap=&peer,.part_ptr=&part};
            nodes[3].run_job_cnt=1;
            rc=_sop_intent(jobs+2,msg+5);
        } else if (!strcmp(msg,"lost")) {
            assert(bits==3);
            bits=1;
            nodes[1].run_job_cnt=0;
            j->nodes="v0001";
            j->node_cnt=1;
        } else if (!strcmp(msg,"inspect")) {
            command(2,"SOP2:CHECK");
            command(2,"SOP2:PASS");
            ccld_async_tick();
        } else if (!strcmp(msg,"expire")) {
            t+=125000;
            ccld_async_tick();
        } else if (!strncmp(msg,"admit ",6)) {
            assert(strlen(msg+6)<sizeof(name));
            strcpy(name,msg+6);
            job_desc_msg_t spec={.name=name,.dependency="expand:1",
                                 .req_nodes="v0003",.min_nodes=1};
            if (!_sop_admit(&spec)) rc=EINVAL;
            else {
                *donor=(job_record_t){.job_id=2,.name=name,.user_id=j->user_id,
                    .running=1,.node_cnt=1,.node_bitmap=&extra,.part_ptr=&part,
                    .nodes="v0003"};
                nodes[2].run_job_cnt=1;
            }
        } else if (!strcmp(msg,"merge")) {
            if (!donor->running || !_sop_merge_allowed(j,donor)) rc=EINVAL;
            else {
                _sop_merged(j,donor);
                bits|=extra;
                j->node_cnt++;
                j->nodes=bits==5 ? "v[0001,0003]" : "v[0001-0003]";
                donor->running=0;
                _sop_delivered(_sop_parent(1));
            }
        } else if (!strcmp(msg,"return2") || !strcmp(msg,"return3")) {
            int k=msg[6]-'1';
            if ((bits!=7 && !(bits==5 && k==2)) || sop.health[k]!=SOP_IN_USE) rc=EINVAL;
            else {
                bits&=~(1ULL<<k);
                j->nodes=bits==1 ? "v0001" : k==1 ? "v[0001,0003]" : "v[0001-0002]";
                j->node_cnt=bits==1 ? 1 : 2;
                nodes[k].run_job_cnt=0;
                ccld_async_tick();
            }
        } else if (!strcmp(msg,"reinspect2") || !strcmp(msg,"reinspect3")) {
            int k=msg[9]-'1';
            assert(!nodes[k].run_job_cnt && sop.health[k]==SOP_SUSPECT);
            command(k,"SOP2:CHECK");
            command(k,"SOP2:PASS");
        } else if (!strcmp(msg,"drain2")) {
            nodes[1].drain=1;
        } else if (!strcmp(msg,"undrain2")) {
            nodes[1].drain=0;
        } else if (!strcmp(msg,"reuse2")) {
            job_desc_msg_t spec={.name="check",.req_nodes="v0002",.min_nodes=1};
            if (!_sop_admit(&spec)) rc=EINVAL;
        } else if (!strncmp(msg,"node2 ",6)) {
            rc=node_cmd(1,msg+6);
        } else if (strcmp(msg,"read")) rc=_sop_intent(j,msg);
        printf("%d|%llu|%s|%s|%s|%u|%u|%s|%u|%s|%s|%s\n",rc,
               (unsigned long long)bits,j->nodes,j->comment?j->comment:"-",
               j->system_comment?j->system_comment:"-",pilot_notifications,
               pilot_recipient,pilot_notice,sop.guard,nodes[0].comment?nodes[0].comment:"-",
               nodes[1].comment?nodes[1].comment:"-",nodes[2].comment?nodes[2].comment:"-");
        fflush(stdout);
    }
}
