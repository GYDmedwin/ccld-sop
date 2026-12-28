/* Read-only forecast for surplus dispatch. No timeout grants a node.
 * Track only native releases of verified training followed by PASS. */
static uint64_t returned_at[SOP_LIMIT], last_return_ms;

static void _return_clock(node_record_t *n,sop_health_t next,const char *why)
{
    int k=n->index;
    sop_health_t old=sop.health[k];
    if (next==SOP_SUSPECT && old==SOP_VERIFIED) {
        returned_at[k]=_sop_now();
        info("SOP_ASYNC return_clock node=%s event=start ms=%llu",
             n->name,(unsigned long long)returned_at[k]);
    } else if (next!=SOP_CHECKING && returned_at[k]) {
        uint64_t stamp=_sop_now();
        bool ok=next==SOP_READY && !xstrcmp(why,"PASS");
        if (ok) last_return_ms=stamp-returned_at[k];
        info("SOP_ASYNC return_clock node=%s event=%s ms=%llu",
             n->name,ok?"pass":"drop",(unsigned long long)stamp);
        returned_at[k]=0;
    }
}

/* A fixed pair has the same useful work in either order. Estimate when
 * both could finish. All quantities here are durations in milliseconds.
 * A forecast is never a reservation. CM and the next dispatch revalidate. */
static bool _finish_order(node_record_t *current,sop_req_t *r,job_record_t *b,
                          uint64_t now,bool baseline,bool active,
                          node_record_t *slot,const char *source,uint64_t eta)
{
    unsigned us,boot,cap;
    /* _ordinary already validated the profile. Use its uncapped job length. */
    if (sscanf(b->comment,"WORK5:%9u:%6u:%9u",&us,&boot,&cap)!=3)
        return baseline;
    uint64_t progress=(now-r->priced)*1000/r->small_us;
    uint64_t left=progress<r->remaining?r->remaining-progress:0;
    uint64_t stay=(left*r->small_us+999)/1000;
    /* While A waits, progress and replay grow together. A new checkpoint
     * can change this estimate, but cannot be inferred from elapsed time. */
    uint64_t move=r->cold+(((uint64_t)r->remaining+r->redo)*r->full_us+999)/1000;
    uint64_t ordinary=boot+((uint64_t)cap*us+999)/1000;
    uint64_t wait_d=eta,wait_a=eta;
    node_record_t *old=r->source;
    /* A can release the old host after its first common update. D releases
     * its node at completion. Both returns still require idle and PASS.
     * Never project a private loan to a different recipient. */
    if (last_return_ms && old && sop.health[old->index]==SOP_NORMAL &&
        !IS_NODE_DRAIN(old) && !IS_NODE_DOWN(old) && !IS_NODE_COMPLETING(old) &&
        bit_test(b->part_ptr->node_bitmap,old->index) && !_binding(old)) {
        uint64_t release=r->cold+(r->full_us+999)/1000+last_return_ms;
        if (!wait_d || release<wait_d) wait_d=release;
    }
    if (last_return_ms && !_binding(current)) {
        uint64_t release=ordinary+last_return_ms;
        if (!wait_a || release<wait_a) wait_a=release;
    }
    uint64_t a_first=wait_d?MAX(move,wait_d+ordinary):0;
    uint64_t later=wait_a<r->until-now?MIN(stay,wait_a+move):stay;
    uint64_t d_first=wait_a?MAX(ordinary,later):0;
    bool choose=baseline;
    if (active && a_first && d_first && a_first!=d_first)
        choose=move<stay && a_first<d_first;
    info("SOP_ASYNC orders ms=%llu node=%s mode=%u next=%s source=%s eta=%llu cycle=%llu wait_d=%llu wait_a=%llu move_ms=%llu stay_ms=%llu ordinary_ms=%llu a_first=%llu d_first=%llu baseline=%u chosen=%u",
         (unsigned long long)now,current->name,active?2u:0u,slot?slot->name:"none",source,
         (unsigned long long)eta,(unsigned long long)last_return_ms,
         (unsigned long long)wait_d,(unsigned long long)wait_a,
         (unsigned long long)move,(unsigned long long)stay,(unsigned long long)ordinary,
         (unsigned long long)a_first,(unsigned long long)d_first,
         baseline?r->jid:b->job_id,choose?r->jid:b->job_id);
    return choose;
}

/* The incoming node must suit either job. Mode 1 retains the historical
 * rolling horizon. Modes 0 and 2 compare both orders for the audit. */
static bool _move_first(node_record_t *current,sop_req_t *r,job_record_t *b,
                        uint64_t now,unsigned gain,unsigned work)
{
    bool baseline=gain>work;
    const char *mode=getenv("SOP_NEXT_READY");
    bool active=mode && !xstrcmp(mode,"1");
    bool finish=mode && !xstrcmp(mode,"2");
    if (!r || !b || (active && (!gain || !work))) return baseline;
    job_record_t *j=find_job_record(r->jid);
    if (!j || !j->part_ptr || !b->part_ptr) return baseline;
    node_record_t *slot=NULL;
    uint64_t due=active?now+JOINT_MS:r->until;
    const char *source="none";
    for (int k=0;k<node_record_count;k++) {
        node_record_t *n=node_record_table_ptr[k];
        if (n==current || !_sop_idle(n) ||
            !bit_test(j->part_ptr->node_bitmap,k) || !bit_test(b->part_ptr->node_bitmap,k) ||
            !_eligible(n,r->jid,0) || !_eligible(n,b->job_id,0)) continue;
        bool review=sop.health[k]==SOP_CHECKING && review_until[k];
        uint64_t t=review ? review_until[k] :
            (returned_at[k] && last_return_ms &&
             (sop.health[k]==SOP_SUSPECT || sop.health[k]==SOP_CHECKING)) ?
             returned_at[k]+last_return_ms : 0;
        if (t>now && t<due && t<r->until) {
            due=t;
            slot=n;
            source=review?"review":"history";
        }
    }
    if (!active)
        return _finish_order(current,r,b,now,baseline,finish,slot,source,slot?due-now:0);
    unsigned later_move=0,later_work=0;
    if (slot) {
        unsigned rest=JOINT_MS-(unsigned)(due-now);
        later_move=_gain_for(r,due,rest);
        if (!_work_for(b->comment,&later_work,rest)) return baseline;
    }
    /* Compare gain(now)+work(later) and work(now)+gain(later).
     * Ties keep the existing dispatch order. Both arms emit the same audit. */
    unsigned first=gain+later_work,second=work+later_move;
    bool take=(active && first!=second)?first>second:baseline;
    info("SOP_ASYNC forecast ms=%llu node=%s mode=%u next=%s source=%s eta=%u move_later=%u work_later=%u baseline=%u chosen=%u",
         (unsigned long long)now,current->name,(unsigned)active,slot?slot->name:"none",source,
         slot?(unsigned)(due-now):0,later_move,later_work,baseline?r->jid:b->job_id,take?r->jid:b->job_id);
    return take;
}
