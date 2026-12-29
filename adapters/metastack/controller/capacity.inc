/* Included at the _sop_intent entry, under the existing scheduler locks.
 * ASK has no queue entry, no lease, no node writes and no scheduler tick. */
static int _capacity(job_record_t *j, const char *msg)
{
    char nonce[17];
    unsigned budget;
    int used = 0;
    bool inquiry = !strncmp(msg, "SOP3:ASK:", 9);
    const char *body = msg + (inquiry ? 9 : 10);
    if (!j->part_ptr || !j->nodes || j->restart_cnt ||
        sscanf(body, "%16[0-9a-f]:%6u:%n", nonce, &budget, &used) != 2 ||
        !used || strlen(nonce) != 16 || strcmp(body + used, j->nodes) ||
        !bit_set_count(j->node_bitmap) || budget > 120000 || inquiry != (budget == 0))
        return EINVAL;

    for (unsigned i = 0; i < sop.count; i++) {
        sop_req_t *q = &sop.queue[i];
        if (q->jid != j->job_id) continue;
        if (!strcmp(nonce, q->nonce)) {
            if (inquiry || !q->minimum || !q->membership || strcmp(j->nodes, q->membership) ||
                q->horizon != budget || q != _sop_parent(j->job_id))
                return EINVAL;
            return SLURM_SUCCESS;
        }
        if (q->stage != SOP_DECLINED && q->stage != SOP_ACK)
            return EBUSY;
    }
    if (inquiry) {
        standby_t *p=_registration(j->job_id);
        if (p && p->asked && !p->consent) return EBUSY;
        uint64_t now = _sop_now(), due = 0;
        node_record_t *best = NULL;
        unsigned ahead = sop.guard;
        for (unsigned k=0; k<sop.count; k++)
            if (sop.queue[k].stage == SOP_WAIT && sop.queue[k].minimum) ahead++;
        /* Only a lower bound on capacity. Never infer PASS from elapsed time. */
        unsigned ready = 0;
        for (int i=0; i<node_record_count; i++) {
            node_record_t *n = node_record_table_ptr[i];
            if (!_sop_idle(n) || !bit_test(j->part_ptr->node_bitmap, i)) continue;
            if (sop.health[i] == SOP_READY && _public_unit(n) && ++ready > ahead &&
                _eligible(n,j->job_id,0) && _preserves_cover(n)) {
                best = n;
                due = now;
                break;
            }
            if (sop.health[i] == SOP_CHECKING && _eligible(n,j->job_id,0) && review_until[i] > now &&
                (!due || review_until[i] < due)) {
                due = review_until[i];
                best = n;
            }
        }
        if (ready < ahead) best = NULL;
        xfree(j->comment);
        if (best)
            j->comment = xstrdup_printf("QUOTE:%s:%s:%llu", nonce, best->name,
                                         (unsigned long long)(due - now));
        else
            j->comment = xstrdup_printf("QUOTE:%s:none:unknown", nonce);
        last_job_update = time(NULL);
        info("SOP_ASYNC quote job=%u result=%s ms=%llu", j->job_id, j->comment,
             (unsigned long long)now);
        return SLURM_SUCCESS;
    }
    standby_t *owner=_registration(j->job_id);
    if (owner && owner->taken[0]) return EBUSY;
    if (sop.count == SOP_LIMIT) return EINVAL;
    sop_req_t *r = &sop.queue[sop.count++];
    r->jid = j->job_id;
    r->membership = xstrdup_printf("%s", j->nodes);
    r->minimum = 1;
    r->horizon = budget;
    r->stage = SOP_WAIT;
    memcpy(r->nonce, nonce, sizeof(nonce));
    r->created = _sop_now();
    r->until = r->created + budget;
    info("SOP_ASYNC need job=%u request=%s nodes=%s budget=%u", r->jid, nonce,
         j->nodes, budget);
    _live_need(r->jid,r->nonce,NULL,r->created);
    _sop_reply(r, "QUEUED", "new");
    ccld_async_tick();
    return SLURM_SUCCESS;
}
