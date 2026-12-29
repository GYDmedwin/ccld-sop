/* Same six-sample update for all contenders in this pilot.
 * The horizon is a rolling comparison interval, never the fault schedule. */
#define JOINT_MS 12000
static bool _standby_mode(void)
{
    return _gp_mode("standby") || _gp_mode("adaptive");
}
static bool _joint(void)
{
    return _gp_mode("unified") || _standby_mode();
}

static void _offer(sop_req_t *r, node_record_t *slot, uint64_t now)
{
    r->stage=SOP_OFFER;
    r->slot=slot;
    r->until=now+SOP_LEASE_MS;
    _sop_set(slot,SOP_LEASED,r->jid,"grant");
    _sop_reply(r,"OFFER",r->minimum?"minimum":"surplus");
}

/* A held ordinary job can take time to start after native release. Track
 * its owner until Slurm confirms job completion AND the node is idle. */
static void _track_loan(node_record_t *n,uint32_t borrower_id);
static uint32_t borrower[SOP_LIMIT];
static void _lend(job_record_t *oldest, node_record_t *first, uint64_t now)
{
    job_details_t *d=oldest->details;
    d->req_nodes=xstrdup_printf("%s",first->name);
    d->req_node_bitmap=bit_alloc(node_record_count);
    bit_set(d->req_node_bitmap,first->index);
    borrower[first->index]=oldest->job_id;
    _sop_set(first,SOP_LENT,oldest->job_id,"ordinary");
    _track_loan(first,oldest->job_id);
    _release_job(oldest,oldest->user_id);
    last_job_update=time(NULL);
    queue_job_scheduler();
    info("SOP_ASYNC lend job=%u node=%s ms=%llu",oldest->job_id,
         first->name,(unsigned long long)now);
}

static bool _work_for(const char *msg, unsigned *value, unsigned window)
{
    int end=0;
    unsigned us, boot, cap;
    if (!msg || sscanf(msg,"WORK5:%9u:%6u:%9u%n",&us,&boot,&cap,&end)!=3 ||
        !end || msg[end] || !us || !cap) return false;
    *value=MIN(cap,_gp_steps(window,boot,us));
    return true;
}

static bool _work(const char *msg, unsigned *value)
{
    return _work_for(msg,value,JOINT_MS);
}

/* Held jobs have priority zero. Use the current Slurm partition record
 * for both pending jobs and running parents, never the expansion donor.
 * Filter owner-specific grants before ranking the remaining candidates. */
static bool _eligible(node_record_t *n,uint32_t jid,unsigned minimum);
static unsigned _sop_tier(const job_record_t *job)
{
    return job && job->part_ptr ? job->part_ptr->priority_tier : 0;
}

static job_record_t *_ordinary(node_record_t *slot, unsigned *value, uint32_t skip)
{
    job_record_t *job,*first=NULL;
    list_itr_t *it=list_iterator_create(job_list);
    *value=0;
    while ((job=list_next(it))) {
        job_details_t *d=job->details;
        unsigned work;
        if (!IS_JOB_PENDING(job) || job->priority || !job->part_ptr || !d ||
            job->user_id!=getuid() || d->min_nodes!=1 || d->req_nodes ||
            d->req_node_bitmap || !bit_test(job->part_ptr->node_bitmap,slot->index) ||
            job->job_id==skip || !_eligible(slot,job->job_id,0) ||
            !_work(job->comment,&work)) continue;
        if (!first || _sop_tier(job)>_sop_tier(first) ||
            (_sop_tier(job)==_sop_tier(first) && first->job_id>job->job_id)) {
            first=job;
            *value=work;
        }
    }
    list_iterator_destroy(it);
    return first;
}

#include "standby.inc"

/* Unfinished work shrinks while waiting. With a fixed checkpoint, each
 * additional update also increases replay cost until CM sends a fresh price. */
static unsigned _gain_for(const sop_req_t *r, uint64_t now, unsigned window)
{
    unsigned elapsed=_gp_steps(now-r->priced,0,r->small_us);
    if (elapsed>=r->remaining) return 0;
    unsigned left=r->remaining-elapsed;
    unsigned stay=MIN(left,_gp_steps(window,0,r->small_us));
    unsigned moved=_gp_steps(window,r->cold,r->full_us);
    unsigned replay=r->redo+elapsed;
    unsigned useful=moved>replay?MIN(left,moved-replay):0;
    return useful>stay?useful-stay:0;
}

static unsigned _gain(const sop_req_t *r, uint64_t now)
{
    return _gain_for(r,now,JOINT_MS);
}

#include "next_ready.inc"

/* With a fixed checkpoint every update made while waiting must be replayed.
 * Both estimates refer to the same checkpoint and pricing clock. */
typedef struct { uint64_t stay,move; } sop_finish_t;
static sop_finish_t _sop_finish(const sop_req_t *r,uint64_t now,bool typical)
{
    uint64_t waited=(now-r->priced)*1000;
    uint64_t total=(uint64_t)r->remaining*(typical?r->typical_stay_us:r->small_us);
    uint64_t pause=typical?r->typical_pause_ms:r->cold;
    uint64_t fast=typical?r->typical_fast_us:r->full_us;
    return (sop_finish_t){total>waited?total-waited:0,
                          pause*1000+((uint64_t)r->remaining+r->redo)*fast};
}

/* An uncontested move can finish earlier even with zero short-window gain. */
static bool _solo_finishes_earlier(const sop_req_t *r,node_record_t *n,uint64_t now)
{
    if (now<r->priced || now>=r->until) return false;
    sop_finish_t cost=_sop_finish(r,now,r->typical_fast_us!=0);
    if (cost.move>=cost.stay) return false;
    info("SOP_ASYNC uncontested job=%u request=%s node=%s ms=%llu age_us=%llu stay_us=%llu move_us=%llu",
         r->jid,r->nonce,n->name,(unsigned long long)now,(unsigned long long)(now-r->priced)*1000,
         (unsigned long long)cost.stay,(unsigned long long)cost.move);
    return true;
}

/* Every currently exposed registration must be able to use this public
 * node. An owner-specific loan or an ordinary referral cannot substitute. */
static bool _covers_exposed(node_record_t *n)
{
    if (!n || !_sop_idle(n) || _binding(n) || sop.referral[n->index][0]) return false;
    /* After a verified swap, the replacement is an ordinary training node.
     * Its later return cannot be counted as new public standby capacity. */
    for (unsigned i=0;i<sop.count;i++) {
        sop_req_t *move=&sop.queue[i];
        if (move->stage==SOP_ACK && move->source && move->slot==n) return false;
    }
    for (unsigned i=0;i<registrations_n;i++) {
        standby_t *p=registrations+i;
        if (p->retired || !p->rigid) continue;
        job_record_t *j=find_job_record(p->owner);
        if (!j || !IS_JOB_RUNNING(j) || _private(p,j)) continue;
        if (!j->part_ptr || !j->part_ptr->node_bitmap ||
            !bit_test(j->part_ptr->node_bitmap,n->index)) return false;
    }
    return true;
}

/* Only the last statistically protected unit can be exposed, for one
 * uncontested MOVE2. A forecast never changes guard or authorizes the
 * CHECKING node. Its actual PASS remains mandatory for future requests. */
static bool _cover_move(const sop_req_t *r,node_record_t *n,unsigned ready,uint64_t now)
{
    if (!_covers_exposed(n)) return false;
    for (unsigned i=0;i<sop.count;i++)
        if (sop.queue[i].minimum && sop.queue[i].stage==SOP_WAIT) return false;
    node_record_t *next=NULL;
    uint64_t eta=0;
    for (int k=0;k<node_record_count;k++) {
        node_record_t *candidate=node_record_table_ptr[k];
        if (candidate==n || candidate==r->source || sop.health[k]!=SOP_CHECKING ||
            !sop.inspection[k] || review_until[k]<=now || !_covers_exposed(candidate))
            continue;
        if (!next || review_until[k]-now<eta) {
            next=candidate;
            eta=review_until[k]-now;
        }
    }
    const char *limit=getenv("SOP_COVER_MS");
    unsigned long long budget=0;
    int end=0;
    if (!limit || !*limit || limit[strspn(limit,"0123456789")] ||
        sscanf(limit,"%12llu%n",&budget,&end)!=1 || limit[end])
        budget=0;
    bool allow=next && eta<=budget;
#ifdef SOP_COVER_CONTROL
    /* Experimental unguarded comparison, unavailable in a normal build. */
    if (limit && !strcmp(limit,"unlimited")) allow=true;
#endif
    info("SOP_ASYNC cover ms=%llu job=%u request=%s node=%s next=%s eta=%llu guard=%u ready=%u allow=%u limit=%s",
         (unsigned long long)now,r->jid,r->nonce,n->name,next?next->name:"none",
         (unsigned long long)eta,sop.guard,ready,(unsigned)allow,limit?limit:"0");
    return allow;
}

/* Resolve only waiting minima. Earlier requests win ties at the current
 * parent partition tier. A higher tier cannot override a node binding. */
static void _match_minimum(uint64_t now)
{
    for (int k=0;k<node_record_count;k++) {
        node_record_t *n=node_record_table_ptr[k];
        if (sop.health[k]!=SOP_READY || !_sop_idle(n)) continue;
        sop_req_t *best=NULL;
        unsigned tier=0;
        for (unsigned i=0;i<sop.count;i++) {
            sop_req_t *r=sop.queue+i;
            if (!r->minimum || r->stage!=SOP_WAIT) continue;
            job_record_t *j=find_job_record(r->jid);
            if (!_can_back(j,n)) continue;
            if (!best || _sop_tier(j)>tier) {
                best=r;
                tier=_sop_tier(j);
            }
        }
        if (best) {
            info("SOP_ASYNC minimum job=%u tier=%u node=%s",best->jid,tier,n->name);
            _offer(best,n,now);
        }
    }
}

/* Multiple moves need not compete. Count only interchangeable, unbound
 * public slots. If in doubt, keep the existing contested comparison. */
static bool _moves_fit(sop_req_t **moves,unsigned count,unsigned ready)
{
    if (count<=1) return count==1;
    if (ready<sop.guard+count) return false;
    unsigned common=0;
    for (int k=0;k<node_record_count;k++) {
        node_record_t *n=node_record_table_ptr[k];
        if (sop.health[k]!=SOP_READY || !_sop_idle(n) || _binding(n)) continue;
        unsigned i=0,work;
        for (;i<count;i++) {
            job_record_t *j=find_job_record(moves[i]->jid);
            if (!j || !j->part_ptr || !bit_test(j->part_ptr->node_bitmap,k)) break;
        }
        if (i==count && !_ordinary(n,&work,0) && _preserves_cover(n) &&
            ++common==count) return true;
    }
    return false;
}

static void _joint_dispatch(uint64_t now)
{
    unsigned ready=0;
    for (int k=0;k<node_record_count;k++)
        if (sop.health[k]==SOP_READY && _sop_idle(node_record_table_ptr[k]) &&
            _public_unit(node_record_table_ptr[k])) ready++;
    if (_gp_mode("adaptive")) {
        static unsigned last_rev, last_ready, last_guard;
        if (last_rev!=pressure.revision || last_ready!=ready || last_guard!=sop.guard) {
            last_rev=pressure.revision;
            last_ready=ready;
            last_guard=sop.guard;
            info("SOP_ASYNC stock rev=%u ready=%u guard=%u spare=%u short=%u ms=%llu",
                 last_rev,ready,sop.guard,ready>sop.guard?ready-sop.guard:0,
                 ready<sop.guard?sop.guard-ready:0,(unsigned long long)now);
        }
    }
    standby_t *loan=_pending_loan();
    int first=loan?loan->spare->index:0;
    for (int i=0;i<node_record_count;i++) {
        int k=(first+i)%node_record_count;
        node_record_t *n=node_record_table_ptr[k];
        bool public_slot=_public_unit(n);
        bool protected_slot=public_slot && ready==sop.guard;
        if (ready<sop.guard) continue;
        if (protected_slot && (ready!=1 || !_gp_mode("adaptive") ||
            !sop.window_ms || sop.fixed || !pressure.count)) continue;
        if (sop.health[k]!=SOP_READY || !_sop_idle(n)) continue;
        /* The final-unit ETA exception above has its own eligibility test.
         * With nominal surplus, never spend a protected job's only option. */
        if (public_slot && !protected_slot && !_preserves_cover(n)) continue;
        unsigned ordinary,best=0,tier=0,contenders=0;
        sop_req_t *choice=NULL,*candidates[SOP_LIMIT];
        job_record_t *b=_ordinary(n,&ordinary,loan && loan->spare!=n?loan->consent:0);
        for (unsigned i=0;i<sop.count;i++) {
            sop_req_t *r=&sop.queue[i];
            if (r->stage!=SOP_WAIT || !r->source || !_eligible(n,r->jid,0)) continue;
            job_record_t *parent=find_job_record(r->jid);
            if (!parent || !parent->part_ptr ||
                !bit_test(parent->part_ptr->node_bitmap,k)) continue;
            /* A stale or no-longer-profitable MOVE2 cannot block a peer. */
            if (r->typical_fast_us) {
                sop_finish_t cost=_sop_finish(r,now,true);
                if (cost.move>=cost.stay) continue;
            }
            candidates[contenders++]=r;
        }
        bool fits=!b && _moves_fit(candidates,contenders,ready);
        if (protected_slot && (!fits || contenders!=1 || !candidates[0]->typical_fast_us ||
            !_cover_move(candidates[0],n,ready,now))) continue;
        if (contenders>1)
            info("SOP_ASYNC moves node=%s requests=%u ready=%u guard=%u fit=%u",
                 n->name,contenders,ready,sop.guard,(unsigned)fits);
        for (unsigned i=0;i<contenders;i++) {
            sop_req_t *r=candidates[i];
            if (r->typical_fast_us || fits) {
                sop_finish_t cost=_sop_finish(r,now,fits && r->typical_fast_us);
                if (r->typical_fast_us)
                    info("SOP_ASYNC dual job=%u request=%s node=%s ms=%llu basis=%s stay_us=%llu move_us=%llu eligible=%u",
                     r->jid,r->nonce,n->name,(unsigned long long)now,fits?"typical":"conservative",
                     (unsigned long long)cost.stay,(unsigned long long)cost.move,
                     (unsigned)(cost.move<cost.stay));
                /* A priority tier only orders profitable moves. */
                if (cost.move>=cost.stay) continue;
            }
            job_record_t *parent=find_job_record(r->jid);
            unsigned gain=_gain(r,now);
            if (!choice || _sop_tier(parent)>tier ||
                (_sop_tier(parent)==tier && gain>best)) {
                choice=r;
                tier=_sop_tier(parent);
                best=gain;
            }
        }
        bool move_first;
        if ((!best && !b) || (fits && choice && choice->typical_fast_us)) {
            if (!fits || !choice || !_solo_finishes_earlier(choice,n,now)) continue;
            move_first=true;
        } else if (choice && b && tier!=_sop_tier(b))
            move_first=tier>_sop_tier(b);
        else
            move_first=ready>sop.guard+1 ? best>ordinary :
                _move_first(n,choice,b,now,best,ordinary);
        info("SOP_ASYNC priority ms=%llu node=%s move=%u move_tier=%u ordinary=%u ordinary_tier=%u winner=%u",
             (unsigned long long)now,n->name,choice?choice->jid:0,tier,
             b?b->job_id:0,_sop_tier(b),move_first?choice->jid:b->job_id);
        info("SOP_ASYNC compare ms=%llu node=%s ready=%u guard=%u window=%u move=%u gain=%u ordinary=%u work=%u winner=%u",
             (unsigned long long)now,n->name,ready,sop.guard,JOINT_MS,
             choice?choice->jid:0,best,b?b->job_id:0,ordinary,
             move_first?choice->jid:b->job_id);
        if (move_first) _offer(choice,n,now);
        else if (_eligible(n,b->job_id,0)) _lend(b,n,now);
        else continue;
        if (public_slot) ready--;
    }
    if (_standby_mode()) _seek_consent();
}

/* Caller holds the Slurm job and node write locks. The nonce is stable
 * across measurements. A refresh never extends the original deadline. */
static int _move(job_record_t *j,const char *msg,sop_req_t *r)
{
    int end=0;
    char nonce[17],source[16];
    unsigned budget,step,remain,redo,full,small,pause;
    bool dual=!strncmp(msg,"SOP3:MOVE2:",11);
    unsigned fast=0,stay=0,handoff=0;
    msg+=dual?11:10;
    if (!_joint() || !j->part_ptr || !j->nodes || j->restart_cnt ||
        sscanf(msg,"%16[0-9a-f]:%6u:%9u:%9u:%9u:%9u:%9u:%6u:%n",
               nonce,&budget,&step,&remain,&redo,&full,&small,&pause,&end)!=8 ||
        !end || strlen(nonce)!=16 || !budget || budget>120000 || !step || !remain ||
        redo>step || !full || !small || (!dual && full>=small))
        return EINVAL;
    if (dual) {
        int extra=0;
        if (sscanf(msg+end,"%9u:%9u:%6u:%n",&fast,&stay,&handoff,&extra)!=3 ||
            !extra || !fast || fast>=stay || fast>full || stay<small || handoff>pause ||
            strspn(msg+17,"0123456789:")<(size_t)(end+extra-17)) return EINVAL;
        end+=extra;
    }
    msg+=end;
    end=0;
    if (sscanf(msg,"%15[^:]:%n",source,&end)!=1 || !end || strcmp(msg+end,j->nodes))
        return EINVAL;
    node_record_t *old=find_node_record(source);
    if (!_can_depart(j,old))
        return EINVAL;
    uint64_t now=_sop_now();
    if (r && !strcmp(nonce,r->nonce)) {
        if (old!=r->source || r->horizon!=budget || !_sop_alive(r) || step<r->progress ||
            dual!=(r->typical_fast_us!=0))
            return EINVAL;
        if (r->stage!=SOP_WAIT) return SLURM_SUCCESS;
        /* The checkpoint can finish saving after the update was observed.
         * At a given step only a newer checkpoint advances the quote. Keep
         * the previous price clock so a delayed save cannot reset its age. */
        if (step==r->progress) {
            if (redo>r->redo) return EINVAL;
            if (redo==r->redo) return SLURM_SUCCESS;
        }
    } else {
        if (r && r->stage!=SOP_DECLINED && r->stage!=SOP_ACK) return EBUSY;
        for (unsigned i=0;i<sop.count;i++)
            if (sop.queue[i].jid==j->job_id && !strcmp(sop.queue[i].nonce,nonce))
                return EINVAL;
        if (sop.count>=SOP_LIMIT) return EINVAL;
        r=&sop.queue[sop.count++];
        r->jid=j->job_id;
        r->source=old;
        r->membership=xstrdup_printf("%s",j->nodes);
        memcpy(r->nonce,nonce,sizeof(nonce));
        r->horizon=budget;
        r->created=now;
        r->until=now+budget;
        r->stage=SOP_WAIT;
        _sop_reply(r,"QUEUED","optional");
    }
    if (step!=r->progress) r->priced=now;
    r->progress=step;
    r->remaining=remain;
    r->redo=redo;
    r->full_us=full;
    r->small_us=small;
    r->cold=pause;
    r->typical_fast_us=fast;
    r->typical_stay_us=stay;
    r->typical_pause_ms=handoff;
    info("SOP_ASYNC price job=%u request=%s ms=%llu step=%u left=%u redo=%u fast_us=%u stay_us=%u pause=%u basis_ms=%llu",
         r->jid,nonce,(unsigned long long)now,step,remain,redo,full,small,pause,
         (unsigned long long)r->priced);
    if (dual)
        info("SOP_ASYNC typical job=%u request=%s ms=%llu fast_us=%u stay_us=%u pause=%u basis_ms=%llu",
             r->jid,nonce,(unsigned long long)now,fast,stay,handoff,(unsigned long long)r->priced);
    ccld_async_tick();
    return SLURM_SUCCESS;
}

static int _withdraw(sop_req_t *r,const char *nonce)
{
    if (!_joint() || !r || (!r->source && !(r->minimum && r->membership)) ||
        strcmp(nonce,r->nonce)) return EINVAL;
    if (r->stage==SOP_DECLINED) return SLURM_SUCCESS;
    if (r->stage==SOP_OFFER && _sop_idle(r->slot) &&
        sop.health[r->slot->index]==SOP_LEASED)
        _sop_set(r->slot,SOP_READY,0,"unclaimed");
    else if (r->stage==SOP_GRANTED) {
        /* A late CM veto must shrink the parent back to its original
         * membership first. The returned node still goes through SUSPECT. */
        job_record_t *j=find_job_record(r->jid);
        if (!_sop_alive(r) || bit_test(j->node_bitmap,r->slot->index))
            return EBUSY;
    } else if (r->stage!=SOP_WAIT) return EBUSY;
    _sop_decline(r,"cancelled");
    ccld_async_tick();
    return SLURM_SUCCESS;
}
