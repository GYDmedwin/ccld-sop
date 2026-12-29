/* Private, single-partition FrontEnd cluster only. All mutations take place
 * under job and node write locks. No external calls while holding the locks.
 * Slots are independent of the native Slurm flags, never able to clear them. */
#define SOP_LIMIT 128
#define SOP_WAIT_MS 3400
#define SOP_LEASE_MS 2100
typedef enum {
    SOP_NORMAL, SOP_CHECKING, SOP_READY, SOP_SUSPECT, SOP_QUARANTINED,
    SOP_LEASED, SOP_TRANSFERRING, SOP_IN_USE, SOP_VERIFIED, SOP_LENT
} sop_health_t;
typedef enum {
    SOP_WAIT, SOP_OFFER, SOP_MERGING, SOP_GRANTED, SOP_ACK, SOP_DECLINED
} sop_stage_t;
typedef struct {
    uint32_t jid, donor;
    char *membership;
    unsigned minimum;
    bool profiled,wait_logged;
    unsigned horizon,full_us,small_us,cold,switch_ms,wait_ms;
    unsigned typical_fast_us,typical_stay_us,typical_pause_ms;
    uint64_t created, until;
    char nonce[17];
    sop_stage_t stage;
    node_record_t *slot, *source;
    uint64_t priced;
    unsigned progress,remaining,redo;
} sop_req_t;
static struct {
    sop_req_t queue[SOP_LIMIT], *returning[SOP_LIMIT];
    sop_health_t health[SOP_LIMIT];
    unsigned count, budget, guard, fixed;
    uint64_t inspection[SOP_LIMIT], last_inspection;
    /* Preserve a referral independently of whether this was a pool node. */
    char referral[SOP_LIMIT][17], finding[SOP_LIMIT][2048];
    bool return_to_pool[SOP_LIMIT];
    uint32_t reviewer[SOP_LIMIT];
    uint64_t window_ms;
    unsigned ids[SOP_LIMIT],rigid[SOP_LIMIT],registered;
    unsigned prev_target,prev_ready,prev_q,prev_wait,prev_n;
    bool configured;
} sop;
static const char *sop_states[] = {"NORMAL","CHECKING","READY","SUSPECT",
    "QUARANTINED","LEASED","TRANSFERRING","IN_USE","VERIFIED","LENT"};

extern void ccld_async_tick(void);
extern int ccld_node_command(update_node_msg_t *msg);
static bool _sop_enabled(void)
{
    return !xstrcmp(getenv("CCLD_ARBITRATION"),"isolated-async-v2") &&
           !xstrcmp(getenv("CCLD_LOOPBACK_ONLY"),"1") &&
           (getuid() == 16402) && !xstrcmp(slurm_conf.cluster_name,"ccldpilot") &&
           (node_record_count <= SOP_LIMIT);
}
static uint64_t _sop_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ((uint64_t)ts.tv_sec)*1000 + ts.tv_nsec/1000000;
}
static void _sop_config(void)
{
    if (sop.configured)
        return;
    sop.configured = true;
    if (getenv("SOP_RESERVED") && getenv("SOP_PROTECT")) {
        sop.budget = MIN(SOP_LIMIT, (unsigned)atoi(getenv("SOP_RESERVED")));
        sop.guard = MIN(sop.budget, (unsigned)atoi(getenv("SOP_PROTECT")));
    }
    const char *window=getenv("SOP_WINDOW_MS");
    if (window && !xstrcmp(getenv("SOP_POLICY"),"adaptive")) {
        int used=0;
        unsigned long long width;
        if (sscanf(window,"%12llu%n",&width,&used)==1 && !window[used] && width) {
            sop.window_ms=width;
            sop.fixed=sop.guard; /* 0 selects live sizing. Positive values are controls. */
            info("SOP_ASYNC online width=%llu fixed=%u",width,sop.fixed);
        }
    }
    info("SOP_ASYNC config budget=%u guard=%u wait_ms=%d lease_ms=%d",
         sop.budget,sop.guard,SOP_WAIT_MS,SOP_LEASE_MS);
}
static bool _sop_idle(node_record_t *n)
{
    return n && IS_NODE_IDLE(n) && !IS_NODE_DRAIN(n) && !IS_NODE_DOWN(n) &&
           !IS_NODE_COMPLETING(n) && !n->run_job_cnt && !n->comp_job_cnt &&
           bit_test(idle_node_bitmap,n->index) && bit_test(avail_node_bitmap,n->index);
}
/* A released, drained source may be inspected but cannot supply capacity. */
static bool _review_idle(node_record_t *n)
{
    return _sop_idle(n) || (n && sop.referral[n->index][0] &&
           IS_NODE_DRAIN(n) && IS_NODE_IDLE(n) && !IS_NODE_DOWN(n) &&
           !IS_NODE_COMPLETING(n) && !n->run_job_cnt && !n->comp_job_cnt);
}
static void _return_clock(node_record_t *,sop_health_t,const char *);
static void _sop_set(node_record_t *n,sop_health_t next,uint32_t jid,const char *why)
{
    info("SOP_ASYNC state node=%s before=%s after=%s owner=%u reason=%s",
         n->name,sop_states[sop.health[n->index]],sop_states[next],jid,why);
    _return_clock(n,next,why);
    sop.health[n->index]=next;
    xfree(n->comment);
    n->comment=xstrdup_printf("SOP2/%s/%llu",sop_states[next],
        (unsigned long long)(next==SOP_CHECKING?sop.inspection[n->index]:jid));
    int k=n->index;
    if (sop.referral[k][0] && strcmp(why,"return_pending")) {
        /* Keep the ticket discoverable after release, even if the job exits.
         * Only the return_pending receipt must stay bare during shrink. */
        char *note=xstrdup_printf("%s/%s%s",n->comment,sop.referral[k],sop.finding[k]);
        xfree(n->comment);
        n->comment=note;
    }
    if (sop.referral[k][0])
        info("SOP_SITE DEVICE job=%u node=%s ticket=%s state=%s drain=%d",sop.reviewer[k],
             n->name,sop.referral[k],sop_states[next],IS_NODE_DRAIN(n)?1:0);
    if (next==SOP_SUSPECT && sop.returning[k]) {
        sop_req_t *r=sop.returning[k];
        info("SOP_SITE RELEASE job=%u request=%s node=%s",r->jid,r->nonce,n->name);
        sop.returning[k]=NULL;
    }
    last_node_update=time(NULL);
}
static sop_req_t *_sop_parent(uint32_t id)
{
    for (unsigned i=sop.count; i-- > 0;)
        if (sop.queue[i].jid==id) return &sop.queue[i];
    return NULL;
}
/* Keep the capacity mailbox intact. Only the current owner can refer a
 * live node. The normal site inspector settles this after native release. */
static void _start_check(node_record_t *n)
{
    sop.last_inspection=MAX(_sop_now(),sop.last_inspection+1);
    sop.inspection[n->index]=sop.last_inspection;
}
static int _attach_finding(node_record_t *n,uint32_t owner,const char *nonce,
                           const char *hint,bool idle)
{
    char kind[33],dev[49],stamp[21];
    int end=0;
    if (*hint && (sscanf(hint,"/%32[a-z_]/%48[a-zA-Z0-9_.:-]/%20[0-9]%n",
                         kind,dev,stamp,&end)!=3 || !end || hint[end])) return EINVAL;
    int k=n->index;
    sop_health_t h=sop.health[k];
    bool managed=h==SOP_VERIFIED || h==SOP_IN_USE;
    if (sop.referral[k][0]) {
        if (strcmp(nonce,sop.referral[k]) || sop.reviewer[k]!=owner ||
            (h!=SOP_CHECKING && !managed)) return EBUSY;
        if (!*hint) return SLURM_SUCCESS;
        /* One target per (kind,device). A new target retires the old round. */
        size_t key=strrchr(hint,'/')-hint+1;
        const char *at=sop.finding[k];
        while (*at) {
            if (!strncmp(at,hint,key)) return SLURM_SUCCESS;
            for (int field=0; field<3; field++) {
                at=strchr(at+1,'/');
                if (!at) break;
            }
            if (!at) break;
        }
    } else {
        if (h!=SOP_NORMAL && !managed && !(idle &&
            (h==SOP_READY || h==SOP_SUSPECT || h==SOP_CHECKING))) return EBUSY;
        memcpy(sop.referral[k],nonce,sizeof(sop.referral[k]));
        sop.reviewer[k]=owner;
        sop.return_to_pool[k]=managed || (idle && h!=SOP_NORMAL);
    }
    size_t offset=strlen(sop.finding[k]);
    if (offset+strlen(hint)>=sizeof(sop.finding[k])) {
        /* Never let a truncated set of targets certify a host. */
        strcpy(sop.finding[k],"/incomplete/-/0");
    } else memcpy(sop.finding[k]+offset,hint,strlen(hint)+1);
    if (!managed) _start_check(n);
    _sop_set(n,managed?h:SOP_CHECKING,managed?owner:0,"owner_referral");
    return SLURM_SUCCESS;
}
static int _refer(job_record_t *j,const char *body)
{
    char name[16],nonce[17];
    int used=0;
    if (!j->nodes || j->restart_cnt ||
        sscanf(body,"%16[0-9a-f]:%15[^:]:%n",nonce,name,&used)!=2 ||
        !used || strlen(nonce)!=16 || strncmp(body+used,j->nodes,strlen(j->nodes)))
        return EINVAL;
    const char *hint=body+used+strlen(j->nodes);
    node_record_t *n=find_node_record(name);
    if (!n || n->run_job_cnt!=1 || !bit_test(j->node_bitmap,n->index))
        return EINVAL;
    return _attach_finding(n,j->job_id,nonce,hint,false);
}
/* An owned source may leave while an owner referral is pending.
 * This predicate never admits a replacement or certifies a host. */
static bool _can_depart(job_record_t *j, node_record_t *n)
{
    if (!n || !bit_test(j->node_bitmap,n->index)) return false;
    int k=n->index;
    /* A committed replacement is also a training host. Never treat the
     * unconfirmed donor or a host awaiting return as a second source. */
    if (sop.health[k]==SOP_VERIFIED) {
        char owner[sizeof(sop.finding[0])+64];
        snprintf(owner,sizeof(owner),"SOP2/VERIFIED/%u%s%s%s",j->job_id,
                 sop.referral[k][0]?"/":"",sop.referral[k],sop.finding[k]);
        return n->run_job_cnt==1 && !n->comp_job_cnt && n->comment &&
               !strcmp(n->comment,owner);
    }
    return sop.health[k]==SOP_NORMAL ||
        (sop.health[k]==SOP_CHECKING && sop.referral[k][0] &&
         sop.inspection[k] && sop.reviewer[k]==j->job_id && n->run_job_cnt==1);
}
static sop_req_t *_sop_donor(uint32_t id)
{
    for (unsigned i=0;i<sop.count;i++)
        if (id && sop.queue[i].donor==id && sop.queue[i].stage==SOP_MERGING)
            return &sop.queue[i];
    return NULL;
}
static void _sop_reply(sop_req_t *r, const char *status, const char *why)
{
    job_record_t *j=find_job_record(r->jid);
    if (j) {
        xfree(j->comment);
        /* A terminal refusal grants no host. Keep the three-field mailbox
         * and use its unused host slot for the controller's existing reason.
         * Older requests without a membership keep their original encoding. */
        if (r->membership && !strcmp(status,"NO_CAPACITY"))
            j->comment=xstrdup_printf("%s:%s:why-%s",status,r->nonce,why);
        else
            j->comment=xstrdup_printf("%s:%s:%s",status,r->nonce,r->slot?r->slot->name:"none");
        last_job_update=time(NULL);
    }
    if (!strcmp(status,"DELIVERED") || !strcmp(status,"VERIFIED") || !strcmp(status,"NO_CAPACITY"))
        info("SOP_SITE RESOURCE job=%u request=%s status=%s target=%s source=%s ticket=%s",
             r->jid,r->nonce,status,r->slot?r->slot->name:"-",r->source?r->source->name:"-",
             r->source && sop.referral[r->source->index][0]?sop.referral[r->source->index]:"-");
    info("SOP_ASYNC decision job=%u request=%s status=%s node=%s reason=%s elapsed_ms=%llu",
         r->jid,r->nonce,status,r->slot?r->slot->name:"none",why,
         (unsigned long long)(_sop_now()-r->created));
}
static bool _sop_alive(sop_req_t *r)
{
    job_record_t *j=find_job_record(r->jid);
    return j && IS_JOB_RUNNING(j) && j->node_bitmap && j->part_ptr &&
           (r->membership ? (j->nodes && !strcmp(j->nodes,r->membership) && !j->restart_cnt) :
            bit_set_count(j->node_bitmap)==2);
}
static void _live_drop(sop_req_t *r);
static void _sop_decline(sop_req_t *r,const char *why)
{
    _live_drop(r);
    r->stage=SOP_DECLINED;
    _sop_reply(r,"NO_CAPACITY",why);
}
/* Isolated Slurm controller, one comparable training unit for every request.
 * Use native held pending jobs in this partition as ordinary demand. The
 * normal job starts only after _release_job and real Slurm scheduling. */
static void _release_job(job_record_t *job_ptr, uid_t uid);
static uint64_t review_until[SOP_LIMIT];
static bool _gp_mode(const char *name)
{
    return !xstrcmp(getenv("SOP_POLICY"),name);
}
static unsigned _gp_steps(uint64_t ms, unsigned start_ms, unsigned step_us)
{
    if (!step_us || ms<=start_ms) return 0;
    return (unsigned)((ms-start_ms)*1000/step_us);
}
static job_record_t *_gp_pending(job_record_t *parent,node_record_t *n,
                                uint64_t horizon,unsigned *value)
{
    job_record_t *b,*best=NULL;
    list_itr_t *it=list_iterator_create(job_list);
    *value=0;
    while ((b=list_next(it))) {
        job_details_t *d=b->details;
        unsigned cap,us,boot,steps;
        int used=0;
        if (!IS_JOB_PENDING(b) || b->priority!=0 || b->part_ptr!=parent->part_ptr ||
            !d || !b->comment || !d->req_node_bitmap ||
            bit_set_count(d->req_node_bitmap)!=1 || !bit_test(d->req_node_bitmap,n->index) ||
            d->min_nodes!=1 || b->user_id!=parent->user_id ||
            sscanf(b->comment,"WORK3:%9u:%9u:%9u%n",&us,&boot,&cap,&used)!=3 ||
            !used || b->comment[used] || !us || !cap) continue;
        steps=MIN(cap,_gp_steps(horizon,boot,us));
        if (steps>*value) {
            best=b;
            *value=steps;
        }
    }
    list_iterator_destroy(it);
    return best;
}
/* The controller's remaining horizon and wait are local monotonic deltas.
 * A time estimate is never permission to allocate an unverified node. */
static bool _gp_defer(sop_req_t *r,job_record_t *j,node_record_t *slot,
                      unsigned ready,unsigned floor,uint64_t now)
{
    uint64_t elapsed=now-r->created;
    unsigned left=elapsed>=r->horizon?0:r->horizon-elapsed;
    unsigned eta=0,full,small,ordinary=0;
    job_record_t *b=NULL;
    bool joint=_gp_mode("joint");
    if (!r->profiled || r->minimum || _gp_mode("eager") || _gp_mode("guarded"))
        return false;
    if (_gp_mode("patient"))
        return !slot;
    if (!slot) {
        uint64_t earliest=0;
        for (int i=0;i<node_record_count;i++) {
            if (sop.health[i]==SOP_CHECKING && review_until[i] &&
                bit_test(j->part_ptr->node_bitmap,i) &&
                (!earliest || review_until[i]<earliest)) earliest=review_until[i];
        }
        if (!earliest) {
            _sop_decline(r,"no_eta");
            return true;
        }
        eta=earliest>now?(unsigned)(earliest-now):0;
    }
    if (slot && ready<=floor) return false;
    full=_gp_steps(left,r->cold+eta,r->full_us);
    small=_gp_steps(left,r->switch_ms,r->small_us);
    if (slot) b=_gp_pending(j,slot,left,&ordinary);
    info("SOP_ASYNC score job=%u policy=%s left_ms=%u eta_ms=%u budget_ms=%u full=%u reduced=%u pending=%u ordinary=%u",
         r->jid,getenv("SOP_POLICY"),left,eta,r->wait_ms,full,small,b?b->job_id:0,ordinary);
    if (joint && b && full<=small+ordinary) {
        _sop_set(slot,SOP_NORMAL,b->job_id,"queue_gain");
        _sop_decline(r,"ordinary_gain");
        _release_job(b,b->user_id);
        last_job_update=time(NULL);
        queue_job_scheduler();
        info("SOP_ASYNC release pending=%u node=%s",b->job_id,slot->name);
        return true;
    }
    if (!r->wait_ms || elapsed+eta>r->wait_ms || full<=small) {
        _sop_decline(r,"budget");
        return true;
    }
    if (!slot && !r->wait_logged) {
        info("SOP_ASYNC wait job=%u eta_ms=%u budget_ms=%u",r->jid,eta,r->wait_ms);
        r->wait_logged=true;
    }
    return !slot;
}

/* Replenishment experiments, private pilot partition. Forecast only the time
 * to the next health result. Never read the injection clock or future queue. */
#include <math.h>
static bool _rs_enabled(void)
{
    return _gp_mode("fixed0") || _gp_mode("fixed1") ||
           _gp_mode("fixed2") || _gp_mode("dynamic");
}
static unsigned _rs_target(unsigned exposed, uint64_t eta, bool known)
{
    if (!_gp_mode("dynamic")) return sop.guard;
    if (!known) return exposed;
    /* Explicit experimental prior. Per-job probability by next check.
     * In-place Bernoulli convolution handles p=0 and p=1. */
    double p=1.0-exp(-0.07*(double)eta/1000.0);
    double dist[SOP_LIMIT+1]={1.0};
    for (unsigned i=0;i<exposed;i++) {
        for (unsigned k=i+1;k>0;k--)
            dist[k]=dist[k]*(1.0-p)+dist[k-1]*p;
        dist[0]*=1.0-p;
    }
    double cum=0;
    for (unsigned i=0;i<=exposed;i++) {
        cum+=dist[i];
        if (cum>=0.90) return i;
    }
    return exposed;
}

#include "joint.inc"

static void _rs_dispatch(uint64_t now)
{
    job_record_t *b,*oldest=NULL;
    unsigned exposed=0, ready=0, queued=0;
    uint64_t next=0;
    bool overdue=false;
    node_record_t *first=NULL;
    for (unsigned i=0;i<sop.registered;i++) {
        job_record_t *j=find_job_record(sop.ids[i]);
        if (j && IS_JOB_RUNNING(j)) exposed+=sop.rigid[i];
    }
    for (int i=0;i<node_record_count;i++) {
        node_record_t *n=node_record_table_ptr[i];
        if (!n) continue;
        if (sop.health[i]==SOP_CHECKING && review_until[i]) {
            if (review_until[i]<=now) overdue=true;
            else if (!next || next>review_until[i]) next=review_until[i];
        }
        if (sop.health[i]==SOP_READY && _sop_idle(n)) {
            ready++;
            if (!first) first=n;
        }
    }
    if (overdue) next=0;
    unsigned eta=next?(unsigned)(next-now):0;
    unsigned target=_rs_target(exposed,eta,next!=0);
    list_itr_t *it=list_iterator_create(job_list);
    while ((b=list_next(it))) {
        job_details_t *d=b->details;
        if (!IS_JOB_PENDING(b) || b->priority!=0 || !d || !b->part_ptr ||
            !b->comment || strcmp(b->comment,"WORK4") ||
            d->req_nodes || d->req_node_bitmap || d->min_nodes!=1 ||
            b->user_id!=getuid()) continue;
        queued++;
        if (first && bit_test(b->part_ptr->node_bitmap,first->index) &&
            (!oldest || oldest->job_id>b->job_id)) oldest=b;
    }
    list_iterator_destroy(it);
    unsigned waiting=0;
    for (unsigned i=0;i<sop.count;i++)
        if (sop.queue[i].minimum && sop.queue[i].stage==SOP_WAIT) waiting++;
    unsigned give=(ready>target && oldest && !waiting)?oldest->job_id:0;
    /* A change log, with monotonic timestamps also shared by the workers. */
    if (target!=sop.prev_target || ready!=sop.prev_ready || queued!=sop.prev_q ||
        waiting!=sop.prev_wait || exposed!=sop.prev_n || give) {
        info("SOP_ASYNC pool ms=%llu policy=%s exposed=%u eta=%u target=%u ready=%u pending=%u hard=%u lend=%u",
             (unsigned long long)now,getenv("SOP_POLICY"),exposed,eta,target,
             ready,queued,waiting,give);
        sop.prev_target=target; sop.prev_ready=ready; sop.prev_q=queued;
        sop.prev_wait=waiting; sop.prev_n=exposed;
    }
    if (!give) return;
    /* Hard requests have already been processed in arrival order. Pin only a
     * surplus slot. No transition back to READY on native job completion. */
    _lend(oldest,first,now);
}

/* One offer per ready node. Expire idle leases before considering the next
 * queued job. Never recycle a node held by a native allocation. */
extern void ccld_async_tick(void)
{
    unsigned served=0;
    uint64_t now;
    if (!_sop_enabled()) return;
    _sop_config();
    now=_sop_now();
    for (int k=0;k<node_record_count;k++) {
        node_record_t *n=node_record_table_ptr[k];
        if (!n) continue;
        if (sop.health[k]==SOP_LENT && _sop_idle(n)) {
            job_record_t *b=find_job_record(borrower[k]);
            if (b && IS_JOB_FINISHED(b) && !IS_JOB_COMPLETING(b)) {
                _sop_set(n,SOP_SUSPECT,0,"ordinary_finished");
                borrower[k]=0;
            }
        }
        if (sop.health[k]==SOP_READY && !_sop_idle(n))
            _sop_set(n,SOP_QUARANTINED,0,"native_unavailable");
        if ((sop.health[k]==SOP_IN_USE || sop.health[k]==SOP_VERIFIED) && _review_idle(n))
            _sop_set(n,SOP_SUSPECT,0,"released_needs_check");
    }
    for (unsigned i=0;i<sop.count;i++) {
        sop_req_t *r=&sop.queue[i];
        node_record_t *n=r->slot;
        if (r->stage==SOP_GRANTED && n && _sop_idle(n)) {
            job_record_t *owner=find_job_record(r->jid);
            if (owner && IS_JOB_FINISHED(owner) && !IS_JOB_COMPLETING(owner)) {
                /* No ACK. Only native completion closes the handoff, and
                 * only subsequent PASS closes the physical shortage. */
                r->stage=SOP_DECLINED;
                info("SOP_SITE RETURN job=%u request=%s node=%s",r->jid,r->nonce,n->name);
                info("SOP_ASYNC unverified_return job=%u request=%s node=%s",
                     r->jid,r->nonce,n->name);
            }
        }
        if (r->stage==SOP_OFFER && n && !n->run_job_cnt &&
            (now>=r->until || !_sop_idle(n) || !_sop_alive(r) ||
             sop.health[n->index]!=SOP_LEASED)) {
            if (sop.health[n->index]==SOP_LEASED)
                _sop_set(n,_sop_idle(n)?SOP_READY:SOP_QUARANTINED,0,
                         _sop_idle(n)?"lease_expired":"native_unavailable");
            _sop_decline(r,now>=r->until?"lease_expired":"withdrawn");
        }
        if (r->stage==SOP_WAIT && (now>=r->until || !_sop_alive(r)))
            _sop_decline(r,now>=r->until?"deadline":"inactive");
        if (r->minimum && r->stage!=SOP_WAIT && r->stage!=SOP_DECLINED)
            served++;
    }
    _guard();
    if (_joint()) {
        _match_minimum(now);
        _joint_dispatch(now);
        return;
    }
    for (int priority=1;priority>=0;priority--) {
        for (unsigned i=0;i<sop.count;i++) {
            sop_req_t *r=&sop.queue[i];
            job_record_t *j;
            node_record_t *slot=NULL;
            unsigned free_count=0, floor=served>=sop.guard?0:sop.guard-served;
            if (r->stage!=SOP_WAIT || r->minimum!=(unsigned)priority) continue;
            j=find_job_record(r->jid);
            for (int k=0;k<node_record_count;k++) {
                node_record_t *n=node_record_table_ptr[k];
                if (sop.health[k]!=SOP_READY || !_sop_idle(n) || !_eligible(n,r->jid,r->minimum) ||
                    !bit_test(j->part_ptr->node_bitmap,k)) continue;
                free_count++;
                if (!slot) slot=n;
            }
            if (_gp_defer(r,j,slot,free_count,floor,now)) continue;
            if (!priority && free_count<=floor) {
                _sop_decline(r,free_count?"protected":"empty");
                continue;
            }
            if (!slot) continue;
            _offer(r,slot,now);
            served+=r->minimum;
        }
    }
    if (_rs_enabled()) _rs_dispatch(now);
}

/* Entered through the private controller's update_node RPC. Only the
 * administrative health result changes this overlay. No change to State=. */
extern int ccld_node_command(update_node_msg_t *msg)
{
    node_record_t *n;
    sop_health_t h,next;
    unsigned enrolled=0;
    const char *op;
    if (!_sop_enabled()) return -1;
    if (!msg->node_names || !msg->comment || strncmp(msg->comment,"SOP2:",5) ||
        !(n=find_node_record(msg->node_names))) return EINVAL;
    op=msg->comment+5;
    _sop_config();
    h=sop.health[n->index];
    for (int i=0;i<node_record_count;i++)
        if (sop.health[i]!=SOP_NORMAL && (!sop.referral[i][0] || sop.return_to_pool[i])) enrolled++;
    /* A site-only referral never accepts a former owner's Job RPC. Recheck
     * the current owner or vacancy under the same lock as the node update. */
    if (!strncmp(op,"LATE:",5)) {
        unsigned origin,current;
        char nonce[17];
        int used=0;
        if (sscanf(op+5,"%10u:%10u:%16[0-9a-f]%n",&origin,&current,nonce,&used)!=3 ||
            !used || !origin || strlen(nonce)!=16 || op[5+used]!='/') return EINVAL;
        if (current) {
            job_record_t *j=find_job_record(current);
            if (!j || !IS_JOB_RUNNING(j) || j->restart_cnt || !j->node_bitmap ||
                n->run_job_cnt!=1 || !bit_test(j->node_bitmap,n->index)) return EBUSY;
        } else if (!_sop_idle(n)) return EBUSY;
        int rc=_attach_finding(n,current?current:origin,nonce,op+5+used,!current);
        if (!rc) review_until[n->index]=0;
        return rc;
    }
    if (!strncmp(op,"PRESSURE:",9)) return _pressure_report(op+9);
    if (!strcmp(op,"PULSE") && (_rs_enabled() || _joint())) {
        ccld_async_tick();
        return SLURM_SUCCESS;
    }
    /* Only an inspector holding this node's current round may update its
     * forecast or settle it. Check and consume under the same node lock. */
    if (h==SOP_CHECKING) {
        char prefix[48];
        int len=snprintf(prefix,sizeof(prefix),"RESULT:%llu:",
                         (unsigned long long)sop.inspection[n->index]);
        if (!sop.inspection[n->index] || len<=0 || strncmp(op,prefix,len))
            return EINVAL;
        op+=len;
    }
    char *ticket=sop.referral[n->index];
    if (!strncmp(op,"REVIEW:",7) && h==SOP_CHECKING && _sop_idle(n) && !ticket[0]) {
        int used=0;
        unsigned expected;
        if (sscanf(op+7,"%6u%n",&expected,&used)!=1 || !used || op[7+used] ||
            !expected || expected>60000) return EINVAL;
        review_until[n->index]=_sop_now()+expected;
        info("SOP_ASYNC review node=%s expected_ms=%u due_ms=%llu",n->name,expected,
             (unsigned long long)review_until[n->index]);
        ccld_async_tick();
        return SLURM_SUCCESS;
    }
    if (!strcmp(op,"RECHECK") && h==SOP_CHECKING && ticket[0] && _review_idle(n)) {
        /* A repair following an inconclusive probe invalidates its callbacks. */
        _start_check(n);
        next=SOP_CHECKING;
    }
    else if (!strcmp(op,"CHECK") && _review_idle(n) &&
        ((h==SOP_NORMAL && enrolled<sop.budget) || h==SOP_QUARANTINED || h==SOP_SUSPECT))
    {
        /* Global within this controller, including two checks in one tick. */
        _start_check(n);
        next=SOP_CHECKING;
    }
    else if (h==SOP_CHECKING && _review_idle(n) &&
             !strcmp(op,sop.finding[n->index][0]?"COVERED":"PASS")) {
        /* A generic pool PASS cannot settle a device referral. Under DRAIN
         * retain the ticket until the pool can recheck native eligibility. */
        bool pool=!ticket[0] || sop.return_to_pool[n->index];
        next=!pool?SOP_NORMAL:(_sop_idle(n)?SOP_READY:SOP_SUSPECT);
        op="PASS";
    }
    else if (!strcmp(op,"FAIL") && h==SOP_CHECKING && (!ticket[0] || _review_idle(n)))
        next=SOP_QUARANTINED;
    else if (!strcmp(op,"SUSPECT") && (h==SOP_READY || h==SOP_LEASED) && !n->run_job_cnt)
        next=SOP_SUSPECT;
    else return EINVAL;
    if (next!=SOP_CHECKING) sop.inspection[n->index]=0;
    review_until[n->index]=0;
    _sop_set(n,next,0,op);
    if ((next==SOP_NORMAL || next==SOP_READY) && ticket[0]) {
        sop.return_to_pool[n->index]=false;
        ticket[0]='\0';
        sop.reviewer[n->index]=0;
        sop.finding[n->index][0]='\0';
    }
    if (next==SOP_READY) _live_refill(n);
    ccld_async_tick();
    return SLURM_SUCCESS;
}
#include "capacity.inc"
#include "impact.inc"
static int _sop_intent(job_record_t *j,const char *msg)
{
    sop_req_t *r=_sop_parent(j->job_id);
    unsigned minimum,target;
    int used=0;
    char nonce[17];
    if (!IS_JOB_RUNNING(j) || !j->node_bitmap) return EINVAL;
    if (!strncmp(msg,"SOP3:HELP:",10)) return _sop_help(j,msg);
    if (!strncmp(msg,"SOP3:IMPACT:",12)) return _sop_impact(j,msg);
    if (!strncmp(msg,"SOP3:REVIEW:",12)) return _refer(j,msg+12);
    if (_standby_mode()) {
        _sop_config();
        if (!strncmp(msg,"SOP3:TAKE:",10)) return _take(j,msg+10);
        if (!strncmp(msg,"SOP3:RISK:",10)) return _register_owner(j,msg+10,false);
        if (!strncmp(msg,"SOP3:RENEW:",11)) return _register_owner(j,msg+11,true);
        if (!strncmp(msg,"SOP3:COVER:",11)) return _cover(j,msg+11);
        if (!strncmp(msg,"SOP3:GIVE:",10)) return _give(j,msg+10,false);
        if (!strncmp(msg,"SOP3:GIVE_HARD:",15)) return _give(j,msg+15,true);
        if (!strncmp(msg,"SOP3:LOCAL:",11)) return _local_commit(j,msg+11);
        _guard();
    }
    if (!strncmp(msg,"SOP3:MOVE:",10) || !strncmp(msg,"SOP3:MOVE2:",11)) {
        standby_t *p=_registration(j->job_id);
        if (p && p->asked && !p->consent) return EBUSY;
        return _move(j,msg,r);
    }
    if (!strncmp(msg,"SOP3:CANCEL:",12)) return _withdraw(r,msg+12);
    if (!strncmp(msg,"SOP3:ASK:",9) || !strncmp(msg,"SOP3:NEED:",10))
        return _capacity(j,msg);
    if (_rs_enabled() && (!strcmp(msg,"SOP3:RISK:0") || !strcmp(msg,"SOP3:RISK:1"))) {
        unsigned hard=(unsigned)(msg[10]-'0');
        if (r || bit_set_count(j->node_bitmap)!=3) return EINVAL;
        for (unsigned i=0;i<sop.registered;i++)
            if (sop.ids[i]==j->job_id)
                return sop.rigid[i]==hard?SLURM_SUCCESS:EINVAL;
        if (sop.registered>=SOP_LIMIT) return EINVAL;
        sop.ids[sop.registered]=j->job_id;
        sop.rigid[sop.registered++]=hard;
        info("SOP_ASYNC risk job=%u hard=%u",j->job_id,hard);
        return SLURM_SUCCESS;
    }
    if (!strncmp(msg,"ACK2:",5)) {
        if (!r || strcmp(msg+5,r->nonce) || !r->slot) return EINVAL;
        if (r->stage==SOP_ACK) return SLURM_SUCCESS;
        if (r->stage!=SOP_GRANTED || sop.health[r->slot->index]!=SOP_IN_USE ||
            !bit_test(j->node_bitmap,r->slot->index) || IS_NODE_DRAIN(r->slot) ||
            IS_NODE_DOWN(r->slot) || IS_NODE_COMPLETING(r->slot)) return EINVAL;
        if (r->source) {
            if (!_can_depart(j,r->source)) return EINVAL;
            /* Retire any inspection started before the native handoff. */
            sop.inspection[r->source->index]=0;
            sop.returning[r->source->index]=r;
            _sop_set(r->source,SOP_IN_USE,r->jid,"return_pending");
        }
        r->stage=SOP_ACK;
        _sop_set(r->slot,SOP_VERIFIED,r->jid,"training_commit");
        _sop_reply(r,"VERIFIED","commit");
        _settle(r);
        return SLURM_SUCCESS;
    }
    if (_joint()) return EINVAL; /* No legacy bypass. */
    sop_req_t val={0};
    if (!strncmp(msg,"SOP3:",5)) {
        if (sscanf(msg,"SOP3:%16[0-9a-f]:%1u:%1u:%6u:%9u:%9u:%6u:%6u:%6u%n",
            nonce,&minimum,&target,&val.horizon,&val.full_us,&val.small_us,&val.cold,&val.switch_ms,&val.wait_ms,&used)!=9 ||
            !used || msg[used] || strlen(nonce)!=16 || minimum>1 || target!=1 ||
            !val.full_us || !val.small_us || val.horizon>120000 || val.wait_ms>val.horizon)
            return EINVAL;
        val.profiled=true;
    } else if (sscanf(msg,"SOP2:%16[0-9a-f]:%1u:%1u%n",nonce,&minimum,&target,&used)!=3 ||
        !used || msg[used] || strlen(nonce)!=16 || minimum>1 || target!=1) return EINVAL;
    if (r) {
        if (strcmp(nonce,r->nonce) || minimum!=r->minimum || r->profiled!=val.profiled ||
            r->horizon!=val.horizon || r->full_us!=val.full_us || r->small_us!=val.small_us ||
            r->cold!=val.cold || r->switch_ms!=val.switch_ms || r->wait_ms!=val.wait_ms)
            return EINVAL;
        info("SOP_ASYNC replay job=%u request=%s",r->jid,nonce);
        ccld_async_tick();
        return SLURM_SUCCESS;
    }
    if (sop.count>=SOP_LIMIT || bit_set_count(j->node_bitmap)!=2 || !j->part_ptr)
        return EINVAL;
    r=&sop.queue[sop.count++];
    *r=val;
    r->jid=j->job_id;
    r->stage=SOP_WAIT;
    r->minimum=minimum;
    memcpy(r->nonce,nonce,sizeof(nonce));
    r->created=_sop_now();
    r->until=r->created+SOP_WAIT_MS;
    if (_rs_enabled() && r->profiled && r->minimum)
        r->until=r->created+MAX(1,r->horizon);
    if (r->profiled && !r->minimum) {
        if (_gp_mode("local") || _gp_mode("joint"))
            r->until=r->created+MAX(1,r->wait_ms);
        if (_gp_mode("patient")) r->until=r->created+10500;
    }
    info("SOP_ASYNC accepted order=%u job=%u request=%s minimum=%u target=%u",
         sop.count,r->jid,r->nonce,minimum,target);
    _sop_reply(r,"QUEUED","new");
    ccld_async_tick();
    return SLURM_SUCCESS;
}
/* Dedicated partition. Regular jobs can use unmanaged pinned hosts. A
 * claim must identify both the parent and the active request. */
static bool _sop_admit(job_desc_msg_t *d)
{
    if (d->dependency && !strncmp(d->dependency,"expand:",7)) {
        char dep[48],name[48];
        ccld_async_tick();
        for (unsigned i=0;i<sop.count;i++) {
            sop_req_t *r=&sop.queue[i];
            if (r->stage!=SOP_OFFER || !r->slot) continue;
            snprintf(dep,sizeof(dep),"expand:%u",r->jid);
            snprintf(name,sizeof(name),"claim-%s",r->nonce);
            if (!xstrcmp(dep,d->dependency) && !xstrcmp(name,d->name) &&
                !xstrcmp(d->req_nodes,r->slot->name) && d->min_nodes==1 &&
                _eligible(r->slot,r->jid,r->minimum) &&
                sop.health[r->slot->index]==SOP_LEASED && _sop_idle(r->slot)) {
                info("SOP_ASYNC admit job=%u request=%s node=%s",r->jid,r->nonce,r->slot->name);
                return true;
            }
        }
        info("SOP_ASYNC reject reason=claim");
        return false;
    }
    unsigned value;
    if (_joint() && _work(d->comment,&value))
        return !d->req_nodes && d->min_nodes==1 && d->priority==0 && !d->dependency;
    if (_rs_enabled() && d->comment && !strcmp(d->comment,"WORK4"))
        return !d->req_nodes && d->min_nodes==1 && d->priority==0 && !d->dependency;
    if (!d->req_nodes) return false;
    hostlist_t *hosts=hostlist_create(d->req_nodes);
    if (!hosts) return false;
    bool ok=(hostlist_count(hosts)==d->min_nodes);
    char *host;
    while ((host=hostlist_shift(hosts))) {
        node_record_t *n=find_node_record(host);
        if (!n || sop.health[n->index]!=SOP_NORMAL ||
            IS_NODE_DRAIN(n) || IS_NODE_DOWN(n)) ok=false;
        free(host);
    }
    hostlist_destroy(hosts);
    if (!ok) info("SOP_ASYNC reject reason=managed");
    return ok;
}
static bool _sop_merge_allowed(job_record_t *j,job_record_t *donor)
{
    sop_req_t *r=_sop_parent(j->job_id);
    char name[48];
    if (!r || r->stage!=SOP_OFFER || !r->slot || !_sop_alive(r) ||
        !_eligible(r->slot,r->jid,r->minimum) ||
        sop.health[r->slot->index]!=SOP_LEASED || !donor->node_bitmap ||
        donor->node_cnt!=1 || !bit_test(donor->node_bitmap,r->slot->index) ||
        IS_NODE_DRAIN(r->slot) || IS_NODE_DOWN(r->slot) ||
        donor->user_id!=j->user_id) return false;
    snprintf(name,sizeof(name),"claim-%s",r->nonce);
    return !xstrcmp(name,donor->name);
}
static void _sop_merged(job_record_t *j,job_record_t *d)
{
    sop_req_t *r=_sop_parent(j->job_id);
#ifdef HAVE_FRONT_END
    /* The pinned linear plugin merges the per-node GRES arrays but leaves
     * the old total. A later shrink can then delete the entire allocation
     * record. Reconcile the job only, never zero a node's device counters. */
    if (j->gres_list_alloc) {
        list_itr_t *it=list_iterator_create(j->gres_list_alloc);
        gres_state_t *state;
        while ((state=list_next(it))) {
            gres_job_state_t *g=state->gres_data;
            if (!g || !g->gres_cnt_node_alloc || g->total_gres==NO_CONSUME_VAL64 ||
                g->node_cnt!=bit_set_count(j->node_bitmap)) continue;
            uint64_t total=0;
            for (uint32_t i=0;i<g->node_cnt;i++) total+=g->gres_cnt_node_alloc[i];
            if (total!=g->total_gres) {
                info("SOP_ASYNC gres job=%u nodes=%u before=%llu allocated=%llu",
                     j->job_id,g->node_cnt,(unsigned long long)g->total_gres,
                     (unsigned long long)total);
                g->total_gres=total;
            }
        }
        list_iterator_destroy(it);
    }
#endif
    r->stage=SOP_MERGING;
    r->donor=d->job_id;
    _sop_set(r->slot,SOP_TRANSFERRING,r->jid,"merge");
    info("SOP_ASYNC merged owner=%u donor=%u node=%s",r->jid,r->donor,r->slot->name);
}
static void _sop_delivered(sop_req_t *r)
{
    r->stage=SOP_GRANTED;
    if (r->minimum) {
        _live_bind(r);
        _track_loan(r->slot,r->jid);
    }
    _sop_set(r->slot,SOP_IN_USE,r->jid,"epilog");
    _sop_reply(r,"DELIVERED","native_handoff");
}
#ifdef HAVE_FRONT_END
extern bool ccld_async_transferred(job_record_t *job);
extern bool ccld_async_transferred(job_record_t *job)
{
    if (!_sop_enabled()) return false;
    sop_req_t *r=_sop_donor(job->job_id);
    return r && job->details && job->details->expanding_jobid==r->jid &&
           !xstrcmp(slurm_conf.select_type,"select/linear") &&
           !job->total_nodes && !job->total_cpus && job->job_resrcs &&
           !job->job_resrcs->nhosts && job->job_resrcs->node_bitmap &&
           !bit_set_count(job->job_resrcs->node_bitmap);
}
#endif
