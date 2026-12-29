/* Standbys are in native allocations. Only the
 * owning CM can approve a release, with a generation and live membership. */
#include "pressure.inc"
#include "online.inc"
typedef struct {
    uint32_t owner, asked, consent, borrower;
    char version[17], taken[17], *membership;
    unsigned members;
    node_record_t *spare;
    bool rigid, lendable, local, settled, withdrawn;
    bool allow_hard, retired, dedicated_due;
} standby_t;
static standby_t registrations[SOP_LIMIT];
static unsigned registrations_n;
static standby_t *_registration(uint32_t jid)
{
    for (unsigned i=0;i<registrations_n;i++)
        if (registrations[i].owner==jid && !registrations[i].retired) return &registrations[i];
    return NULL;
}
static bool _busy(uint32_t jid)
{
    sop_req_t *r=_sop_parent(jid);
    return r && r->stage!=SOP_ACK && r->stage!=SOP_DECLINED;
}
static bool _private(standby_t *p,job_record_t *j)
{
    node_record_t *n=p->spare;
    return n && !p->retired && !p->consent && !p->taken[0] && !p->local && !j->restart_cnt &&
        j->nodes && !strcmp(j->nodes,p->membership) && j->node_bitmap &&
        bit_test(j->node_bitmap,n->index) && sop.health[n->index]==SOP_IN_USE &&
        !sop.referral[n->index][0] &&
        n->run_job_cnt==1 && !IS_NODE_DRAIN(n) && !IS_NODE_DOWN(n) &&
        !IS_NODE_COMPLETING(n);
}
/* A private node can only back its own owner. Test the post-release
 * exposure before asking for consent, then recheck it under the same locks. */
static unsigned _exposure(const standby_t *release)
{
    unsigned exposed=0;
    for (unsigned i=0;i<registrations_n;i++) {
        standby_t *p=registrations+i;
        job_record_t *j=find_job_record(p->owner);
        if (!p->retired && p->rigid && j && IS_JOB_RUNNING(j) && (p==release || !_private(p,j)))
            exposed++;
    }
    return exposed;
}
static unsigned _standby_floor(const standby_t *release)
{
    unsigned target=1;
    if (_gp_mode("adaptive")) {
        if (!sop.fixed && !pressure.count) return sop.budget;
        target=sop.fixed?sop.fixed:pressure.target;
    }
    unsigned exposed=_exposure(release);
    return MIN(target,exposed);
}
static void _guard(void)
{
    if (!_standby_mode()) return;
    _live_advance(_sop_now());
    unsigned next=_standby_floor(NULL);
    if (next!=sop.guard) {
        info("SOP_ASYNC protect previous=%u guard=%u",sop.guard,next);
        sop.guard=next;
    }
}
static void _owner_reply(job_record_t *j,standby_t *p,const char *action)
{
    xfree(j->comment);
    j->comment=xstrdup_printf("%s:%s:%s:%u",action,p->version,
        p->spare?p->spare->name:"none",p->asked);
    last_job_update=time(NULL);
    info("SOP_ASYNC standby owner=%u action=%s version=%s node=%s peer=%u ms=%llu",
        j->job_id,action,p->version,p->spare?p->spare->name:"none",p->asked,
        (unsigned long long)_sop_now());
}
/* The active CM may read the actual recipient without overwriting a pending
 * offer. Consumption and restoration of private cover are separate events. */
static int _cover(job_record_t *j,const char *version)
{
    standby_t *p=_registration(j->job_id);
    if (!p || strcmp(version,p->version) || _busy(j->job_id) || j->restart_cnt ||
        (p->asked && !p->consent)) return EINVAL;
    const char *state=_private(p,j)?"PRIVATE":
        ((p->dedicated_due || p->spare)?"PENDING":"SHARED");
    xfree(j->comment);
    j->comment=xstrdup_printf("%s:%s:%s:%u",state,p->version,
        p->spare?p->spare->name:"none",p->borrower);
    last_job_update=time(NULL);
    return SLURM_SUCCESS;
}
static int _register_owner(job_record_t *j,const char *body,bool renew)
{
    unsigned minimum,allow;
    int end=0;
    char nonce[17],name[16];
    standby_t *old=_registration(j->job_id);
    if (renew) {
        if (!old || strncmp(body,old->version,16) || body[16]!=':' ||
            (old->spare && !old->local &&
              !(old->settled && (old->borrower || old->withdrawn)))) return EINVAL;
        body+=17;
    }
    if (_busy(j->job_id) || !j->nodes || j->restart_cnt ||
        sscanf(body,"%16[0-9a-f]:%1u:%1u:%15[^:]:%n",nonce,&minimum,&allow,name,&end)!=4 ||
        !end || strlen(nonce)!=16 || minimum>1 || allow>1 || strcmp(body+end,j->nodes))
        return EINVAL;
    node_record_t *n=strcmp(name,"none")?find_node_record(name):NULL;
    if (!n && (allow || strcmp(name,"none"))) return EINVAL;
    standby_t *p=old;
    if (p && !renew) return !strcmp(nonce,p->version) && p->spare==n && p->rigid==minimum &&
        p->lendable==allow && !strcmp(j->nodes,p->membership) ? SLURM_SUCCESS:EINVAL;
    for (unsigned i=0;i<registrations_n;i++)
        if (registrations[i].owner==j->job_id && !strcmp(nonce,registrations[i].version))
            return EINVAL;
    if (registrations_n>=SOP_LIMIT) return EINVAL;
    if (n && (sop.health[n->index]!=SOP_NORMAL || !bit_test(j->node_bitmap,n->index) ||
        n->run_job_cnt!=1 || IS_NODE_DOWN(n) || IS_NODE_DRAIN(n) ||
        IS_NODE_COMPLETING(n) || bit_set_count(j->node_bitmap)<2)) return EINVAL;
    p=&registrations[registrations_n++];
    /* Keep prior nonces immutable while their refill samples are open. */
    if (old) {
        old->retired=true;
        p->dedicated_due=!n && (old->spare || old->dedicated_due);
    }
    p->owner=j->job_id;
    p->spare=n;
    p->rigid=minimum;
    p->members=bit_set_count(j->node_bitmap);
    p->lendable=allow;
    p->membership=xstrdup_printf("%s",j->nodes);
    memcpy(p->version,nonce,sizeof(nonce));
    if (n) _sop_set(n,SOP_IN_USE,j->job_id,"dedicated");
    _owner_reply(j,p,"REGISTERED");
    _guard();
    return SLURM_SUCCESS;
}

/* No match if physical cover is absent or a hard request is waiting.
 * An unclaimed YIELD never removes the owner's right of local use. */
static bool _public_unit(node_record_t *);
/* Use the same partition and authorization checks as a real minimum.
 * Count alternatives only up to the existing guard, never forecast nodes. */
static bool _can_back(job_record_t *j,node_record_t *n)
{
    return j && j->part_ptr && j->part_ptr->node_bitmap &&
        bit_test(j->part_ptr->node_bitmap,n->index) && _eligible(n,j->job_id,1);
}
static bool _has_cover(job_record_t *j,node_record_t *exclude,unsigned goal)
{
    if (!goal) return true;
    for (int k=0;k<node_record_count;k++) {
        node_record_t *n=node_record_table_ptr[k];
        if (n!=exclude && sop.health[k]==SOP_READY && _sop_idle(n) &&
            _public_unit(n) && _can_back(j,n) && !--goal) return true;
    }
    return false;
}
static bool _preserves_cover(node_record_t *n)
{
    if (!sop.guard) return true;
    for (unsigned i=0;i<registrations_n;i++) {
        standby_t *p=registrations+i;
        if (p->retired || !p->rigid) continue;
        job_record_t *j=find_job_record(p->owner);
        if (!j || !IS_JOB_RUNNING(j) || _private(p,j) || !_can_back(j,n)) continue;
        if (!_has_cover(j,n,sop.guard)) return false;
    }
    return true;
}
static job_record_t *_borrow_candidate(standby_t *p)
{
    job_record_t *owner=find_job_record(p->owner);
    if (!p->lendable || !owner || !IS_JOB_RUNNING(owner) || !_private(p,owner) ||
        _busy(p->owner)) return NULL;
    for (unsigned i=0;i<sop.count;i++)
        if (sop.queue[i].stage==SOP_WAIT && sop.queue[i].minimum) return NULL;
    unsigned cover=0,work;
    for (int i=0;i<node_record_count;i++)
        if (sop.health[i]==SOP_READY && _sop_idle(node_record_table_ptr[i]) &&
            _public_unit(node_record_table_ptr[i])) cover++;
    if (!cover || cover>sop.guard ||
        (p->rigid && !_has_cover(owner,NULL,_standby_floor(p)))) return NULL;
    if (_gp_mode("adaptive") && ((!sop.fixed && !pressure.count) || cover<_standby_floor(p)))
        return NULL;
    job_record_t *b=_ordinary(p->spare,&work,0);
    return (b && work)?b:NULL;
}
/* A consent is a one-use grant for this registration and peer. A cancelled
 * peer does not convert a dedicated node to unowned surplus. Until settlement
 * or owner exit, only the owner and explicitly authorized peers are eligible. */
static standby_t *_binding(node_record_t *n)
{
    for (unsigned i=registrations_n;i-- > 0;) {
        standby_t *p=registrations+i;
        if (p->retired || p->spare!=n || !p->consent ||
            (p->settled && (p->borrower || p->withdrawn))) continue;
        job_record_t *j=find_job_record(p->owner);
        if (j && !IS_JOB_FINISHED(j)) return p;
    }
    return NULL;
}
static bool _public_unit(node_record_t *n)
{
    standby_t *p=_binding(n);
    return !p || (p->allow_hard && !p->borrower);
}
static bool _eligible(node_record_t *n,uint32_t jid,unsigned minimum)
{
    standby_t *p=_binding(n);
    if (minimum) return !p || p->owner==jid || (p->allow_hard && !p->borrower);
    return !p || (!p->withdrawn && !p->borrower && p->consent==jid);
}
/* Prefer the named node even when a public node sorts before it. */
static standby_t *_pending_loan(void)
{
    for (unsigned i=0;i<registrations_n;i++) {
        standby_t *p=registrations+i;
        if (!p->consent || p->borrower || p->withdrawn || _binding(p->spare)!=p) continue;
        job_record_t *b=find_job_record(p->consent);
        if (b && IS_JOB_PENDING(b) && !b->priority) return p;
        job_record_t *owner=find_job_record(p->owner);
        if (owner->node_bitmap && bit_test(owner->node_bitmap,p->spare->index)) return p;
        /* Don't overwrite a running owner's NEED/DELIVERED mailbox. */
        p->withdrawn=true;
        if (!_busy(p->owner)) _owner_reply(owner,p,"WITHDRAWN");
        info("SOP_ASYNC withdrawn owner=%u version=%s peer=%u node=%s",
             p->owner,p->version,p->consent,p->spare->name);
    }
    return NULL;
}
static void _seek_consent(void)
{
    if (_pending_loan()) return;
    for (unsigned i=0;i<registrations_n;i++) {
        standby_t *p=registrations+i;

        job_record_t *b=_borrow_candidate(p);
        if (!b && p->asked && !p->consent && !_busy(p->owner)) {
            job_record_t *peer=find_job_record(p->asked);
            if (!peer || !IS_JOB_PENDING(peer)) p->asked=0;
        }
        if (!b) continue;
        if (p->asked!=b->job_id) {
            p->asked=b->job_id;
            _owner_reply(find_job_record(p->owner),p,"YIELD");
        }
        break;
    }
}
static int _give(job_record_t *j,const char *body,bool allow_hard)
{
    char nonce[17],name[16];
    unsigned peer;
    int end=0;
    standby_t *p=_registration(j->job_id);
    if (!p || !p->spare || !p->asked || p->consent || !j->nodes ||
        sscanf(body,"%16[0-9a-f]:%15[^:]:%u:%n",nonce,name,&peer,&end)!=3 ||
        !end || strcmp(nonce,p->version) || strcmp(name,p->spare->name) ||
        peer!=p->asked || strcmp(body+end,j->nodes)) return EINVAL;
    _guard();
    job_record_t *b=_borrow_candidate(p);
    if (!b || b->job_id!=peer) {
        p->asked=0;
        _owner_reply(j,p,"RETAIN");
        return SLURM_SUCCESS;
    }
    p->consent=peer;
    p->allow_hard=allow_hard;
    _owner_reply(j,p,"CONSENT");
    _guard();
    return SLURM_SUCCESS;
}
static void _track_loan(node_record_t *n,uint32_t borrower_id)
{
    standby_t *p=_binding(n);
    if (p && !p->borrower) {
        p->borrower=borrower_id;
        info("SOP_ASYNC loan owner=%u version=%s borrower=%u node=%s ms=%llu",
            p->owner,p->version,borrower_id,n->name,(unsigned long long)_sop_now());
    }
}
static void _settle(sop_req_t *r)
{
    standby_t *p=_registration(r->jid);
    if (!p || !p->consent || p->settled || !r->minimum) return;
    p->settled=true;
    info("SOP_ASYNC settle owner=%u version=%s request=%s borrowed=%s replacement=%s",
        p->owner,p->version,r->nonce,p->spare->name,r->slot->name);
}
/* Owner has already lost a member and holds a checked spare. This is a
 * consumption receipt, not a request for another allocation or a commit. */
static int _take(job_record_t *j,const char *body)
{
    standby_t *p=_registration(j->job_id);
    char version[17],nonce[17];
    int end=0;
    if (!sop.window_ms || !p || !p->spare || p->consent || !p->rigid ||
        _busy(j->job_id) || j->restart_cnt || !j->nodes ||
        sscanf(body,"%16[0-9a-f]:%16[0-9a-f]:%n",version,nonce,&end)!=2 ||
        !end || strcmp(version,p->version) || strlen(nonce)!=16 ||
        strcmp(body+end,j->nodes) || !bit_test(j->node_bitmap,p->spare->index) ||
        (unsigned)bit_set_count(j->node_bitmap)+1!=p->members) return EINVAL;
    if (p->taken[0]) return strcmp(nonce,p->taken)?EINVAL:SLURM_SUCCESS;
    if (sop.health[p->spare->index]!=SOP_IN_USE || p->spare->run_job_cnt!=1 ||
        IS_NODE_DOWN(p->spare) || IS_NODE_DRAIN(p->spare) ||
        IS_NODE_COMPLETING(p->spare)) return EINVAL;
    memcpy(p->taken,nonce,sizeof(nonce));
    _live_need(p->owner,p->taken,p->spare,_sop_now());
    ccld_async_tick();
    return SLURM_SUCCESS;
}
static int _local_commit(job_record_t *j,const char *body)
{
    standby_t *p=_registration(j->job_id);
    if (!p || !p->spare || p->consent || _busy(j->job_id) ||
        j->restart_cnt || strcmp(p->version,body) ||
        !bit_test(j->node_bitmap,p->spare->index)) return EINVAL;
    if (sop.window_ms && p->rigid && !p->taken[0]) return EINVAL;
    if (p->local) return SLURM_SUCCESS;
    if (sop.health[p->spare->index]!=SOP_IN_USE || IS_NODE_DOWN(p->spare) ||
        IS_NODE_DRAIN(p->spare) || IS_NODE_COMPLETING(p->spare)) return EINVAL;
    p->local=true;
    _sop_set(p->spare,SOP_VERIFIED,j->job_id,"local_training_commit");
    _owner_reply(j,p,"LOCAL");
    _guard();
    return SLURM_SUCCESS;
}
