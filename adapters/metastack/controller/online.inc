/* One sample per accepted hard need. At most one per request record or
 * private registration over this bounded pilot's lifetime. An expired sample
 * can still represent a missing unit. No RPC, log reader or timer per job. */
typedef struct {
    uint32_t jid;
    const char *nonce;
    node_record_t *slot;
    uint64_t at;
    unsigned depth;
    bool open;
} demand_t;
static struct {
    demand_t events[2*SOP_LIMIT];
    unsigned first, count, open;
} live;

static void _live_update(uint64_t now)
{
    _pressure_apply(pressure.revision+1,9900,live.count-live.first,
                    pressure.bins,"live",now);
}

static void _live_advance(uint64_t now)
{
    if (!sop.window_ms) return;
    unsigned before=live.first;
    while (live.first<live.count &&
        now-live.events[live.first].at>sop.window_ms) {
        unsigned depth=live.events[live.first++].depth;
        pressure.bins[depth-1]--;
    }
    if (live.first!=before) _live_update(now);
}

static void _live_need(uint32_t jid,const char *nonce,node_record_t *slot,uint64_t now)
{
    if (!sop.window_ms) return;
    _live_advance(now);
    live.open++;
    unsigned depth=MIN(live.open,SOP_LIMIT);
    live.events[live.count++]=(demand_t){jid,nonce,slot,now,depth,true};
    pressure.bins[depth-1]++;
    info("SOP_ASYNC demand job=%u request=%s node=%s depth=%u active=%u ms=%llu",
        jid,nonce,slot?slot->name:"none",depth,live.open,(unsigned long long)now);
    _live_update(now);
}

static demand_t *_live_find(sop_req_t *r)
{
    if (sop.window_ms && r->minimum)
        for (unsigned i=live.count;i-- > 0;) {
            demand_t *d=&live.events[i];
            if (d->open && d->jid==r->jid && !strcmp(d->nonce,r->nonce)) return d;
        }
    return NULL;
}
static void _live_bind(sop_req_t *r)
{
    demand_t *d=_live_find(r);
    if (d) d->slot=r->slot;
}
static void _live_close(demand_t *d,const char *kind)
{
    d->open=false;
    live.open--;
    uint64_t now=_sop_now();
    info("SOP_ASYNC %s job=%u request=%s node=%s active=%u age_ms=%llu ms=%llu",
        kind,d->jid,d->nonce,d->slot?d->slot->name:"none",live.open,
        (unsigned long long)(now-d->at),(unsigned long long)now);
}
static void _live_drop(sop_req_t *r)
{
    demand_t *d=_live_find(r);
    /* An unserved request has left the queue. Keep its sample, but never
     * manufacture a refill or close a unit that has actually been used. */
    if (d && !d->slot) _live_close(d,"unserved");
}
static void _live_refill(node_record_t *n)
{
    if (!sop.window_ms) return;
    for (unsigned i=live.count;i-- > 0;) {
        demand_t *d=&live.events[i];
        if (d->open && d->slot==n) {
            _live_close(d,"refill");
            return;
        }
    }
}
