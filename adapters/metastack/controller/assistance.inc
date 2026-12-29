/* One operator request per job. The two current advisories share only the
 * job query, never the scheduler's request/reply slot. The first token is
 * the help record, when present. The remainder is the existing impact text. */
typedef struct {
    char attempt[97], epoch[10], revision[10], observed[20];
    char ticket[17], state[10], reason[65], common[11], request[17], progress[13];
} sop_help_t;

static bool _help_parse(const char *s, sop_help_t *r)
{
    int used=0;
    return sscanf(s,"SOP3:HELP:%96[a-zA-Z0-9_.:-]/%9[0-9]/%9[0-9]/%19[0-9]/"
                    "%16[0-9a-f]/%9[a-z]/%64[a-z0-9_]/%10[0-9-]/%16[0-9a-f-]%n",
                  r->attempt,r->epoch,r->revision,r->observed,r->ticket,r->state,
                  r->reason,r->common,r->request,&used)==9 && used &&
           (!s[used] || (!strcmp(r->state,"open") &&
              (!strcmp(s+used,"/interrupted") || !strcmp(s+used,"/advanced")))) &&
           atoi(r->revision) && strtoull(r->observed,NULL,10) &&
           strlen(r->ticket)==16 &&
           (!strcmp(r->state,"open") || !strcmp(r->state,"withdrawn")) &&
           (!strcmp(r->common,"-") || _impact_number(r->common)) &&
           (!strcmp(r->request,"-") || (strlen(r->request)==16 &&
             !strchr(r->request,'-') && !strcmp(r->state,"open")));
}

typedef struct {
    char help[sizeof(sop_help_t)+sizeof("SOP3:HELP:")];
    char impact[sizeof(sop_impact_t)+sizeof("SOP3:IMPACT:")];
    const char *description;
    sop_help_t h;
    sop_impact_t i;
} sop_advisories_t;

static bool _advisories(const char *stored, sop_advisories_t *a)
{
    memset(a,0,sizeof(*a));
    if (!stored || !*stored) return true;
    if (!strncmp(stored,"SOP3:HELP:",10)) {
        size_t n=strcspn(stored," ");
        if (n>=sizeof(a->help)) return false;
        memcpy(a->help,stored,n);
        if (!_help_parse(a->help,&a->h)) return false;
        if (!stored[n]) return true;
        stored+=n+1;
    }
    size_t n=strcspn(stored," ");
    if (n>=sizeof(a->impact)) return false;
    memcpy(a->impact,stored,n);
    a->description=stored;
    return _impact_parse(a->impact,&a->i);
}

static bool _current_advisory(sop_advisories_t *a,const char *attempt,const char *epoch)
{
    return (!*a->help || (!strcmp(a->h.attempt,attempt) && atoi(a->h.epoch)<=atoi(epoch))) &&
           (!*a->impact || (!strcmp(a->i.attempt,attempt) && atoi(a->i.epoch)<=atoi(epoch)));
}

static void _store_advisories(job_record_t *j,const char *help,const char *description)
{
    char *next=xstrdup_printf("%s%s%s",help,
                               (*help && description) ? " " : "",
                               description ? description : "");
    xfree(j->system_comment);
    j->system_comment=next;
    last_job_update=time(NULL);
}

/* HELP acknowledgements can race the next NEED. Match the original
 * controller record, even when the current mailbox already moved on. */
static bool _unused_minimum(uint32_t job,const char *nonce)
{
    for (unsigned i=sop.count; i-- > 0;) {
        sop_req_t *q=&sop.queue[i];
        if (q->jid==job && !strcmp(q->nonce,nonce))
            return q->minimum && q->stage==SOP_DECLINED;
    }
    return false;
}

static int _sop_help(job_record_t *j,const char *msg)
{
    sop_help_t r;
    sop_advisories_t a;
    if (j->restart_cnt || !_help_parse(msg,&r)) return EINVAL;
    if (!_advisories(j->system_comment,&a)) return EBUSY;
    if (!strcmp(msg,a.help)) return SLURM_SUCCESS;
    if (!_current_advisory(&a,r.attempt,r.epoch)) return EINVAL;
    bool prior=*a.help && atoi(r.epoch)==atoi(a.h.epoch);
    bool active=prior && !strcmp(a.h.state,"open");
    bool same=prior && !strcmp(a.h.ticket,r.ticket);
    bool withdraw=!strcmp(r.state,"withdrawn");
    if ((prior && atoi(r.revision)<=atoi(a.h.revision)) ||
        (active && !same) || (same && !active) ||
        (withdraw && (!active || strcmp(r.reason,a.h.reason))) ||
        (active && strcmp(a.h.request,"-") && strcmp(r.request,a.h.request) &&
         !(withdraw && !strcmp(r.request,"-") && _unused_minimum(j->job_id,a.h.request))))
        return EINVAL;
    _store_advisories(j,msg,a.description);
    info("SOP_HELP job=%u record=%s",j->job_id,msg);
    info("SOP_SITE HELP job=%u record=%s",j->job_id,msg);
    return SLURM_SUCCESS;
}
