/* Advisory updates from the authenticated job owner. Use the job's system
 * comment for the last accepted revision in the isolated pilot. The job
 * comment, node state, scheduler queue and allocation are never touched. */
typedef struct {
    char attempt[97], op[17], action[12], result[13], performance[12], check[65];
    char epoch[10], revision[10], observed[20], basis[11], common[11], loss[6], rail[6];
    char high[11], previous[17];
} sop_impact_t;

static bool _impact_number(const char *s)
{
    return s[0] && strspn(s, "0123456789") == strlen(s);
}

static bool _impact_parse(const char *s, sop_impact_t *r)
{
    int used = 0;
    if (sscanf(s, "SOP3:IMPACT:%96[a-zA-Z0-9_.:-]/%9[0-9]/%9[0-9]/%19[0-9]/"
                  "%16[0-9a-f]/%11[a-z]/%12[a-z]/%10[0-9]/%10[0-9-]/"
                  "%11[a-z]/%5[0-9-]/%5[0-9-]/%64[a-z_-]%n",
               r->attempt, r->epoch, r->revision, r->observed, r->op,
               r->action, r->result, r->basis, r->common, r->performance,
               r->loss, r->rail, r->check, &used) != 13 ||
        !used || strlen(r->op) != 16 || !atoi(r->revision) ||
        !strtoull(r->observed,NULL,10))
        return false;
    r->high[0] = r->previous[0] = 0;
    if (s[used]) {
        int n = 0;
        if (sscanf(s+used,"/%10[0-9]/%16[0-9a-f-]%n",r->high,r->previous,&n)!=2 ||
            !n || s[used+n] || strcmp(r->result,"resumed") ||
            !strcmp(r->action,"reroute") ||
            strtoull(r->high,NULL,10) < strtoull(r->basis,NULL,10) ||
            (strcmp(r->previous,"-") && (strlen(r->previous)!=16 ||
             strchr(r->previous,'-') || !strcmp(r->previous,r->op))))
            return false;
    }
    bool reroute = !strcmp(r->action, "reroute");
    bool resumed = !strcmp(r->result, "resumed");
    bool failed = !strcmp(r->result, "unconfirmed");
    bool degraded = !strcmp(r->performance, "degraded");
    if (!reroute && strcmp(r->action, "restart") &&
        strcmp(r->action, "replace") && strcmp(r->action, "shrink"))
        return false;
    if (!resumed && !failed && !(reroute && !strcmp(r->result, "applied")))
        return false;
    if (failed != (strcmp(r->check, "-") != 0) ||
        (strcmp(r->common, "-") && !_impact_number(r->common)) ||
        (strcmp(r->rail, "-") && (!reroute || !_impact_number(r->rail))) ||
        (resumed && (!_impact_number(r->common) ||
                     strtoull(r->common,NULL,10) <= strtoull(r->basis,NULL,10))))
        return false;
    if (strcmp(r->performance,"pending") &&
        (!resumed || (!degraded && strcmp(r->performance,"stable"))))
        return false;
    return degraded ? (_impact_number(r->loss) && atoi(r->loss) <= 10000)
                    : !strcmp(r->loss, "-");
}

#include "assistance.inc"

static bool _caught_up(const sop_impact_t *r)
{
    return *r->high && strtoull(r->common,NULL,10) >= strtoull(r->high,NULL,10);
}

static int _sop_impact(job_record_t *j, const char *msg)
{
    sop_impact_t r;
    sop_advisories_t a;
    bool notify;
    char text[384], rate[96] = "", replay[96] = "";
    if (j->restart_cnt || !_impact_parse(msg, &r))
        return EINVAL;
    /* A delivery by itself is visible to operations. Do not tell the owner
     * that training continued until a later effective update is confirmed. */
    notify = strcmp(r.result, "applied") != 0;
    if (!_advisories(j->system_comment,&a)) return EBUSY;
    if (!strcmp(a.impact,msg)) return SLURM_SUCCESS;
    if (!_current_advisory(&a,r.attempt,r.epoch)) return EINVAL;
    if (*a.impact) {
        sop_impact_t old=a.i;
        if (atoi(r.epoch) == atoi(old.epoch)) {
            if (atoi(r.revision) <= atoi(old.revision))
                return EINVAL;
            if (!strcmp(old.op, r.op)) {
                if (strcmp(old.action,r.action) || strcmp(old.basis,r.basis) ||
                    strcmp(old.high,r.high) || strcmp(old.previous,r.previous) ||
                    (*r.high && strcmp(old.performance,"pending") &&
                     !strcmp(r.performance,"pending")) ||
                    !strcmp(r.result,"applied") ||
                    (!strcmp(old.result,"resumed") && (!strcmp(r.result,"unconfirmed") ||
                     strtoull(r.common,NULL,10) < strtoull(old.common,NULL,10))))
                    return EINVAL;
                /* Initial stable windows merely confirm that performance is
                 * normal. A measured drop or its end changes the user's view. */
                if (_caught_up(&old) == _caught_up(&r) &&
                    !strcmp(old.result,r.result) &&
                    (!strcmp(old.performance,r.performance) ||
                     (!*r.high && !strcmp(old.performance,"pending") &&
                      !strcmp(r.performance,"stable"))))
                    notify = false;
            }
        }
    }
    const char *what = !strcmp(r.action,"reroute") ? "a switch to an alternate network path" :
                       !strcmp(r.action,"restart") ? "a restart on the original nodes" :
                       !strcmp(r.action,"shrink") ? "a reduction in worker count" :
                       "a node replacement";
    if (!strcmp(r.performance,"degraded"))
        snprintf(rate,sizeof(rate)," Throughput fell by at least %.2f%% in both measured windows.",
                 atoi(r.loss) / 100.0);
    if (!strcmp(r.performance,"stable"))
        snprintf(rate,sizeof(rate)," Throughput is within the normal range.");
    if (*r.high)
        snprintf(replay,sizeof(replay),_caught_up(&r) ?
                 " Loaded step %s. Caught up to step %s." :
                 " Loaded step %s. Replaying up to step %s.",r.basis,r.high);
    else if (strcmp(r.action,"reroute"))
        snprintf(replay,sizeof(replay)," Loaded step %s. Some steps may be repeated.",r.basis);
    if (!rate[0])
        snprintf(rate,sizeof(rate)," Throughput has not yet been verified.");
    if (!strcmp(r.result,"applied"))
        snprintf(text,sizeof(text),"Training job %u switched network paths at step %s."
                 " Training progress is being checked.",j->job_id,r.basis);
    else if (!strcmp(r.result,"unconfirmed"))
        snprintf(text,sizeof(text),"Training job %u attempted %s."
                 " Progress is unconfirmed. Operator review is needed.",j->job_id,what);
    else
        snprintf(text,sizeof(text),"Training job %u is running after %s. Progress confirmed at step %s."
                 "%s%s No user action is needed.",j->job_id,what,r.common,replay,rate);

    /* Keep a readable result in the existing job query even when no client
     * is attached. Never place user-supplied text in a notification. */
    char *description=xstrdup_printf("%s %s",msg,text);
    _store_advisories(j,a.help,description);
    xfree(description);
    info("SOP_IMPACT job=%u record=%s", j->job_id, msg);
    int route = 0;
    if (notify) {
        /* Slurm resolves the original job's existing interactive/batch route.
         * Acceptance by the agent is not an acknowledgement by a person. */
        int rc = srun_user_message(j, text);
        route = rc;
        info("SOP_IMPACT notify job=%u revision=%s rc=%d",j->job_id,r.revision,rc);
    }
    /* Preserve dispatch independently of accepting this revision. The site
     * can retry a failed route without resending the training operation. */
    info("SOP_SITE IMPACT job=%u notify=%d rc=%d record=%s",j->job_id,(int)notify,route,msg);
    return SLURM_SUCCESS;
}
