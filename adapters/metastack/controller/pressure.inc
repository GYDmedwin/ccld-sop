/* Administrative, versioned histogram of unmet + served demand at arrival.
 * Bin i counts events which required i + 1 interchangeable units at once.
 * No forecast or trace I/O on the controller's lock path. */
static struct {
    unsigned revision, goal, count, target;
    unsigned bins[SOP_LIMIT];
} pressure;
static void _pressure_apply(unsigned revision,unsigned goal,unsigned count,
    const unsigned *bins,const char *hist,uint64_t now)
{
    unsigned rank,k=0;
    /* With no observations protect every exposed job and suspend lending. */
    rank=(unsigned)(((uint64_t)count*goal+9999)/10000);
    if (count) {
        unsigned sum=0;
        while (sum<rank) sum+=bins[k++];
    } else k=SOP_LIMIT;
    pressure.revision=revision;
    pressure.goal=goal;
    pressure.count=count;
    pressure.target=k;
    if (bins!=pressure.bins) memcpy(pressure.bins,bins,sizeof(pressure.bins));
    info("SOP_ASYNC pressure rev=%u goal=%u samples=%u rank=%u target=%u hist=%s ms=%llu",
        revision,goal,count,rank,k,hist,
        (unsigned long long)now);
}
static int _pressure_report(const char *body)
{
    unsigned revision,goal,count=0,n=0,bins[SOP_LIMIT]={0};
    int end=0;
    if (sop.window_ms || !_gp_mode("adaptive") ||
        sscanf(body,"%9u:%5u:%n",&revision,&goal,&end)!=2 || !end ||
        !revision || revision>999999999 || revision<pressure.revision ||
        !goal || goal>10000) return EINVAL;
    const char *hist=body+end, *p=hist;
    for (;;) {
        end=0;
        if (n>=SOP_LIMIT || *p<'0' || *p>'9' ||
            sscanf(p,"%7u%n",&bins[n],&end)!=1 || !end) return EINVAL;
        count+=bins[n++];
        p+=end;
        if (!*p) break;
        if (*p++!=',') return EINVAL;
    }
    if (revision==pressure.revision)
        return goal==pressure.goal && !memcmp(bins,pressure.bins,sizeof(bins))
            ? SLURM_SUCCESS : EINVAL;
    _pressure_apply(revision,goal,count,bins,hist,_sop_now());
    ccld_async_tick();
    return SLURM_SUCCESS;
}
