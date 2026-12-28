/* One decision per process. Real MetaStack dispatch with fixture job records. */
#define main fixture_main
#include "queue_fixture.c"
#undef main

int main(int argc, char **argv)
{
    setenv("SOP_POLICY", "unified", 1);
    setenv("SOP_NEXT_READY", "0", 1);
    unsigned left, replay, fast, slow, pause, age, other;
    assert(scanf("%u%u%u%u%u%u%u", &left, &replay, &fast, &slow, &pause,
                 &age, &other) == 7);
    assert(JOINT_MS == 12000 && other > 0 && other <= 120);
    t = 100 + age;
    for (int i = 0; i < node_record_count; ++i) {
        nodes[i].index = i;
        nodes[i].name = xstrdup_printf("v%04d", i + 1);
        nodes[i].run_job_cnt = i > 0;
        node_record_table_ptr[i] = &nodes[i];
    }
    /* Normalize B's service profile to its score at the fixed horizon. */
    job_details_t detail = {.min_nodes = 1};
    jobs[0] = (job_record_t){.job_id=1, .part_ptr=&part, .running=1};
    jobs[1] = (job_record_t){.job_id=2, .part_ptr=&part, .pending=1,
        .user_id=16402, .details=&detail,
        .comment=xstrdup_printf("WORK5:100000:0:%u", other)};
    if (argc == 2) {
        /* Same two jobs and same checkpoint at dispatch. In the second
         * variant the checkpoint finishes after the first quote. */
        setenv("CCLD_LOOPBACK_ONLY", "1", 1);
        setenv("CCLD_ARBITRATION", "isolated-async-v2", 1);
        setenv("SOP_RESERVED", "1", 1);
        setenv("SOP_PROTECT", "0", 1);
        setenv("SOP_WINDOW_MS", "65000", 1);
        uint64_t members = 6;
        jobs[0].nodes = "v[0002-0003]";
        jobs[0].node_cnt = 2;
        jobs[0].node_bitmap = &members;
        jobs[0].user_id = 16402;
        t = 100;
        ccld_async_tick();
        const char *older = "SOP3:MOVE:1234567890abcdef:30000:128:232:8:45554:157021:3623:v0002:v[0002-0003]";
        const char *current = "SOP3:MOVE:1234567890abcdef:30000:128:232:0:45554:157021:3623:v0002:v[0002-0003]";
        bool first = !strcmp(argv[1], "first");
        bool aged = !strcmp(argv[1], "aged");
        assert(first || aged || !strcmp(argv[1], "late"));
        if (!first) {
            assert(!_sop_intent(jobs, older));
            assert(_gain(_sop_parent(1), t) == 99);
        }
        t = 145;
        assert(!_sop_intent(jobs, current));
        sop_req_t *r = _sop_parent(1);
        assert(r && r->stage == SOP_WAIT && r->redo == 0);
        if (aged) {
            /* Retransmission cannot roll back the saved state, reprice the
             * same observation, or renew the original waiting deadline. */
            t = 211;
            assert(_sop_intent(jobs, older) == EINVAL);
            assert(!_sop_intent(jobs, current));
        }
        assert(sop.count == 1 && r->priced == (first ? 145 : 100));
        assert(r->until == r->priced + 30000 && r->redo == 0);
        t = aged ? 260 : 214;
        unsigned gain = _gain(r, t);
        sop.health[0] = SOP_READY;
        _joint_dispatch(t);
        assert(r->stage == SOP_OFFER || simulated_releases == 1);
        printf("%u,%u,%c\n", r->redo, gain, r->stage == SOP_OFFER ? 'A' : 'B');
        return 0;
    }
    sop.health[0] = SOP_READY;
    sop.count = 1;
    sop.queue[0] = (sop_req_t){.jid=1, .source=nodes+1, .stage=SOP_WAIT,
        .priced=100, .until=t+1000, .remaining=left, .redo=replay,
        .full_us=fast, .small_us=slow, .cold=pause};
    unsigned gain = _gain(sop.queue, t), work;
    assert(_ordinary(nodes, &work, 0) == jobs+1 && work == other);
    _joint_dispatch(t);
    bool move = sop.queue[0].stage == SOP_OFFER;
    assert(move ? (sop.health[0] == SOP_LEASED && !simulated_releases) :
                  (sop.health[0] == SOP_LENT && simulated_releases == 1));
    printf("%u %c\n", gain, move ? 'A' : 'B');
    return 0;
}
