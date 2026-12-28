/* Freeze current limitations of the archived queue, without patching it.
 * Uses the same fake clock and native objects as the archived unit tests.
 * From ccld-sop, compile with -I../outputs/CCLD-Reserve/tests. */
#define main archived_queue_main
#include "queue_fixture.c"
#undef main

int main(void)
{
    setenv("CCLD_LOOPBACK_ONLY", "1", 1);
    setenv("CCLD_ARBITRATION", "isolated-async-v2", 1);
    setenv("SOP_POLICY", "dynamic", 1);
    setenv("SOP_RESERVED", "2", 1);
    setenv("SOP_PROTECT", "0", 1);
    for (int i = 0; i < node_record_count; ++i) {
        nodes[i].index = i;
        nodes[i].name = xstrdup_printf("v%04d", i + 1);
        node_record_table_ptr[i] = &nodes[i];
    }
    uint64_t a = 0x1c, b = 0xe0;  /* v3..v5 and v6..v8 */
    for (int i = 2; i < 8; ++i)
        nodes[i].run_job_cnt = 1;
    jobs[0] = (job_record_t){.job_id=1, .running=1, .node_cnt=3, .user_id=16402,
                             .part_ptr=&part, .node_bitmap=&a};
    jobs[1] = (job_record_t){.job_id=2, .running=1, .node_cnt=3, .user_id=16402,
                             .part_ptr=&part, .node_bitmap=&b};
    assert(!_sop_intent(jobs, "SOP3:RISK:0"));
    assert(!_sop_intent(jobs + 1, "SOP3:RISK:1"));
    command(0, "SOP2:CHECK");
    command(0, "SOP2:PASS");
    command(1, "SOP2:CHECK");
    command(1, "SOP2:REVIEW:10000");
    job_details_t ordinary = {.min_nodes=1};
    jobs[2] = (job_record_t){.job_id=3, .user_id=16402, .part_ptr=&part, .pending=1,
                             .details=&ordinary, .comment="WORK4"};
    ccld_async_tick();
    assert(sop.prev_target == 1 && sop.prev_ready == 1 && sop.prev_q == 1);
    assert(!jobs[2].priority && !simulated_releases);
    puts("dynamic target=1 ready=1 ordinary=held");
    const char *optional = "SOP3:0000000000000001:0:1:18000:66000:99000:3277:150:2900";
    assert(_sop_intent(jobs, optional) == EINVAL && !sop.count);
    puts("optional at 3 allocated nodes=EINVAL");
    a &= ~(1ULL << 4);
    jobs[0].node_cnt = 2;
    nodes[4].run_job_cnt = 0;
    nodes[4].down = 1;
    assert(!_sop_intent(jobs, optional));
    assert(_sop_parent(1)->stage == SOP_OFFER && _sop_parent(1)->slot == &nodes[0]);
    assert(sop.prev_target == 1 && !sop.prev_ready && !simulated_releases);
    puts("optional at 2 allocated nodes=OFFER target=1 ready=0");
    t = 100;
    b &= ~(1ULL << 7);
    jobs[1].node_cnt = 2;
    nodes[7].run_job_cnt = 0;
    nodes[7].down = 1;
    assert(!_sop_intent(jobs + 1, "SOP3:0000000000000002:1:1:18000:66000:99000:3277:150:0"));
    assert(_sop_parent(2)->stage == SOP_WAIT);
    puts("mandatory 100ms later=WAIT");
    t = SOP_LEASE_MS;
    ccld_async_tick();
    assert(_sop_parent(1)->stage == SOP_DECLINED && _sop_parent(2)->stage == SOP_OFFER);
    assert(_sop_parent(2)->slot == &nodes[0]);
    puts("unclaimed offer expired; mandatory=OFFER");
    assert(_sop_intent(jobs, "SOP2:0000000000000003:0:1") == EINVAL);
    puts("second request ID on same job after expiry=EINVAL");
    for (int i = 0; i < node_record_count; ++i) {
        xfree(nodes[i].name);
        xfree(nodes[i].comment);
    }
    xfree(jobs[0].comment);
    xfree(jobs[1].comment);
    return 0;
}
