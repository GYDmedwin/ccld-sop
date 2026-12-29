"""Build the real controller extension against the fixed synthetic Slurm API."""

import subprocess
from tools.prepare_metastack import ROOT, build


def compile_controller(tmp_path, suite, *, site_events=False):
    build(tmp_path / "metastack")
    harness = tmp_path / "tests"
    harness.mkdir()
    src = ROOT / "tests/queue_fixture.c"
    fixture = src.read_text()
    if site_events:
        # The cycle driver reads command replies on stdout. Keep the real
        # controller notices on a separate stream for the site reader.
        stub = "static void info(const char *fmt,...) { (void)fmt; }"
        if fixture.count(stub) != 1:
            raise ValueError("unexpected controller logging stub")
        fixture = fixture.replace(
            stub,
            r"""static void info(const char *fmt,...) {
    if (strncmp(fmt, "SOP_SITE ", 9)) return;
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
    fputc('\n', stderr);
    fflush(stderr);
}""",
        )
    (harness / src.name).write_text(
        fixture.replace(
            "*node_bitmap; } partition_t;",
            "*node_bitmap; uint16_t priority_tier; } partition_t;",
        )
        .replace("part={&bitmap}", "part={&bitmap,0}")
        .replace(
            "#define IS_JOB_PENDING",
            "#define IS_JOB_FINISHED(j) (!(j)->pending && !(j)->running)\n"
            "#define IS_JOB_COMPLETING(j) 0\n#define IS_JOB_PENDING",
        )
        .replace(
            "uint32_t job_id,node_cnt,user_id;",
            "uint32_t job_id,node_cnt,user_id,restart_cnt;char *nodes,*system_comment;",
        )
        .replace(
            '#include "../metastack/ccld_async.inc"',
            '''static unsigned pilot_notifications, pilot_recipient;
static char pilot_notice[512];
static int srun_user_message(job_record_t *j,char *message) {
    ++pilot_notifications;
    pilot_recipient=j->job_id;
    snprintf(pilot_notice,sizeof(pilot_notice),"%s",message);
    return 0;
}
#include "../metastack/ccld_async.inc"''',
        )
        .replace(
            "    update_node_msg_t request={msg,nodes[idx].name};",
            """    /* Synchronous fixture client. Delayed replies use the raw RPC. */
    static unsigned long long check[12];
    if (!strcmp(msg,"SOP2:PASS") || !strcmp(msg,"SOP2:FAIL") ||
        !strncmp(msg,"SOP2:REVIEW:",12)) {
        char result[80];
        snprintf(result,sizeof(result),"SOP2:RESULT:%llu:%s",check[idx],msg+5);
        update_node_msg_t reply={result,nodes[idx].name};
        assert(ccld_node_command(&reply)==0);
        return;
    }
    update_node_msg_t request={msg,nodes[idx].name};""",
        )
        .replace(
            "    assert(ccld_node_command(&request)==0);",
            """    assert(ccld_node_command(&request)==0);
    if (!strcmp(msg,"SOP2:CHECK"))
        assert(sscanf(nodes[idx].comment,"SOP2/CHECKING/%llu",&check[idx])==1);""",
        )
    )
    exe = tmp_path / "queue"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-function",
            "-I",
            str(harness),
            str(ROOT / "experiments" / suite / "queue.c"),
            "-o",
            str(exe),
            "-lm",
        ],
        check=True,
    )
    return exe
