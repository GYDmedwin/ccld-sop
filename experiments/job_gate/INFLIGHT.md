# Job authorization during an active transfer

The job can authorize an unfinished receive while the training thread waits
inside a collective. Waiting for all workers to finish that update would
also wait for the blocked transfer. The receiver therefore reports through
the communication progress thread. No new training-thread barrier is needed.

## Ownership

The [native receiver](../one_side/flight.h) checks that a flushed completion
belongs to the first unretired request on the primary queue pair. It preserves
the original buffers and reports connection identity, sequence, tag, posted
and completed positions, error status and standby readiness. The job's most
recent complete training update may lag behind the communication operation.

The [job planner](../../adapters/reroute.py) uses the same supervisor,
pending action checks, local socket and single-decision record as the
[boundary test](README.md). The [policy](../../ccld_sop/reroute.py) matches
both registered endpoints, the receiver process, the current execution, the
data-parallel group and the first missing sequence. It can refuse the same
transport observation if another job action is pending.

When approved, the receiver forwards the job's 56-byte command over the
existing peer bootstrap socket. The command identifies the connection,
first missing sequence, tag, receiver and request. The receiver reposts from
this sequence. The sender requires both a matching command and the expected
alternate receive slot before switching. It retransmits the entire interrupted
frame. Later transfers use the other three paths. This assumes trusted job
processes and a private peer channel. The request ID correlates records.

The [job observer](../../adapters/flight.py) checks the request ID, direction,
connection and sequence against the replay, send completion and receiver
delivery. A later common training update establishes resumption. Missing
or stale commands fail closed. If the progress thread cannot obtain a grant
within the bounded control exchange it returns a transport error. No arbitrary
rollback or worker restart is attempted by this executor.

## Reproduce

Use the same external inputs, site checks and authorized running allocation
as the [boundary experiment](README.md). Package the in-flight mode from
the repository root.

```bash
python3.12 -B -m experiments.job_gate.package --flight /path/to/new/src.tgz
```

In the private site directory, with the same job ownership and current
device checks, run the two arms sequentially in a short step.

```bash
tar xzf src.tgz reuse.sh step.sh env.sh
bash reuse.sh "$JOB_ID" "$PAIR" legacy2 job2 job3 legacy3
```

Use a fresh directory and recheck eligibility for a reverse-order batch.
Verify archived steps from the repository root with assertions enabled.

```bash
python3.12 -B -m experiments.job_gate.flight_score /path/to/abba /path/to/baab
```

Both arms prepare a private fault before update 41. During the gradient
collective the sender writes half a frame followed by a private marker,
without the completion notification. The receiver stops only that connection's
receive queue pair when it sees the marker. The job and replay logic observe
the resulting completion error independently of the marker. The legacy arm
uses the existing automatic retry. The job arm adds the authorization,
readiness checks and command forwarding. The training model and injector,
payload and fanout policy are identical.

## Interpretation

The [verifier](flight_score.py) uses rank 0's clock for the request round
trip and receiver error-to-delivery duration. The error timestamp is captured
at detection and recorded with the full byte count after delivery. The sender
measures partial write to acknowledgment independently. The affected collective
and the training step have their own spans. These measurements overlap.
Compare matched trials within one step and one build. Count complete runs
as samples, not individual ranks.

This pilot covers a single interrupted direction from rank 8 to rank 0 in
a two-host, 16-worker layout. The receiver is on the job supervisor's host.
Both hosts have four active paths. The control path and buffers must survive.
The test does not cover physical link loss, repeated or simultaneous faults,
a lost completion after ambiguous delivery, or failed processes. Only the
in-flight kit enables this path. The default boundary kit remains independent.

## Keeping urgent decisions responsive

An error can enter the normal observation loop before the receiver asks
for replay. A synchronous device scan in that loop then delays the socket
listener. With the in-flight Job path enabled, one background worker owns
the local device probe. It coalesces periodic reads and pending evidence
requests. The Job thread still handles the symptom, authorization, and
incident updates. It attaches a completed sample only to a live incident
with the matching observation timestamp. Missing evidence stays unknown.
Replay safety depends on the original transport and Job checks. An action
that requires independent hardware clearance must still wait for it.

The two timing arms both require Job authorization. The serial arm uses
the original inline probe. The urgent arm uses the same background probe
as the job arm. Both buffer dispatch traces in memory and write them at
shutdown. For a controlled collision, serve one actual observation pass
after socket readiness and before accept. There is no synthetic sleep.
For natural ordering, omit that hook. Use fresh eligible allocations or
revalidate the same permitted idle pair and unpack a fresh kit per batch.

```bash
SOP_OBSERVE_FIRST=1 bash reuse.sh "$JOB_ID" "$PAIR" serial1 urgent1 urgent2 serial2
# In a separate directory after the previous step has finished
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" urgent3 serial3 serial4 urgent4
# Repeat with reversed order and fresh checks
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" serial5 urgent5 urgent6 serial6
```

Run the [timing verifier](urgent_score.py) on the archived batch folders.
It keeps arrival modes separate, pairs trials within a step, and checks
observation continuity, late hardware evidence, and the training verdict
against worker records. The controlled trial measures the cost when the
paths contend. Estimating how often they contend requires natural arrivals.

```bash
python3.12 -B -m experiments.job_gate.urgent_score /path/to/controlled /path/to/baab /path/to/abba
```

## Handling replay while a Job observation is running

An asynchronous hardware probe removes one cause of blocking. The supervisor
can still be busy processing ordinary observations when the receiver calls.
The in-flight job path checks the existing socket once after the event queue
has drained and before the routine assessment. This is a cooperative check
on the Job thread. It does not interrupt a partial event update or create
another owner of the replay decision.

For a ready request, the Job first consumes new transport records with the
same decoder and offsets used by the regular poll. This catches an advanced
completion cursor or invalid evidence. The original eligibility, persistence
and command checks still apply. The Job processes at most one request here
and then continues assessment and publication. A partial message stays on
its connection until a later poll, EOF, or the original two-second input
deadline. The additional check never waits for a new connection or bytes.
Transport reads and persisting a decision can still take time. A request
arriving during assessment must wait until the next service point.

Compare the previous asynchronous arm (urgent) with the cooperative arm
(eager). Both use the same input reader, device worker and authorization
policy. The normal job arm enables the cooperative check without timing
instrumentation. Use the in-flight kit and the same isolation requirements
above. Each invocation needs a fresh directory and an idle device check
after the preceding step finishes.

```bash
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" urgent1 eager1 eager2 urgent2
SOP_OBSERVE_FIRST=1 bash reuse.sh "$JOB_ID" "$PAIR" eager3 urgent3 urgent4 eager4
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" eager5 urgent5 urgent6 eager6
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" urgent7 eager7 eager8 urgent8
```

In the controlled comparison the connection is left in the backlog until
one real observation pass starts. Only that pass can serve it early. This
makes queue competition reproducible. Natural arrivals use the normal event
loop. The [verifier](eager_score.py) separates these groups and checks the
order of events, service, assessment and publication on the same thread.

```bash
python3.12 -B -m experiments.job_gate.eager_score /path/to/nat1 /path/to/nat2 /path/to/nat3 /path/to/fixed
```

## Timing the grant at the receiver

The Job's local send can complete while the receiver is still blocked or
revalidating its standby queue pairs. Both comparison arms use the same
cooperative Job and the same 56-byte permit. In the in-flight kit, `probe`
records the existing serial receiver check. In `fan`, the receiver may create
two temporary helpers after validating the command. Each checks one separate
queue pair. The receiver checks the remaining lanes, joins all helpers and
requires every check to pass. A failed thread creation leaves its check on
the receiver. Initial readiness, the sender checks and Job authority stay
unchanged. Both settings are experimental. Ordinary runs keep serial checks
and skip the extra instrumentation.

Use the same isolation checks and a fresh directory for each short step.
Reverse the order across batches. Use natural arrivals for this comparison.

```bash
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" probe1 fan1 fan2 probe2
SOP_OBSERVE_FIRST=0 bash reuse.sh "$JOB_ID" "$PAIR" fan3 probe3 probe4 fan4
python3.12 -B -m experiments.job_gate.receiver_score /path/to/batch1 /path/to/batch2
```

For a later incident, keep both nodes' complete records and inspect one
observed run directly. No parallel comparison run is required.

```bash
python3.12 -B -m experiments.job_gate.receiver_score --incident /path/to/batch1/result/node-0/probe1
```

The [receiver trace](../one_side/receiver.h) buffers one accepted grant on
the injected connection until teardown. The [verifier](receiver_score.py)
matches it to the Job and replay records. It measures the first readable
poll, all remaining reads, socket close, permit validation, standby state
checks and the final approval timestamp. A short read can require further
polls. The first poll interval includes time spent waiting for the Job.
The signed offset from the Job's send timestamp can be slightly negative
when the two threads run concurrently.

For each thread the trace records wall and CPU time, context switches and,
when available, Linux run-queue delay. These counters are read in sequence.
Small intervals include sampling costs. A difference between wall and CPU
time can also reflect blocking inside a driver. Zero or missing scheduler
counters alone cannot exclude scheduling delay. Parallel queries overlap.
The verifier calculates their union and keeps time outside that union
separate. It never adds helper CPU time to the receiver's wall time.
