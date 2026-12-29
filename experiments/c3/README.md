# Site notifications and closure

The cluster is the contact point for both job owners and site operators. The job reports the impact of an operation and requests help if automatic handling has stopped. The runtime has no contact list or scheduling authority. No new scheduler node state or fault-specific timeout is needed.

## Evidence

* The job reports actual operations over the existing impact channel. Switching a path does not establish progress. A later common update establishes resumption. Restart messages include the load point and the possibility of repeated steps. Only comparable throughput observations establish a slowdown or its end.
* The help record may carry an interrupted or advanced progress indication. Legacy records default to unknown. An interruption that blocks automatic handling can warrant a user notice even without an operation. An uncertain handoff alone goes to operations. An operator can explicitly ask for a trusted checkpoint or additional authorization. The site can ask one current job about progress using the existing inspection exchange.
* The private controller records accepted advisories, the native dispatch result, ownership decisions, actual releases and device transitions. Returning an uncommitted grant after native job completion settles its ownership without asserting successful activation.
* The existing release inspector owns device alerts. Site acceptance records who took the ticket. A repair acknowledgement cannot admit a node. A passing check and clearance of the relevant restriction settle the referral. Independent maintenance remains in force.

## Running the station

Use one trusted writer and a fresh private directory per controller instance. The station reads only the private controller log. Keep the input available across restarts. If it rotates or shrinks, reconcile it before continuing. The snapshot binds the log cursor, accepted revisions, current obligations and delivery receipts. A site sink receives a stable message key. Failed attempts remain eligible for retry. A native route acceptance or a local inbox entry says nothing about whether a person has read a message.

The surrounding site process supplies current job registrations, any verified final training result, identities of authenticated operators and the existing device inspector. Neither the operator API nor its actor label implements authentication. The pilot uses isolated mailboxes. A production deployment would require the site's actual paging and user delivery integrations, retention policy, controller log continuity and access control.

Use `IncidentDesk.poll` and `deliver` from the site loop, as in [the private driver](station.py). Use `check_progress` only for ambiguous current cases. Use `case_status` for an operation or help ticket and `status` for all obligations of a job. Only exact references join a request to its operation, release and device ticket. The trusted final-result hook settles training evidence only. Never infer completion from the disappearance of a process or job.

## Reproduction

Use the [C2 private Linux launcher and prerequisites](../c2/README.md). The package command creates an archive locally. It never submits a job.

```bash
python3.12 -B -m tools.prepare_cm
python3.12 -B -m pytest -q tests/test_c3.py tests/test_assistance.py tests/test_impact.py
python3.12 -B -m experiments.c3.package /path/to/new-kit.tgz
python3.12 -B -m experiments.c3.verify /path/to/private-run
```

The support case drives controlled job observations through the actual controller, suppresses the acknowledgement of a real private allocation change, and checks the native return. It includes a failed sink, a station restart, two membership generations and a simulated operator. The six-node device exercise uses controlled probe inputs. The joint exercise runs four CPU training jobs against the private scheduler and retains all C1 and C2 evidence checks. No physical GPU or production alert is involved.

The optional local replay uses the existing two-process CPU harness and its synthetic controller allocations. It reconstructs accepted records from the fixture output. It does not measure live notification delivery.

```bash
python3.12 -B -m experiments.job_cycle.verify /path/to/new-local-run --run
python3.12 -B -m experiments.c3.replay /path/to/new-local-run
```
