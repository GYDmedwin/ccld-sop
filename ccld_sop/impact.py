"""Job -> cluster observations. These messages never confer authority."""

from dataclasses import dataclass

USER_BLOCKERS = frozenset(("unchanged_input_conflict", "retry_no_progress"))


@dataclass(frozen=True, slots=True)
class OperationUpdate:
    job: str  # training identity; the port binds the native job ID
    attempt: str
    epoch: int  # originating membership generation
    revision: int  # ordered across operations within this generation
    observed_ns: int
    operation: str  # stable reference across updates to the same action
    action: str  # reroute, restart, replace, shrink
    result: str  # applied, resumed, unconfirmed
    basis: int  # transport step or restart point
    common: int | None  # verified training progress, never a log hint
    performance: str = "pending"
    loss_bp: int | None = None
    rail: int | None = None  # logical source rail, not a physical fault diagnosis
    check: str | None = None
    high_water: int | None = None  # last effective step of a fixed-work group
    previous: str | None = None  # the specific earlier impact this action addresses


@dataclass(frozen=True, slots=True)
class AssistanceUpdate:
    """One outstanding blocker per execution. No authority to move a node."""

    job: str
    attempt: str
    epoch: int
    revision: int
    observed_ns: int
    ticket: str
    state: str  # open or withdrawn by the job
    reason: str  # reuse the job's existing follow-up / HOLD reason
    common: int | None
    request: str | None  # link to the in-flight handoff when one exists
    progress: str = "unconfirmed"  # optional on the original wire format
