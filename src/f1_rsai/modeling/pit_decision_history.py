"""Immutable decision history for dynamic pit-strategy replanning."""

from dataclasses import dataclass

from f1_rsai.modeling.pit_dynamic_replanning import (
    PitReplanningDecision,
)
from f1_rsai.modeling.pit_dynamic_state import (
    PitDynamicStateError,
    PitObservedTransition,
)
from f1_rsai.modeling.pit_strategy_revision import (
    PitStrategyRevision,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    degradation_fingerprint,
    validate_digest,
    validate_integer,
)

PIT_DECISION_HISTORY_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class PitDecisionRecord:
    """One recommendation and its preceding observation evidence."""

    sequence: int
    decision: PitReplanningDecision
    previous_record_fingerprint: str | None = None
    transition: PitObservedTransition | None = None
    revision: PitStrategyRevision | None = None

    def __post_init__(self) -> None:
        validate_integer(
            "sequence",
            self.sequence,
            minimum=0,
        )

        if self.sequence == 0:
            if any(
                item is not None
                for item in (
                    self.previous_record_fingerprint,
                    self.transition,
                    self.revision,
                )
            ):
                raise PitDynamicStateError("Initial record cannot reference earlier decisions.")

            if self.decision.previous_strategy_available:
                raise PitDynamicStateError("Initial record cannot declare an earlier strategy.")

        else:
            if self.previous_record_fingerprint is None or self.transition is None:
                raise PitDynamicStateError(
                    "Subsequent record requires previous identity and transition."
                )

            validate_digest(
                "previous_record_fingerprint",
                self.previous_record_fingerprint,
            )

            if self.transition.after != self.decision.snapshot:
                raise PitDynamicStateError("Decision snapshot does not match observed transition.")

        if self.revision is not None:
            if self.revision.transition != self.transition:
                raise PitDynamicStateError("Strategy revision transition mismatch.")

            if not self.decision.previous_strategy_available:
                raise PitDynamicStateError("Strategy revision requires an earlier recommendation.")

            incumbent = self.decision.incumbent

            if incumbent is not None and incumbent.plan != self.revision.continuation:
                raise PitDynamicStateError("Incumbent does not match reconciled continuation.")

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_DECISION_HISTORY_VERSION,
            "sequence": self.sequence,
            "decision_fingerprint": self.decision.fingerprint(),
            "previous_record_fingerprint": (self.previous_record_fingerprint),
            "transition_fingerprint": (
                self.transition.fingerprint() if self.transition is not None else None
            ),
            "revision_fingerprint": (
                self.revision.fingerprint() if self.revision is not None else None
            ),
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())


@dataclass(frozen=True, slots=True)
class PitDecisionHistory:
    """Ordered fingerprint-linked decision records."""

    records: tuple[PitDecisionRecord, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple):
            raise PitDynamicStateError("Decision records must be a tuple.")

        for index, record in enumerate(self.records):
            if not isinstance(record, PitDecisionRecord):
                raise PitDynamicStateError("Invalid decision history record.")

            if record.sequence != index:
                raise PitDynamicStateError("Decision history sequence mismatch.")

            if index == 0:
                continue

            previous = self.records[index - 1]

            if record.previous_record_fingerprint != previous.fingerprint():
                raise PitDynamicStateError("Decision history fingerprint chain mismatch.")

            transition = record.transition

            if transition is None:
                raise PitDynamicStateError("Missing observation transition.")

            if transition.before != previous.decision.snapshot:
                raise PitDynamicStateError("Decision history observation boundary mismatch.")

            previous_selected = previous.decision.selected

            if previous_selected is None:
                if record.revision is not None:
                    raise PitDynamicStateError("Cannot revise a nonexistent recommendation.")

                if record.decision.previous_strategy_available:
                    raise PitDynamicStateError("Previous strategy availability mismatch.")

            else:
                if record.revision is None:
                    raise PitDynamicStateError("Previous recommendation requires reconciliation.")

                if record.revision.previous_plan != previous_selected.plan:
                    raise PitDynamicStateError(
                        "Revision does not reference the previous recommendation."
                    )

    @property
    def latest(self) -> PitDecisionRecord | None:
        return self.records[-1] if self.records else None

    @property
    def decision_count(self) -> int:
        return len(self.records)

    @property
    def strategy_change_count(self) -> int:
        return sum(record.decision.strategy_changed for record in self.records)

    @property
    def execution_deviation_count(self) -> int:
        return sum(
            record.revision is not None and record.revision.execution_deviated
            for record in self.records
        )

    @property
    def executed_stop_count(self) -> int:
        return sum(
            record.transition.executed_stop_count
            for record in self.records
            if record.transition is not None
        )

    def append(
        self,
        decision: PitReplanningDecision,
        *,
        transition: PitObservedTransition | None = None,
        revision: PitStrategyRevision | None = None,
    ) -> "PitDecisionHistory":
        previous = self.latest

        record = PitDecisionRecord(
            sequence=self.decision_count,
            decision=decision,
            previous_record_fingerprint=(previous.fingerprint() if previous is not None else None),
            transition=transition,
            revision=revision,
        )

        return PitDecisionHistory(self.records + (record,))

    def payload(self) -> dict[str, object]:
        return {
            "version": PIT_DECISION_HISTORY_VERSION,
            "decision_count": self.decision_count,
            "strategy_change_count": self.strategy_change_count,
            "execution_deviation_count": (self.execution_deviation_count),
            "executed_stop_count": self.executed_stop_count,
            "records": [record.payload() for record in self.records],
            "deployment_authorized": False,
        }

    def fingerprint(self) -> str:
        return degradation_fingerprint(self.payload())
