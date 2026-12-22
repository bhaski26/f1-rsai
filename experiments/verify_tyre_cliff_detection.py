"""Offline verification of tyre cliff detection."""

from collections import Counter, defaultdict
from pathlib import Path

from f1_rsai.data.canonical_race_store import (
    CanonicalRaceStore,
)
from f1_rsai.modeling.tyre_cliff_contract import (
    TyreCliffEvidenceStatus,
    TyreCliffPoint,
)
from f1_rsai.modeling.tyre_cliff_detection import (
    TyreCliffDetector,
)
from f1_rsai.modeling.tyre_compound_nonlinear_model import (
    TyreCompoundNonlinearConfig,
    TyreCompoundNonlinearModel,
    compound_subset,
)
from f1_rsai.modeling.tyre_context_adjustment import (
    TyreContextAdjuster,
)
from f1_rsai.modeling.tyre_context_contract import (
    AdjustedTyreObservation,
)
from f1_rsai.modeling.tyre_degradation_contract import (
    TyreDegradationModelKind,
    TyreDegradationRegime,
)
from f1_rsai.modeling.tyre_feature_builder import (
    TyreFeatureBuilder,
)
from f1_rsai.modeling.tyre_linear_contract import (
    TyreLinearFitConfig,
)
from f1_rsai.modeling.tyre_nonlinear_contract import (
    TyreNonlinearFitConfig,
)
from f1_rsai.modeling.tyre_stint_extraction import (
    TyreStintExtractor,
)

CANONICAL_DIGEST = "00f463636a1722e1864ae081282994be6" "403115e4812f377f7a2f7ed1af4a31b"

ADJUSTED_DIGEST = "e3a9234f13b856ba7ab182c646432c2238" "e03e07e3330971c6b0f3bbbef46957"


def main() -> None:
    checks = 0

    def check(condition: bool, description: str) -> None:
        nonlocal checks

        if not condition:
            raise AssertionError(description)

        checks += 1

        print(f"PASS: {description}")

    print("=" * 72)
    print("TYRE CLIFF DETECTION VERIFICATION")
    print("=" * 72)

    store = CanonicalRaceStore(Path("data/processed/fastf1/canonical"))

    canonical = store.load(CANONICAL_DIGEST)

    extracted = TyreStintExtractor().extract(canonical)

    features = TyreFeatureBuilder().build(extracted)

    dataset = TyreContextAdjuster().adjust(features)

    detector = TyreCliffDetector()

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset fingerprint preserved",
    )

    check(
        dataset.observation_count == 747,
        "Historical observation inventory",
    )

    check(
        dataset.stint_count == 48,
        "Historical stint inventory",
    )

    grouped: dict[
        tuple[int, int, str, int],
        list[AdjustedTyreObservation],
    ] = defaultdict(list)

    for row in dataset.observations:
        grouped[row.observation.identity.stint_key].append(row)

    check(
        len(grouped) == 48,
        "Complete historical stint grouping",
    )

    regimes: Counter[str] = Counter()
    evidence: Counter[str] = Counter()

    evaluated = 0
    detected = 0

    for key in sorted(grouped):
        observations = tuple(grouped[key])

        for index, row in enumerate(observations):
            cutoff = row.observation.completed_at_seconds

            prefix = observations[: index + 1]

            result = detector.detect_from_observations(
                observations,
                cutoff_seconds=cutoff,
            )

            prefix_result = detector.detect_from_observations(
                prefix,
                cutoff_seconds=cutoff,
            )

            if result != prefix_result:
                raise AssertionError(f"Future leakage detected: {key}")

            assessment = result.assessment

            if assessment.cutoff_age_laps != row.observation.tyre_age_laps:
                raise AssertionError(f"Cutoff mismatch: {key}")

            regimes[assessment.regime.value] += 1

            evidence[assessment.evidence_status.value] += 1

            evaluated += 1

            if assessment.cliff_detected:
                detected += 1

                print(
                    "Exploratory cliff signal:",
                    key,
                    "age=",
                    assessment.cutoff_age_laps,
                    "recent_rate=",
                    assessment.recent_rate,
                    "acceleration=",
                    assessment.acceleration_rate,
                )

    check(
        evaluated == dataset.observation_count,
        "Every historical observation cutoff evaluated",
    )

    check(
        sum(regimes.values()) == evaluated,
        "Regime inventory reconciled",
    )

    check(
        sum(evidence.values()) == evaluated,
        "Evidence inventory reconciled",
    )

    check(
        detected == regimes[TyreDegradationRegime.CLIFF.value],
        "Cliff signal inventory reconciled",
    )

    check(
        evaluated == 747,
        "Prefix equivalence and cutoff safety at all 747 observations",
    )

    print()
    print("OBSERVATION-BASED REGIMES")
    print("-" * 72)

    for regime, count in sorted(regimes.items()):
        print(f"{regime}: {count}")

    print()
    print("OBSERVATION EVIDENCE")
    print("-" * 72)

    for status, count in sorted(evidence.items()):
        print(f"{status}: {count}")

    configuration = TyreCompoundNonlinearConfig(
        nonlinear_configuration=TyreNonlinearFitConfig(
            selection=TyreLinearFitConfig(minimum_training_races=1)
        )
    )

    fitted = TyreCompoundNonlinearModel(configuration).fit(dataset)

    print()
    print("MODEL-BASED CLIFF ASSESSMENT")
    print("-" * 72)

    supported_models = 0

    for estimate in fitted.estimates:
        if estimate.fit is None:
            raise AssertionError("Expected exploratory nonlinear fit.")

        fit = estimate.fit

        linear = fitted.linear_result.estimate_for(estimate.compound)

        if fit.adjusted_dataset_fingerprint == dataset.fingerprint:
            training_dataset = dataset

        else:
            subset = compound_subset(
                dataset,
                estimate.compound,
            )

            if subset is None:
                raise AssertionError("Missing compound training subset.")

            training_dataset = subset

        if training_dataset.fingerprint != fit.adjusted_dataset_fingerprint:
            raise AssertionError("Model training provenance mismatch.")

        excluded = {item.row_key for item in fit.linear_summary.excluded}

        training_ages = tuple(
            row.observation.tyre_age_laps
            for row in training_dataset.observations
            if row.row_key not in excluded
        )

        check(
            len(training_ages) == fit.linear_summary.training_observations,
            f"{estimate.compound.value}: training inventory",
        )

        candidate = fit.candidate(TyreDegradationModelKind.PIECEWISE)

        assessment = detector.assess_piecewise_model(
            candidate.curve,
            training_ages,
            linear_rmse_seconds=(fit.linear_summary.weighted_rmse_seconds),
            piecewise_rmse_seconds=(candidate.weighted_rmse_seconds),
        )

        print()
        print("Compound:", estimate.compound.value)
        print("Linear status:", linear.status.value)
        print("Nonlinear status:", estimate.status.value)
        print("Breakpoint:", assessment.breakpoint_age_laps)
        print(
            "Additional degradation rate:",
            assessment.additional_rate_seconds_per_lap,
        )
        print(
            "RMSE improvement fraction:",
            assessment.rmse_improvement_fraction,
        )
        print(
            "Evidence:",
            assessment.evidence_status.value,
        )

        if assessment.cliff_supported:
            supported_models += 1

    check(
        supported_models == 0,
        "Historical fitted breakpoints do not establish supported cliffs",
    )

    synthetic_points = tuple(
        TyreCliffPoint(
            tyre_age_laps=index + 1,
            adjusted_pace_change_seconds=(0.05 * min(index, 5) + 0.4 * max(0, index - 5)),
        )
        for index in range(11)
    )

    synthetic = detector.detect(synthetic_points)

    check(
        synthetic.assessment.cliff_detected,
        "Synthetic sustained cliff detected",
    )

    check(
        synthetic.assessment.evidence_status == TyreCliffEvidenceStatus.SUPPORTED,
        "Synthetic cliff evidence supported",
    )

    check(
        synthetic == detector.detect(synthetic_points),
        "Deterministic detection result",
    )

    check(
        synthetic.payload()["historically_validated"] is False,
        "No unsupported historical validation claim",
    )

    check(
        synthetic.payload()["deployment_authorized"] is False,
        "Deployment remains unauthorized",
    )

    check(
        dataset.fingerprint == ADJUSTED_DIGEST,
        "Historical dataset remains unchanged",
    )

    print()
    print("Evaluated historical cutoffs:", evaluated)
    print("Exploratory observation cliff signals:", detected)
    print("Supported fitted model cliffs:", supported_models)

    print(
        "Synthetic detection fingerprint:",
        synthetic.fingerprint(),
    )

    print()
    print("=" * 72)
    print(f"VERIFICATION PASSED: {checks}/{checks}")
    print("Historical cliff signals are exploratory.")
    print("Physical tyre failure is not established.")
    print("=" * 72)


if __name__ == "__main__":
    main()
