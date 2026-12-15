from pathlib import Path

import fastf1


def main() -> None:
    cache_dir = Path("data/cache/fastf1")
    cache_dir.mkdir(parents=True, exist_ok=True)

    fastf1.Cache.configure(cache_dir=str(cache_dir))

    print("=" * 90)
    print("F1-RSAI FASTF1 DATA CONNECTIVITY PROBE")
    print("=" * 90)

    print("FastF1 version:", fastf1.__version__)
    print("Cache directory:", cache_dir.resolve())

    session = fastf1.get_session(2024, 4, "R")

    session.load(
        laps=True,
        telemetry=False,
        weather=True,
        messages=True,
    )

    print("\nSESSION INFORMATION")
    print("-" * 90)

    print("Event:", session.event["EventName"])
    print("Round:", session.event["RoundNumber"])
    print("Session:", session.name)
    print("Session date:", session.date)

    laps = session.laps

    print("\nLAP DATA")
    print("-" * 90)

    print("Total lap records:", len(laps))
    print("Unique drivers:", laps["Driver"].nunique())
    print("Maximum lap number:", laps["LapNumber"].max())
    print("Duplicate driver-lap keys:", laps.duplicated(["DriverNumber", "LapNumber"]).sum())

    print("\nAVAILABLE LAP COLUMNS")

    for column in laps.columns:
        print(f"{column:<28}" f"{laps[column].dtype!s:<22}" f"Missing: {laps[column].isna().sum()}")

    print("\nTYRE COMPOUND DISTRIBUTION")
    print("-" * 90)
    print(laps["Compound"].value_counts(dropna=False))

    print("\nSTINT INFORMATION")
    print("-" * 90)
    print("Missing stint values:", laps["Stint"].isna().sum())
    print("Missing tyre life:", laps["TyreLife"].isna().sum())
    print("Pit entry observations:", laps["PitInTime"].notna().sum())
    print("Pit exit observations:", laps["PitOutTime"].notna().sum())

    print("\nTRACK STATUS DISTRIBUTION")
    print("-" * 90)
    print(laps["TrackStatus"].value_counts(dropna=False))

    print("\nWEATHER DATA")
    print("-" * 90)

    weather = session.weather_data

    print("Weather records:", len(weather))
    print("Weather columns:", list(weather.columns))
    print(weather.head(3).to_string(index=False))

    print("\nRACE CONTROL MESSAGES")
    print("-" * 90)

    messages = session.race_control_messages

    print("Message count:", len(messages))
    print("Message columns:", list(messages.columns))

    print("\nSESSION RESULTS")
    print("-" * 90)

    print("Result records:", len(session.results))
    print("Result columns:", list(session.results.columns))

    print("\nSAMPLE LAP RECORDS")
    print("-" * 90)

    columns = [
        "Driver",
        "DriverNumber",
        "LapNumber",
        "LapTime",
        "Stint",
        "Compound",
        "TyreLife",
        "FreshTyre",
        "PitInTime",
        "PitOutTime",
        "TrackStatus",
        "IsAccurate",
    ]

    print(laps[columns].head(10).to_string(index=False))

    if laps.empty:
        raise RuntimeError("No lap data was acquired.")

    print("\nFASTF1 CONNECTIVITY PROBE: PASSED")


if __name__ == "__main__":
    main()
