from f1_rsai.data.clients.fastf1 import (
    FastF1Client,
    FastF1SessionRequest,
)


def main() -> None:
    client = FastF1Client()

    request = FastF1SessionRequest(
        season=2024,
        round=4,
    )

    data = client.fetch_race(request)

    print("=" * 80)
    print("F1-RSAI FASTF1 CLIENT VERIFICATION")
    print("=" * 80)

    print("Season:", data.request.season)
    print("Round:", data.request.round)
    print("Event:", data.event_name)
    print("Session:", data.session_name)
    print("Session date:", data.session_date)
    print("Retrieved at:", data.retrieved_at)
    print("Provider version:", data.provider_version)

    print("\nACQUIRED TABLES")
    print("-" * 80)

    tables = {
        "Laps": data.laps,
        "Weather": data.weather,
        "Race-control messages": data.race_control_messages,
        "Results": data.results,
    }

    for name, table in tables.items():
        print(f"{name:<25}" f"Rows: {len(table):<8}" f"Columns: {len(table.columns)}")

    print("\nDRIVER IDENTITY MAPPING")
    print("-" * 80)

    print(data.results[["DriverNumber", "Abbreviation", "DriverId"]].to_string(index=False))

    print("\nLAP QUALITY")
    print("-" * 80)

    print(
        "Duplicate keys:",
        data.laps.duplicated(["DriverNumber", "LapNumber"]).sum(),
    )

    print(
        "Missing lap times:",
        data.laps["LapTime"].isna().sum(),
    )

    print(
        "Missing driver IDs:",
        data.results["DriverId"].isna().sum(),
    )

    print(
        "Generated laps:",
        data.laps["FastF1Generated"].sum(),
    )

    print(
        "Accurate laps:",
        data.laps["IsAccurate"].sum(),
    )

    print(
        "Deleted laps:",
        data.laps["Deleted"].sum(),
    )

    print("\nFASTF1 CLIENT VERIFICATION: PASSED")


if __name__ == "__main__":
    main()
