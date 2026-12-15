from pathlib import Path

from f1_rsai.data.ingestion.fastf1_reader import (
    FastF1SnapshotReader,
)


def main() -> None:
    acquisition_dir = Path("data/raw/fastf1/2024_4_race/" "retrieved_20261215T074806000729Z")

    reader = FastF1SnapshotReader()

    data = reader.read(acquisition_dir)

    print("=" * 80)
    print("F1-RSAI OFFLINE SNAPSHOT READER")
    print("=" * 80)

    print(f"Season           : {data.request.season}")
    print(f"Round            : {data.request.round}")
    print(f"Event            : {data.event_name}")
    print(f"Session          : {data.session_name}")
    print(f"Session date     : {data.session_date}")
    print(f"Retrieved at     : {data.retrieved_at}")
    print(f"Provider version : {data.provider_version}")

    print("\nTABLE INVENTORY")
    print(f"Laps             : {data.laps.shape}")
    print(f"Weather          : {data.weather.shape}")
    print(f"Race control     : " f"{data.race_control_messages.shape}")
    print(f"Results          : {data.results.shape}")

    print("\nDATA QUALITY")
    print(f"Unique drivers   : " f"{data.laps['DriverNumber'].nunique()}")
    print(f"Missing lap times: " f"{data.laps['LapTime'].isna().sum()}")
    print(f"Generated laps   : " f"{data.laps['FastF1Generated'].sum()}")
    print(f"Accurate laps    : " f"{data.laps['IsAccurate'].sum()}")
    print(f"Deleted laps     : " f"{data.laps['Deleted'].sum()}")

    print("\nOFFLINE SNAPSHOT READING: PASSED")


if __name__ == "__main__":
    main()
