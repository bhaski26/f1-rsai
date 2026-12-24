"""Import verified Jolpica historical race snapshots."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import tarfile
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

META = "https://api.jolpi.ca/data/dumps/download/"
DUMP = META + "delayed/?dump_type=csv"
LICENSE = "CC BY-NC-SA 4.0"

MAX_DUMP = 128 * 1024 * 1024
MAX_UNPACKED = 1024 * 1024 * 1024

SCHEMA = {
    "season": "id year",
    "circuit": "id reference name country",
    "round": "id circuit_id date is_cancelled name number season_id",
    "session": "id round_id scheduled_laps timestamp type is_cancelled",
    "driver": "id api_id reference abbreviation forename surname",
    "team": "id api_id reference name",
    "teamdriver": "id driver_id team_id",
    "roundentry": "id car_number round_id team_driver_id",
    "sessionentry": (
        "id api_id round_entry_id session_id grid position "
        "is_classified laps_completed points status detail time"
    ),
    "lap": ("id api_id session_entry_id number position time " "is_deleted is_entry_fastest_lap"),
    "pitstop": ("id api_id session_entry_id lap_id number " "duration local_timestamp"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def log(event, **fields):
    print(
        json.dumps({"event": event, **fields}, ensure_ascii=True),
        flush=True,
    )


def integer(value):
    return int(value) if value else None


def number(value):
    if not value:
        return None

    result = float(value)

    require(math.isfinite(result), "Non-finite source number")

    return result


def boolean(value):
    require(
        value in {"", "t", "f", "true", "false"},
        "Unexpected source boolean",
    )

    return None if not value else value in {"t", "true"}


def seconds(value):
    if not value:
        return None

    match = re.fullmatch(
        r"(?:(\d+) days? )?(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)",
        value,
    )

    require(
        match is not None,
        "Unsupported source interval: " + value,
    )

    days, hours, minutes, sec = match.groups()

    return int(days or 0) * 86400 + int(hours) * 3600 + int(minutes) * 60 + float(sec)


def timestamp(value):
    if not value:
        return None

    parsed = datetime.fromisoformat(value)

    require(
        parsed.utcoffset() is not None,
        "Source timestamp has no timezone",
    )

    return parsed.isoformat()


def index(rows):
    result = {}

    for row in rows:
        key = row["id"]

        require(
            key and key not in result,
            "Missing or duplicate source primary key",
        )

        result[key] = row

    return result


def read_csv(stream, name):
    with io.TextIOWrapper(
        stream,
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []

        require(
            len(header) == len(set(header)),
            "Duplicate CSV column: " + name,
        )

        require(
            set(SCHEMA[name].split()) <= set(header),
            "Source schema changed: " + name,
        )

        for row in reader:
            require(
                None not in row and None not in row.values(),
                "Malformed CSV row: " + name,
            )

            yield row


def collect_tables(members, filename, opener):
    files = {}

    for member in members:
        name = PurePosixPath(filename(member)).name

        if name.startswith("formula_one_") and name.endswith(".csv"):
            short = name[len("formula_one_") : -4]

            require(
                short not in files,
                "Duplicate source table: " + short,
            )

            files[short] = member

    require(
        set(SCHEMA) <= set(files),
        "Required source tables missing",
    )

    result = {}

    for name in SCHEMA:
        with opener(files[name]) as stream:
            result[name] = index(read_csv(stream, name))

    return result


def read_archive(data):
    buffer = io.BytesIO(data)

    if zipfile.is_zipfile(buffer):
        with zipfile.ZipFile(buffer) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]

            require(
                sum(member.file_size for member in members) <= MAX_UNPACKED,
                "Archive expansion limit exceeded",
            )

            return collect_tables(
                members,
                lambda member: member.filename,
                archive.open,
            )

    buffer.seek(0)

    with tarfile.open(fileobj=buffer, mode="r:*") as archive:
        members = [member for member in archive.getmembers() if member.isfile()]

        require(
            sum(member.size for member in members) <= MAX_UNPACKED,
            "Archive expansion limit exceeded",
        )

        return collect_tables(
            members,
            lambda member: member.name,
            archive.extractfile,
        )


def build_records(tables, dump_sha):
    rounds = tables["round"]
    seasons = tables["season"]
    sessions = tables["session"]

    candidate_ids = {
        sid
        for sid, session in sessions.items()
        if session["type"] == "R"
        and boolean(session["is_cancelled"]) is not True
        and boolean(rounds[session["round_id"]]["is_cancelled"]) is not True
    }

    entries = defaultdict(list)
    entry_session = {}

    for entry in tables["sessionentry"].values():
        sid = entry["session_id"]

        if sid in candidate_ids:
            entries[sid].append(entry)
            entry_session[entry["id"]] = sid

    lap_rows = defaultdict(list)
    lap_links = {}

    for row in tables["lap"].values():
        sid = entry_session.get(row["session_entry_id"])

        if sid is not None:
            lap_rows[sid].append(row)

            lap_links[row["id"]] = (
                sid,
                integer(row["number"]),
            )

    pit_rows = defaultdict(list)

    for row in tables["pitstop"].values():
        sid = entry_session.get(row["session_entry_id"])

        if sid is not None:
            pit_rows[sid].append(row)

    expected = {
        "expected_races": len(entries),
        "expected_results": len(entry_session),
        "expected_laps": sum(
            integer(row["number"]) is not None for group in lap_rows.values() for row in group
        ),
        "expected_pit_stops": sum(map(len, pit_rows.values())),
    }

    unnumbered = sum(map(len, lap_rows.values())) - expected["expected_laps"]

    records = []
    keys = set()

    for sid, group in entries.items():
        session = sessions[sid]
        event = rounds[session["round_id"]]

        year = int(seasons[event["season_id"]]["year"])

        rnd = int(event["number"])

        circuit = tables["circuit"][event["circuit_id"]]

        key = f"{year}_{rnd}_race"

        require(
            key not in keys,
            "Duplicate completed race: " + key,
        )

        keys.add(key)

        meta = {
            "session_key": key,
            "season": year,
            "round_number": rnd,
            "session_type": "race",
            "event_name": event["name"],
            "session_name": "Race",
            "circuit_name": circuit["name"],
            "circuit_id": circuit["reference"] or None,
            "country": circuit["country"] or None,
            "scheduled_at": timestamp(session["timestamp"]),
            "scheduled_laps": integer(session["scheduled_laps"]),
            "source": "jolpica",
            "provider_version": None,
            "snapshot_manifest_sha256": dump_sha,
            "car_telemetry_available": False,
            "circuit_geometry_available": False,
            "event_date": event["date"],
        }

        joined = []

        for entry in group:
            round_entry = tables["roundentry"][entry["round_entry_id"]]

            require(
                round_entry["round_id"] == session["round_id"],
                "Cross-round entry relationship",
            )

            team_driver = tables["teamdriver"][round_entry["team_driver_id"]]

            driver = tables["driver"][team_driver["driver_id"]]

            team = tables["team"][team_driver["team_id"]]

            joined.append((entry, round_entry, driver, team))

        refs = Counter(driver["reference"] or driver["api_id"] for _, _, driver, _ in joined)

        drivers = []
        results = []
        ids = {}

        joined.sort(
            key=lambda item: (
                integer(item[0]["position"]) is None,
                integer(item[0]["position"]) or 0,
                int(item[0]["id"]),
            )
        )

        for entry, round_entry, driver, team in joined:

            ref = driver["reference"] or driver["api_id"]

            did = ref if refs[ref] == 1 else ref + "~" + entry["id"]

            ids[entry["id"]] = did

            car = round_entry["car_number"]

            car_number = int(car) if re.fullmatch(r"[0-9]+", car) else None

            pos = integer(entry["position"])
            classified = boolean(entry["is_classified"])

            recorded_time = seconds(entry["time"])

            drivers.append(
                {
                    "driver_id": did,
                    "driver_number": car_number,
                    "source_car_number": car or None,
                    "source_driver_reference": ref,
                    "abbreviation": driver["abbreviation"] or None,
                    "first_name": driver["forename"] or None,
                    "last_name": driver["surname"] or None,
                    "constructor_id": (team["reference"] or team["api_id"]),
                    "constructor_name": team["name"],
                }
            )

            results.append(
                {
                    "driver_id": did,
                    "driver_number": car_number,
                    "finishing_position": pos,
                    "classified_position": (
                        str(pos)
                        if classified is True and pos is not None
                        else ("NC" if classified is False else None)
                    ),
                    "grid_position": integer(entry["grid"]),
                    "completed_laps": integer(entry["laps_completed"]),
                    "race_time_seconds": (
                        recorded_time if pos == 1 and classified is True else None
                    ),
                    "gap_to_winner_seconds": None,
                    "points": number(entry["points"]),
                    "status": (
                        entry["detail"]
                        or ("Source status " + entry["status"] if entry["status"] else None)
                    ),
                    "source_status_code": entry["status"] or None,
                    "source_recorded_time": entry["time"] or None,
                    "source_is_classified": classified,
                }
            )

        laps = []
        other_laps = []
        stops = []

        for row in lap_rows[sid]:
            did = ids[row["session_entry_id"]]
            lap_no = integer(row["number"])

            item = {
                "driver_id": did,
                "source_id": row["api_id"],
                "lap_number": lap_no,
                "lap_time_seconds": seconds(row["time"]),
                "position": integer(row["position"]),
                "is_deleted": boolean(row["is_deleted"]),
                "is_entry_fastest_lap": boolean(row["is_entry_fastest_lap"]),
            }

            if lap_no is None:
                other_laps.append(item)
                continue

            item.update(
                dict.fromkeys(
                    (
                        "lap_start_seconds",
                        "lap_end_seconds",
                        "sector_1_seconds",
                        "sector_2_seconds",
                        "sector_3_seconds",
                        "stint_number",
                        "tyre_age_laps",
                        "fresh_tyre",
                        "pit_in_seconds",
                        "pit_out_seconds",
                        "track_status",
                        "is_accurate",
                    ),
                    None,
                )
            )

            item.update(
                compound="unknown",
                quality_flag="source_accuracy_unknown",
            )

            laps.append(item)

        for row in pit_rows[sid]:
            linked = lap_links.get(row["lap_id"])

            require(
                linked is None or linked[0] == sid,
                "Cross-race pit-stop relationship",
            )

            stops.append(
                {
                    "driver_id": ids[row["session_entry_id"]],
                    "source_id": row["api_id"],
                    "source_lap_id": row["lap_id"] or None,
                    "source_local_timestamp": (row["local_timestamp"] or None),
                    "stop_number": integer(row["number"]),
                    "pit_in_lap": linked[1] if linked else None,
                    "pit_out_lap": None,
                    "pit_in_seconds": None,
                    "pit_out_seconds": None,
                    "pit_duration_seconds": seconds(row["duration"]),
                    "incoming_compound": "unknown",
                    "outgoing_compound": "unknown",
                }
            )

        laps.sort(
            key=lambda row: (
                row["lap_number"],
                row["driver_id"],
                row["source_id"],
            )
        )

        other_laps.sort(
            key=lambda row: (
                row["driver_id"],
                row["source_id"],
            )
        )

        stops.sort(
            key=lambda row: (
                row["pit_in_lap"] is None,
                row["pit_in_lap"] or 0,
                row["source_id"],
            )
        )

        payload = {
            "schema_version": "1.0.0",
            "deployment_authorized": False,
            "source_mode": "historical_replay",
            "metadata": meta,
            "drivers": drivers,
            "results": results,
            "laps": laps,
            "tyre_stints": [],
            "pit_stops": stops,
            "weather": [],
            "race_control": [],
            "unnumbered_laps": other_laps,
        }

        digest = sha(encode(payload))

        payload["digest"] = digest

        summary = {
            k: v
            for k, v in meta.items()
            if k
            not in {
                "car_telemetry_available",
                "circuit_geometry_available",
            }
        }

        summary.update(
            {
                "digest": digest,
                "cache_status": "validated_jolpica_snapshot",
                "file_bytes": len(encode(payload)),
                "counts": {
                    name: len(payload[name])
                    for name in (
                        "drivers",
                        "results",
                        "laps",
                        "pit_stops",
                        "tyre_stints",
                        "weather",
                        "race_control",
                    )
                },
                "capabilities": {
                    "lap_timing": any(lap["lap_time_seconds"] is not None for lap in laps),
                    "pit_stops": bool(stops),
                    **dict.fromkeys(
                        (
                            "sector_timing",
                            "tyre_stints",
                            "weather",
                            "race_control",
                            "car_telemetry",
                            "circuit_geometry",
                            "historical_replay",
                            "counterfactual_research",
                        ),
                        False,
                    ),
                },
            }
        )

        records.append(
            {
                "import_sha256": dump_sha,
                "race_key": key,
                "season": year,
                "round_number": rnd,
                "dataset_digest": digest,
                "summary": summary,
                "session": payload,
            }
        )

    records.sort(
        key=lambda row: (
            row["season"],
            row["round_number"],
        )
    )

    observed = {
        "expected_races": len(records),
        **{
            f"expected_{key}": sum(row["summary"]["counts"][key] for row in records)
            for key in (
                "results",
                "laps",
                "pit_stops",
            )
        },
    }

    require(
        observed == expected,
        "Normalization lost or duplicated source records",
    )

    require(
        sum(len(row["session"]["unnumbered_laps"]) for row in records) == unnumbered,
        "Unnumbered source laps lost",
    )

    return records, expected, unnumbered


def validate_coverage(records):
    years = sorted({row["season"] for row in records})

    require(
        len(records) >= 1000 and years and years[0] == 1950 and years[-1] >= 2024,
        "Insufficient historical coverage",
    )

    require(
        years == list(range(years[0], years[-1] + 1)),
        "Missing historical season",
    )

    japanese = next(
        (row for row in records if row["race_key"] == "2024_4_race"),
        None,
    )

    require(
        japanese is not None and "Japanese" in japanese["summary"]["event_name"],
        "Japanese GP reference missing",
    )

    require(
        japanese["summary"]["counts"]["results"] == 20
        and japanese["summary"]["counts"]["laps"] > 0,
        "Japanese GP reference incomplete",
    )

    require(
        len(encode([row["summary"] for row in records])) < 3_800_000,
        "Catalog exceeds API response budget",
    )

    return years


def get_source(url, limit):
    request = Request(
        url,
        headers={"User-Agent": "F1-RSAI historical archive/1.1"},
    )

    with urlopen(request, timeout=120) as response:
        require(
            urlsplit(response.geturl()).scheme == "https",
            "Insecure source redirect",
        )

        data = response.read(limit + 1)

    require(
        len(data) <= limit,
        "Source response exceeds byte budget",
    )

    return data


class NoRedirect(HTTPRedirectHandler):

    def redirect_request(
        self,
        req,
        fp,
        code,
        msg,
        headers,
        newurl,
    ):
        return None


class Database:

    def __init__(self):
        self.url = os.environ.get("SUPABASE_URL", "").rstrip("/")

        self.key = os.environ.get("SUPABASE_SECRET_KEY", "")

        require(
            re.fullmatch(
                r"https://[a-z0-9]+\.supabase\.co",
                self.url,
            )
            is not None,
            "Invalid Supabase project URL",
        )

        require(
            self.key.startswith("sb_secret_"),
            "Supabase secret key missing or invalid",
        )

        self.opener = build_opener(NoRedirect())

    def request(
        self,
        method,
        path,
        query=None,
        body=None,
        prefer=None,
    ):
        url = self.url + "/rest/v1/" + path

        if query:
            url += "?" + urlencode(query)

        headers = {
            "apikey": self.key,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "F1-RSAI ingestion",
        }

        if prefer:
            headers["Prefer"] = prefer

        data = encode(body) if body is not None else None

        for attempt in range(4):
            try:
                request = Request(
                    url,
                    data=data,
                    headers=headers,
                    method=method,
                )

                with self.opener.open(
                    request,
                    timeout=120,
                ) as response:

                    raw = response.read(5_000_001)

                require(
                    len(raw) <= 5_000_000,
                    "Database response exceeds budget",
                )

                return json.loads(raw) if raw else None

            except HTTPError as exc:
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                    raise RuntimeError(
                        f"Database {method} {path} " f"failed with HTTP {exc.code}"
                    ) from None

            except (URLError, TimeoutError):
                if attempt == 3:
                    raise RuntimeError(f"Database {method} {path} unavailable") from None

            time.sleep(2**attempt)

        raise RuntimeError("Database retry exhausted")


def publish(
    db,
    records,
    expected,
    digest,
    uploaded_at,
):
    imports = "f1rsai_history_imports"
    races = "f1rsai_historical_races"

    selector = {"import_sha256": "eq." + digest}

    info = {
        "import_sha256": digest,
        "source": "jolpica",
        "source_license": LICENSE,
        "upstream_uploaded_at": uploaded_at,
        **expected,
    }

    active = db.request(
        "GET",
        imports,
        {
            "active": "eq.true",
            "select": ("import_sha256,upstream_uploaded_at"),
        },
    )

    if active and datetime.fromisoformat(
        active[0]["upstream_uploaded_at"]
    ) > datetime.fromisoformat(uploaded_at):
        raise RuntimeError("Refusing to replace a newer active snapshot")

    db.request(
        "POST",
        imports,
        {"on_conflict": "import_sha256"},
        info,
        "resolution=ignore-duplicates,return=minimal",
    )

    existing = db.request(
        "GET",
        imports,
        {
            **selector,
            "select": (
                "import_sha256,active,source,source_license,"
                "expected_races,expected_results,"
                "expected_laps,expected_pit_stops"
            ),
        },
    )

    require(
        len(existing) == 1 and all(existing[0][key] == value for key, value in expected.items()),
        "Staged import metadata mismatch",
    )

    require(
        existing[0]["source"] == "jolpica" and existing[0]["source_license"] == LICENSE,
        "Staged source mismatch",
    )

    if not existing[0]["active"]:
        batch = []
        size = 2
        done = 0

        for record in records:
            encoded_size = len(encode(record)) + 1

            require(
                encoded_size < 3_800_000,
                "Race exceeds request budget: " + record["race_key"],
            )

            if batch and (size + encoded_size > 3_800_000 or len(batch) >= 25):
                db.request(
                    "POST",
                    races,
                    {"on_conflict": ("import_sha256,race_key")},
                    batch,
                    "resolution=merge-duplicates,return=minimal",
                )

                done += len(batch)

                batch = []
                size = 2

                if done % 100 < 25:
                    log(
                        "staging_progress",
                        races=done,
                        total=len(records),
                    )

            batch.append(record)
            size += encoded_size

        if batch:
            db.request(
                "POST",
                races,
                {"on_conflict": ("import_sha256,race_key")},
                batch,
                "resolution=merge-duplicates,return=minimal",
            )

        db.request(
            "POST",
            "rpc/f1rsai_activate_history",
            body={"target_sha256": digest},
        )

    state = db.request(
        "GET",
        imports,
        {
            "active": "eq.true",
            "select": "import_sha256,catalog",
        },
    )

    require(
        len(state) == 1 and state[0]["import_sha256"] == digest,
        "Activation read-back failed",
    )

    expected_digests = {row["dataset_digest"] for row in records}

    require(
        len(state[0]["catalog"]) == len(records)
        and {row["digest"] for row in state[0]["catalog"]} == expected_digests,
        "Activated catalog differs from verified snapshot",
    )

    log(
        "historical_snapshot_active",
        sha256=digest,
        **expected,
    )

    # Retain the active snapshot and one previously
    # activated snapshot for controlled rollback.

    old = db.request(
        "GET",
        imports,
        {
            "active": "eq.false",
            "source": "eq.jolpica",
            "upstream_uploaded_at": "lt." + uploaded_at,
            "select": "import_sha256,activated_at",
            "order": "activated_at.desc.nullslast",
        },
    )

    retained = next(
        (row["import_sha256"] for row in old if row["activated_at"] is not None),
        None,
    )

    for row in old:
        if row["import_sha256"] != retained:
            db.request(
                "DELETE",
                imports,
                {
                    "import_sha256": ("eq." + row["import_sha256"]),
                    "active": "eq.false",
                    "source": "eq.jolpica",
                    "upstream_uploaded_at": ("lt." + uploaded_at),
                },
            )


def self_test():
    require(
        seconds("1 day 02:03:04.125") == 93784.125,
        "Interval decoding regression",
    )

    require(
        seconds("") is None and boolean("") is None,
        "Null decoding regression",
    )

    tables = {name: {} for name in SCHEMA}

    def add(table, **values):
        row = dict.fromkeys(
            SCHEMA[table].split(),
            "",
        )

        row.update({k: str(v) for k, v in values.items()})

        tables[table][row["id"]] = row

    add("season", id=1, year=1950)

    add(
        "circuit",
        id=1,
        reference="silverstone",
        name="Silverstone",
        country="UK",
    )

    add(
        "round",
        id=1,
        season_id=1,
        circuit_id=1,
        number=1,
        name="British Grand Prix",
        date="1950-05-13",
        is_cancelled="f",
    )

    add(
        "session",
        id=1,
        round_id=1,
        type="R",
        is_cancelled="f",
        timestamp="1950-05-13 00:00:00+00:00",
    )

    add(
        "session",
        id=2,
        round_id=1,
        type="Q",
        is_cancelled="f",
    )

    add(
        "driver",
        id=1,
        reference="farina",
        forename="Nino",
        surname="Farina",
    )

    add(
        "team",
        id=1,
        reference="alfa",
        name="Alfa Romeo",
    )

    add(
        "teamdriver",
        id=1,
        team_id=1,
        driver_id=1,
    )

    add(
        "roundentry",
        id=1,
        car_number="2",
        round_id=1,
        team_driver_id=1,
    )

    add(
        "roundentry",
        id=2,
        car_number="2T",
        round_id=1,
        team_driver_id=1,
    )

    add(
        "sessionentry",
        id=1,
        round_entry_id=1,
        session_id=1,
        position=1,
        is_classified="t",
        time="02:13:23.6",
        detail="Finished",
    )

    add(
        "sessionentry",
        id=2,
        round_entry_id=2,
        session_id=1,
        position=3,
        is_classified="f",
        time="00:00:04",
        detail="Retired",
    )

    add(
        "sessionentry",
        id=3,
        round_entry_id=1,
        session_id=2,
    )

    add(
        "lap",
        id=1,
        api_id="l1",
        session_entry_id=1,
        number=1,
        time="00:01:35.2",
        is_deleted="f",
    )

    add(
        "lap",
        id=2,
        api_id="l2",
        session_entry_id=2,
        time="00:01:34",
        is_entry_fastest_lap="t",
    )

    add(
        "lap",
        id=3,
        api_id="l3",
        session_entry_id=3,
        number=1,
    )

    add(
        "pitstop",
        id=1,
        api_id="p1",
        session_entry_id=1,
        lap_id=1,
        number=1,
        duration="00:00:24.036",
    )

    packed = io.BytesIO()

    with zipfile.ZipFile(packed, "w") as archive:

        for name, rows in tables.items():
            stream = io.StringIO(newline="")

            writer = csv.DictWriter(
                stream,
                fieldnames=SCHEMA[name].split(),
            )

            writer.writeheader()
            writer.writerows(rows.values())

            archive.writestr(
                "formula_one_" + name + ".csv",
                stream.getvalue(),
            )

    records, expected, unnumbered = build_records(
        read_archive(packed.getvalue()),
        "a" * 64,
    )

    payload = records[0]["session"]

    require(
        expected
        == {
            "expected_races": 1,
            "expected_results": 2,
            "expected_laps": 1,
            "expected_pit_stops": 1,
        },
        "Race selection/count regression",
    )

    require(
        unnumbered == 1 and len(payload["unnumbered_laps"]) == 1,
        "Unnumbered lap lost",
    )

    require(
        payload["metadata"]["scheduled_laps"] is None
        and payload["drivers"][1]["driver_number"] is None,
        "Fabricated missing metadata",
    )

    require(
        payload["drivers"][0]["driver_id"] != payload["drivers"][1]["driver_id"],
        "Shared entry identity collision",
    )

    require(
        payload["results"][1]["gap_to_winner_seconds"] is None
        and payload["results"][1]["source_recorded_time"] == "00:00:04",
        "Unverified time interpretation",
    )

    require(
        payload["pit_stops"][0]["pit_in_lap"] == 1
        and payload["pit_stops"][0]["pit_duration_seconds"] == 24.036,
        "Pit mapping regression",
    )

    require(
        payload["laps"][0]["is_accurate"] is None
        and not records[0]["summary"]["capabilities"]["historical_replay"],
        "Fabricated evidence",
    )

    require(
        sha(encode({k: v for k, v in payload.items() if k != "digest"})) == payload["digest"],
        "Digest regression",
    )

    log(
        "fixture_tests_passed",
        archive="zip",
        source="synthetic_test_fixture",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    args = parser.parse_args()

    self_test()

    if args.self_test:
        return

    db = Database()

    metadata = json.loads(get_source(META, 1_000_000))

    upstream = metadata["delayed_dumps"]["csv"]

    digest = upstream["file_hash"]
    size = upstream["file_size"]

    uploaded = timestamp(upstream["uploaded_at"])

    require(
        re.fullmatch(r"[a-f0-9]{64}", digest) is not None and 0 < size <= MAX_DUMP,
        "Invalid dump metadata",
    )

    require(
        uploaded is not None and metadata["delay_days"] >= 14,
        "Unexpected dump access tier",
    )

    data = get_source(DUMP, MAX_DUMP)

    require(
        len(data) == size and sha(data) == digest,
        "Official dump bytes/checksum mismatch",
    )

    log(
        "dump_verified",
        sha256=digest,
        bytes=size,
        uploaded_at=uploaded,
    )

    tables = read_archive(data)

    records, expected, unnumbered = build_records(
        tables,
        digest,
    )

    del tables, data

    years = validate_coverage(records)

    log(
        "normalized_races",
        source="jolpica",
        oldest=years[0],
        newest=years[-1],
        unnumbered_laps=unnumbered,
        **expected,
    )

    publish(
        db,
        records,
        expected,
        digest,
        uploaded,
    )


if __name__ == "__main__":
    main()
