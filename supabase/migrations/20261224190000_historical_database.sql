begin;

create table if not exists public.f1rsai_history_imports (
    import_sha256 text primary key
        check (import_sha256 ~ '^[a-f0-9]{64}$'),

    source text not null default 'jolpica'
        check (source = 'jolpica'),

    source_license text not null default 'CC BY-NC-SA 4.0',

    upstream_uploaded_at timestamptz not null,

    expected_races integer not null check (expected_races > 0),
    expected_results bigint not null check (expected_results > 0),
    expected_laps bigint not null check (expected_laps > 0),
    expected_pit_stops bigint not null check (expected_pit_stops > 0),

    created_at timestamptz not null default now(),
    activated_at timestamptz,

    active boolean not null default false,

    catalog jsonb not null default '[]'::jsonb
        check (jsonb_typeof(catalog) = 'array'),

    check (
        not active
        or (
            activated_at is not null
            and jsonb_array_length(catalog) = expected_races
        )
    )
);

create unique index if not exists f1rsai_single_active_import
    on public.f1rsai_history_imports (active)
    where active;

create table if not exists public.f1rsai_historical_races (
    import_sha256 text not null
        references public.f1rsai_history_imports(import_sha256)
        on delete cascade,

    race_key text not null,

    season integer not null
        check (season between 1950 and 2200),

    round_number integer not null
        check (round_number between 1 and 100),

    dataset_digest text not null
        check (dataset_digest ~ '^[a-f0-9]{64}$'),

    summary jsonb not null,
    session jsonb not null,

    primary key (import_sha256, race_key),

    unique (import_sha256, dataset_digest),
    unique (import_sha256, season, round_number),

    check (
        race_key =
            season::text || '_' || round_number::text || '_race'
    ),

    check (jsonb_typeof(summary) = 'object'),
    check (jsonb_typeof(session) = 'object'),

    check (
        summary->>'digest'
            is not distinct from dataset_digest
    ),

    check (
        session->>'digest'
            is not distinct from dataset_digest
    ),

    check (
        (summary->>'season')::integer
            is not distinct from season
    ),

    check (
        (summary->>'round_number')::integer
            is not distinct from round_number
    ),

    check (
        (session#>>'{metadata,season}')::integer
            is not distinct from season
    ),

    check (
        (session#>>'{metadata,round_number}')::integer
            is not distinct from round_number
    ),

    check (
        summary->>'source'
            is not distinct from 'jolpica'
    ),

    check (
        session#>>'{metadata,source}'
            is not distinct from 'jolpica'
    ),

    check (
        session->>'deployment_authorized'
            is not distinct from 'false'
    ),

    check (
        summary#>>'{capabilities,historical_replay}'
            is not distinct from 'false'
    ),

    check (
        summary#>>'{capabilities,counterfactual_research}'
            is not distinct from 'false'
    ),

    check (
        jsonb_typeof(session->'drivers')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'results')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'laps')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'pit_stops')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'tyre_stints')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'weather')
            is not distinct from 'array'
    ),

    check (
        jsonb_typeof(session->'race_control')
            is not distinct from 'array'
    ),

    check (
        jsonb_array_length(session->'drivers')
            is not distinct from
                (summary#>>'{counts,drivers}')::integer
    ),

    check (
        jsonb_array_length(session->'results')
            is not distinct from
                (summary#>>'{counts,results}')::integer
    ),

    check (
        jsonb_array_length(session->'laps')
            is not distinct from
                (summary#>>'{counts,laps}')::integer
    ),

    check (
        jsonb_array_length(session->'pit_stops')
            is not distinct from
                (summary#>>'{counts,pit_stops}')::integer
    ),

    check (
        jsonb_array_length(session->'tyre_stints')
            is not distinct from
                (summary#>>'{counts,tyre_stints}')::integer
    ),

    check (
        jsonb_array_length(session->'weather')
            is not distinct from
                (summary#>>'{counts,weather}')::integer
    ),

    check (
        jsonb_array_length(session->'race_control')
            is not distinct from
                (summary#>>'{counts,race_control}')::integer
    ),

    check (jsonb_array_length(session->'tyre_stints') = 0),
    check (jsonb_array_length(session->'weather') = 0),
    check (jsonb_array_length(session->'race_control') = 0)
);

create index if not exists f1rsai_history_digest_idx
    on public.f1rsai_historical_races(dataset_digest);

create index if not exists f1rsai_history_season_idx
    on public.f1rsai_historical_races(season, round_number);

alter table public.f1rsai_history_imports
    enable row level security;

alter table public.f1rsai_historical_races
    enable row level security;

revoke all on public.f1rsai_history_imports
    from public, anon, authenticated;

revoke all on public.f1rsai_historical_races
    from public, anon, authenticated;

grant select on public.f1rsai_history_imports
    to anon, authenticated;

grant select on public.f1rsai_historical_races
    to anon, authenticated;

grant all on public.f1rsai_history_imports
    to service_role;

grant all on public.f1rsai_historical_races
    to service_role;

drop policy if exists f1rsai_read_active_import
    on public.f1rsai_history_imports;

create policy f1rsai_read_active_import
    on public.f1rsai_history_imports
    for select
    to anon, authenticated
    using (active = true);

drop policy if exists f1rsai_read_active_races
    on public.f1rsai_historical_races;

create policy f1rsai_read_active_races
    on public.f1rsai_historical_races
    for select
    to anon, authenticated
    using (
        exists (
            select 1
            from public.f1rsai_history_imports as imports
            where imports.import_sha256 =
                f1rsai_historical_races.import_sha256
            and imports.active = true
        )
    );

create or replace function public.f1rsai_activate_history(
    target_sha256 text
)
returns jsonb
language plpgsql
security invoker
set search_path = ''
as $$
declare
    manifest public.f1rsai_history_imports%rowtype;

    race_count bigint;
    result_count bigint;
    lap_count bigint;
    pit_count bigint;

    earliest_season integer;
    latest_season integer;

    complete_catalog jsonb;
begin
    perform pg_catalog.pg_advisory_xact_lock(31207164);

    select *
    into strict manifest
    from public.f1rsai_history_imports
    where import_sha256 = target_sha256
    for update;

    select
        count(*),
        coalesce(sum(jsonb_array_length(session->'results')), 0),
        coalesce(sum(jsonb_array_length(session->'laps')), 0),
        coalesce(sum(jsonb_array_length(session->'pit_stops')), 0),
        min(season),
        max(season),
        coalesce(
            jsonb_agg(summary order by season desc, round_number),
            '[]'::jsonb
        )
    into
        race_count,
        result_count,
        lap_count,
        pit_count,
        earliest_season,
        latest_season,
        complete_catalog
    from public.f1rsai_historical_races
    where import_sha256 = target_sha256;

    if race_count <> manifest.expected_races
        or result_count <> manifest.expected_results
        or lap_count <> manifest.expected_laps
        or pit_count <> manifest.expected_pit_stops
    then
        raise exception 'Historical import count verification failed';
    end if;

    if race_count < 1000
        or earliest_season is distinct from 1950
        or latest_season < 2024
    then
        raise exception 'Historical archive coverage is incomplete';
    end if;

    if exists (
        select 1
        from pg_catalog.generate_series(
            earliest_season, latest_season
        ) as years(season_number)
        where not exists (
            select 1
            from public.f1rsai_historical_races as races
            where races.import_sha256 = target_sha256
            and races.season = years.season_number
        )
    ) then
        raise exception 'Historical archive contains a missing season';
    end if;

    if not exists (
        select 1
        from public.f1rsai_historical_races
        where import_sha256 = target_sha256
        and season = 2024
        and round_number = 4
        and lower(summary->>'event_name') like '%japanese%'
    ) then
        raise exception '2024 Japanese Grand Prix is missing';
    end if;

    update public.f1rsai_history_imports
    set active = false
    where active = true
    and import_sha256 <> target_sha256;

    update public.f1rsai_history_imports
    set
        active = true,
        activated_at = now(),
        catalog = complete_catalog
    where import_sha256 = target_sha256;

    return jsonb_build_object(
        'status', 'activated',
        'import_sha256', target_sha256,
        'races', race_count,
        'results', result_count,
        'laps', lap_count,
        'pit_stops', pit_count,
        'earliest_season', earliest_season,
        'latest_season', latest_season,
        'deployment_authorized', false
    );
end;
$$;

revoke all on function public.f1rsai_activate_history(text)
    from public, anon, authenticated;

grant execute on function public.f1rsai_activate_history(text)
    to service_role;

do $$
begin
    if not has_table_privilege(
        'anon',
        'public.f1rsai_historical_races',
        'SELECT'
    ) then
        raise exception 'Historical read permission is missing';
    end if;

    if has_table_privilege(
        'anon',
        'public.f1rsai_historical_races',
        'INSERT'
    ) or has_table_privilege(
        'anon',
        'public.f1rsai_historical_races',
        'UPDATE'
    ) or has_table_privilege(
        'anon',
        'public.f1rsai_historical_races',
        'DELETE'
    ) then
        raise exception 'Public historical write permission is unsafe';
    end if;

    if has_function_privilege(
        'anon',
        'public.f1rsai_activate_history(text)',
        'EXECUTE'
    ) then
        raise exception 'Public archive activation permission is unsafe';
    end if;
end;
$$;

commit;

select
    'F1-RSAI historical database initialized' as status,
    true as permission_checks_passed,
    (
        select count(*)
        from public.f1rsai_history_imports
        where active
    ) as active_imports;
