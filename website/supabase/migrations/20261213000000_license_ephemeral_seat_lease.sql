-- Ephemeral seats (2026-12-13). The 7-day activation lease (20261111000000) still let CI exhaust a key: a Docker
-- container has no /etc/machine-id, so the SDK's machine id falls back to hostname|user|os, and a container's hostname
-- is its random id. Every CI container was a new machine holding a seat for 7 days, and one day of containerised CI
-- filled a 10-seat key ("maximum number of developer seats"), which can lock the owner's own machines out.
--
-- The SDK now reports seat_mode = 'ephemeral' from CI systems and from containers without a persistent machine id
-- (AIDOTNET_SEAT_MODE overrides the detection). An ephemeral activation holds its seat for
-- license_keys.ephemeral_activation_lease (default 2 hours, never longer than activation_lease) after its last
-- validation, instead of the full activation_lease. It still counts while in use - the SDK revalidates at least
-- hourly while it runs, which renews the lease - so concurrent use stays bounded by max_activations; the seat simply
-- frees itself soon after the container exits. The mode is stored per activation; the latest validation wins.
-- (The SDK also honours AIDOTNET_SEAT_ID, an explicit seat identity, so every container of one CI pipeline can share
-- a single seat. That needs no server change.)
--
-- Deploy order: this migration BEFORE the validate-license / issue-license functions that send p_seat_mode.
-- Idempotent: the columns and check are added if missing. The 5-argument function is replaced by a 6-argument one
-- whose new parameter defaults to null, so callers still passing 5 named arguments keep working; the old overload is
-- dropped first because leaving it would make a 5-argument call ambiguous.

alter table public.license_keys
    add column if not exists ephemeral_activation_lease interval not null default interval '2 hours';

do $$
begin
    if not exists (
        select 1 from pg_constraint
        where conname = 'license_keys_ephemeral_activation_lease_positive' and conrelid = 'public.license_keys'::regclass
    ) then
        alter table public.license_keys
            add constraint license_keys_ephemeral_activation_lease_positive check (ephemeral_activation_lease > interval '0');
    end if;
end;
$$;

comment on column public.license_keys.ephemeral_activation_lease is
    'How long an EPHEMERAL activation (CI job, throwaway container) holds a seat after its last validation. Capped at activation_lease.';

alter table public.license_activations
    add column if not exists is_ephemeral boolean not null default false;

comment on column public.license_activations.is_ephemeral is
    'True when the latest validation from this machine reported seat_mode=ephemeral; its seat lease is license_keys.ephemeral_activation_lease.';

drop function if exists public.validate_license_key(text, text, text, text, text);

create or replace function public.validate_license_key(
    p_license_key text,
    p_machine_id_hash text,
    p_hostname text default null,
    p_os_description text default null,
    p_package text default null,
    p_seat_mode text default null
)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
    v_license record;
    v_activation_count int;
    v_existing_activation record;
    v_capabilities jsonb;
    v_started timestamptz := clock_timestamp();
    v_now timestamptz;
    v_status_code int;
    v_response jsonb;
    v_endpoint constant text := 'validate_license_key';
    v_ephemeral boolean := lower(btrim(coalesce(p_seat_mode, ''))) = 'ephemeral';
    v_cutoff timestamptz;
    v_ephemeral_cutoff timestamptz;
begin
    select * into v_license from public.license_keys where license_key = p_license_key;
    if not found then
        return jsonb_build_object('valid', false, 'error', 'invalid_key', 'message', 'License key not found.');
    end if;

    -- Every lease decision for this key is serialized, and made on a time read AFTER the lock. Renewing before
    -- the lock let a machine pass the lease check just before expiry, stall, and renew after another machine had
    -- already taken the freed seat, leaving two leases on one seat. now() would not do even after the lock: it is
    -- the transaction's start time, so a request that waited here would judge leases by a clock from before it
    -- waited. One clock_timestamp() taken after the lock is used for every lease check and renewal below.
    -- bigint advisory lock, not the uuid overload that doesn't exist.
    perform pg_advisory_xact_lock(hashtextextended(v_license.id::text, 0));
    v_now := clock_timestamp();

    -- Status and expiry are judged after the lock, on a fresh read and the decision-time clock: a key revoked or
    -- expiring while this request waited must not be admitted on the state read before it waited.
    select * into v_license from public.license_keys where id = v_license.id;
    if v_license.status != 'active' then
        v_status_code := 403;
        v_response := jsonb_build_object('valid', false, 'error', 'license_' || v_license.status::text,
            'message', 'License is ' || v_license.status::text || '.');
        insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
        values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
        return v_response;
    end if;

    -- A persistent activation holds its seat for activation_lease after its last validation, an ephemeral one for
    -- ephemeral_activation_lease (never longer than activation_lease).
    v_cutoff := v_now - v_license.activation_lease;
    v_ephemeral_cutoff := v_now - least(v_license.ephemeral_activation_lease, v_license.activation_lease);

    if v_license.expires_at is not null and v_license.expires_at <= v_now then
        v_status_code := 403;
        v_response := jsonb_build_object('valid', false, 'error', 'license_expired', 'message', 'License has expired.');
        insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
        values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
        return v_response;
    end if;

    v_capabilities := case v_license.tier
        when 'community' then jsonb_build_array('tensors:load')
        when 'professional' then jsonb_build_array('tensors:save', 'tensors:load', 'model:save', 'model:load')
        when 'enterprise' then jsonb_build_array('tensors:save', 'tensors:load', 'model:save', 'model:load')
        else jsonb_build_array()
    end;

    select * into v_existing_activation from public.license_activations
    where license_key_id = v_license.id and machine_id_hash = p_machine_id_hash and is_active = true
      and last_seen_at >= case when is_ephemeral then v_ephemeral_cutoff else v_cutoff end;
    if found then
        -- Renewal re-checks the seat count: max_activations may have been lowered below the leases already held,
        -- and a renewal must not keep an over-limit seat alive (this machine is among the counted leases).
        select count(*) into v_activation_count from public.license_activations
        where license_key_id = v_license.id and is_active = true
          and last_seen_at >= case when is_ephemeral then v_ephemeral_cutoff else v_cutoff end;
        if v_activation_count > v_license.max_activations then
            v_status_code := 429;
            v_response := jsonb_build_object('valid', false, 'error', 'activation_limit',
                'message', 'Maximum activations (' || v_license.max_activations || ') exceeded. Deactivate a machine first.',
                'current_activations', v_activation_count, 'max_activations', v_license.max_activations);
            insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
            values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
            return v_response;
        end if;
        update public.license_activations
        set last_seen_at = v_now, hostname = coalesce(p_hostname, hostname),
            os_description = coalesce(p_os_description, os_description),
            last_seen_package = coalesce(p_package, last_seen_package),
            is_ephemeral = v_ephemeral
        where id = v_existing_activation.id;
        v_status_code := 200;
        v_response := jsonb_build_object('valid', true, 'tier', v_license.tier::text, 'capabilities', v_capabilities,
            'license_id', v_license.id, 'activation_id', v_existing_activation.id, 'message', 'License validated (existing activation).');
        insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
        values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
        return v_response;
    end if;

    -- Seats held: active activations whose lease is current. This machine's own row, if its lease lapsed, is
    -- not among them, so it re-activates exactly when a seat is free.
    select count(*) into v_activation_count from public.license_activations
    where license_key_id = v_license.id and is_active = true
      and last_seen_at >= case when is_ephemeral then v_ephemeral_cutoff else v_cutoff end;
    if v_activation_count >= v_license.max_activations then
        v_status_code := 429;
        v_response := jsonb_build_object('valid', false, 'error', 'activation_limit',
            'message', 'Maximum activations (' || v_license.max_activations || ') reached. Deactivate a machine first.',
            'current_activations', v_activation_count, 'max_activations', v_license.max_activations);
        insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
        values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
        return v_response;
    end if;

    -- A lapsed machine renews its own row (the partial unique index allows one active row per machine);
    -- a new one is inserted.
    update public.license_activations
    set last_seen_at = v_now, hostname = coalesce(p_hostname, hostname),
        os_description = coalesce(p_os_description, os_description),
        last_seen_package = coalesce(p_package, last_seen_package),
        is_ephemeral = v_ephemeral
    where license_key_id = v_license.id and machine_id_hash = p_machine_id_hash and is_active = true;
    if not found then
        insert into public.license_activations (license_key_id, machine_id_hash, hostname, os_description, last_seen_package, last_seen_at, is_ephemeral)
        values (v_license.id, p_machine_id_hash, p_hostname, p_os_description, p_package, v_now, v_ephemeral);
    end if;
    v_status_code := 200;
    v_response := jsonb_build_object('valid', true, 'tier', v_license.tier::text, 'capabilities', v_capabilities,
        'license_id', v_license.id, 'message', 'License validated and activated on this machine.');
    insert into public.api_usage (user_id, endpoint, status_code, latency_ms)
    values (v_license.user_id, v_endpoint, v_status_code, extract(milliseconds from clock_timestamp() - v_started)::int);
    return v_response;
end;
$$;

revoke execute on function public.validate_license_key(text, text, text, text, text, text) from public;
revoke execute on function public.validate_license_key(text, text, text, text, text, text) from anon;
grant execute on function public.validate_license_key(text, text, text, text, text, text) to service_role;
