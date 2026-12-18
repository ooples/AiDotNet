-- Offline license files share the seat count (2026-12-18). An enterprise license's max_activations now bounds
-- online activation leases and live offline license files (20261218000000) together, via
-- public.license_seats_in_use: a machine is one seat whether it validates online, holds a bound offline file, or
-- both; each unbound offline file is one more seat. Before this, a license with N seats could run N machines
-- online AND N more from offline files.
--
-- Only the two seat-count queries change, and only for enterprise keys; everything else is copied verbatim from
-- 20261213000000, except that the post-lock re-read now also matches the key and handles a vanished row. Offline files exist only for enterprise licenses (a tier change revokes them), so every other
-- tier keeps the original activation-only count and its latency. Measured locally (PostgreSQL 17, pgbench, one
-- client, async commit, renewal of an existing activation, 5 activations + 3 live files): enterprise renewals
-- went from about 1.3 ms to 1.8 ms per call (median of three 20 s runs each); other tiers are unchanged.
-- Deploy order: after 20261218000000 (which creates license_seats_in_use). Same signature, so no caller changes.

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
    -- Re-read by id AND key: a license deleted, or whose key was rotated, while this request waited is
    -- refused as an unknown key rather than erroring or admitting the old key.
    select * into v_license from public.license_keys where id = v_license.id and license_key = p_license_key;
    if not found then
        return jsonb_build_object('valid', false, 'error', 'invalid_key', 'message', 'License key not found.');
    end if;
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
        -- Renewal re-checks the seat count: max_activations may have been lowered below the seats already held,
        -- and a renewal must not keep an over-limit seat alive (this machine is among the counted leases).
        -- Seats include live enterprise offline files (license_seats_in_use).
        if v_license.tier = 'enterprise' then
            v_activation_count := public.license_seats_in_use(
                v_license.id, v_cutoff, v_ephemeral_cutoff, v_now, p_machine_id_hash);
        else
            select count(*) into v_activation_count from public.license_activations
            where license_key_id = v_license.id and is_active = true
              and last_seen_at >= case when is_ephemeral then v_ephemeral_cutoff else v_cutoff end;
        end if;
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

    -- Seats held: active activations whose lease is current, plus live offline files on other machines (a file
    -- for THIS machine is the seat it is taking now, so it is not counted twice). This machine's own row, if its
    -- lease lapsed, is not among them, so it re-activates exactly when a seat is free.
    if v_license.tier = 'enterprise' then
        v_activation_count := public.license_seats_in_use(
            v_license.id, v_cutoff, v_ephemeral_cutoff, v_now, p_machine_id_hash);
    else
        select count(*) into v_activation_count from public.license_activations
        where license_key_id = v_license.id and is_active = true
          and last_seen_at >= case when is_ephemeral then v_ephemeral_cutoff else v_cutoff end;
    end if;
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
