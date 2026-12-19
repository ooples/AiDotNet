-- One consistent read of the revocation deny-list, versioned by the data it read.
--
-- get-revocations and the admin offline CRL export used to page through public.revocations over several
-- PostgREST requests and stamp the signed list with the edge function's clock at signing time. Two builds
-- running side by side could then sign in the opposite order to the one they read in: the list signed LATER
-- (higher iat, so the SDK prefers it) could be the one that read EARLIER and lack a revocation the other list
-- carries.
--
-- This function reads every revocation in a single statement and returns it with its version (iat). Builds are
-- serialised by a transaction advisory lock, and the version is taken after the lock and before the read, so a
-- build that takes the lock later has a later-or-equal iat AND a snapshot that includes everything an earlier
-- build read. Lists with equal iat are merged by the SDK. The result is one jsonb value, so PostgREST's max_rows
-- cap (which limits rows, not the size of a scalar) cannot truncate it.
create or replace function public.revocation_snapshot()
returns jsonb
-- plpgsql and volatile: each statement takes a fresh snapshot, so the read below sees every revocation
-- committed before the lock was granted.
language plpgsql
volatile
security definer
set search_path = public
as $$
declare
    v_iat bigint;
    v_rjti jsonb;
    v_rkids jsonb;
begin
    perform pg_advisory_xact_lock(hashtextextended('public.revocation_snapshot', 0));
    v_iat := floor(extract(epoch from clock_timestamp()))::bigint;

    select coalesce(jsonb_agg(j order by j), '[]'::jsonb) into v_rjti
      from (select distinct jti as j from public.revocations where jti is not null) t;
    select coalesce(jsonb_agg(k order by k), '[]'::jsonb) into v_rkids
      from (select distinct kid as k from public.revocations where kid is not null) t;

    return jsonb_build_object('iat', v_iat, 'rjti', v_rjti, 'rkids', v_rkids);
end;
$$;

revoke execute on function public.revocation_snapshot() from public, anon, authenticated;
grant execute on function public.revocation_snapshot() to service_role;
