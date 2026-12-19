// Shared reader for the revocation deny-list, used by get-revocations and the admin offline CRL export.

// The list is read by the revocation_snapshot() RPC in one consistent database read, which also returns the
// list's version (iat). Signing with that iat, rather than the time of signing, orders lists by the data
// they hold: of two lists, the one with the higher iat read later and carries every revocation the other
// carries, so the SDK's newest-list-wins rule never drops a revocation (equal iats are merged by the SDK).
// The result is a single jsonb value, so PostgREST's max_rows cap cannot truncate it.
export interface RevocationSnapshot {
  iat: number;
  rjti: string[];
  rkids: string[];
}

function isStringArray(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((x) => typeof x === "string" && x.length > 0);
}

// deno-lint-ignore no-explicit-any
export async function loadRevocationSnapshot(supabase: any): Promise<{ snapshot: RevocationSnapshot | null; error: unknown }> {
  const { data, error } = await supabase.rpc("revocation_snapshot");
  if (error) return { snapshot: null, error };
  if (
    data === null || typeof data !== "object" ||
    !Number.isSafeInteger(data.iat) || data.iat <= 0 ||
    !isStringArray(data.rjti) || !isStringArray(data.rkids)
  ) {
    return { snapshot: null, error: new Error("revocation_snapshot returned an unexpected value") };
  }
  return { snapshot: { iat: data.iat, rjti: data.rjti, rkids: data.rkids }, error: null };
}
