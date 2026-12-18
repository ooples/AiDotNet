// Shared reader for public.revocations, used by get-revocations and the admin offline-license export.

// PostgREST caps every response at the project's max_rows (1000 in supabase/config.toml, but a deployed
// project can be configured lower), so a single select would silently drop revocations past that and the
// signed CRL would re-enable those tokens. Page through the table in a stable order, advancing by the rows
// actually returned, until a page comes back empty. Rows are only ever inserted, so a row added while paging
// is at worst missing from this CRL and present in the next one.
export const REVOCATION_PAGE_SIZE = 1000;

// deno-lint-ignore no-explicit-any
export async function loadAllRevocations(supabase: any): Promise<{ rows: { jti: string | null; kid: string | null }[]; error: unknown }> {
  const rows: { jti: string | null; kid: string | null }[] = [];
  for (let from = 0; ;) {
    const { data, error } = await supabase
      .from("revocations")
      .select("id, jti, kid")
      .order("id", { ascending: true })
      .range(from, from + REVOCATION_PAGE_SIZE - 1);
    if (error) return { rows: [], error };
    const page = (data ?? []) as { jti: string | null; kid: string | null }[];
    if (page.length === 0) return { rows, error: null };
    rows.push(...page);
    from += page.length;
  }
}
