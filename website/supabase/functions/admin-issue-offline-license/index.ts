import { serve as serveHttp } from "https://deno.land/std@0.177.0/http/server.ts";
import { withCors } from "../_shared/cors.ts";
const serve = (handler: (req: Request) => Response | Promise<Response>) => serveHttp(withCors(handler));
import { createClient } from "https://esm.sh/@supabase/supabase-js@2.39.3";
import { capsForTier, OFFLINE_LICENSE_MAX_DAYS, signOfflineCrl, signOfflineLicenseToken } from "../_shared/aidn2.ts";
import { loadRevocationSnapshot } from "../_shared/revocations.ts";

// Admin-only endpoint that issues an enterprise OFFLINE license file: a long-lived (<= 1 year) aidn2
// token the SDK verifies with no network access (air-gapped hosts). Used by the "offline file" action on
// /admin/licenses.
//
// Authorization model (identical to admin-resend-license-email):
//   1. Caller must present a valid Supabase JWT in the Authorization header.
//   2. The corresponding profile must satisfy public.is_admin() — same
//      function the existing /admin/* RLS policies key off.
//
// Actions (field "action", default "issue"):
//   issue:      { license_id, expires_in_days?: 1..365 (default 365), machine_id_hash?: 64 hex, allow_unbound?: true }
//               -> { success, issuance_id, expires_at, machine_bound, file_name, license_file }
//   revoke:     { issuance_id, reason? } -> { success }   (puts that one file on the CRL)
//   export_crl: { expires_in_days?: 1..365 (default 90) } -> { success, file_name, crl_file }
//               A signed revocation list for air-gapped hosts (AIDOTNET_LICENSE_CRL_FILE); they never fetch
//               the 1-day online list. Re-export and redeploy it whenever a file is revoked.
//
// Rules:
//   * The license must be an active, enterprise-tier AiDotNet license (re-checked under a row lock by
//     record_offline_license_issuance, so a concurrent revoke can't slip past).
//   * A file is node-locked to machine_id_hash (the value AiDotNetLicenseKey.GetMachineIdHash() prints on
//     the target host). An UNBOUND file is a bearer credential valid on any machine until it expires, so it
//     is only issued when the caller sets allow_unbound: true explicitly.
//   * The token's jti is a fresh issuance id, recorded (with a SHA-256 of the token, never the token) BEFORE
//     the token is returned. If recording fails the token is discarded, so every file in existence is
//     revocable through the CRL.
//   * The token is never logged. Error logs carry only database/signing errors, which never contain it.

const ALLOWED_ORIGIN = Deno.env.get("ALLOWED_ORIGIN") ?? "https://www.aidotnet.dev";
const corsHeaders = {
  "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
  "Access-Control-Allow-Headers": "authorization, x-client-info, apikey, content-type",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};

const MACHINE_ID_HASH = /^[0-9a-f]{64}$/;
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const DAY_SECONDS = 86400;

serve(async (req: Request) => {
  if (req.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders });
  }
  if (req.method !== "POST") {
    return json({ success: false, error: "method_not_allowed" }, 405);
  }

  const authHeader = req.headers.get("Authorization");
  if (!authHeader) {
    return json({ success: false, error: "unauthorized", message: "Authentication required." }, 401);
  }

  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  const supabaseAnonKey = Deno.env.get("SUPABASE_ANON_KEY");
  const supabaseServiceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY");
  if (!supabaseUrl || !supabaseAnonKey || !supabaseServiceKey) {
    console.error("admin-issue-offline-license: missing supabase env (URL / ANON_KEY / SERVICE_ROLE_KEY)");
    return json({ success: false, error: "server_configuration_error" }, 500);
  }

  // User-scoped client to verify the caller's identity. We use the same
  // is_admin() SQL function that gates the RLS policies on /admin/* tables;
  // running it as the user (not service-role) means an attacker who steals
  // a non-admin JWT cannot bypass the check by hitting this endpoint.
  const userClient = createClient(supabaseUrl, supabaseAnonKey, {
    global: { headers: { Authorization: authHeader } },
  });

  // Pass the token explicitly. esm.sh resolves supabase-js@2.39.3's auth dependency to the
  // latest gotrue-js, whose argument-less getUser() returns AuthSessionMissingError without a
  // stored session unless the client sets hasCustomAuthorizationHeader, which 2.39.3 never does.
  const jwt = authHeader.replace(/^Bearer\s+/i, "");
  const { data: { user }, error: authError } = await userClient.auth.getUser(jwt);
  if (authError || !user) {
    return json({ success: false, error: "unauthorized", message: "Invalid or expired session." }, 401);
  }

  const { data: isAdminResult, error: isAdminError } = await userClient.rpc("is_admin");
  if (isAdminError) {
    console.error("admin-issue-offline-license: is_admin() rpc failed:", isAdminError);
    return json({ success: false, error: "authorization_check_failed" }, 500);
  }
  if (!isAdminResult) {
    return json({ success: false, error: "forbidden", message: "Admin role required." }, 403);
  }

  let body: unknown;
  try {
    body = await req.json();
  } catch {
    return json({ success: false, error: "invalid_json" }, 400);
  }
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return json({ success: false, error: "invalid_body", message: "Request body must be a JSON object." }, 400);
  }
  const input = body as {
    action?: unknown;
    license_id?: unknown;
    expires_in_days?: unknown;
    machine_id_hash?: unknown;
    allow_unbound?: unknown;
    issuance_id?: unknown;
    reason?: unknown;
  };

  // Service-role client for the cross-user license lookup. The is_admin()
  // gate above is what authorizes this; service-role here just bypasses
  // the per-user RLS so the row read works.
  const serviceClient = createClient(supabaseUrl, supabaseServiceKey);

  const action = input.action ?? "issue";
  if (action === "revoke") return await revokeIssuance(serviceClient, input.issuance_id, input.reason);
  if (action === "export_crl") return await exportCrl(serviceClient, input.expires_in_days);
  if (action !== "issue") {
    return json({ success: false, error: "invalid_action", message: "action must be issue, revoke or export_crl." }, 400);
  }

  if (typeof input.license_id !== "string" || !UUID.test(input.license_id.trim())) {
    return json({ success: false, error: "invalid_license_id", message: "license_id must be a license UUID." }, 400);
  }
  const licenseId = input.license_id.trim().toLowerCase();

  let days = OFFLINE_LICENSE_MAX_DAYS;
  if (input.expires_in_days !== undefined && input.expires_in_days !== null) {
    const d = input.expires_in_days;
    if (typeof d !== "number" || !Number.isSafeInteger(d) || d < 1 || d > OFFLINE_LICENSE_MAX_DAYS) {
      return json({
        success: false,
        error: "invalid_expiry",
        message: `expires_in_days must be a whole number of days from 1 to ${OFFLINE_LICENSE_MAX_DAYS}.`,
      }, 400);
    }
    days = d;
  }

  let machineIdHash: string | null = null;
  if (input.machine_id_hash !== undefined && input.machine_id_hash !== null) {
    if (typeof input.machine_id_hash !== "string") {
      return json({ success: false, error: "invalid_machine_id_hash", message: "machine_id_hash must be a string." }, 400);
    }
    const trimmed = input.machine_id_hash.trim().toLowerCase();
    if (trimmed.length > 0) {
      if (!MACHINE_ID_HASH.test(trimmed)) {
        return json({
          success: false,
          error: "invalid_machine_id_hash",
          message: "machine_id_hash must be the 64-character hex value AiDotNetLicenseKey.GetMachineIdHash() prints on the target host.",
        }, 400);
      }
      machineIdHash = trimmed;
    }
  }
  if (input.allow_unbound !== undefined && typeof input.allow_unbound !== "boolean") {
    return json({ success: false, error: "invalid_allow_unbound", message: "allow_unbound must be a boolean." }, 400);
  }
  if (machineIdHash === null && input.allow_unbound !== true) {
    return json({
      success: false,
      error: "machine_binding_required",
      message: "Supply the target host's machine_id_hash. An unbound file works on any machine until it expires; "
        + "issue one only for an air-gapped host whose id cannot be read, and only with allow_unbound: true.",
    }, 400);
  }
  if (machineIdHash !== null && input.allow_unbound === true) {
    return json({
      success: false,
      error: "conflicting_binding",
      message: "Supply either machine_id_hash or allow_unbound: true, not both.",
    }, 400);
  }

  const { data: license, error: licenseError } = await serviceClient
    .from("license_keys")
    .select("id, product, tier, status, expires_at")
    .eq("id", licenseId)
    .maybeSingle();
  if (licenseError) {
    console.error("admin-issue-offline-license: license lookup failed:", licenseError);
    return json({ success: false, error: "license_lookup_failed" }, 500);
  }
  if (!license) {
    return json({ success: false, error: "license_not_found" }, 404);
  }
  const refusal = refuseLicense(license);
  if (refusal) {
    return json({ success: false, error: refusal.error, message: refusal.message }, 409);
  }

  const now = Math.floor(Date.now() / 1000);
  let exp = now + days * DAY_SECONDS;
  let clampedToLicenseExpiry = false;
  if (license.expires_at) {
    const licenseExp = Math.floor(Date.parse(license.expires_at) / 1000);
    if (!Number.isFinite(licenseExp)) {
      console.error(`admin-issue-offline-license: license ${license.id} has an unparseable expires_at.`);
      return json({ success: false, error: "license_expiry_invalid" }, 500);
    }
    // An offline file never outlives the license it was cut from.
    if (licenseExp < exp) {
      exp = licenseExp;
      clampedToLicenseExpiry = true;
    }
    if (exp < now + DAY_SECONDS) {
      return json({
        success: false,
        error: "license_expiring",
        message: "The license expires within a day. Extend the license before issuing an offline file.",
      }, 409);
    }
  }

  // The license's model-key secret: created on its first offline file, then reused by every renewal.
  const candidate = b64url(crypto.getRandomValues(new Uint8Array(32)));
  const { data: modelKey, error: modelKeyError } = await serviceClient.rpc("offline_license_model_key", {
    p_license_key_id: license.id,
    p_candidate: candidate,
  });
  if (modelKeyError || typeof modelKey !== "string" || !/^[A-Za-z0-9_-]{43}$/.test(modelKey)) {
    console.error("admin-issue-offline-license: model-key lookup failed:", modelKeyError ?? "unexpected value");
    return json({ success: false, error: "issuance_record_failed" }, 500);
  }

  const issuanceId = crypto.randomUUID();
  let token: string;
  try {
    token = await signOfflineLicenseToken({
      sub: license.id,
      tier: "enterprise",
      seats: 1,
      caps: [...capsForTier("enterprise"), "offline"],
      jti: issuanceId,
      exp,
      mach: machineIdHash ?? undefined,
      mk: modelKey,
    }, now);
  } catch (e) {
    console.error("admin-issue-offline-license: signing failed:", e instanceof Error ? e.message : String(e));
    return json({
      success: false,
      error: "signing_unavailable",
      message: "Offline license signing is not configured on the server.",
    }, 503);
  }

  const kid = kidOf(token);
  const tokenSha256 = await sha256Hex(token);
  const expiresAtIso = new Date(exp * 1000).toISOString();

  const { error: recordError } = await serviceClient.rpc("record_offline_license_issuance", {
    p_id: issuanceId,
    p_license_key_id: license.id,
    p_issued_by: user.id,
    p_expires_at: expiresAtIso,
    p_machine_id_hash: machineIdHash,
    p_kid: kid,
    p_token_sha256: tokenSha256,
  });
  if (recordError) {
    // The token is discarded: an unrecorded file could not be revoked.
    const code = typeof recordError.message === "string" ? recordError.message : "";
    if (code === "offline_seat_limit") {
      return json({
        success: false,
        error: code,
        message: "Every seat on this license is in use: online activations and live offline files share "
          + "max_activations. Revoke a file (action: revoke, with the Issuance id from the file header), "
          + "deactivate a machine, or raise max_activations.",
      }, 409);
    }
    if (/^(license_not_(found|aidotnet|enterprise|active)|offline_expiry_(out_of_range|after_license))$/.test(code)) {
      return json({
        success: false,
        error: code,
        message: "The license changed while the file was being issued. Reload and try again.",
      }, 409);
    }
    console.error("admin-issue-offline-license: recording the issuance failed:", recordError);
    return json({ success: false, error: "issuance_record_failed" }, 500);
  }

  return json({
    success: true,
    issuance_id: issuanceId,
    license_id: license.id,
    expires_at: expiresAtIso,
    clamped_to_license_expiry: clampedToLicenseExpiry,
    machine_bound: machineIdHash !== null,
    file_name: `aidotnet-license-${license.id}.lic`,
    license_file: buildLicenseFile(token, license.id, issuanceId, expiresAtIso, machineIdHash),
  }, 200);
});

// deno-lint-ignore no-explicit-any
async function revokeIssuance(serviceClient: any, rawId: unknown, rawReason: unknown): Promise<Response> {
  if (typeof rawId !== "string" || !UUID.test(rawId.trim())) {
    return json({ success: false, error: "invalid_issuance_id", message: "issuance_id must be the Issuance UUID from the file header." }, 400);
  }
  if (rawReason !== undefined && rawReason !== null && typeof rawReason !== "string") {
    return json({ success: false, error: "invalid_reason", message: "reason must be a string." }, 400);
  }
  const reason = typeof rawReason === "string" && rawReason.trim().length > 0 ? rawReason.trim().slice(0, 500) : null;
  const { error } = await serviceClient.rpc("revoke_offline_license_issuance", {
    p_id: rawId.trim().toLowerCase(),
    p_reason: reason,
  });
  if (error) {
    if (error.message === "offline_license_not_found") {
      return json({ success: false, error: "offline_license_not_found" }, 404);
    }
    console.error("admin-issue-offline-license: revoking an issuance failed:", error);
    return json({ success: false, error: "revoke_failed" }, 500);
  }
  return json({
    success: true,
    message: "Offline license file revoked. A connected host refuses it once it has refreshed its revocation list "
      + "(it tries daily; a failed refresh delays this). For air-gapped hosts, export a new revocation list and deploy it.",
  }, 200);
}

const DEFAULT_CRL_EXPORT_DAYS = 90;
// Must equal LicenseRevocationProvider.MaxCrlFileBytes in the SDK.
const MAX_CRL_FILE_BYTES = 16 * 1024 * 1024;

// deno-lint-ignore no-explicit-any
async function exportCrl(serviceClient: any, rawDays: unknown): Promise<Response> {
  let days = DEFAULT_CRL_EXPORT_DAYS;
  if (rawDays !== undefined && rawDays !== null) {
    if (typeof rawDays !== "number" || !Number.isSafeInteger(rawDays) || rawDays < 1 || rawDays > OFFLINE_LICENSE_MAX_DAYS) {
      return json({
        success: false,
        error: "invalid_expiry",
        message: `expires_in_days must be a whole number of days from 1 to ${OFFLINE_LICENSE_MAX_DAYS}.`,
      }, 400);
    }
    days = rawDays;
  }
  const { snapshot, error } = await loadRevocationSnapshot(serviceClient);
  if (error || !snapshot) {
    console.error("admin-issue-offline-license: revocations query failed:", error);
    return json({ success: false, error: "revocations_lookup_failed" }, 500);
  }
  const { rjti, rkids } = snapshot;
  let crl: string;
  try {
    crl = await signOfflineCrl(rjti, rkids, days, snapshot.iat);
  } catch (e) {
    console.error("admin-issue-offline-license: CRL signing failed:", e instanceof Error ? e.message : String(e));
    return json({ success: false, error: "signing_unavailable" }, 503);
  }
  // The SDK ignores a revocation list file larger than this (LicenseRevocationProvider.MaxCrlFileBytes), so a
  // larger export would silently apply none of its revocations on the air-gapped host.
  if (new TextEncoder().encode(crl).length > MAX_CRL_FILE_BYTES) {
    return json({
      success: false,
      error: "crl_too_large",
      message: "The revocation history is too large for an offline revocation list file (over 16 MiB), "
        + "which the SDK would ignore. No file was produced.",
    }, 422);
  }
  const stamp = new Date().toISOString().slice(0, 10);
  return json({
    success: true,
    revoked_tokens: rjti.length,
    revoked_keys: rkids.length,
    file_name: `aidotnet-revocations-${stamp}.json`,
    crl_file: crl,
  }, 200);
}

function refuseLicense(license: { product: string; tier: string; status: string }):
  { error: string; message: string } | null {
  if (license.product !== "aidotnet") {
    return { error: "license_not_aidotnet", message: "Offline license files are only issued for AiDotNet licenses." };
  }
  if (license.tier !== "enterprise") {
    return { error: "license_not_enterprise", message: "Offline license files are an Enterprise feature." };
  }
  if (license.status !== "active") {
    return {
      error: "license_not_active",
      message: `Only active licenses can receive an offline file. Current status: ${license.status}.`,
    };
  }
  return null;
}

/** The signing kid, read back from the token's claims so the audit row records exactly what was signed. */
function kidOf(token: string): string {
  const claimsB64 = token.split(".")[1] ?? "";
  const padded = claimsB64.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((claimsB64.length + 3) % 4);
  const claims = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(padded), (c) => c.charCodeAt(0))));
  return String(claims.kid);
}

function b64url(bytes: Uint8Array): string {
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

async function sha256Hex(text: string): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
  return Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** The downloadable file: '#' comment lines (the SDK's license-file reader skips them) and the token. */
function buildLicenseFile(
  token: string,
  licenseId: string,
  issuanceId: string,
  expiresAtIso: string,
  machineIdHash: string | null,
): string {
  return [
    "# AiDotNet Enterprise offline license file",
    `# License: ${licenseId}`,
    `# Issuance: ${issuanceId}`,
    `# Expires: ${expiresAtIso}`,
    machineIdHash
      ? `# Bound to machine: ${machineIdHash}`
      : "# Bound to machine: none (valid on any machine; keep this file secret)",
    "# Install: save as ~/.aidotnet/license.key, or set AIDOTNET_LICENSE_FILE to this file's path.",
    "# The line below is the signed license (aidn2: Ed25519 signature over JSON claims). Do not edit it.",
    token,
    "",
  ].join("\n");
}

function json(body: unknown, status: number): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}
