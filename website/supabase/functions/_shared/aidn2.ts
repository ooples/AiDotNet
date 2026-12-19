// Shared aidn2 (v2) token signer + CRL signer for the license edge functions.
//
// aidn2 grammar (must match src/Helpers/AsymmetricLicenseVerifier.cs in ooples/AiDotNet and the
// AiDotNet.Tensors verifier): aidn2.<base64url(claims_json)>.<base64url(ed25519_signature)>, where the
// Ed25519 signature is over the RAW UTF-8 bytes of claims_json. Claims mirror LicenseClaims:
//   { sub, tier, seats, iat, exp, kid, alg:"EdDSA", jti, caps[], mach?, scope? }
//
// The Ed25519 PRIVATE signing key never ships to clients — it lives ONLY here as the
// AIDOTNET_LICENSE_SIGNING_KEY_PKCS8 function secret (base64 PKCS#8). The matching PUBLIC key is embedded
// in the SDKs (as JWK OKP) so they can verify offline. Set the secret with:
//   supabase secrets set AIDOTNET_LICENSE_SIGNING_KEY_PKCS8=<base64 pkcs8> AIDOTNET_LICENSE_KID=<kid>

function b64urlEncode(bytes: Uint8Array): string {
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function b64ToBytes(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function importSigningKey(): Promise<CryptoKey> {
  const pkcs8B64 = Deno.env.get("AIDOTNET_LICENSE_SIGNING_KEY_PKCS8");
  if (!pkcs8B64) {
    throw new Error(
      "AIDOTNET_LICENSE_SIGNING_KEY_PKCS8 is not configured — cannot sign aidn2 tokens. " +
        "Set it (base64 PKCS#8 Ed25519 private key) as a function secret.",
    );
  }
  return await crypto.subtle.importKey(
    "pkcs8",
    b64ToBytes(pkcs8B64),
    { name: "Ed25519" },
    false,
    ["sign"],
  );
}

// Require an EXPLICIT signing-key id. A silent default (e.g. "prod-2026a") lets a rotated or
// mis-configured private key sign under the wrong kid, making every token/CRL it produces unverifiable
// against the embedded public key selected by that kid — fail loudly at sign time instead.
function getSigningKeyId(): string {
  const kid = Deno.env.get("AIDOTNET_LICENSE_KID");
  if (!kid || kid.trim().length === 0) {
    throw new Error(
      "AIDOTNET_LICENSE_KID is not configured — refusing to sign under a defaulted key id. " +
        "Set it to the kid whose PRIVATE key AIDOTNET_LICENSE_SIGNING_KEY_PKCS8 holds.",
    );
  }
  return kid.trim();
}

// Validate a validity period BEFORE it becomes a signed exp. NaN/zero/negative/fractional/excessive values
// would otherwise produce malformed or unsafe lifetimes — especially dangerous for CRLs, whose verification
// is fail-open (a broken CRL silently revokes nothing). Offline tokens are short by design, so cap at 30d.
function validateExpDays(expDays: number): void {
  if (!Number.isSafeInteger(expDays) || expDays < 1 || expDays > 30) {
    throw new Error(`Validity must be an integer number of days in [1, 30]; got ${expDays}.`);
  }
}

export interface Aidn2Claims {
  sub: string;
  tier: string;
  seats: number;
  caps: string[];
  /** Token id — revocation target (use the license row id). */
  jti: string;
  /** Validity in days. Keep short so a leaked offline token self-expires; the client re-validates online. */
  expDays: number;
  /** Optional machine-binding hash (node-lock). */
  mach?: string;
  /** Optional audience/scope binding (e.g. "ci"). */
  scope?: string;
}

/** Mints a signed aidn2 token. Field order mirrors LicenseClaims for readability (verification is
 *  order-agnostic — the signature is over the exact bytes emitted here). */
export async function signAidn2Token(c: Aidn2Claims): Promise<string> {
  validateExpDays(c.expDays);
  const now = Math.floor(Date.now() / 1000);
  return await signClaims(c, now, now + c.expDays * 86400);
}

/** Upper bound on an offline license file's lifetime: one year. Enterprise offline files are renewed
 *  annually (see /enterprise), so nothing longer is ever minted. */
export const OFFLINE_LICENSE_MAX_DAYS = 365;

export interface OfflineLicenseClaims {
  sub: string;
  tier: string;
  seats: number;
  caps: string[];
  /** Token id — the revocation target (the offline_license_issuances row id). */
  jti: string;
  /** Absolute expiry, unix seconds. Must be in the future and at most OFFLINE_LICENSE_MAX_DAYS away. */
  exp: number;
  /** Optional machine-binding hash (node-lock). Omitted only for a deliberately unbound file. */
  mach?: string;
  /** Per-license model-key secret (32 random bytes, base64url). The same for every file of a license, so
   *  models saved under one file open with its renewal. */
  mk?: string;
}

/** Mints the long-lived (≤ 1 year) aidn2 token inside an enterprise offline license file. Same grammar,
 *  key and claims as signAidn2Token; only the lifetime bound differs. Callers MUST record the issuance
 *  (jti) before releasing the token so it can be revoked through the CRL. */
export async function signOfflineLicenseToken(c: OfflineLicenseClaims, nowSeconds?: number): Promise<string> {
  const now = nowSeconds ?? Math.floor(Date.now() / 1000);
  validateOfflineExp(c.exp, now);
  return await signClaims(c, now, c.exp);
}

/** Validates an absolute offline-license expiry against [now + 1 day, now + OFFLINE_LICENSE_MAX_DAYS]. */
export function validateOfflineExp(exp: number, now: number): void {
  if (!Number.isSafeInteger(exp) || exp < now + 86400 || exp > now + OFFLINE_LICENSE_MAX_DAYS * 86400) {
    throw new Error(
      `Offline license expiry must be between 1 and ${OFFLINE_LICENSE_MAX_DAYS} days from now; got ${exp}.`,
    );
  }
}

async function signClaims(c: Omit<Aidn2Claims, "expDays">, iat: number, exp: number): Promise<string> {
  const kid = getSigningKeyId();
  const claims: Record<string, unknown> = {
    sub: c.sub,
    tier: c.tier,
    seats: c.seats,
    iat,
    exp,
    kid,
    alg: "EdDSA",
    jti: c.jti,
    caps: c.caps,
  };
  if (c.mach) claims.mach = c.mach;
  if (c.scope) claims.scope = c.scope;
  if ("mk" in c && typeof c.mk === "string") {
    if (!/^[A-Za-z0-9_-]{43}$/.test(c.mk)) throw new Error("Model-key secret must be 32 bytes of base64url.");
    claims.mk = c.mk;
  }

  const claimsBytes = new TextEncoder().encode(JSON.stringify(claims));
  const key = await importSigningKey();
  const sig = new Uint8Array(await crypto.subtle.sign({ name: "Ed25519" }, key, claimsBytes));
  return `aidn2.${b64urlEncode(claimsBytes)}.${b64urlEncode(sig)}`;
}

/** Signs a revocation list (CRL) envelope the SDK's LicenseRevocationProvider verifies:
 *  { kid, payload:base64url({iat,exp,rkids,rjti}), sig:base64url(ed25519 over payload) }. */
export async function signCrl(revokedJti: string[], revokedKids: string[], expDays: number, iat: number): Promise<string> {
  validateExpDays(expDays);
  return await signCrlEnvelope(revokedJti, revokedKids, expDays, iat);
}

/** Signs a long-lived CRL file (<= OFFLINE_LICENSE_MAX_DAYS) for air-gapped hosts, which load it through
 *  AIDOTNET_LICENSE_CRL_FILE because they never fetch the 1-day online list. Same envelope and key. A long
 *  lifetime is safe: revocation is additive, and the SDK unions every valid list it holds. */
export async function signOfflineCrl(revokedJti: string[], revokedKids: string[], expDays: number, iat: number): Promise<string> {
  if (!Number.isSafeInteger(expDays) || expDays < 1 || expDays > OFFLINE_LICENSE_MAX_DAYS) {
    throw new Error(`Validity must be an integer number of days in [1, ${OFFLINE_LICENSE_MAX_DAYS}]; got ${expDays}.`);
  }
  return await signCrlEnvelope(revokedJti, revokedKids, expDays, iat);
}

/** iat is the version of the revocation snapshot the list was built from (see _shared/revocations.ts), not the
 *  time of signing, so lists are ordered by the data they hold. */
async function signCrlEnvelope(revokedJti: string[], revokedKids: string[], expDays: number, iat: number): Promise<string> {
  if (!Number.isSafeInteger(iat) || iat <= 0) throw new Error(`CRL iat must be a positive whole number of seconds; got ${iat}.`);
  const kid = getSigningKeyId();
  const payload = { iat, exp: iat + expDays * 86400, rkids: revokedKids, rjti: revokedJti };
  const payloadBytes = new TextEncoder().encode(JSON.stringify(payload));
  const key = await importSigningKey();
  const sig = new Uint8Array(await crypto.subtle.sign({ name: "Ed25519" }, key, payloadBytes));
  return JSON.stringify({ kid, payload: b64urlEncode(payloadBytes), sig: b64urlEncode(sig) });
}

/** Maps a tier to its capability grants.
 *
 *  MUST stay byte-for-byte identical to the tier→capabilities CASE in the validate_license_key RPC
 *  (website/supabase/migrations/…_fix_validate_license_advisory_lock_uuid.sql) so an offline aidn2 token
 *  and an online validation of the same license grant the exact same capabilities — any drift means a
 *  customer's save works online but not offline (or vice-versa). If you extend a tier (e.g. add
 *  "model:encrypt" / "offline"), change BOTH places in one coordinated migration. */
export function capsForTier(tier: string): string[] {
  switch (tier) {
    case "professional":
    case "pro":
      return ["tensors:save", "tensors:load", "model:save", "model:load"];
    case "enterprise":
      return ["tensors:save", "tensors:load", "model:save", "model:load"];
    case "community":
    default:
      return ["tensors:load"];
  }
}
