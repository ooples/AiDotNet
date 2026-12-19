using AiDotNet.Enums;
using AiDotNet.Models;
using Org.BouncyCastle.Crypto.Parameters;
using Org.BouncyCastle.Crypto.Signers;

namespace AiDotNet.Helpers;

/// <summary>
/// Verifies <c>aidn2.</c> asymmetric license tokens against the embedded PUBLIC signing key(s).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This is the security core of the new licensing scheme. A token looks
/// like <c>aidn2.&lt;claims&gt;.&lt;signature&gt;</c>. We recompute nothing secret — we only check that
/// the signature was produced by the holder of the private key (which lives on the server and never
/// ships). Because verification uses a <b>public</b> key, an attacker who extracts it from the DLL
/// still cannot forge a valid token. This is strictly stronger than the old symmetric HMAC scheme,
/// where the same secret had to ship in every DLL and could be used to mint unlimited fake keys.</para>
///
/// <para><b>Primitive:</b> Ed25519 (EdDSA over Curve25519, RFC 8032) — the modern, security-forward
/// signature standard: fast, 32-byte public keys, 64-byte signatures, deterministic (no per-signature
/// randomness to leak), side-channel-resistant by construction, and free of the RSA
/// padding/parameter-oracle class of pitfalls. .NET's <c>System.Security.Cryptography</c> ships no
/// Ed25519 type on ANY target framework (net471/net8/net10), so verification uses the well-audited
/// <c>BouncyCastle.Cryptography</c> library, which provides Ed25519 uniformly across all three.</para>
///
/// <para><b>Token grammar:</b> <c>aidn2.&lt;base64url(claims_json)&gt;.&lt;base64url(signature)&gt;</c>
/// where the signature is computed over the raw UTF-8 bytes of <c>claims_json</c> (i.e. the exact
/// bytes obtained by base64url-decoding the middle segment). Claims carry <c>alg:"EdDSA"</c>.</para>
/// </remarks>
internal static class AsymmetricLicenseVerifier
{
    /// <summary>The token version prefix for asymmetric (public-key-signed) licenses.</summary>
    internal const string Prefix = "aidn2";

    /// <summary>The signature algorithm this verifier implements. Tokens must declare this (or omit alg).</summary>
    internal const string Algorithm = "EdDSA";

    /// <summary>Ed25519 signatures are exactly 64 bytes.</summary>
    private const int Ed25519SignatureSize = 64;

    /// <summary>
    /// Upper bound for a Unix-seconds <c>exp</c> claim (9999-12-31T23:59:59Z), the max
    /// <see cref="DateTimeOffset"/> can represent. Values outside (0, MaxUnixSeconds] are rejected
    /// up front so <see cref="DateTimeOffset.FromUnixTimeSeconds"/> can never throw.
    /// </summary>
    private const long MaxUnixSeconds = 253402300799L;

    /// <summary>
    /// Allowed clock skew when checking expiry, so a token that is a few seconds past <c>exp</c>
    /// due to clock drift between the signing server and the client is not spuriously rejected.
    /// Kept small — expiry is the primary bound on offline use.
    /// </summary>
    // Tokens are accepted until exp + ClockSkew; a recorded denial is kept at least that long.
    internal static readonly TimeSpan ClockSkew = TimeSpan.FromMinutes(5);

    /// <summary>
    /// Returns true if <paramref name="key"/> is in the asymmetric token shape:
    /// <c>aidn2.&lt;base64url&gt;.&lt;base64url&gt;</c>. Does NOT verify the signature — this is a
    /// cheap structural check used for routing (see <see cref="LicenseValidator"/>).
    /// </summary>
    internal static bool IsAsymmetricKeyFormat(string? key)
    {
        if (key is null) return false;
        var parts = key.Split('.');
        if (parts.Length != 3 || parts[0] != Prefix || parts[1].Length == 0 || parts[2].Length == 0)
        {
            return false;
        }

        for (int i = 0; i < parts[1].Length; i++)
        {
            if (!IsBase64UrlChar(parts[1][i])) return false;
        }

        for (int i = 0; i < parts[2].Length; i++)
        {
            if (!IsBase64UrlChar(parts[2][i])) return false;
        }

        return true;
    }

    private static bool IsBase64UrlChar(char c)
    {
        return (c >= 'A' && c <= 'Z')
            || (c >= 'a' && c <= 'z')
            || (c >= '0' && c <= '9')
            || c == '-'
            || c == '_';
    }

    /// <summary>
    /// Cheaply decodes the <c>kid</c> claim from an <c>aidn2.</c> token WITHOUT verifying the signature.
    /// Used only for routing (to decide whether this build embeds the matching public key). It never
    /// grants a license — <see cref="Verify"/> remains the sole path that can return
    /// <see cref="LicenseKeyStatus.Active"/>. Returns false on any malformed input or absent kid.
    /// </summary>
    /// <summary>
    /// True when <paramref name="key"/> claims to be an aidn2 token: it starts with <c>aidn2.</c> after trimming,
    /// whether or not the rest is well formed. Such a key is a self-contained credential and is only ever
    /// verified locally; a malformed one is rejected locally, never sent to a server.
    /// </summary>
    internal static bool LooksLikeToken(string? key) =>
        key is not null && key.Trim().StartsWith(Prefix + ".", StringComparison.Ordinal);

    internal static bool TryGetKid(string? key, out string kid)
    {
        kid = string.Empty;
        if (!IsAsymmetricKeyFormat(key)) return false;

        // key is non-null and 3 parts here (IsAsymmetricKeyFormat guaranteed it).
        var parts = (key ?? throw new InvalidOperationException("key is null where it is required.")).Split('.');
        try
        {
            byte[] claimsBytes = Base64UrlHelper.Decode(parts[1]);
            if (claimsBytes.Length == 0) return false;
            string claimsJson = System.Text.Encoding.UTF8.GetString(claimsBytes);
            LicenseClaims? claims = LicenseClaims.TryParse(claimsJson);
            string? parsedKid = claims?.Kid;
            if (parsedKid is null || parsedKid.Length == 0) return false;
            kid = parsedKid;
            return true;
        }
        catch (Exception ex) when (ex is FormatException or ArgumentException)
        {
            return false;
        }
    }

    /// <summary>
    /// Checks an aidn2 token's structure, algorithm and Ed25519 signature against the embedded public key
    /// selected by its kid, and returns the signed claims. It does NOT check expiry, revocation, machine or
    /// scope bindings: callers that grant a license must use <see cref="Verify"/>.
    /// </summary>
    internal static bool TryVerifySignature(string? key, out LicenseClaims claims, out string error)
    {
        if (key is null || string.IsNullOrWhiteSpace(key))
        {
            return Fail(out claims, out error, "License key is empty or missing.");
        }

        var parts = key.Split('.');
        if (parts.Length != 3 || parts[0] != Prefix)
        {
            return Fail(out claims, out error, "License token is not a valid aidn2 token.");
        }

        byte[] claimsBytes;
        byte[] signature;
        try
        {
            claimsBytes = Base64UrlHelper.Decode(parts[1]);
            signature = Base64UrlHelper.Decode(parts[2]);
        }
        catch (FormatException)
        {
            return Fail(out claims, out error, "License token encoding is malformed.");
        }

        // Canonical encoding only: unpadded base64url that re-encodes to exactly the same text. Otherwise the
        // same signed claims would have many spellings (padding, non-zero trailing bits), so anything keyed by
        // the token text could be sidestepped by re-spelling it.
        if (!string.Equals(Base64UrlHelper.Encode(claimsBytes), parts[1], StringComparison.Ordinal) ||
            !string.Equals(Base64UrlHelper.Encode(signature), parts[2], StringComparison.Ordinal))
        {
            return Fail(out claims, out error, "License token encoding is not canonical base64url.");
        }

        if (claimsBytes.Length == 0 || signature.Length == 0)
        {
            return Fail(out claims, out error, "License token is missing claims or signature.");
        }

        if (signature.Length != Ed25519SignatureSize)
        {
            return Fail(out claims, out error, "License signature is not a valid Ed25519 signature.");
        }

        string claimsJson;
        try
        {
            claimsJson = System.Text.Encoding.UTF8.GetString(claimsBytes);
        }
        catch (ArgumentException)
        {
            return Fail(out claims, out error, "License token claims are not valid UTF-8.");
        }

        LicenseClaims? parsed = LicenseClaims.TryParse(claimsJson);
        if (parsed is null)
        {
            return Fail(out claims, out error, "License token claims are malformed.");
        }

        // Reject a token that declares a signature algorithm this verifier does not implement, so a
        // future primitive can never be silently treated as Ed25519. A missing alg is tolerated
        // (implicitly EdDSA for aidn2), but a present, mismatched alg fails closed.
        if (parsed.Alg is not null && parsed.Alg.Length > 0 &&
            !string.Equals(parsed.Alg, Algorithm, StringComparison.Ordinal))
        {
            return Fail(out claims, out error, "License token declares unsupported signature algorithm '" + parsed.Alg + "'.");
        }

        string? kid = parsed.Kid;
        if (kid is null || kid.Length == 0)
        {
            return Fail(out claims, out error, "License token does not name a signing key (kid).");
        }

        // A build that embeds no public key CANNOT verify a signature. It must NOT trust the token —
        // fail closed exactly like the HMAC path does when the build key is absent.
        if (!LicensePublicKeyProvider.TryGetPublicKey(kid, out byte[] publicKey))
        {
            return Fail(out claims, out error,
                "This build cannot verify the license signature: no embedded public key matches the " +
                "token's key id (kid='" + kid + "'). Use an official build, or online validation.");
        }

        bool signatureValid;
        try
        {
            var publicKeyParameters = new Ed25519PublicKeyParameters(publicKey, 0);
            var verifier = new Ed25519Signer();
            verifier.Init(false, publicKeyParameters);
            verifier.BlockUpdate(claimsBytes, 0, claimsBytes.Length);
            signatureValid = verifier.VerifySignature(signature);
        }
        catch (Exception ex)
        {
            // BouncyCastle can throw on structurally-bad key/signature material — treat as invalid.
            System.Diagnostics.Trace.TraceWarning(
                "AsymmetricLicenseVerifier: verification error: " + ex.GetType().Name + ": " + ex.Message);
            return Fail(out claims, out error, "License signature verification failed.");
        }

        if (!signatureValid)
        {
            return Fail(out claims, out error, "License signature verification failed.");
        }

        claims = parsed;
        error = string.Empty;
        return true;
    }

    private static bool Fail(out LicenseClaims claims, out string error, string message)
    {
        claims = new LicenseClaims();
        error = message;
        return false;
    }

    /// <summary>
    /// Verifies an <c>aidn2.</c> token fully offline: checks the Ed25519 signature against the embedded
    /// public key selected by the token's <c>kid</c>, then enforces expiry. Fails closed on any problem.
    /// </summary>
    /// <param name="key">The full <c>aidn2.&lt;claims&gt;.&lt;sig&gt;</c> token.</param>
    /// <param name="nowUtc">The current UTC time (injectable for tests).</param>
    /// <returns>
    /// An <see cref="LicenseValidationResult"/>: <see cref="LicenseKeyStatus.Active"/> when the
    /// signature verifies and the token is unexpired; <see cref="LicenseKeyStatus.Expired"/> when the
    /// signature verifies but <c>exp</c> has passed; <see cref="LicenseKeyStatus.Invalid"/> for a bad
    /// signature, unknown <c>kid</c>, unsupported <c>alg</c>, malformed token, or a build that embeds
    /// no public key.
    /// </returns>
    internal static LicenseValidationResult Verify(string key, DateTimeOffset nowUtc)
    {
        if (!TryVerifySignature(key, out LicenseClaims claims, out string signatureError))
        {
            return Invalid(signatureError);
        }

        string kid = claims.Kid ?? string.Empty;

        // Signature is authentic. Now enforce the optional bindings and the revocation list — all only
        // AFTER the signature check so an attacker cannot strip/alter them (they are signed claims).

        // Revocation (CRL deny-list): a specific leaked token (jti) or a compromised signing key (kid)
        // can be killed before exp. Absent/expired/unsigned CRL => not enforced (token exp still bounds).
        if (LicenseRevocationProvider.IsRevoked(kid, claims.Jti, claims.Exp))
        {
            return new LicenseValidationResult(
                LicenseKeyStatus.Revoked,
                tier: claims.Tier,
                message: "License token has been revoked.");
        }

        // Machine binding (node-lock): a token carrying `mach` is only valid on the machine whose id hash
        // matches, so a leaked customer token is useless elsewhere. Omitted on non-node-locked tokens.
        if (claims.Mach is { Length: > 0 } &&
            !string.Equals(claims.Mach, LicenseValidator.GetMachineIdHash(), StringComparison.Ordinal))
        {
            return Invalid("License token is bound to a different machine.");
        }

        // Scope/audience binding: a token carrying `scope` is only valid where the host declares the same
        // expected scope (AIDOTNET_LICENSE_SCOPE). This fences a scoped token (e.g. the CI key, scope="ci")
        // off from unintended contexts even if it leaks. A scoped token on an unscoped host is rejected.
        if (claims.Scope is { Length: > 0 } &&
            !string.Equals(claims.Scope, ResolveExpectedScope(), StringComparison.Ordinal))
        {
            return Invalid("License token scope '" + claims.Scope + "' does not match this host's expected scope.");
        }

        // Fail CLOSED on a missing / non-positive / out-of-range exp claim
        // BEFORE converting it: a malformed exp must never be treated as "non-expiring" (that would let
        // a token with no/garbage expiry live forever offline), and DateTimeOffset.FromUnixTimeSeconds
        // throws on out-of-range input. Every legitimately-issued aidn2 token carries a positive,
        // bounded exp (offline use is expiry-bounded by design).
        if (claims.Exp <= 0 || claims.Exp > MaxUnixSeconds)
        {
            return Invalid("License token has a missing or invalid expiry (exp).");
        }

        // Enforce expiry (bounds offline use of a leaked token).
        DateTimeOffset expiresAt = DateTimeOffset.FromUnixTimeSeconds(claims.Exp);
        if (expiresAt + ClockSkew < nowUtc)
        {
            return new LicenseValidationResult(
                LicenseKeyStatus.Expired,
                tier: claims.Tier,
                expiresAt: expiresAt,
                seatsMax: claims.Seats > 0 ? claims.Seats : (int?)null,
                message: "License token expired on " + expiresAt.UtcDateTime.ToString("u") + ".");
        }

        return new LicenseValidationResult(
            LicenseKeyStatus.Active,
            tier: claims.Tier,
            expiresAt: expiresAt,
            seatsMax: claims.Seats > 0 ? claims.Seats : (int?)null,
            message: "Offline validation succeeded (signature verified).",
            // Carry the signed capabilities so the persistence/encryption guards gate on exactly what this
            // token grants (caps are authoritative offline — no "any Active unlocks everything").
            capabilities: claims.Caps);
    }

    /// <summary>
    /// The scope this host expects a scoped license token to declare, from the
    /// <c>AIDOTNET_LICENSE_SCOPE</c> environment variable (empty when unset). A token that carries a
    /// <c>scope</c> claim is accepted only when it equals this value, so a scoped token (e.g. the CI key)
    /// cannot be reused on a host that does not opt into the same scope.
    /// </summary>
    private static string ResolveExpectedScope()
    {
        try
        {
            return Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_SCOPE")?.Trim() ?? string.Empty;
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                "AsymmetricLicenseVerifier: unable to read AIDOTNET_LICENSE_SCOPE: " + ex.Message);
            return string.Empty;
        }
    }

    private static LicenseValidationResult Invalid(string message) =>
        new(LicenseKeyStatus.Invalid, message: message);
}
