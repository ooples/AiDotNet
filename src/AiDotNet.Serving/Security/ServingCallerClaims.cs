using System.Security.Claims;
using AiDotNet.Serving.Configuration;
using AiDotNet.Serving.Security.ApiKeys;

namespace AiDotNet.Serving.Security;

/// <summary>
/// Reads who the caller is, whether they are an administrator and which API scopes they hold.
/// </summary>
/// <remarks>
/// API-key callers carry their scopes as <see cref="ApiKeyClaimTypes.Scope"/> claims. JWT callers carry a tier claim
/// instead, so their scopes come from the tier (the same table that assigns default scopes to new API keys), unless the
/// token names scopes in a <c>scope</c> or <c>scp</c> claim.
/// </remarks>
internal static class ServingCallerClaims
{
    /// <summary>The JWT subject claim, read as issued because inbound claim mapping is turned off.</summary>
    internal const string JwtSubjectClaimType = "sub";

    private static readonly string[] JwtScopeClaimTypes = { "scope", "scp" };

    /// <summary>
    /// Returns a stable identifier for the caller, or <c>null</c> when the caller is anonymous or carries no identifier.
    /// </summary>
    public static string? GetCallerId(ClaimsPrincipal? user)
    {
        if (user?.Identity?.IsAuthenticated != true)
        {
            return null;
        }

        if (IsApiKeyCaller(user))
        {
            var keyId = user.FindFirst(ApiKeyClaimTypes.KeyId)?.Value;
            return string.IsNullOrWhiteSpace(keyId) ? null : "key:" + keyId;
        }

        var subject = user.FindFirst(JwtSubjectClaimType)?.Value ?? user.FindFirst(ClaimTypes.NameIdentifier)?.Value;
        return string.IsNullOrWhiteSpace(subject) ? null : "sub:" + subject;
    }

    /// <summary>
    /// Returns whether the caller holds the Admin API-key scope or the configured admin claim.
    /// </summary>
    public static bool IsAdmin(ClaimsPrincipal? user, AdminAuthorizationOptions admin)
    {
        if (user?.Identity?.IsAuthenticated != true)
        {
            return false;
        }

        return user.HasClaim(ApiKeyClaimTypes.Scope, ApiKeyScopes.Admin.ToString()) ||
               user.HasClaim(admin.ClaimType, admin.ClaimValue);
    }

    /// <summary>
    /// Returns whether the caller holds <paramref name="scope"/>. Administrators hold every scope.
    /// </summary>
    /// <param name="user">The caller.</param>
    /// <param name="scope">A single scope flag.</param>
    /// <param name="admin">The admin claim settings.</param>
    /// <param name="resolveTier">Resolves the caller's tier; called only for callers that carry no scope list.</param>
    public static bool HasScope(ClaimsPrincipal? user, ApiKeyScopes scope, AdminAuthorizationOptions admin, Func<SubscriptionTier> resolveTier)
    {
        if (user?.Identity?.IsAuthenticated != true || scope == ApiKeyScopes.None)
        {
            return false;
        }

        if (IsAdmin(user, admin))
        {
            return true;
        }

        // An API key, or any principal that already carries scope claims, is limited to exactly those claims.
        if (IsApiKeyCaller(user) || user.HasClaim(c => c.Type == ApiKeyClaimTypes.Scope))
        {
            return user.HasClaim(ApiKeyClaimTypes.Scope, scope.ToString());
        }

        // A token that names any of our scopes is limited to the ones it names. Scope values that are not ours
        // (for example "openid profile") say nothing about this server, so such a token falls through to its tier.
        var named = ApiKeyScopes.None;
        foreach (var claimType in JwtScopeClaimTypes)
        {
            foreach (var claim in user.FindAll(claimType))
            {
                foreach (var token in claim.Value.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
                {
                    if (Enum.TryParse<ApiKeyScopes>(token, ignoreCase: true, out var parsed) &&
                        Enum.IsDefined(parsed) &&
                        parsed != ApiKeyScopes.None &&
                        parsed != ApiKeyScopes.All &&
                        parsed != ApiKeyScopes.Admin &&
                        !int.TryParse(token, out _))
                    {
                        named |= parsed;
                    }
                }
            }
        }

        if (named != ApiKeyScopes.None)
        {
            return (named & scope) == scope;
        }

        var fromTier = ApiKeyService.DefaultScopesForTier(resolveTier()) & ~ApiKeyScopes.Admin;
        return (fromTier & scope) == scope;
    }

    private static bool IsApiKeyCaller(ClaimsPrincipal user)
    {
        foreach (var identity in user.Identities)
        {
            if (identity.IsAuthenticated &&
                string.Equals(identity.AuthenticationType, ApiKeyAuthenticationDefaults.Scheme, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }
}
