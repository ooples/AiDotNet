namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Security configuration for AiDotNet.Serving, bound from the <c>ServingSecurity</c> configuration section.
/// </summary>
/// <remarks>
/// The server binds this section at startup and validates it before it accepts requests: an invalid value stops
/// the host with an error that names the setting.
/// </remarks>
public sealed class ServingSecurityOptions
{
    /// <summary>
    /// The configuration section this class is bound from.
    /// </summary>
    public const string SectionName = "ServingSecurity";

    /// <summary>
    /// Gets or sets the API key settings: the request header, hashing cost and config-backed (static) keys.
    /// </summary>
    public ServingApiKeyOptions ApiKeys { get; set; } = new();

    /// <summary>
    /// Gets or sets the JWT bearer authentication settings. JWT callers are accepted alongside API key callers.
    /// </summary>
    public ServingJwtAuthenticationOptions JwtAuthentication { get; set; } = new();

    /// <summary>
    /// Gets or sets how a JWT caller's subscription tier is read from its claims.
    /// </summary>
    public ServingJwtTierOptions Jwt { get; set; } = new();

    /// <summary>
    /// Gets or sets the claim that grants a JWT caller access to the admin endpoints.
    /// </summary>
    public AdminAuthorizationOptions Admin { get; set; } = new();

    /// <summary>
    /// Gets or sets the rate limits: per-client limits on the anonymous license validation endpoint (on by default)
    /// and, optionally, on every request.
    /// </summary>
    public ServingRateLimitingOptions RateLimiting { get; set; } = new();

    /// <summary>
    /// Gets or sets where secrets are read from: <c>secret://env/NAME</c> and <c>secret://file/name</c> references
    /// in any setting, and whether literal secrets are refused.
    /// </summary>
    public ServingSecretsOptions Secrets { get; set; } = new();

    /// <summary>
    /// Gets or sets the trusted reverse proxies whose <c>X-Forwarded-For</c> gives the client address (off by
    /// default), so per-client rate limits see the real client behind a proxy.
    /// </summary>
    public ServingForwardedHeadersOptions ForwardedHeaders { get; set; } = new();

    /// <summary>
    /// Validates every subsection and throws <see cref="InvalidOperationException"/> naming the first invalid
    /// setting.
    /// </summary>
    public void Validate()
    {
        ApiKeys.Validate($"{SectionName}:{nameof(ApiKeys)}");
        JwtAuthentication.Validate($"{SectionName}:{nameof(JwtAuthentication)}");
        Jwt.Validate($"{SectionName}:{nameof(Jwt)}");
        Admin.Validate($"{SectionName}:{nameof(Admin)}");
        if (RateLimiting is null)
        {
            throw new InvalidOperationException($"{SectionName}:{nameof(RateLimiting)} must be set.");
        }

        RateLimiting.Validate($"{SectionName}:{nameof(RateLimiting)}");

        if (Secrets is null)
        {
            throw new InvalidOperationException($"{SectionName}:{nameof(Secrets)} must be set.");
        }

        Secrets.Validate($"{SectionName}:{nameof(Secrets)}");

        if (ForwardedHeaders is null)
        {
            throw new InvalidOperationException($"{SectionName}:{nameof(ForwardedHeaders)} must be set.");
        }

        ForwardedHeaders.Validate($"{SectionName}:{nameof(ForwardedHeaders)}");
    }
}
