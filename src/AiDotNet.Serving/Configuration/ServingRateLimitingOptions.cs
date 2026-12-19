namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Rate limiting for the serving host (<c>ServingSecurity:RateLimiting</c>).
/// </summary>
/// <remarks>
/// <para>
/// Two limiters, each a sliding window partitioned by client IP address:
/// </para>
/// <list type="bullet">
/// <item><see cref="LicenseValidation"/> guards the anonymous <c>POST api/licenses/validate</c> endpoint, where the
/// license key is the only credential. It is on by default.</item>
/// <item><see cref="Global"/> applies to every request, before authentication runs. It is off by default: behind a
/// reverse proxy that is not configured for forwarded headers every client shares the proxy's address, and one
/// bucket for all clients would throttle legitimate traffic.</item>
/// </list>
/// <para>A rejected request gets <c>429 Too Many Requests</c> and a <c>Retry-After</c> header.</para>
/// </remarks>
public sealed class ServingRateLimitingOptions
{
    /// <summary>Gets or sets the limiter for the license validation endpoint.</summary>
    public ServingRateLimitPolicyOptions LicenseValidation { get; set; } = new()
    {
        Enabled = true,
        PermitLimit = 30,
        Window = TimeSpan.FromMinutes(1),
        SegmentsPerWindow = 6,
        QueueLimit = 0
    };

    /// <summary>Gets or sets the limiter applied to every request.</summary>
    public ServingRateLimitPolicyOptions Global { get; set; } = new()
    {
        Enabled = false,
        PermitLimit = 600,
        Window = TimeSpan.FromMinutes(1),
        SegmentsPerWindow = 6,
        QueueLimit = 0
    };

    /// <summary>
    /// Validates these settings and throws <see cref="InvalidOperationException"/> naming the first invalid one.
    /// </summary>
    /// <param name="configurationPath">The configuration path used in error messages.</param>
    public void Validate(string configurationPath)
    {
        if (string.IsNullOrWhiteSpace(configurationPath))
        {
            configurationPath = $"{ServingSecurityOptions.SectionName}:RateLimiting";
        }

        if (LicenseValidation is null)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(LicenseValidation)} must be set.");
        }

        if (Global is null)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(Global)} must be set.");
        }

        LicenseValidation.Validate($"{configurationPath}:{nameof(LicenseValidation)}");
        Global.Validate($"{configurationPath}:{nameof(Global)}");
    }
}

/// <summary>
/// One sliding-window rate limit, partitioned by client IP address.
/// </summary>
public sealed class ServingRateLimitPolicyOptions
{
    /// <summary>Gets or sets whether the limit is enforced.</summary>
    public bool Enabled { get; set; } = true;

    /// <summary>Gets or sets how many requests one client may make per <see cref="Window"/>.</summary>
    public int PermitLimit { get; set; } = 30;

    /// <summary>Gets or sets the length of the sliding window.</summary>
    public TimeSpan Window { get; set; } = TimeSpan.FromMinutes(1);

    /// <summary>Gets or sets how many segments the window is divided into; more segments slide more smoothly.</summary>
    public int SegmentsPerWindow { get; set; } = 6;

    /// <summary>
    /// Gets or sets how many requests over the limit wait for a permit instead of being rejected at once
    /// (0 rejects immediately).
    /// </summary>
    public int QueueLimit { get; set; }

    /// <summary>
    /// Validates these settings and throws <see cref="InvalidOperationException"/> naming the first invalid one.
    /// </summary>
    /// <param name="configurationPath">The configuration path used in error messages.</param>
    public void Validate(string configurationPath)
    {
        if (PermitLimit < 1)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(PermitLimit)} must be at least 1.");
        }

        if (Window <= TimeSpan.Zero || Window > TimeSpan.FromDays(1))
        {
            throw new InvalidOperationException(
                $"{configurationPath}:{nameof(Window)} must be greater than zero and at most one day.");
        }

        if (SegmentsPerWindow < 1)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(SegmentsPerWindow)} must be at least 1.");
        }

        if (QueueLimit < 0)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(QueueLimit)} cannot be negative.");
        }
    }
}

/// <summary>
/// Names of the serving host's rate-limiting policies.
/// </summary>
internal static class ServingRateLimitPolicies
{
    /// <summary>The policy on <c>POST api/licenses/validate</c>.</summary>
    public const string LicenseValidation = "license-validation";
}
