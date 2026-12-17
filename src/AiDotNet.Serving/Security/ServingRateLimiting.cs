using System.Globalization;
using System.Threading.RateLimiting;
using AiDotNet.Serving.Configuration;
using Microsoft.AspNetCore.RateLimiting;

namespace AiDotNet.Serving.Security;

/// <summary>
/// Registers the serving host's rate limiters from <see cref="ServingRateLimitingOptions"/>.
/// </summary>
internal static class ServingRateLimiting
{
    private const string HealthPath = "/health";

    /// <summary>
    /// Adds the <see cref="ServingRateLimitPolicies.LicenseValidation"/> policy and, when enabled, the global
    /// limiter. The policy is always registered, as a no-op when disabled, so the endpoint attribute resolves.
    /// </summary>
    internal static IServiceCollection AddServingRateLimiting(this IServiceCollection services, ServingRateLimitingOptions options)
    {
        if (services is null) throw new ArgumentNullException(nameof(services));
        if (options is null) throw new ArgumentNullException(nameof(options));
        options.Validate($"{ServingSecurityOptions.SectionName}:{nameof(ServingSecurityOptions.RateLimiting)}");

        var license = options.LicenseValidation;
        var global = options.Global;

        services.AddRateLimiter(limiter =>
        {
            limiter.RejectionStatusCode = StatusCodes.Status429TooManyRequests;
            // The middleware runs the endpoint policy's handler when the endpoint limiter rejects, and this default
            // handler when the global limiter does, so each response advises the window of the limiter that refused.
            limiter.OnRejected = (context, _) => SetRetryAfter(context, global);
            limiter.AddPolicy(ServingRateLimitPolicies.LicenseValidation, new LicenseValidationPolicy(license));

            if (global.Enabled)
            {
                limiter.GlobalLimiter = PartitionedRateLimiter.Create<HttpContext, string>(httpContext =>
                    httpContext.Request.Path.StartsWithSegments(HealthPath, StringComparison.OrdinalIgnoreCase)
                        ? RateLimitPartition.GetNoLimiter(string.Empty)
                        : RateLimitPartition.GetSlidingWindowLimiter(ClientKey(httpContext), _ => ToLimiterOptions(global)));
            }
        });

        return services;
    }

    /// <summary>
    /// Sets <c>Retry-After</c> from the lease, or else the policy's whole window: a sliding window frees an exhausted
    /// segment's permits only once that segment leaves the window, so anything shorter can still be refused.
    /// </summary>
    internal static ValueTask SetRetryAfter(OnRejectedContext context, ServingRateLimitPolicyOptions policy)
    {
        TimeSpan retryAfter = context.Lease.TryGetMetadata(MetadataName.RetryAfter, out TimeSpan fromLease)
            ? fromLease
            : policy.Window;
        long seconds = Math.Max(1L, (long)Math.Ceiling(retryAfter.TotalSeconds));
        context.HttpContext.Response.Headers.RetryAfter = seconds.ToString(CultureInfo.InvariantCulture);
        return ValueTask.CompletedTask;
    }

    /// <summary>The license-validation policy, with its own rejection handler.</summary>
    private sealed class LicenseValidationPolicy : IRateLimiterPolicy<string>
    {
        private readonly ServingRateLimitPolicyOptions _options;

        public LicenseValidationPolicy(ServingRateLimitPolicyOptions options)
        {
            _options = options;
            OnRejected = (context, _) => SetRetryAfter(context, _options);
        }

        public Func<OnRejectedContext, CancellationToken, ValueTask>? OnRejected { get; }

        public RateLimitPartition<string> GetPartition(HttpContext httpContext) =>
            _options.Enabled
                ? RateLimitPartition.GetSlidingWindowLimiter(ClientKey(httpContext), _ => ToLimiterOptions(_options))
                : RateLimitPartition.GetNoLimiter(string.Empty);
    }

    /// <summary>The partition key: the client's IP address, or one shared bucket when it is unknown.</summary>
    internal static string ClientKey(HttpContext httpContext) =>
        httpContext.Connection.RemoteIpAddress?.ToString() ?? "unknown";

    private static SlidingWindowRateLimiterOptions ToLimiterOptions(ServingRateLimitPolicyOptions policy) => new()
    {
        PermitLimit = policy.PermitLimit,
        Window = policy.Window,
        SegmentsPerWindow = policy.SegmentsPerWindow,
        QueueLimit = policy.QueueLimit,
        QueueProcessingOrder = QueueProcessingOrder.OldestFirst,
        AutoReplenishment = true
    };
}
