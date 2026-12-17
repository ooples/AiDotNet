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
            limiter.OnRejected = (context, _) =>
            {
                var policy = context.HttpContext.GetEndpoint()?.Metadata.GetMetadata<EnableRateLimitingAttribute>()
                    ?.PolicyName == ServingRateLimitPolicies.LicenseValidation ? license : global;
                TimeSpan retryAfter = context.Lease.TryGetMetadata(MetadataName.RetryAfter, out TimeSpan fromLease)
                    ? fromLease
                    : TimeSpan.FromTicks(policy.Window.Ticks / policy.SegmentsPerWindow);
                long seconds = Math.Max(1L, (long)Math.Ceiling(retryAfter.TotalSeconds));
                context.HttpContext.Response.Headers.RetryAfter = seconds.ToString(CultureInfo.InvariantCulture);
                return ValueTask.CompletedTask;
            };

            limiter.AddPolicy(ServingRateLimitPolicies.LicenseValidation, httpContext =>
                license.Enabled
                    ? RateLimitPartition.GetSlidingWindowLimiter(ClientKey(httpContext), _ => ToLimiterOptions(license))
                    : RateLimitPartition.GetNoLimiter(string.Empty));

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
