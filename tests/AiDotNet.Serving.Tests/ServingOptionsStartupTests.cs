using AiDotNet.Serving.Services;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Xunit;

namespace AiDotNet.Serving.Tests;

/// <summary>
/// ServingOptions through the real host: turning performance metrics off must leave the request batcher (and so the
/// inference, stats and metrics routes) working, and a value the batcher would reject must stop the host at startup.
/// </summary>
public class ServingOptionsStartupTests
{
    [Theory]
    [InlineData("Adaptive")]
    [InlineData("Continuous")]
    public void With_metrics_disabled_the_request_batcher_builds_and_reports_metrics_off(string strategy)
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            ["ServingOptions:EnablePerformanceMetrics"] = "false",
            ["ServingOptions:BatchingStrategy"] = strategy,
        });
        using var client = factory.CreateClient();

        var batcher = factory.Services.GetRequiredService<IRequestBatcher>();

        var metrics = batcher.GetPerformanceMetrics();
        Assert.Equal(false, metrics["metricsEnabled"]);
        Assert.NotNull(batcher.GetStatistics());
    }

    [Fact]
    public void A_latency_sample_count_below_one_with_metrics_on_stops_the_host()
    {
        using var factory = CreateFactory(new Dictionary<string, string?> { ["ServingOptions:MaxLatencySamples"] = "0" });

        var error = Assert.Throws<OptionsValidationException>(() => factory.CreateClient());
        Assert.Contains("ServingOptions.MaxLatencySamples", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void A_latency_sample_count_below_one_is_ignored_when_metrics_are_off()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            ["ServingOptions:EnablePerformanceMetrics"] = "false",
            ["ServingOptions:MaxLatencySamples"] = "0",
        });
        using var client = factory.CreateClient();

        Assert.Equal(false, factory.Services.GetRequiredService<IRequestBatcher>().GetPerformanceMetrics()["metricsEnabled"]);
    }

    [Fact]
    public void A_batch_size_the_adaptive_strategy_rejects_stops_the_host()
    {
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            ["ServingOptions:MinBatchSize"] = "8",
            ["ServingOptions:MaxBatchSize"] = "4",
        });

        var error = Assert.Throws<OptionsValidationException>(() => factory.CreateClient());
        Assert.Contains("ServingOptions.MaxBatchSize", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Infinite_adaptive_latency_settings_the_strategy_accepts_still_start()
    {
        // The adaptive strategy only rejects non-positive values, so infinity served before and must keep starting.
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            ["ServingOptions:TargetLatencyMs"] = "Infinity",
            ["ServingOptions:LatencyToleranceFactor"] = "Infinity",
        });
        using var client = factory.CreateClient();

        Assert.NotNull(factory.Services.GetRequiredService<IRequestBatcher>());
    }

    [Fact]
    public void A_non_positive_adaptive_target_latency_stops_the_host()
    {
        using var factory = CreateFactory(new Dictionary<string, string?> { ["ServingOptions:TargetLatencyMs"] = "0" });

        var error = Assert.Throws<OptionsValidationException>(() => factory.CreateClient());
        Assert.Contains("ServingOptions.TargetLatencyMs", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Values_the_continuous_batcher_replaces_with_defaults_still_start()
    {
        // The continuous batcher substitutes defaults for non-positive sizes and windows, so these served before and
        // must keep starting.
        using var factory = CreateFactory(new Dictionary<string, string?>
        {
            ["ServingOptions:BatchingStrategy"] = "Continuous",
            ["ServingOptions:MaxBatchSize"] = "0",
            ["ServingOptions:BatchingWindowMs"] = "0",
            ["ServingOptions:TargetLatencyMs"] = "0",
        });
        using var client = factory.CreateClient();

        Assert.NotNull(factory.Services.GetRequiredService<IRequestBatcher>());
    }

    private static WebApplicationFactory<Program> CreateFactory(IReadOnlyDictionary<string, string?> settings) =>
        new WebApplicationFactory<Program>().WithWebHostBuilder(builder =>
        {
            foreach (var setting in settings)
            {
                builder.UseSetting(setting.Key, setting.Value);
            }
        });
}
