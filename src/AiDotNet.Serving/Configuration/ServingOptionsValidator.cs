using System.Collections.Generic;
using Microsoft.Extensions.Options;

namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Checks <see cref="ServingOptions"/> when the host starts, so a value the request batcher would reject fails at boot,
/// naming the setting, instead of on the first inference request (the batcher is built lazily, on first use).
/// </summary>
/// <remarks>
/// The rules mirror what the configured batcher and its strategies already reject. A setting the selected batcher
/// ignores, or replaces with a default (the continuous batcher does that for non-positive sizes and windows), is not
/// checked, so every configuration that served requests before still starts.
/// </remarks>
internal sealed class ServingOptionsValidator : IValidateOptions<ServingOptions>
{
    public ValidateOptionsResult Validate(string? name, ServingOptions options)
    {
        var failures = new List<string>();

        if (options.EnablePerformanceMetrics && options.MaxLatencySamples < 1)
        {
            failures.Add($"ServingOptions.MaxLatencySamples must be at least 1 when EnablePerformanceMetrics is true " +
                $"(was {options.MaxLatencySamples}).");
        }

        // The continuous batcher builds no batching or padding strategy and substitutes defaults for non-positive
        // sizes, windows and latency targets; only the static batcher constructs the strategies below.
        if (options.BatchingStrategy != BatchingStrategyType.Continuous)
        {
            ValidateBatching(options, failures);
            ValidatePadding(options, failures);
        }

        if (options.ReverseTunnel is not null)
        {
            try
            {
                options.ReverseTunnel.Validate("ServingOptions:ReverseTunnel");
            }
            catch (InvalidOperationException ex)
            {
                failures.Add(ex.Message);
            }
        }

        return failures.Count == 0 ? ValidateOptionsResult.Success : ValidateOptionsResult.Fail(failures);
    }

    private static void ValidateBatching(ServingOptions o, List<string> failures)
    {
        if (o.BatchingWindowMs < 0)
            failures.Add($"ServingOptions.BatchingWindowMs cannot be negative (was {o.BatchingWindowMs}).");

        switch (o.BatchingStrategy)
        {
            case BatchingStrategyType.Timeout:
            case BatchingStrategyType.Size:
                RequireMaxBatchSize(o, failures);
                break;
            case BatchingStrategyType.Bucket:
                RequireMaxBatchSize(o, failures);
                RequireBucketSizes(o, failures, positive: true);
                break;
            default: // Adaptive, and any unrecognized value, which the batcher also treats as Adaptive.
                if (o.MinBatchSize < 1)
                    failures.Add($"ServingOptions.MinBatchSize must be at least 1 (was {o.MinBatchSize}).");
                else if (o.MaxBatchSize < o.MinBatchSize)
                    failures.Add($"ServingOptions.MaxBatchSize must be at least MinBatchSize ({o.MinBatchSize}) " +
                        $"(was {o.MaxBatchSize}).");
                // Same predicates as the AdaptiveBatchingStrategy constructor, so every value it accepts still starts.
                if (o.TargetLatencyMs <= 0)
                    failures.Add($"ServingOptions.TargetLatencyMs must be positive (was {o.TargetLatencyMs}).");
                if (o.LatencyToleranceFactor <= 0)
                    failures.Add($"ServingOptions.LatencyToleranceFactor must be positive (was {o.LatencyToleranceFactor}).");
                break;
        }
    }

    private static void ValidatePadding(ServingOptions o, List<string> failures)
    {
        switch (o.PaddingStrategy)
        {
            case PaddingStrategyType.Bucket:
                RequireBucketSizes(o, failures, positive: false);
                break;
            case PaddingStrategyType.Fixed:
                if (o.FixedPaddingSize < 1)
                    failures.Add($"ServingOptions.FixedPaddingSize must be positive (was {o.FixedPaddingSize}).");
                break;
        }
    }

    private static void RequireMaxBatchSize(ServingOptions o, List<string> failures)
    {
        if (o.MaxBatchSize < 1)
            failures.Add($"ServingOptions.MaxBatchSize must be at least 1 (was {o.MaxBatchSize}).");
    }

    private static void RequireBucketSizes(ServingOptions o, List<string> failures, bool positive)
    {
        if (o.BucketSizes is null || o.BucketSizes.Length == 0)
        {
            const string message = "ServingOptions.BucketSizes cannot be empty when bucket batching or padding is selected.";
            if (!failures.Contains(message)) failures.Add(message);
            return;
        }

        if (positive)
        {
            for (int i = 0; i < o.BucketSizes.Length; i++)
            {
                if (o.BucketSizes[i] <= 0)
                    failures.Add($"ServingOptions.BucketSizes[{i}] must be positive (was {o.BucketSizes[i]}).");
            }
        }
    }
}
