using AiDotNet.Interfaces;
using AiDotNet.MixedPrecision;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet;

/// <content>Steps around the training that builds on rows and builds on graphs have in common.</content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>Turns the configured mixed precision on for the model and the optimizer, and says where it took effect.</summary>
    private (bool Engaged, string Status) EnableConfiguredMixedPrecision(IOptimizer<T, TInput, TOutput>? optimizer)
    {
        if (_mixedPrecisionConfig is null) return (false, "not requested");
        if (typeof(T) != typeof(float))
        {
            throw new InvalidOperationException(
                $"Mixed-precision training requires T = float, got T = {typeof(T).Name}. " +
                "Use AiModelBuilder<float, ...> to enable mixed-precision training.");
        }

        var config = ResolveMixedPrecisionConfig(_mixedPrecisionConfig);
        var targets = new List<string>();
        if (_model is NeuralNetworkBase<T> network)
        {
            network.EnableMixedPrecision(config);
            targets.Add("model");
        }

        if (optimizer is GradientBasedOptimizerBase<T, TInput, TOutput> gradientOptimizer)
        {
            gradientOptimizer.EnableMixedPrecision(config);
            targets.Add("optimizer");
        }

        return targets.Count > 0
            ? (true, $"engaged: {config.PrecisionType} on {string.Join(" + ", targets)}")
            : (false, "ignored: neither the model nor the optimizer supports mixed precision");
    }

    /// <summary>The errors on each split, as they are written into the experiment run, the checkpoint and the registry.</summary>
    private static Dictionary<string, T> FinalMetrics(OptimizationResult<T, TInput, TOutput> result)
    {
        var metrics = new Dictionary<string, T>();
        void Add(string split, ErrorStats<T>? errors)
        {
            if (errors is null) return;
            metrics[$"{split}_rmse"] = errors.RMSE;
            metrics[$"{split}_mae"] = errors.MAE;
            metrics[$"{split}_mse"] = errors.MSE;
        }

        Add("training", result.TrainingResult.ErrorStats);
        Add("validation", result.ValidationResult.ErrorStats);
        Add("test", result.TestResult.ErrorStats);
        return metrics;
    }

    /// <summary>Puts the trained model into the configured model registry.</summary>
    /// <returns>The name and version it has there, or nulls without a registry.</returns>
    private (string? Name, int? Version) RegisterTrainedModel(
        IFullModel<T, TInput, TOutput> model, string modelName, int featureCount, Dictionary<string, T> metrics, string? runId,
        TimeSpan duration, string optimizerName, DateTime started)
    {
        if (_modelRegistry is not { } registry) return (null, null);
        string registeredModelName = $"{modelName}-{started:yyyyMMdd-HHmmss}";

        var modelMetadata = new ModelMetadata<T>
        {
            Name = registeredModelName,
            Version = "1.0",
            TrainingDate = started,
            FeatureCount = featureCount,
            Complexity = model.GetType().GetProperties().Length,
            Description = $"Model trained via AiModelBuilder on {started:yyyy-MM-dd HH:mm:ss} UTC",
            AdditionalInfo = new Dictionary<string, object>
            {
                ["experiment_run_id"] = runId ?? string.Empty,
                ["training_duration_seconds"] = duration.TotalSeconds,
                ["optimizer_type"] = optimizerName
            }
        };

        // Add final metrics to AdditionalInfo (only non-null values)
        foreach (var metric in metrics)
        {
            if (metric.Value is not null)
            {
                modelMetadata.AdditionalInfo[$"metric_{metric.Key}"] = metric.Value;
            }
        }

        // Register the model name first — CreateModelVersion requires a
        // pre-existing registration. Without this call, the upstream
        // CreateModelVersion throws ArgumentException ("Model not found
        // in registry"). Discovered by AiDotNet#1345's integration-test
        // framework (Bucket3_QualityOfLifeTests
        // ConfigureModelRegistry_AndBuildAsync_TracksTrainedModel).
        registry.RegisterModel(
            name: registeredModelName,
            model: model,
            metadata: modelMetadata,
            tags: new Dictionary<string, string>
            {
                ["auto-registered"] = "true",
                ["source"] = "build-async",
                ["registered-at"] = started.ToString("yyyy-MM-ddTHH:mm:ssZ")
            });

        int modelVersion = registry.CreateModelVersion(
            modelName: registeredModelName,
            model: model,
            metadata: modelMetadata,
            description: $"Auto-registered from training run {runId ?? "unknown"}");
        return (registeredModelName, modelVersion);
    }

    /// <summary>
    /// Applies the configured post-training quantization to the trained model of a result, which it replaces.
    /// </summary>
    /// <param name="result">The result whose best solution is replaced.</param>
    /// <param name="sample">Training inputs as the model sees them, to calibrate on.</param>
    /// <returns>What was done, or nulls when nothing is configured or the model keeps its precision.</returns>
    private (QuantizationInfo? Info, AiDotNet.Diagnostics.QuantizationRetentionReport? Report) QuantizeTrainedModel(
        OptimizationResult<T, TInput, TOutput> result, TInput? sample)
    {
        if (_quantizer is not { } quantizer || result.BestSolution is not { } trained) return (null, null);
        QuantizationInfo? quantizationInfo = null;
        AiDotNet.Diagnostics.QuantizationRetentionReport? quantizationRetentionReport = null;
        ValidateQuantizationConfiguration(trained, quantizer);
        try
        {
            // Use preprocessed training data as calibration data for consistent quantization
            // This ensures calibration sees the same data distribution as during training
            int calibrationSampleCount = quantizer.Configuration.NumCalibrationSamples;
            IEnumerable<TInput>? calibrationData = null;
            if (sample is TInput[] inputs)
            {
                calibrationData = inputs.Take(Math.Min(calibrationSampleCount, inputs.Length));
            }
            else if (sample is IEnumerable<TInput> enumerable)
            {
                calibrationData = enumerable.Take(calibrationSampleCount);
            }
            else if (sample != null)
            {
                // Wrap single item as calibration data if not enumerable
                calibrationData = new[] { sample };
            }

            var (quantizedModel, quantizationInfoResult, retentionReportResult) = ApplyQuantizationIfConfigured(
                trained,
                quantizer,
                calibrationData);

            if (quantizedModel != null && quantizationInfoResult != null)
            {
                // CRITICAL: Use the quantized model instead of the original
                result.BestSolution = quantizedModel;
                quantizationInfo = quantizationInfoResult;
                quantizationRetentionReport = retentionReportResult;
                var strategy = quantizer.Configuration.Strategy;
                Console.WriteLine($"Quantization applied: {strategy} strategy, " +
                    $"{quantizationInfo.BitWidth}-bit, compression ratio: {quantizationInfo.CompressionRatio:F2}x");
            }
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Warning: Quantization failed: {ex}. Model will use original precision.");
        }

        return (quantizationInfo, quantizationRetentionReport);
    }
}
