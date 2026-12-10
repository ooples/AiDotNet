using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <summary>
/// End-of-training loss attribution (<see cref="ProfilingConfig.EnableLossAttribution"/>,
/// <see cref="ProfilingConfig.EnableWeightBitEntropy"/>, <see cref="ProfilingConfig.EnableBitPlaneSensitivity"/>):
/// measured on the trained model and the held-out data the build already holds, and attached to the profile report on
/// the result, for both the in-memory and the streaming supervised paths.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    private bool IsLossAttributionRequested =>
        _profilingConfig is { } config
        && (config.EnableLossAttribution || config.EnableWeightBitEntropy || config.EnableBitPlaneSensitivity);

    /// <summary>
    /// Fails before training when the loss-attribution flags cannot take effect, rather than silently producing no
    /// report after it.
    /// </summary>
    private void ValidateLossAttributionConfiguration()
    {
        if (!IsLossAttributionRequested || _profilingConfig is not { } config) return;
        if (!config.Enabled)
        {
            throw new InvalidOperationException(
                "ProfilingConfig.EnableLossAttribution / EnableWeightBitEntropy / EnableBitPlaneSensitivity attach their " +
                "report to the profile report, which is produced only when ProfilingConfig.Enabled is true.");
        }

        if (config.LossAttributionMaxLayers < 0)
        {
            throw new InvalidOperationException(
                $"ProfilingConfig.LossAttributionMaxLayers must be non-negative; got {config.LossAttributionMaxLayers}.");
        }

        if (config.LossAttributionMaxEvalSamples < 1)
        {
            throw new InvalidOperationException(
                $"ProfilingConfig.LossAttributionMaxEvalSamples must be positive; got {config.LossAttributionMaxEvalSamples}.");
        }
    }

    /// <summary>
    /// Measures the configured loss-attribution report on <paramref name="model"/> with the held-out
    /// <paramref name="evalX"/> / <paramref name="evalY"/> and attaches it to <paramref name="session"/>.
    /// </summary>
    private void AttachLossAttribution(ProfilerSession? session, IFullModel<T, TInput, TOutput>? model, TInput? evalX, TOutput? evalY)
    {
        if (session is null || model is null || !IsLossAttributionRequested || _profilingConfig is not { } config) return;
        var request = new LossAttributionRequest
        {
            TokenMetrics = config.EnableLossAttribution,
            WeightBitEntropy = config.EnableWeightBitEntropy,
            BitPlaneSensitivity = config.EnableBitPlaneSensitivity,
            MaxLayers = config.LossAttributionMaxLayers,
            MaxEvalSamples = config.LossAttributionMaxEvalSamples,
            Seed = _streamingTrainingOptions?.Seed ?? 0,
        };

        using var scope = session.Scope("LossAttribution");
        session.SetLossAttribution(ComputeLossAttribution(model, evalX, evalY, request));
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static LossAttributionReport ComputeLossAttribution(
        IFullModel<T, TInput, TOutput> model, TInput? evalX, TOutput? evalY, LossAttributionRequest request)
    {
        if (model is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            return network.ComputeLossAttribution(evalX as Tensor<T>, evalY as Tensor<T>, request);
        }

        // A model without layers exposes one parameter vector; its entropy is the only section measurable without
        // a categorical output head.
        var report = new LossAttributionReport { ModelName = model.GetType().Name };
        if (request.WeightBitEntropy)
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            var span = model.GetParameters().AsSpan();
            var values = new float[span.Length];
            for (int i = 0; i < values.Length; i++) values[i] = (float)numOps.ToDouble(span[i]);
            report.WeightBitEntropies = new[] { LossAttributionAnalyzer.ComputeWeightBitEntropy("parameters", values) };
        }

        return report;
    }

    /// <summary>
    /// The streaming path's held-out data for the report: the first samples of the configured validation loader
    /// (unshuffled, with the same preprocessing the streaming validation applies), stacked into one batch. Returns
    /// defaults when no report is requested or no validation loader is configured.
    /// </summary>
    private async Task<(TInput? X, TOutput? Y)> CollectStreamingLossAttributionDataAsync()
    {
        if (!IsLossAttributionRequested || _profilingConfig is not { Enabled: true } config
            || _streamingTrainingOptions?.ValidationLoader is not { } loader)
        {
            return (default, default);
        }

        if (!loader.IsLoaded)
        {
            await loader.LoadAsync().ConfigureAwait(false);
        }

        var xs = new List<Tensor<T>>();
        var ys = new List<Tensor<T>>();
        int max = config.LossAttributionMaxEvalSamples;
        await foreach (var (inputs, outputs) in loader.GetBatchesAsync(shuffle: false).ConfigureAwait(false))
        {
            for (int i = 0; i < inputs.Length && xs.Count < max; i++)
            {
                var input = _preprocessingPipeline is { IsFitted: true } pipeline
                    && pipeline.Transform(inputs[i]) is TInput transformed ? transformed : inputs[i];
                var output = _targetPipeline is { IsFitted: true } targets ? targets.Transform(outputs[i]) : outputs[i];
                if (input is not Tensor<T> x || output is not Tensor<T> y) return (default, default);
                xs.Add(x);
                ys.Add(y);
            }

            if (xs.Count >= max) break;
        }

        if (xs.Count == 0
            || !TryStackTensorBatch(xs.ToArray(), out var stackedX) || stackedX is not TInput batchX
            || !TryStackTensorBatch(ys.ToArray(), out var stackedY) || stackedY is not TOutput batchY)
        {
            return (default, default);
        }

        return (batchX, batchY);
    }
}
