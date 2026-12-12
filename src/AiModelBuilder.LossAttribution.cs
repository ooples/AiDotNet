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
    /// <paramref name="evalX"/> / <paramref name="evalY"/> and attaches it to <paramref name="session"/>. Never throws:
    /// a failure is recorded in <see cref="LossAttributionReport.Error"/>, and the trained model is returned unchanged.
    /// </summary>
    /// <param name="session">The profiler session the report is attached to.</param>
    /// <param name="model">The trained model.</param>
    /// <param name="evalX">The held-out inputs, or default when there are none.</param>
    /// <param name="evalY">The held-out targets, or default when there are none.</param>
    /// <param name="evaluationSplit">Which split <paramref name="evalX"/> came from, recorded in the report.</param>
    /// <param name="trainingTargets">The training targets, used only to rank target classes by frequency.</param>
    /// <param name="notes">Reasons recorded before measurement (such as why no held-out data is available).</param>
    private void AttachLossAttribution(
        ProfilerSession? session,
        IFullModel<T, TInput, TOutput>? model,
        TInput? evalX,
        TOutput? evalY,
        string? evaluationSplit,
        TOutput? trainingTargets = default,
        IEnumerable<string>? notes = null)
    {
        if (session is null || model is null || !IsLossAttributionRequested || _profilingConfig is not { } config) return;
        var request = new LossAttributionRequest
        {
            TokenMetrics = config.EnableLossAttribution,
            WeightBitEntropy = config.EnableWeightBitEntropy,
            BitPlaneSensitivity = config.EnableBitPlaneSensitivity,
            MaxLayers = config.LossAttributionMaxLayers,
            MaxEvalSamples = config.LossAttributionMaxEvalSamples,
            Seed = ResolveLossAttributionSeed(),
            BatchSize = ResolveConfiguredDirectBatchSize(32),
            EvaluationSplit = evaluationSplit,
        };

        LossAttributionReport report;
        using (session.Scope("LossAttribution"))
        {
            try
            {
                report = ComputeLossAttribution(model, evalX, evalY, trainingTargets, request);
            }
            catch (Exception ex)
            {
                report = new LossAttributionReport
                {
                    ModelName = model.GetType().Name,
                    EvaluationSplit = evaluationSplit,
                    Error = $"{ex.GetType().Name}: {ex.Message}",
                };
                System.Diagnostics.Trace.TraceWarning($"Loss attribution failed and was skipped: {ex}");
            }
        }

        if (notes is not null)
        {
            foreach (var note in notes) report.AddNote(note);
        }

        session.SetLossAttribution(report);
    }

    /// <summary>
    /// The bit-plane coin-flip seed: the streaming options' seed, else the configured optimizer's seed, else 0.
    /// </summary>
    private int ResolveLossAttributionSeed()
        => _streamingTrainingOptions?.Seed ?? _optimizer?.GetOptions()?.Seed ?? 0;

    /// <summary>The network inside distributed wrappers, which forward to the model they shard.</summary>
    private static IFullModel<T, TInput, TOutput> UnwrapForLossAttribution(IFullModel<T, TInput, TOutput> model)
    {
        var current = model;
        for (int depth = 0; depth < 16 && current is IShardedModel<T, TInput, TOutput> sharded; depth++)
        {
            current = sharded.WrappedModel;
        }

        return current;
    }

    private static LossAttributionReport ComputeLossAttribution(
        IFullModel<T, TInput, TOutput> model, TInput? evalX, TOutput? evalY, TOutput? trainingTargets, LossAttributionRequest request)
    {
        var inner = UnwrapForLossAttribution(model);
        if (inner is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            var networkReport = network.ComputeLossAttribution(
                evalX as Tensor<T>, evalY as Tensor<T>, request, trainingTargets as Tensor<T>);
            if (!ReferenceEquals(inner, model))
            {
                networkReport.AddNote($"Measured on the {inner.GetType().Name} inside the returned {model.GetType().Name}.");
            }

            if ((request.TokenMetrics || request.BitPlaneSensitivity) && evalX is not null && evalX is not Tensor<T>)
            {
                networkReport.AddNote($"The held-out data is {evalX.GetType().Name}, not a tensor; the token-level sections were not measured.");
            }

            return networkReport;
        }

        // A model without layers exposes one parameter vector; its entropy is the only section measurable without
        // a categorical output head.
        var report = new LossAttributionReport { ModelName = model.GetType().Name, EvaluationSplit = request.EvaluationSplit };
        if (request.TokenMetrics || request.BitPlaneSensitivity)
        {
            report.AddNote(
                $"The returned model {inner.GetType().Name} is not a neural network (it may be a compressed or other wrapper); " +
                "only the parameter entropy can be measured.");
        }

        if (request.WeightBitEntropy)
        {
            report.WeightBitEntropies = new[] { LossAttributionAnalyzer.ComputeHalfBitEntropy("parameters", ToHalfBits(model.GetParameters())) };
        }

        return report;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to FP16 bits, run once at the end of training.")]
    private static ushort[] ToHalfBits(Vector<T> parameters)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var span = parameters.AsSpan();
        var values = new ushort[span.Length];
        for (int i = 0; i < values.Length; i++) values[i] = AiDotNet.Diagnostics.HalfBits.FromDouble(numOps.ToDouble(span[i]));
        return values;
    }

    /// <summary>
    /// The streaming path's held-out data for the report: the first samples of the configured validation loader
    /// (unshuffled, with the same preprocessing the streaming validation applies), stacked into one batch. Returns
    /// defaults, with the reason, when no report is requested, no validation loader is configured, or its samples are
    /// not tensors that stack into one batch.
    /// </summary>
    private async Task<(TInput? X, TOutput? Y, string? Reason)> CollectStreamingLossAttributionDataAsync()
    {
        if (!IsLossAttributionRequested || _profilingConfig is not { Enabled: true } config)
        {
            return (default, default, null);
        }

        if (_streamingTrainingOptions?.ValidationLoader is not { } loader)
        {
            return (default, default,
                "The streaming build has no StreamingTrainingOptions.ValidationLoader, so there is no held-out data; " +
                "the token-level sections were not measured.");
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
                if (input is not Tensor<T> x || output is not Tensor<T> y)
                {
                    return (default, default, "The streaming validation samples are not tensors; the token-level sections were not measured.");
                }

                xs.Add(x);
                ys.Add(y);
            }

            if (xs.Count >= max) break;
        }

        if (xs.Count == 0)
        {
            return (default, default, "The streaming validation loader yielded no samples; the token-level sections were not measured.");
        }

        if (!TryStackTensorBatch(xs.ToArray(), out var stackedX) || stackedX is not TInput batchX
            || !TryStackTensorBatch(ys.ToArray(), out var stackedY) || stackedY is not TOutput batchY)
        {
            return (default, default, "The streaming validation samples do not stack into one batch; the token-level sections were not measured.");
        }

        return (batchX, batchY, null);
    }
}
