using AiDotNet.Diagnostics;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet;

/// <summary>
/// End-of-training loss attribution (<see cref="ProfilingConfig.EnableLossAttribution"/>,
/// <see cref="ProfilingConfig.EnableWeightEntropyCalorimeter"/>, <see cref="ProfilingConfig.EnableBitPlaneSensitivity"/>):
/// the build's own training and validation NLL, the weight sections, and the evaluation measured on the trained model
/// with the held-out data the build already holds, attached to the result and to its profile report.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    // The measured evaluation sections of the build in progress and the model they were measured on, taken by
    // AttachLossAttribution for that model's result.
    private (IFullModel<T, TInput, TOutput> Model, LossAttributionMeasurement Measurement)? _pendingLossAttribution;

    private bool IsLossAttributionRequested =>
        _profilingConfig is { } config
        && (config.EnableLossAttribution || config.EnableWeightEntropyCalorimeter || config.EnableBitPlaneSensitivity);

    /// <summary>
    /// Fails before training when the loss-attribution flags cannot take effect, rather than silently producing no
    /// report after it. Also drops a measurement a previous build left behind.
    /// </summary>
    private void ValidateLossAttributionConfiguration()
    {
        _pendingLossAttribution = null;
        if (!IsLossAttributionRequested || _profilingConfig is not { } config) return;
        if (!config.Enabled)
        {
            throw new InvalidOperationException(
                "ProfilingConfig.EnableLossAttribution / EnableWeightEntropyCalorimeter / EnableBitPlaneSensitivity attach " +
                "their report to the result and its profile report, which are produced only when ProfilingConfig.Enabled is true.");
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

    private LossAttributionRequest CreateLossAttributionRequest(ProfilingConfig config, string? evaluationSplit) => new()
    {
        TokenMetrics = config.EnableLossAttribution,
        WeightBitEntropy = config.EnableWeightEntropyCalorimeter,
        BitPlaneSensitivity = config.EnableBitPlaneSensitivity,
        MaxLayers = config.LossAttributionMaxLayers,
        MaxEvalSamples = config.LossAttributionMaxEvalSamples,
        Seed = ResolveLossAttributionSeed(),
        BatchSize = ResolveConfiguredDirectBatchSize(32),
        EvaluationSplit = evaluationSplit,
    };

    /// <summary>
    /// Measures the evaluation sections on <paramref name="model"/> with the held-out <paramref name="evalX"/> /
    /// <paramref name="evalY"/> and keeps them for <see cref="AttachLossAttribution"/>. Never throws: a failure is
    /// recorded in <see cref="LossAttributionReport.Error"/>, and the trained model is returned unchanged.
    /// </summary>
    /// <param name="session">The profiler session the measurement is timed in.</param>
    /// <param name="model">The trained model.</param>
    /// <param name="evalX">The held-out inputs, or default when there are none.</param>
    /// <param name="evalY">The held-out targets, or default when there are none.</param>
    /// <param name="evaluationSplit">Which split <paramref name="evalX"/> came from, recorded in the report.</param>
    /// <param name="trainingTargets">The training targets, used only to rank target classes by frequency.</param>
    /// <param name="notes">Reasons recorded before measurement (such as why no held-out data is available).</param>
    private void MeasureLossAttribution(
        ProfilerSession? session,
        IFullModel<T, TInput, TOutput>? model,
        TInput? evalX,
        TOutput? evalY,
        string? evaluationSplit,
        TOutput? trainingTargets = default,
        IEnumerable<string>? notes = null)
    {
        _pendingLossAttribution = null;
        if (model is null || !IsLossAttributionRequested || _profilingConfig is not { Enabled: true } config) return;
        LossAttributionMeasurement measurement;
        using (session?.Scope("LossAttribution"))
        {
            measurement = SafeMeasureLossAttribution(
                model, evalX, evalY, trainingTargets, CreateLossAttributionRequest(config, evaluationSplit));
        }

        if (notes is not null)
        {
            foreach (var note in notes) measurement.AddNote(note);
        }

        _pendingLossAttribution = (model, measurement);
    }

    private LossAttributionMeasurement SafeMeasureLossAttribution(
        IFullModel<T, TInput, TOutput> model, TInput? evalX, TOutput? evalY, TOutput? trainingTargets, LossAttributionRequest request)
    {
        string? failure = null;
        if (TryReportPart(BuildReport.LossAttribution, "The loss attribution", null, () =>
            {
                try
                {
                    return ComputeLossAttribution(model, evalX, evalY, trainingTargets, request);
                }
                catch (Exception ex)
                {
                    failure = $"{ex.GetType().Name}: {ex.Message}";
                    throw;
                }
            }, out var measurement))
        {
            return measurement;
        }

        return new LossAttributionMeasurement
        {
            ModelName = model.GetType().Name,
            EvaluationSplit = request.EvaluationSplit,
            Error = failure ?? "The measurement was skipped.",
        };
    }

    // Builds the loss-attribution report that ProfilingConfig.EnableLossAttribution / EnableWeightEntropyCalorimeter /
    // EnableBitPlaneSensitivity ask for, from the trained model, the build's own training and validation predictions and
    // the evaluation the build measured on its held-out data, and attaches it to the result (and to its profiling report
    // when one was captured). Runs from AttachDiagnostics, so every path that returns a model (in-memory and streaming
    // builds, LoadModel, DeserializeModel) reports it; a path without held-out data reports why in Notes.
    private void AttachLossAttribution(AiModelResult<T, TInput, TOutput> result)
    {
        var pending = _pendingLossAttribution;
        _pendingLossAttribution = null;
        if (_profilingConfig is not { Enabled: true } config
            || !IsLossAttributionRequested
            || result.Model is not { } model)
        {
            return;
        }

        // The build's measurement belongs to this result only when it was measured on this result's model.
        var measured = pending is { } p
            && (ReferenceEquals(p.Model, model) || ReferenceEquals(UnwrapForLossAttribution(p.Model), UnwrapForLossAttribution(model)))
            ? p.Measurement
            : SafeMeasureLossAttribution(model, default, default, default, CreateLossAttributionRequest(config, null));

        var numOps = MathHelper.GetNumericOperations<T>();
        var weightEntropies = new List<WeightEntropySummary>();
        var mantissaPrecisions = new List<MantissaPrecisionSummary>();
        if (config.EnableWeightEntropyCalorimeter)
        {
            double nominalBits = NominalBitsPerWeight();
            foreach (var (name, parameters, weightMatrix) in ParameterGroups(model))
            {
                var values = new float[parameters.Length];
                numOps.ToFloatSpan(parameters.AsSpan(), values);
                // Redundancy is measured between rows of the layer's weight matrix alone (no biases); a group without
                // one reports it as not measured.
                int rows = 0, cols = 0;
                float[] matrix = Array.Empty<float>();
                if (weightMatrix is { Rank: >= 2, Length: > 0 } weights && weights.Shape[0] >= 2)
                {
                    rows = weights.Shape[0];
                    cols = weights.Length / rows;
                    var weightValues = weights.ToArray();
                    matrix = new float[weightValues.Length];
                    numOps.ToFloatSpan(weightValues, matrix);
                }
                weightEntropies.Add(LossAttributionAnalyzer.AnalyzeWeights(
                    name, values, rows: rows, cols: cols, nominalBitsPerWeight: nominalBits,
                    numBins: config.WeightEntropyBins, matrix: matrix));
                mantissaPrecisions.Add(LossAttributionAnalyzer.AnalyzeMantissaPrecision(name, values));
            }
        }

        double validationNll = double.NaN;
        double? trainingNll = null;
        long evaluatedTokens = 0;
        if (config.EnableLossAttribution
            && NegativeLogLikelihoodKindOf(model.DefaultLossFunction) is { } kind
            && result.OptimizationResult is { } optimization)
        {
            if (TryMeanLoss(kind, optimization.ValidationResult, numOps, out double validation, out long count))
            {
                validationNll = validation;
                evaluatedTokens = count;
            }
            if (TryMeanLoss(kind, optimization.TrainingResult, numOps, out double training, out _))
                trainingNll = training;
        }

        var report = measured.ToReport(validationNll, trainingNll, evaluatedTokens, weightEntropies, mantissaPrecisions);
        result.LossAttributionReport = report;
        if (result.ProfilingReport is { } profile)
            profile.LossAttribution = report;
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

    private static LossAttributionMeasurement ComputeLossAttribution(
        IFullModel<T, TInput, TOutput> model, TInput? evalX, TOutput? evalY, TOutput? trainingTargets, LossAttributionRequest request)
    {
        var inner = UnwrapForLossAttribution(model);
        if (inner is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            var networkReport = network.MeasureLossAttribution(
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
        var report = new LossAttributionMeasurement { ModelName = model.GetType().Name, EvaluationSplit = request.EvaluationSplit };
        if (request.TokenMetrics || request.BitPlaneSensitivity)
        {
            report.AddNote(
                $"The returned model {inner.GetType().Name} is not a neural network (it may be a compressed or other wrapper); " +
                "only the parameter entropy can be measured.");
        }

        if (request.WeightBitEntropy)
        {
            report.WeightBitEntropies = new[] { LossAttributionAnalyzer.ComputeHalfBitEntropy("parameters", ToHalfBits(inner.GetParameters())) };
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

    // One group per parameterized layer for a neural network (with the layer's weight matrix, when it has one),
    // otherwise the model's whole parameter vector.
    private static IEnumerable<(string Name, Vector<T> Parameters, Tensor<T>? WeightMatrix)> ParameterGroups(
        IFullModel<T, TInput, TOutput> model)
    {
        if (model is NeuralNetworkBase<T> network)
        {
            var layers = network.LayersReadOnly;
            for (int i = 0; i < layers.Count; i++)
            {
                if (layers[i].ParameterCount > 0)
                    yield return ($"{i}:{layers[i].GetType().Name}", layers[i].GetParameters(), layers[i].GetWeights());
            }
            yield break;
        }

        yield return (model.GetType().Name, model.GetParameters(), null);
    }

    // The losses whose value is a negative log-likelihood, and how their predictions and targets are laid out.
    private static NegativeLogLikelihoodKind? NegativeLogLikelihoodKindOf(ILossFunction<T> loss) => loss switch
    {
        SparseCategoricalCrossEntropyLoss<T> => NegativeLogLikelihoodKind.SparseCategorical,
        CrossEntropyWithLogitsLoss<T> => NegativeLogLikelihoodKind.CategoricalLogits,
        CrossEntropyLoss<T> or CategoricalCrossEntropyLoss<T> => NegativeLogLikelihoodKind.Categorical,
        BinaryCrossEntropyWithLogitsLoss<T> => NegativeLogLikelihoodKind.BinaryLogits,
        BinaryCrossEntropyLoss<T> => NegativeLogLikelihoodKind.Binary,
        _ => null,
    };

    // The mean NLL per row (one row per sample or token, the class axis last) or per element for binary losses. The
    // loss's own CalculateLoss is not used: on flattened vectors it sums over rows and classes, normalizes logits across
    // rows and reads every sparse label from the first row; and a model trained on logits may predict probabilities.
    private static bool TryMeanLoss(
        NegativeLogLikelihoodKind kind,
        OptimizationResult<T, TInput, TOutput>.DatasetResult? data,
        INumericOperations<T> numOps,
        out double meanLoss,
        out long count)
    {
        meanLoss = double.NaN;
        count = 0;
        if (data is null || data.Predictions is not { } predictions || data.Y is not { } targets)
            return false;
        if (!TryFlatten(predictions, numOps, out var predicted, out int classes)
            || !TryFlatten(targets, numOps, out var actual, out _))
        {
            return false;
        }

        return LossAttributionAnalyzer.TryMeanNegativeLogLikelihood(kind, predicted, classes, actual, out meanLoss, out count);
    }

    // The values of a prediction or target in row-major order, with the size of its last (class) axis.
    [AiDotNet.Attributes.ScalarKernel("Copies each prediction and target value once into the double buffer the report's NLL is computed from.")]
    private static bool TryFlatten(TOutput value, INumericOperations<T> numOps, out double[] values, out int lastAxis)
    {
        switch (value)
        {
            case Tensor<T> tensor:
            {
                var data = tensor.ToArray();
                values = new double[data.Length];
                for (int i = 0; i < data.Length; i++)
                    values[i] = numOps.ToDouble(data[i]);
                lastAxis = tensor.Rank >= 2 ? tensor.Shape[tensor.Rank - 1] : 1;
                break;
            }
            case Matrix<T> matrix:
            {
                values = new double[matrix.Rows * matrix.Columns];
                for (int r = 0; r < matrix.Rows; r++)
                {
                    for (int c = 0; c < matrix.Columns; c++)
                        values[r * matrix.Columns + c] = numOps.ToDouble(matrix[r, c]);
                }
                lastAxis = matrix.Columns;
                break;
            }
            default:
            {
                Vector<T> flat;
                try
                {
                    flat = ConversionsHelper.ConvertToVector<T, TOutput>(value);
                }
                catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
                {
                    values = Array.Empty<double>();
                    lastAxis = 0;
                    return false;
                }
                values = new double[flat.Length];
                for (int i = 0; i < values.Length; i++)
                    values[i] = numOps.ToDouble(flat[i]);
                lastAxis = 1;
                break;
            }
        }

        return values.Length > 0;
    }

    private static double NominalBitsPerWeight() =>
        typeof(T) == typeof(double) ? 64.0
        : typeof(T) == typeof(float) ? 32.0
#if NET5_0_OR_GREATER
        : typeof(T) == typeof(Half) ? 16.0
#endif
        : 32.0;
}
