using AiDotNet.Diagnostics;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Measured loss attribution shared by every neural network: FP16 stored-bit entropy of each layer's parameter
/// tensors, held-out token NLL and stored information, per-layer zero-ablation and bit-plane sensitivity, and NLL
/// stratification. Produced at the end of training when the profiling configuration asks for it.
/// </summary>
public abstract partial class NeuralNetworkBase<T>
{
    private static readonly int[] FrequencyRankBounds = { 0, 9, 99, 999, 9999, 99999 };
    private static readonly int[] PositionBounds = { 15, 63, 255, 1023, 4095, 16383 };

    /// <summary>How the network's output encodes the categorical distribution its loss scores.</summary>
    private enum CategoricalOutputKind
    {
        Logits,
        Probabilities,
    }

    /// <summary>
    /// Measures the loss-attribution report on the trained network. Sections that cannot be measured (no evaluation
    /// data, or a loss that is not a categorical likelihood over the last output axis) are left <c>null</c>. Every
    /// parameter is restored bit-for-bit before this returns, also on failure.
    /// </summary>
    internal LossAttributionReport ComputeLossAttribution(Tensor<T>? evalInput, Tensor<T>? evalTarget, LossAttributionRequest request)
    {
        if (request is null) throw new ArgumentNullException(nameof(request));
        var report = new LossAttributionReport { ModelName = GetType().Name };
        bool wasTraining = IsTrainingMode;
        try
        {
            SetTrainingMode(false);
            if (request.WeightBitEntropy)
            {
                report.WeightBitEntropies = CollectLayerWeightBitEntropies();
            }

            if ((request.TokenMetrics || request.BitPlaneSensitivity)
                && evalInput is not null && evalTarget is not null
                && PrepareTokenEvaluation(evalInput, evalTarget, request.MaxEvalSamples) is { } eval)
            {
                MeasureTokenSections(report, eval, request);
            }
        }
        finally
        {
            if (wasTraining) SetTrainingMode(true);
        }

        return report;
    }

    private sealed class TokenEvaluation
    {
        public TokenEvaluation(Tensor<T> input, int samples, CategoricalOutputKind kind, int[] outputShape, int[] targets, float[] logits)
        {
            Input = input;
            Samples = samples;
            Kind = kind;
            OutputShape = outputShape;
            Targets = targets;
            Logits = logits;
        }

        public Tensor<T> Input { get; }
        public int Samples { get; }
        public CategoricalOutputKind Kind { get; }
        public int[] OutputShape { get; }
        public int[] Targets { get; }
        public float[] Logits { get; }
        public int Classes => OutputShape[OutputShape.Length - 1];
    }

    private void MeasureTokenSections(LossAttributionReport report, TokenEvaluation eval, LossAttributionRequest request)
    {
        int classes = eval.Classes;
        var nll = LossAttributionAnalyzer.ComputeTokenNll(eval.Logits, classes, eval.Targets);
        report.EvaluatedSamples = eval.Samples;
        var summary = LossAttributionAnalyzer.SummarizeTokenNll(nll, classes);
        report.TokenNll = summary;

        var ranks = LossAttributionAnalyzer.FrequencyRanks(eval.Targets);
        var (rankBounds, rankLabels) = LossAttributionAnalyzer.BuildBuckets(ranks.Length == 0 ? 0 : ranks.Max(), FrequencyRankBounds, "rank");
        report.TokenFrequencyBuckets = LossAttributionAnalyzer.StratifyByBounds(nll, ranks, rankBounds, rankLabels);

        if (eval.OutputShape.Length >= 3)
        {
            int positions = eval.OutputShape[eval.OutputShape.Length - 2];
            var keys = new int[nll.Length];
            for (int r = 0; r < keys.Length; r++) keys[r] = r % positions;
            var (posBounds, posLabels) = LossAttributionAnalyzer.BuildBuckets(positions - 1, PositionBounds, "position");
            report.ContextPositionBuckets = LossAttributionAnalyzer.StratifyByBounds(nll, keys, posBounds, posLabels);
        }

        if (!TryGetLayerSlices(out var original, out var slices))
        {
            return;
        }

        var probed = slices.Where(s => s.Length > 0).Take(Math.Max(0, request.MaxLayers)).ToList();
        var numOps = MathHelper.GetNumericOperations<T>();
        float[] Evaluate() => ToLogits(Predict(eval.Input), eval.Kind);
        try
        {
            if (request.TokenMetrics)
            {
                double baseline = summary.MeanNllNats;
                var ablations = new List<LayerAblationEntry>(probed.Count);
                foreach (var slice in probed)
                {
                    var zeroed = CopyVector(original);
                    zeroed.AsWritableSpan().Slice(slice.Offset, slice.Length).Fill(numOps.Zero);
                    SetParameters(zeroed);
                    double ablated = LossAttributionAnalyzer.MeanNll(Evaluate(), classes, eval.Targets, 1.0);
                    SetParameters(CopyVector(original));
                    ablations.Add(new LayerAblationEntry
                    {
                        LayerIndex = slice.Index,
                        LayerName = slice.Name,
                        ParameterCount = slice.Length,
                        BaselineNllNats = baseline,
                        AblatedNllNats = ablated,
                        DeltaNllNats = ablated - baseline,
                    });
                }

                report.LayerAblations = ablations;
            }

            if (request.BitPlaneSensitivity)
            {
                var planes = new List<LayerBitPlaneSensitivity>(probed.Count);
                foreach (var slice in probed)
                {
                    var weights = ToSingles(original.AsSpan().Slice(slice.Offset, slice.Length));
                    void Apply(float[] w)
                    {
                        var candidate = CopyVector(original);
                        WriteSingles(w, candidate.AsWritableSpan().Slice(slice.Offset, slice.Length));
                        SetParameters(candidate);
                    }

                    try
                    {
                        planes.Add(LossAttributionAnalyzer.MeasureBitPlanesCore(
                            slice.Index, slice.Name, weights, Apply, Evaluate, eval.Targets, classes,
                            unchecked(request.Seed * 31 + slice.Index)));
                    }
                    finally
                    {
                        SetParameters(CopyVector(original));
                    }
                }

                report.BitPlaneSensitivities = planes;
            }
        }
        finally
        {
            SetParameters(CopyVector(original));
        }

        var restored = GetParameters();
        var cmp = EqualityComparer<T>.Default;
        var a = restored.AsSpan();
        var b = original.AsSpan();
        bool identical = a.Length == b.Length;
        for (int i = 0; identical && i < a.Length; i++) identical = cmp.Equals(a[i], b[i]);
        if (!identical)
        {
            throw new InvalidOperationException(
                $"{GetType().Name}: the loss-attribution probes did not restore the original parameters exactly.");
        }
    }

    private readonly struct LayerSlice
    {
        public LayerSlice(int index, string name, int offset, int length)
        {
            Index = index;
            Name = name;
            Offset = offset;
            Length = length;
        }

        public int Index { get; }
        public string Name { get; }
        public int Offset { get; }
        public int Length { get; }
    }

    /// <summary>
    /// Locates each layer's slice of the flat parameter vector (layers come first, in order) and verifies it against
    /// the layer's own parameters, so a probe written into the flat vector changes exactly that layer.
    /// </summary>
    private bool TryGetLayerSlices(out Vector<T> parameters, out List<LayerSlice> slices)
    {
        parameters = GetParameters();
        slices = new List<LayerSlice>();
        var cmp = EqualityComparer<T>.Default;
        var all = parameters.AsSpan();
        int offset = 0;
        var layers = Layers;
        for (int i = 0; i < layers.Count; i++)
        {
            var own = layers[i].GetParameters();
            int length = own.Length;
            if (offset > all.Length - length) return false;
            var ownSpan = own.AsSpan();
            for (int j = 0; j < length; j++)
            {
                if (!cmp.Equals(all[offset + j], ownSpan[j])) return false;
            }

            slices.Add(new LayerSlice(i, layers[i].LayerName, offset, length));
            offset += length;
        }

        return true;
    }

    private List<WeightBitEntropy> CollectLayerWeightBitEntropies()
    {
        var result = new List<WeightBitEntropy>();
        var layers = Layers;
        for (int i = 0; i < layers.Count; i++)
        {
            var layer = layers[i];
            var flat = layer.GetParameters();
            if (flat.Length == 0) continue;
            var tensors = layer is Layers.LayerBase<T> layerBase ? layerBase.GetTrainableParameters() : null;
            if (tensors is { Count: > 0 } && tensors.Sum(t => (long)(t?.Length ?? 0)) == flat.Length)
            {
                for (int j = 0; j < tensors.Count; j++)
                {
                    var tensor = tensors[j];
                    if (tensor is null || tensor.Length == 0) continue;
                    result.Add(LossAttributionAnalyzer.ComputeWeightBitEntropy(
                        $"{i}:{layer.LayerName}[{j}]({string.Join("x", tensor._shape)})", TensorToSingles(tensor)));
                }
            }
            else
            {
                result.Add(LossAttributionAnalyzer.ComputeWeightBitEntropy($"{i}:{layer.LayerName}", ToSingles(flat.AsSpan())));
            }
        }

        return result;
    }

    /// <summary>
    /// Takes the first <paramref name="maxSamples"/> evaluation samples, runs the network, and reads one target class
    /// per output row. Returns <c>null</c> when the loss is not a categorical likelihood over the last output axis,
    /// or the targets are neither one-hot rows nor class indices.
    /// </summary>
    private TokenEvaluation? PrepareTokenEvaluation(Tensor<T> input, Tensor<T> target, int maxSamples)
    {
        if (input.Rank == 0 || target.Rank == 0 || maxSamples <= 0) return null;
        int samples = Math.Min(Math.Min(input._shape[0], target._shape[0]), maxSamples);
        if (samples <= 0) return null;
        var x = TakeLeading(input, samples);
        var y = TakeLeading(target, samples);

        var output = Predict(x);
        var kind = ResolveCategoricalOutput(DefaultLossFunction, output.Rank);
        if (kind is null || output.Rank < 2) return null;
        var shape = output._shape.ToArray();
        var logits = ToLogits(output, kind.Value);
        int classes = shape[shape.Length - 1];
        if (classes < 2 || logits.Length == 0) return null;
        int rows = logits.Length / classes;
        var targets = ReadTargets(y, shape, rows, classes);
        return targets is null ? null : new TokenEvaluation(x, samples, kind.Value, shape, targets, logits);
    }

    private static CategoricalOutputKind? ResolveCategoricalOutput(ILossFunction<T> loss, int outputRank)
    {
        switch (loss)
        {
            case LossFunctions.CrossEntropyWithLogitsLoss<T> logitsLoss:
                if (logitsLoss.ClassAxis is int axis && (axis < 0 ? outputRank + axis : axis) != outputRank - 1) return null;
                return CategoricalOutputKind.Logits;
            case LossFunctions.CrossEntropyLoss<T>:
            case LossFunctions.CategoricalCrossEntropyLoss<T>:
            case LossFunctions.SparseCategoricalCrossEntropyLoss<T>:
                return CategoricalOutputKind.Probabilities;
            default:
                return null;
        }
    }

    /// <summary>
    /// One class index per output row: from one-hot rows (target shape equals the output shape, every row exactly one
    /// 1 and otherwise 0), or from integral class indices shaped like the output without its class axis (optionally
    /// with a trailing 1). Anything else (soft targets, out-of-range indices) returns <c>null</c>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static int[]? ReadTargets(Tensor<T> target, int[] outputShape, int rows, int classes)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var targetShape = target._shape;
        var leading = outputShape.Take(outputShape.Length - 1).ToArray();
        var result = new int[rows];
        if (targetShape.SequenceEqual(outputShape))
        {
            for (int r = 0; r < rows; r++)
            {
                int hot = -1;
                for (int c = 0; c < classes; c++)
                {
                    double v = numOps.ToDouble(target.GetFlat(r * classes + c));
                    if (v == 1.0 && hot < 0) hot = c;
                    else if (v != 0.0) return null;
                }

                if (hot < 0) return null;
                result[r] = hot;
            }

            return result;
        }

        bool indexShape = targetShape.SequenceEqual(leading)
            || (targetShape.Length == outputShape.Length && targetShape[targetShape.Length - 1] == 1
                && targetShape.Take(targetShape.Length - 1).SequenceEqual(leading));
        if (!indexShape || target.Length != rows) return null;
        for (int r = 0; r < rows; r++)
        {
            double v = numOps.ToDouble(target.GetFlat(r));
            if (v < 0 || v >= classes || v != Math.Floor(v)) return null;
            result[r] = (int)v;
        }

        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static Tensor<T> TakeLeading(Tensor<T> source, int count)
    {
        if (source._shape[0] == count) return source;
        var shape = source._shape.ToArray();
        int stride = source.Length / shape[0];
        shape[0] = count;
        var result = new Tensor<T>(shape);
        for (int i = 0; i < count * stride; i++) result[i] = source.GetFlat(i);
        return result;
    }

    /// <summary>
    /// The output as logits: unchanged for a logits head, <c>ln p</c> for a probability head (whose log-softmax is
    /// <c>ln p</c> again when the row sums to 1, so the NLL is the head's own).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static float[] ToLogits(Tensor<T> output, CategoricalOutputKind kind)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var logits = new float[output.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            double v = numOps.ToDouble(output.GetFlat(i));
            logits[i] = kind == CategoricalOutputKind.Probabilities ? (float)Math.Log(v) : (float)v;
        }

        return logits;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static float[] ToSingles(ReadOnlySpan<T> values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new float[values.Length];
        for (int i = 0; i < result.Length; i++) result[i] = (float)numOps.ToDouble(values[i]);
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static float[] TensorToSingles(Tensor<T> tensor)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var result = new float[tensor.Length];
        for (int i = 0; i < result.Length; i++) result[i] = (float)numOps.ToDouble(tensor.GetFlat(i));
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Diagnostic conversion of each value to single precision, run once per probe at the end of training.")]
    private static void WriteSingles(float[] source, Span<T> destination)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < source.Length; i++) destination[i] = numOps.FromDouble(source[i]);
    }

    private static Vector<T> CopyVector(Vector<T> source)
    {
        var copy = new Vector<T>(source.Length);
        source.AsSpan().CopyTo(copy.AsWritableSpan());
        return copy;
    }
}
