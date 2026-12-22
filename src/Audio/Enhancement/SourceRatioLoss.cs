using AiDotNet.Audio.SourceSeparation;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// The negative scale-invariant signal-to-distortion ratio of recordings, in decibels, for the best assignment of predictions to
/// sources in each example (utterance-level permutation invariant training). TF-GridNet's loss (Wang et al. 2023, Sec. 2.3).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class SourceRatioLoss<T> : RecordingLoss<T>
{
    private const double Epsilon = 1e-8;
    private const int MostSources = 6;

    private readonly int _sources;

    internal SourceRatioLoss(int fft, int hop, int sources) : base(fft, hop, fft, framed: true)
    {
        if (sources <= 0 || sources > MostSources)
            throw new ArgumentOutOfRangeException(nameof(sources), sources, $"Every order of the sources is tried, so there can be 1 to {MostSources}.");
        _sources = sources;
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        var (p, t) = Rows(predicted, target);
        if (p.Shape[0] % _sources != 0) throw new ArgumentException($"Expected {_sources} sources per example, got {p.Shape[0]} in all.", nameof(predicted));
        Tensor<T> estimates = Recording(p), clean = Recording(t);
        int batch = p.Shape[0] / _sources, samples = clean.Shape[2];

        // Every estimate [B, S, 1, N] against every source [B, 1, S, N].
        var pairs = new[] { batch, _sources, _sources, samples };
        var e = Engine.TensorBroadcastTo(Engine.Reshape(estimates, new[] { batch, _sources, 1, samples }), pairs);
        var s = Engine.TensorBroadcastTo(Engine.Reshape(clean, new[] { batch, 1, _sources, samples }), pairs);
        Tensor<T> Sum(Tensor<T> x) => Engine.ReduceSum(x, new[] { 3 }, keepDims: true);
        Tensor<T> Safe(Tensor<T> x) => Engine.TensorAddScalar(x, NumOps.FromDouble(Epsilon));
        var scaled = Engine.TensorMultiply(Engine.TensorBroadcastTo(Engine.TensorDivide(Sum(Engine.TensorMultiply(e, s)), Safe(Sum(Engine.TensorSquare(s)))), pairs), s);
        var ratio = Engine.TensorDivide(Sum(Engine.TensorSquare(scaled)), Safe(Sum(Engine.TensorSquare(Engine.TensorSubtract(e, scaled)))));
        var decibels = Engine.TensorMultiplyScalar(Engine.TensorLog(Safe(ratio)), NumOps.FromDouble(10 / Math.Log(10)));
        if (_sources == 1) return Engine.TensorNegate(Mean(decibels));

        var flat = Engine.Reshape(decibels, new[] { batch, _sources * _sources });
        var orders = Orders(_sources).Select(order =>
        {
            var picks = order.Select((source, estimate) => (estimate * _sources) + source).ToArray();
            return Engine.ReduceMean(Engine.TensorIndexSelect(flat, new Tensor<int>(picks, new[] { _sources }), 1), new[] { 1 }, keepDims: true);
        }).ToArray();
        return Engine.TensorNegate(Mean(Engine.ReduceMax(Engine.TensorConcatenate(orders, 1), new[] { 1 }, false)));
    }

    private static IEnumerable<int[]> Orders(int count)
        => count == 1 ? new[] { new[] { 0 } }
            : Orders(count - 1).SelectMany(rest => Enumerable.Range(0, count).Select(at => rest.Take(at).Append(count - 1).Concat(rest.Skip(at)).ToArray()));
}
