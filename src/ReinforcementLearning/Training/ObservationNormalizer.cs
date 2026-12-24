using AiDotNet.Preprocessing;
using Newtonsoft.Json;

namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>
/// Scales observations to mean 0 and variance 1, or divides them by fixed limits, and clips them to [-10, 10]. During
/// training the statistics follow the observations; afterwards they are fixed, and the trained model applies them to its inputs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class ObservationNormalizer<T> : TransformerBase<T, Vector<T>, Vector<T>>
{
    private const double Limit = 10.0;
    private const double Epsilon = 1e-8;

    [JsonProperty]
    private double[] _mean = Array.Empty<double>();
    [JsonProperty]
    private double[] _deviation = Array.Empty<double>();

    /// <inheritdoc/>
    public override bool SupportsInverseTransform => false;

    /// <summary>Takes over the current statistics.</summary>
    internal void Follow(RunningMoments moments)
    {
        _mean = moments.Mean.ToArray();
        _deviation = moments.Deviation(Epsilon).ToArray();
        IsFitted = true;
    }

    /// <summary>A scaling that divides every value by its limit and never changes.</summary>
    internal static ObservationNormalizer<T> DividingBy(double[] limits) => new()
    {
        _mean = new double[limits.Length],
        _deviation = (double[])limits.Clone(),
        IsFitted = true,
    };

    /// <summary>One observation has no spread, so fitting on it only centers.</summary>
    protected override void FitCore(Vector<T> data)
    {
        var moments = new RunningMoments();
        moments.Add(data.AsTensor().Cast<double>().ToVector());
        Follow(moments);
    }

    /// <inheritdoc/>
    protected override Vector<T> TransformCore(Vector<T> data)
    {
        if (data.Length != _mean.Length)
            throw new ArgumentException($"Expected an observation of {_mean.Length} values, got {data.Length}.", nameof(data));
        var scaled = Engine.Divide(
            Engine.Subtract(data.AsTensor().Cast<double>().ToVector(), new Vector<double>(_mean)), new Vector<double>(_deviation));
        return Engine.Clamp(scaled, -Limit, Limit).AsTensor().Cast<T>().ToVector();
    }
}
