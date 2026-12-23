using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.Speaker;

/// <summary>
/// Permutation-invariant powerset cross-entropy (Plaquet and Bredin 2023, Sec. 2): the speakers of a recording are first put in the
/// order that fits the network's answer best, because their numbering means nothing.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Predictions are log probabilities <c>[B, T, classes]</c>. Targets are who talks, <c>[B, T, speakers]</c>, or shares of the classes,
/// <c>[B, T, classes]</c>, which are taken as they are.</para>
/// <para><b>For Beginners:</b> If the network calls Ann "1" and Bob "2" while the labels say the opposite, it is still right. This loss
/// does not punish it.</para>
/// </remarks>
internal sealed class PowersetDiarizationLoss<T> : LossFunctionBase<T>
{
    private readonly SpeakerPowerset _powerset;

    /// <summary>Initializes the loss.</summary>
    internal PowersetDiarizationLoss(SpeakerPowerset powerset) => _powerset = powerset;

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
        => ComputeTapeLoss(new Tensor<T>(predicted.ToArray(), new[] { predicted.Length / _powerset.Sets.Count, _powerset.Sets.Count }),
            new Tensor<T>(actual.ToArray(), new[] { actual.Length })).ToArray()[0];

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        int classes = _powerset.Sets.Count, speakers = _powerset.Speakers;
        if (predicted.Rank is < 2 or > 3 || predicted.Shape[predicted.Rank - 1] != classes)
            throw new ArgumentException($"Expected scores [batch, frames, {classes}], got [{string.Join(",", predicted.Shape.ToArray())}].", nameof(predicted));
        int batch = predicted.Rank == 3 ? predicted.Shape[0] : 1, rows = predicted.Length / classes;
        Tensor<T> shares;
        if (target.Length == predicted.Length) shares = Engine.Reshape(target, predicted._shape);
        else if (target.Length == rows * speakers) shares = Classes(predicted, target, batch, rows / batch).Cast<T>();
        else
            throw new ArgumentException($"Expected labels [{batch}, {rows / batch}, {speakers}] or [{batch}, {rows / batch}, {classes}], got [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        var sum = Engine.ReduceSum(Engine.Reshape(Engine.TensorMultiply(shares, predicted), new[] { predicted.Length }), new[] { 0 }, keepDims: false);
        return Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(-1.0 / rows));
    }

    private Tensor<double> Classes(Tensor<T> predicted, Tensor<T> target, int batch, int frames)
    {
        int classes = _powerset.Sets.Count, speakers = _powerset.Speakers;
        var active = _powerset.Decode(ConversionsHelper.ToDoubles<T>(predicted.ToArray()));
        var labels = ConversionsHelper.ToDoubles<T>(target.ToArray());
        var shares = new double[predicted.Length];
        for (int b = 0; b < batch; b++)
        {
            int first = b * frames;
            // The mean squared difference of every pair of a speaker of the network's and one of the labels'.
            var costs = Enumerable.Range(0, speakers).Select(label => Enumerable.Range(0, speakers).Select(speaker => Enumerable.Range(first, frames)
                .Average(f => Math.Pow((active[f][speaker] ? 1 : 0) - labels[(f * speakers) + label], 2))).ToArray()).ToArray();
            double most = costs.Max(row => row.Max());
            var order = SpeakerPowerset.Pair(costs.Select(row => row.Select(c => most + 1 - c).ToArray()).ToArray(), speakers);
            for (int f = first; f < first + frames; f++)
                shares[(f * classes) + _powerset.Encode(speaker => labels[(f * speakers) + order[speaker]])] = 1;
        }

        return new Tensor<double>(shares, predicted._shape);
    }
}
