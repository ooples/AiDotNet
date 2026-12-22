using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// FDY-SED's supervised loss (Nam et al. 2022, Sec. 3): the binary cross-entropy of every frame, plus half of that of the whole clip.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>Labels per frame are <c>[B, T, classes]</c>, or <c>[T, classes]</c> for one clip. The clip's label is then the largest of its frames'.
/// Labels <c>[B, classes]</c> only say what occurs in a clip, so only the clip's part counts.</para>
/// <para><b>For Beginners:</b> Marking when a sound starts and stops takes long; noting that it occurs is quick. The network learns from
/// both.</para>
/// </remarks>
internal sealed class FDYSEDLoss<T> : LossFunctionBase<T>
{
    private const double ClipWeight = 0.5;
    private const double Floor = 1e-30;

    private readonly BinaryCrossEntropyWithLogitsLoss<T> _scores = new();
    private readonly SmoothedEventLoss<T> _labels;

    /// <summary>Initializes the loss.</summary>
    /// <param name="smoothing">How far labels move from 0 and 1 toward one half.</param>
    internal FDYSEDLoss(double smoothing = 0) => _labels = new SmoothedEventLoss<T>(smoothing);

    /// <inheritdoc />
    /// <remarks>Vectors do not say which values belong to a frame, so these are plain scores.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual) => _labels.CalculateLoss(predicted, actual);

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        target = _labels.Smoothed(target);
        // Layers of the caller's own return scores without shares.
        if (predicted.Rank != 3 || predicted.Shape[2] % 2 != 0 || target.Shape[target.Rank - 1] != predicted.Shape[2] / 2)
            return _scores.ComputeTapeLoss(predicted, target);

        int batch = predicted.Shape[0], frames = predicted.Shape[1], classes = predicted.Shape[2] / 2;
        if (target.Length == batch * classes && (frames > 1 || target.Rank < 3))
            return Clip(predicted, Engine.Reshape(target, new[] { batch, classes }));
        if (target.Length != batch * frames * classes)
            throw new ArgumentException($"Expected labels [{batch}, {frames}, {classes}] or [{batch}, {classes}], got [{string.Join(",", target.Shape.ToArray())}].", nameof(target));

        target = Engine.Reshape(target, new[] { batch, frames, classes });
        return Engine.TensorAdd(_scores.ComputeTapeLoss(FrequencyDynamicNetworkLayer<T>.Frames(predicted), target),
            Clip(predicted, Engine.ReduceMax(target, new[] { 1 }, keepDims: false)));
    }

    private Tensor<T> Clip(Tensor<T> predicted, Tensor<T> label)
    {
        var (present, absent) = FrequencyDynamicNetworkLayer<T>.Clip(predicted);
        Tensor<T> Part(Tensor<T> of, Tensor<T> probability)
            => Engine.TensorMultiply(of, Engine.TensorLog(Engine.TensorAddScalar(probability, NumOps.FromDouble(Floor))));
        var likelihood = Engine.TensorAdd(Part(label, present), Part(Engine.TensorAddScalar(Engine.TensorNegate(label), NumOps.One), absent));
        return Engine.TensorMultiplyScalar(Engine.ReduceMean(Engine.Reshape(likelihood, new[] { likelihood.Length }), new[] { 0 }, keepDims: false),
            NumOps.FromDouble(-ClipWeight));
    }
}
