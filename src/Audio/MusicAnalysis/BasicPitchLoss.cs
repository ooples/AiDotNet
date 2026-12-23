using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Basic Pitch's training loss (Bittner et al. 2022, section 2.3): the sum of binary cross-entropies for the notes, the
/// onsets and the contours, with labels smoothed by 0.2 and the rare onsets weighted 0.95 against 0.05.
/// </summary>
/// <remarks>
/// Follows <c>transcription_loss</c> and <c>weighted_transcription_loss</c> in Spotify's <c>basic_pitch/models.py</c>:
/// positive and zero onset targets are averaged separately before they are weighted.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class BasicPitchLoss<T> : LossFunctionBase<T>
{
    private const double LabelSmoothing = 0.2;
    private const double PositiveOnsetWeight = 0.95;
    private readonly int _notes;
    private readonly int _contourBins;

    /// <param name="notes">Notes of the note and onset outputs.</param>
    /// <param name="contourBins">Bins of the contour output.</param>
    internal BasicPitchLoss(int notes, int contourBins)
    {
        if (notes <= 0) throw new ArgumentOutOfRangeException(nameof(notes));
        if (contourBins <= 0) throw new ArgumentOutOfRangeException(nameof(contourBins));
        _notes = notes;
        _contourBins = contourBins;
    }

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        int width = (2 * _notes) + _contourBins;
        if (predicted.Length == 0 || predicted.Length % width != 0)
            throw new ArgumentException($"The length {predicted.Length} is not a positive multiple of {width} outputs per frame.", nameof(predicted));
        var shape = new[] { predicted.Length / width, width };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int width = (2 * _notes) + _contourBins;
        if (predicted.Shape[predicted.Rank - 1] != width || target.Length != predicted.Length)
            throw new ArgumentException($"Expected predictions and targets with {width} outputs per frame, got [{string.Join(",", predicted.Shape.ToArray())}] and [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        int frames = predicted.Length / width;
        var p = Engine.Reshape(predicted, new[] { frames, width });
        var y = Engine.Reshape(target, new[] { frames, width });
        var losses = CrossEntropy(p, y);

        Tensor<T> Part(Tensor<T> x, int start, int count) => Engine.TensorSlice(x, new[] { 0, start }, new[] { frames, count });
        var both = new[] { 0, 1 };
        var note = Engine.ReduceMean(Part(losses, 0, _notes), both, keepDims: false);
        var contour = Engine.ReduceMean(Part(losses, 2 * _notes, _contourBins), both, keepDims: false);

        var onset = Part(losses, _notes, _notes);
        var negative = Engine.TensorEquals(Part(y, _notes, _notes), NumOps.Zero);
        var positive = Engine.ScalarMinusTensor(NumOps.One, negative);
        Tensor<T> MaskedMean(Tensor<T> mask, double weight) => Engine.TensorMultiplyScalar(
            Engine.TensorDivide(
                Engine.ReduceSum(Engine.TensorMultiply(onset, mask), both, keepDims: false),
                Engine.TensorClampMin(Engine.ReduceSum(mask, both, keepDims: false), NumOps.One)),
            NumOps.FromDouble(weight));
        var onsets = Engine.TensorAdd(MaskedMean(negative, 1 - PositiveOnsetWeight), MaskedMean(positive, PositiveOnsetWeight));
        return Engine.TensorAdd(Engine.TensorAdd(note, contour), onsets);
    }

    // Keras's binary_crossentropy with label smoothing, per element.
    private Tensor<T> CrossEntropy(Tensor<T> predicted, Tensor<T> target)
    {
        var p = Engine.TensorClamp(predicted, NumOps.FromDouble(1e-7), NumOps.FromDouble(1 - 1e-7));
        var y = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(target, NumOps.FromDouble(1 - LabelSmoothing)), NumOps.FromDouble(0.5 * LabelSmoothing));
        return Engine.TensorNegate(Engine.TensorAdd(
            Engine.TensorMultiply(y, Engine.TensorLog(p)),
            Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, y), Engine.TensorLog(Engine.ScalarMinusTensor(NumOps.One, p)))));
    }
}
