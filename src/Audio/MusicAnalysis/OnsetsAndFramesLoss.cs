using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// The Onsets and Frames training loss (Hawthorne et al. 2018, equations 1 to 4): the cross-entropy of the onsets plus that
/// of the frames, with the frames of a note weighted toward its start.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>While a note's onset lasts its frames weigh 5; <c>k</c> frames later they weigh <c>5 / k</c>; frames where the note
/// is silent weigh 1. Both terms are averaged over the notes and frames, as in Magenta's code.</para>
/// <para><b>For Beginners:</b> A wrong answer at the start of a note costs more than one while it fades, because the
/// start is what a listener notices.</para>
/// </remarks>
internal sealed class OnsetsAndFramesLoss<T> : LossFunctionBase<T>
{
    private const double OnsetWeight = 5.0;
    private const double Epsilon = 1e-7;
    private readonly int _notes;

    internal OnsetsAndFramesLoss(int notes)
    {
        if (notes <= 0) throw new ArgumentOutOfRangeException(nameof(notes));
        _notes = notes;
    }

    /// <inheritdoc />
    /// <remarks>The values are read as one recording: a vector does not say where one ends and the next starts.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        int width = 2 * _notes;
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
        int width = 2 * _notes;
        if (predicted.Shape[predicted.Rank - 1] != width || target.Length != predicted.Length)
            throw new ArgumentException($"Expected predictions and targets with {width} outputs per frame, got [{string.Join(",", predicted.Shape.ToArray())}] and [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        int frames = predicted.Rank > 1 ? predicted.Shape[predicted.Rank - 2] : 1, batch = predicted.Length / (frames * width);
        var shape = new[] { batch, frames, width };
        var y = Engine.Reshape(target, shape);
        var losses = CrossEntropy(Engine.Reshape(predicted, shape), y);

        Tensor<T> Part(Tensor<T> x, int start) => Engine.TensorSlice(x, new[] { 0, 0, start }, new[] { batch, frames, _notes });
        var all = new[] { 0, 1, 2 };
        var onsets = Engine.ReduceMean(Part(losses, 0), all, keepDims: false);
        var weighted = Engine.TensorMultiply(Part(losses, _notes), FrameWeights(Part(y, 0), Part(y, _notes)));
        return Engine.TensorAdd(onsets, Engine.ReduceMean(weighted, all, keepDims: false));
    }

    // Equation 4, from the labels: how many frames each sounding note is past the last frame of its onset.
    internal Tensor<T> FrameWeights(Tensor<T> onsets, Tensor<T> frames)
    {
        int batch = onsets.Shape[0], count = onsets.Shape[1];
        var shape = new[] { batch, count, _notes };
        var number = Engine.TensorBroadcastTo(
            new Tensor<double>(Enumerable.Range(1, count).Select(t => (double)t).ToArray(), new[] { 1, count, 1 }).Cast<T>(), shape);

        // The latest onset frame so far (0: none), as a running maximum built by doubling shifts.
        var latest = Engine.TensorMultiply(onsets, number);
        for (int shift = 1; shift < count; shift *= 2)
        {
            var earlier = Engine.TensorSlice(latest, new[] { 0, 0, 0 }, new[] { batch, count - shift, _notes });
            latest = Engine.TensorMax(latest, Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { batch, shift, _notes }), earlier }, 1));
        }

        var none = Engine.TensorEquals(latest, NumOps.Zero);
        var weighted = Engine.TensorMultiply(frames, Engine.ScalarMinusTensor(NumOps.One, none));
        var past = Engine.TensorClampMin(Engine.TensorSubtract(number, latest), NumOps.One);
        var extra = Engine.TensorSubtractScalar(Engine.TensorDivide(Tensor<T>.CreateDefault(shape, NumOps.FromDouble(OnsetWeight)), past), NumOps.One);
        return Engine.TensorAddScalar(Engine.TensorMultiply(weighted, extra), NumOps.One);
    }

    // Magenta's tf_utils.log_loss, per element.
    private Tensor<T> CrossEntropy(Tensor<T> p, Tensor<T> y)
    {
        var epsilon = NumOps.FromDouble(Epsilon);
        var on = Engine.TensorMultiply(y, Engine.TensorLog(Engine.TensorAddScalar(p, epsilon)));
        var off = Engine.TensorMultiply(Engine.ScalarMinusTensor(NumOps.One, y),
            Engine.TensorLog(Engine.TensorAddScalar(Engine.ScalarMinusTensor(NumOps.One, p), epsilon)));
        return Engine.TensorNegate(Engine.TensorAdd(on, off));
    }
}
