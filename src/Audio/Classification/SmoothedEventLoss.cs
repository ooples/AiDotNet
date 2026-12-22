using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// The binary cross-entropy of every event's score, with labels that move from 0 and 1 toward one half.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Labels are sometimes wrong. A smoothed label keeps the model from being completely sure.</para>
/// </remarks>
internal sealed class SmoothedEventLoss<T> : LossFunctionBase<T>
{
    private readonly BinaryCrossEntropyWithLogitsLoss<T> _scores = new();
    private readonly double _smoothing;

    /// <summary>Initializes the loss.</summary>
    /// <param name="smoothing">How far labels move: 0 not at all, 1 all the way to one half.</param>
    internal SmoothedEventLoss(double smoothing = 0)
    {
        if (!(smoothing >= 0) || smoothing >= 1) throw new ArgumentOutOfRangeException(nameof(smoothing));
        _smoothing = smoothing;
    }

    /// <summary>The labels to train on.</summary>
    internal Tensor<T> Smoothed(Tensor<T> labels) => _smoothing == 0 ? labels
        : Engine.TensorAddScalar(Engine.TensorMultiplyScalar(labels, NumOps.FromDouble(1 - _smoothing)), NumOps.FromDouble(_smoothing / 2));

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
        => _scores.CalculateLoss(predicted, Smoothed(new Tensor<T>(new[] { actual.Length }, actual)).ToVector());

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target) => _scores.ComputeTapeLoss(predicted, Smoothed(target));
}
