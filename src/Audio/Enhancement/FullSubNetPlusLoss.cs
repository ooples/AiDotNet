using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.Enhancement;

/// <summary>FullSubNet+'s loss (Chen et al. 2022, Sec. 3.2): the mean squared error of the compressed complex ratio mask.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>In training the predictions are masks followed by the noisy spectrogram they belong to, <c>[B, 4, F, T]</c>, and the targets clean
/// spectrograms, <c>[B, 2, F, T]</c>. Anything else is compared as it is.</para>
/// <para><b>For Beginners:</b> The network is graded on how much it turns every pitch up or down, not on the sound itself, so quiet
/// parts count as much as loud ones.</para>
/// </remarks>
internal sealed class FullSubNetPlusLoss<T> : LossFunctionBase<T>
{
    // Masks are compressed into (-Limit, Limit).
    internal const double Limit = 10;
    private const double Steepness = 0.1;
    private const double LeastMask = -100;
    // The rounding error of a 32-bit float, as in the authors' code.
    private const double Epsilon = 1.1920928955078125e-7;

    private readonly int _groups;

    /// <summary>Initializes the loss.</summary>
    /// <param name="groups">The network's groups of frequencies in training.</param>
    internal FullSubNetPlusLoss(int groups) => _groups = groups;

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { predicted.Length };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (predicted.Rank == 4 && predicted.Shape[1] == 4)
        {
            var two = new[] { predicted.Shape[0], 2, predicted.Shape[2], predicted.Shape[3] };
            if (target.Rank == 4 && target.Shape[2] > two[2]) target = FullSubNetNetworkLayer<T>.Bands(target, _groups);
            if (!target.Shape.ToArray().SequenceEqual(two))
                throw new ArgumentException($"Expected clean spectrograms [{string.Join(",", two)}], got [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
            target = Mask(Engine.TensorSlice(predicted, new[] { 0, 2, 0, 0 }, two), target);
            predicted = Engine.TensorSlice(predicted, new[] { 0, 0, 0, 0 }, two);
        }
        else if (predicted.Length != target.Length || predicted.Length == 0)
        {
            throw new ArgumentException($"Predictions [{string.Join(",", predicted.Shape.ToArray())}] and targets [{string.Join(",", target.Shape.ToArray())}] differ.", nameof(target));
        }

        var shape = new[] { predicted.Length };
        return Engine.ReduceMean(Engine.TensorSquare(Engine.TensorSubtract(Engine.Reshape(predicted, shape), Engine.Reshape(target, shape))), new[] { 0 }, keepDims: false);
    }

    /// <summary>The compressed mask that makes the noisy spectrogram the clean one.</summary>
    private Tensor<T> Mask(Tensor<T> noisy, Tensor<T> clean)
    {
        var half = new[] { noisy.Shape[0], 1, noisy.Shape[2], noisy.Shape[3] };
        Tensor<T> Part(Tensor<T> of, int part) => Engine.TensorSlice(of, new[] { 0, part, 0, 0 }, half);
        Tensor<T> xr = Part(noisy, 0), xi = Part(noisy, 1), sr = Part(clean, 0), si = Part(clean, 1);
        var power = Engine.TensorAddScalar(Engine.TensorAdd(Engine.TensorSquare(xr), Engine.TensorSquare(xi)), NumOps.FromDouble(Epsilon));
        var mask = Engine.TensorConcatenate(new[]
        {
            Engine.TensorDivide(Engine.TensorAdd(Engine.TensorMultiply(xr, sr), Engine.TensorMultiply(xi, si)), power),
            Engine.TensorDivide(Engine.TensorSubtract(Engine.TensorMultiply(xr, si), Engine.TensorMultiply(xi, sr)), power),
        }, 1);
        mask = Engine.TensorMax(mask, NumOps.FromDouble(LeastMask));
        // K (1 - exp(-C m)) / (1 + exp(-C m)).
        return Engine.TensorMultiplyScalar(Engine.Tanh(Engine.TensorMultiplyScalar(mask, NumOps.FromDouble(Steepness / 2))), NumOps.FromDouble(Limit));
    }
}
