using AiDotNet.LossFunctions;

namespace AiDotNet.Audio.SourceSeparation;

/// <summary>
/// SCNet's training loss (Tong et al. 2024, Sec. 2.4): the root mean square error of each source's complex spectrogram,
/// averaged over the sources and recordings.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Each separated instrument is graded on its own, so a quiet one counts as much as a loud
/// one.</para>
/// </remarks>
internal sealed class SCNetLoss<T> : LossFunctionBase<T>
{
    private readonly int _sources;

    internal SCNetLoss(int sources)
    {
        if (sources <= 0) throw new ArgumentOutOfRangeException(nameof(sources));
        _sources = sources;
    }

    /// <inheritdoc />
    /// <remarks>The values are read as one recording: a vector does not say where one ends and the next starts.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        var shape = new[] { 1, predicted.Length };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        int rows = predicted.Shape[0] * _sources;
        if (target.Length != predicted.Length || predicted.Length == 0 || predicted.Length % rows != 0)
            throw new ArgumentException($"Expected predictions and targets of {_sources} sources, got [{string.Join(",", predicted.Shape.ToArray())}] and [{string.Join(",", target.Shape.ToArray())}].", nameof(target));
        var shape = new[] { rows, predicted.Length / rows };
        var error = Engine.TensorSubtract(Engine.Reshape(predicted, shape), Engine.Reshape(target, shape));
        var mean = Engine.ReduceMean(Engine.TensorMultiply(error, error), new[] { 1 }, keepDims: false);
        // The floor keeps the gradient finite when a source is matched exactly.
        var root = Engine.TensorSqrt(Engine.TensorAddScalar(mean, NumOps.FromDouble(1e-20)));
        return Engine.ReduceMean(root, new[] { 0 }, keepDims: false);
    }
}
