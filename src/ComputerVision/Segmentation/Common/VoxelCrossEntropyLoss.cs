using AiDotNet.LossFunctions;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// The softmax cross-entropy over the class axis of <c>[B, C, D, H, W]</c> scores, with a weight per class and a label
/// that isn't scored: <c>-sum(w[label] log softmax(scores)[label]) / sum(w[label])</c>, as PyTorch's
/// <c>F.cross_entropy(scores, labels, weight, ignore_index)</c>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// The target holds class labels <c>[B, D, H, W]</c> or <c>[B, 1, D, H, W]</c>, or it is one-hot with the shape of the
/// scores. A voxel whose one-hot target is all zeros isn't scored either.
/// </remarks>
internal sealed class VoxelCrossEntropyLoss<T> : LossFunctionBase<T>, IIgnoreIndexLoss
{
    private readonly double[]? _classWeights;

    /// <summary>Creates the loss for <paramref name="numClasses"/> classes.</summary>
    internal VoxelCrossEntropyLoss(int numClasses, double[]? classWeights = null, int? ignoreIndex = null)
    {
        if (numClasses < 2) throw new ArgumentOutOfRangeException(nameof(numClasses), "The loss needs at least two classes.");
        if (classWeights is not null && classWeights.Length != numClasses)
            throw new ArgumentException($"{classWeights.Length} class weights don't fit {numClasses} classes.", nameof(classWeights));
        NumClasses = numClasses;
        _classWeights = (double[]?)classWeights?.Clone();
        IgnoreIndex = ignoreIndex;
    }

    /// <summary>The number of classes.</summary>
    internal int NumClasses { get; }

    /// <summary>The label whose voxels the loss leaves out.</summary>
    public int? IgnoreIndex { get; }

    // The labels are checked on the host, so a compiled plan cannot replay this loss.
    internal override bool ReadsTargetOnHost => true;

    /// <inheritdoc />
    /// <remarks>The vectors are read as one sample <c>[1, C, N]</c>: scores and a one-hot target, class by class.</remarks>
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        ValidateVectorLengths(predicted, actual);
        if (predicted.Length == 0 || predicted.Length % NumClasses != 0)
            throw new ArgumentException($"The length {predicted.Length} is not a positive multiple of {NumClasses} classes.", nameof(predicted));
        var shape = new[] { 1, NumClasses, predicted.Length / NumClasses };
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeTapeLoss(new Tensor<T>(shape, predicted), new Tensor<T>(shape, actual)).ToArray()[0];
    }

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var shape = predicted.Shape.ToArray();
        if (shape.Length < 3 || shape[1] != NumClasses)
            throw new ArgumentException($"Expected scores [batch, {NumClasses}, ...], got [{string.Join(", ", shape)}].", nameof(predicted));
        if (!shape.SequenceEqual(target.Shape.ToArray()))
            SegmentationTargets.ValidateClassLabels(target, NumClasses, nameof(target), IgnoreIndex);
        var weights = SegmentationTargets.MaskedOneHot(Engine, shape, target, IgnoreIndex).OneHot;
        if (_classWeights is not null)
        {
            var classShape = Enumerable.Repeat(1, shape.Length).ToArray();
            classShape[1] = NumClasses;
            weights = Engine.TensorBroadcastMultiply(weights, new Tensor<double>(_classWeights, classShape).Cast<T>());
        }
        var all = Enumerable.Range(0, shape.Length).ToArray();
        var total = Engine.ReduceSum(Engine.TensorMultiply(weights, Engine.TensorLogSoftmax(predicted, axis: 1)), all, keepDims: false);
        // A batch without a scored voxel gives 0, not 0 / 0.
        var scored = Engine.TensorClampMin(Engine.ReduceSum(weights, all, keepDims: false), NumOps.FromDouble(1e-12));
        return Engine.TensorMultiplyScalar(Engine.TensorDivide(total, scored), NumOps.FromDouble(-1));
    }

    /// <inheritdoc />
    /// <remarks>The scored voxels. With class weights a rank's share is the sum of its weights, rounded.</remarks>
    [AiDotNet.Attributes.ScalarKernel("Host count of the scored voxels of one batch, once per step for gradient weighting")]
    internal override long? CountMeanReductionElements(Tensor<T> target)
    {
        if (target is null) return null;
        var values = target.Contiguous().AsSpan();
        double sum = 0;
        if (target.Rank > 1 && target.Shape[1] == NumClasses && target.Rank == 5)
        {
            int batch = target.Shape[0], voxels = values.Length / (batch * NumClasses);
            for (int i = 0; i < values.Length; i++)
                sum += NumOps.ToDouble(values[i]) * (_classWeights?[i / voxels % NumClasses] ?? 1);
        }
        else
        {
            for (int i = 0; i < values.Length; i++)
            {
                double label = NumOps.ToDouble(values[i]);
                if (label != IgnoreIndex) sum += _classWeights?[(int)label] ?? 1;
            }
        }
        return (long)Math.Round(sum * (_classWeights is null ? 1 : 1024));
    }
}

/// <summary>
/// Gives a loss that reads the classes from the last axis the scores <c>[B, C, ...]</c> as <c>[N, C]</c>, one row per
/// voxel.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class ClassAxisLastLoss<T> : LossFunctionBase<T>
{
    private readonly LossFunctionBase<T> _inner;

    /// <summary>Wraps <paramref name="inner"/>.</summary>
    internal ClassAxisLastLoss(LossFunctionBase<T> inner) => _inner = inner ?? throw new ArgumentNullException(nameof(inner));

    /// <summary>The wrapped loss.</summary>
    internal LossFunctionBase<T> Inner => _inner;

    internal override bool ReadsTargetOnHost => _inner.ReadsTargetOnHost;

    internal override bool KeepsResultsBetweenCalls => _inner.KeepsResultsBetweenCalls;

    /// <inheritdoc />
    public override T CalculateLoss(Vector<T> predicted, Vector<T> actual) => _inner.CalculateLoss(predicted, actual);

    /// <inheritdoc />
    public override Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target) => _inner.ComputeTapeLoss(Rows(predicted), Rows(target));

    private Tensor<T> Rows(Tensor<T> values)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (values.Rank < 3) return values;
        int classes = values.Shape[1];
        var order = new[] { 0 }.Concat(Enumerable.Range(2, values.Rank - 2)).Concat(new[] { 1 }).ToArray();
        return Engine.Reshape(Engine.TensorPermute(values, order), new[] { values.Length / classes, classes });
    }
}
