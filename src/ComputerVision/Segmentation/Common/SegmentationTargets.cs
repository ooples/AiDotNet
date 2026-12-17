namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>Turns segmentation targets into the one-hot form a per-class loss reads.</summary>
internal static class SegmentationTargets
{
    /// <summary>
    /// Whether <paramref name="target"/> holds class labels (<c>[B, spatial...]</c> or <c>[B, 1, spatial...]</c>) rather
    /// than per-class channels <c>[B, classes, spatial...]</c>, for an input batch with <paramref name="spatialDims"/>
    /// spatial axes and a model of <paramref name="numClasses"/> classes.
    /// </summary>
    internal static bool IsClassLabels<T>(Tensor<T> target, int spatialDims, int numClasses)
        => target.Rank == spatialDims + 1 || (target.Rank == spatialDims + 2 && target.Shape[1] == 1 && numClasses > 1);

    /// <summary>
    /// Rejects class labels that name no class: each must be an integer in <c>[0, <paramref name="numClasses"/>)</c>.
    /// The losses one-hot the labels, so an out-of-range or fractional label would become an all-zero target column
    /// that silently trains every class towards background. (The reference trainers, MONAI's DiceCELoss with
    /// <c>to_onehot_y</c> and torch's <c>one_hot</c>, reject such labels too; neither has an ignore index.)
    /// </summary>
    /// <exception cref="ArgumentException">A label is NaN, negative, fractional, or not below the class count.</exception>
    internal static void ValidateClassLabels<T>(Tensor<T> labels, int numClasses, string parameterName)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        var values = labels.Contiguous().Cast<double>().ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            if (double.IsNaN(v) || v < 0 || v >= numClasses || v != Math.Floor(v))
                throw new ArgumentException(
                    $"Target value {v} at flat index {i} is not a class index in [0, {numClasses}).", parameterName);
        }
    }

    /// <summary>
    /// Per-class channels <c>[B, classes, spatial...]</c> from class labels <c>[B, spatial...]</c> or
    /// <c>[B, 1, spatial...]</c>, after <see cref="ValidateClassLabels"/>; a target that already has per-class channels
    /// is returned as it is. With one class the mask <c>[B, spatial...]</c> is that class's channel already and only
    /// gains the channel axis.
    /// </summary>
    internal static Tensor<T> ChannelTarget<T>(IEngine engine, Tensor<T> target, int spatialDims, int numClasses, string parameterName)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (numClasses == 1 && target.Rank == spatialDims + 1)
            return engine.Reshape(target, new[] { target.Shape[0], 1 }.Concat(target.Shape.ToArray().Skip(1)).ToArray());
        if (!IsClassLabels(target, spatialDims, numClasses)) return target;
        ValidateClassLabels(target, numClasses, parameterName);
        var spatial = target.Shape.ToArray().Skip(target.Rank == spatialDims + 1 ? 1 : 2).ToArray();
        var shape = new[] { target.Shape[0], numClasses }.Concat(spatial).ToArray();
        return OneHot(engine, shape, target);
    }

    /// <summary>
    /// The target as a one-hot tensor of <paramref name="shape"/> (<c>[B, C, ...]</c>): kept when it already has that
    /// shape, else built from class labels <c>[B, ...]</c> or <c>[B, 1, ...]</c> with engine operations, so no host read
    /// is needed and a compiled plan replays it.
    /// </summary>
    internal static Tensor<T> OneHot<T>(IEngine engine, int[] shape, Tensor<T> target)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var targetShape = target.Shape.ToArray();
        if (targetShape.SequenceEqual(shape)) return target;

        var spatial = shape.Skip(2).ToArray();
        Tensor<T> labels;
        if (targetShape.Length == shape.Length && targetShape[0] == shape[0] && targetShape[1] == 1
            && targetShape.Skip(2).SequenceEqual(spatial))
            labels = target;
        else if (targetShape.Length == shape.Length - 1 && targetShape[0] == shape[0] && targetShape.Skip(1).SequenceEqual(spatial))
            labels = engine.Reshape(target, new[] { shape[0], 1 }.Concat(spatial).ToArray());
        else
            throw new ArgumentException(
                $"The target [{string.Join(", ", targetShape)}] is neither one-hot nor class labels for a prediction [{string.Join(", ", shape)}].",
                nameof(target));

        var classShape = Enumerable.Repeat(1, shape.Length).ToArray();
        classShape[1] = shape[1];
        var classIds = engine.Reshape(engine.TensorArange<T>(0, shape[1], 1), classShape);
        return engine.TensorEquals(engine.TensorBroadcastTo(labels, shape), engine.TensorBroadcastTo(classIds, shape));
    }
}
