namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>Turns segmentation targets into the one-hot form a per-class loss reads.</summary>
internal static class SegmentationTargets
{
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
