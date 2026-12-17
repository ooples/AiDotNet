using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>Input batching and volume results shared by the medical U-Nets that run in 2D or 3D.</summary>
internal static class MedicalUNetIO<T>
{
    /// <summary>
    /// Runs <paramref name="network"/> on a batched input (rank <c>dims + 2</c>), adding and removing the batch axis
    /// for an unbatched one (rank <c>dims + 1</c>).
    /// </summary>
    internal static Tensor<T> RunBatched(Tensor<T> input, int spatialDims, Func<Tensor<T>, Tensor<T>> network)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int batched = spatialDims + 2;
        if (input.Rank != batched && input.Rank != batched - 1)
            throw new ArgumentException($"Input must be rank {batched - 1} or {batched} (with a batch axis).", nameof(input));
        var engine = AiDotNetEngine.Current;
        bool hasBatch = input.Rank == batched;
        if (!hasBatch) input = engine.Reshape(input, new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
        var output = network(input);
        return hasBatch ? output : engine.Reshape(output, output.Shape.ToArray().Skip(1).ToArray());
    }

    /// <summary>Class map, class probabilities and per-structure statistics of volume logits <c>[classes, D, H, W]</c>.</summary>
    internal static MedicalSegmentationResult<T> VolumeResult(Tensor<T> logits)
    {
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        var engine = AiDotNetEngine.Current;
        int classes = logits.Shape[0];
        var labels = engine.Reshape(CvTensorOps<T>.IndicesAsValues(engine.TensorArgMax(logits, 0), classes),
            logits.Shape.ToArray().Skip(1).ToArray());
        var probabilities = engine.Softmax(logits, 0);
        return new MedicalSegmentationResult<T>
        {
            Labels = labels,
            Probabilities = probabilities,
            Structures = Common.SegmentationStructureStatistics.Summarize(labels, probabilities),
        };
    }
}
