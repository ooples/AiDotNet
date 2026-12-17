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

    /// <summary>
    /// The output axes of one volume: a rank-4 input <c>[C, D, H, W]</c> (whose inherited axis names are Batch,
    /// Channels, Height and Width) gives <c>[classes, D, H, W]</c>, as SegMamba declares it.
    /// </summary>
    internal static IReadOnlyList<OutputAxisContract>? VolumeOutputAxes(int inputRank, int classes)
        => inputRank != 4 || classes <= 0
            ? null
            : new[]
            {
                new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(classes)),
                new OutputAxisContract(TensorAxis.Depth, AxisRelation.Same(TensorAxis.Channels)),
                new OutputAxisContract(TensorAxis.Height, AxisRelation.Same(TensorAxis.Height)),
                new OutputAxisContract(TensorAxis.Width, AxisRelation.Same(TensorAxis.Width)),
            };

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
