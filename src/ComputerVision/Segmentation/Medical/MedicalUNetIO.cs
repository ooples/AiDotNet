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
    /// The spatial dimensionality a model runs with: an ONNX export's declared input rank decides it (rank 4, a batch of
    /// images, gives 2; rank 5, a batch of volumes, gives 3), since the export was traced for one of them whatever the
    /// options say. <paramref name="configured"/> applies to the native network and to an export that declares neither.
    /// </summary>
    internal static int SpatialDims(Microsoft.ML.OnnxRuntime.InferenceSession? session, int configured)
    {
        int rank = session?.InputMetadata.Values.FirstOrDefault()?.Dimensions.Length ?? 0;
        return rank == 4 || rank == 5 ? rank - 2 : configured;
    }

    /// <summary>
    /// Runs an ONNX export on an image or volume, batched or not. The export's declared input rank decides where the
    /// batch axis is (4 for 2D images, 5 for 3D volumes; see <see cref="SpatialDims"/>), so a 2D export and a 3D export
    /// each receive their batched form; <paramref name="fallbackSpatialDims"/> applies when the export declares neither.
    /// </summary>
    internal static Tensor<T> RunOnnx(Microsoft.ML.OnnxRuntime.InferenceSession session, Tensor<T> input, int fallbackSpatialDims)
    {
        if (session is null) throw new ArgumentNullException(nameof(session));
        if (input is null) throw new ArgumentNullException(nameof(input));
        string inputName = session.InputMetadata.Keys.FirstOrDefault() ?? "images";
        return RunBatched(input, SpatialDims(session, fallbackSpatialDims), batched =>
        {
            var inputs = new List<Microsoft.ML.OnnxRuntime.NamedOnnxValue>
            {
                Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(inputName, CvTensorOps<T>.ToOnnxFloat(batched)),
            };
            using var results = session.Run(inputs);
            return CvTensorOps<T>.FromOnnxFloat(results.First().AsTensor<float>());
        });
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

    /// <summary>
    /// Class map, class probabilities and per-structure statistics of one volume's logits <c>[classes, D, H, W]</c>. A
    /// single logit per voxel (one class, trained with binary cross-entropy) is a binary mask: the foreground
    /// probability is its sigmoid, the probabilities hold the background and foreground planes, and a voxel is labeled
    /// 1 where the foreground is the more probable.
    /// </summary>
    internal static MedicalSegmentationResult<T> VolumeResult(Tensor<T> logits)
    {
        if (logits is null) throw new ArgumentNullException(nameof(logits));
        if (logits.Rank != 4)
            throw new ArgumentException($"Expected one volume's logits [classes, D, H, W], got rank {logits.Rank}.", nameof(logits));
        var engine = AiDotNetEngine.Current;
        Tensor<T> probabilities;
        if (logits.Shape[0] == 1)
        {
            var foreground = engine.Sigmoid(logits);
            var background = engine.ScalarMinusTensor(MathHelper.GetNumericOperations<T>().One, foreground);
            probabilities = engine.TensorConcatenate(new[] { background, foreground }, 0);
        }
        else
        {
            probabilities = engine.Softmax(logits, 0);
        }

        int classes = probabilities.Shape[0];
        var labels = engine.Reshape(CvTensorOps<T>.IndicesAsValues(engine.TensorArgMax(probabilities, 0), classes),
            logits.Shape.ToArray().Skip(1).ToArray());
        return new MedicalSegmentationResult<T>
        {
            Labels = labels,
            Probabilities = probabilities,
            Structures = Common.SegmentationStructureStatistics.Summarize(labels, probabilities),
        };
    }
}
