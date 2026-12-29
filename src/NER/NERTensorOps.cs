using AiDotNet.Tensors.Engines;

namespace AiDotNet.NER;

/// <summary>
/// Engine-backed sequence padding and truncation for NER models.
/// </summary>
internal static class NERTensorOps
{
    /// <summary>
    /// Slices or zero-pads the first <c>min(seqLen, maxLen)</c> positions and first <paramref name="featureDim"/>
    /// features of a rank-2 <c>[seqLen, features]</c> or rank-3 <c>[batch, seqLen, features]</c> tensor to
    /// <c>[maxLen, featureDim]</c> or <c>[batch, maxLen, featureDim]</c> using compilable engine operations.
    /// </summary>
    internal static Tensor<T> FitSequence<T>(Tensor<T> source, int maxLen, int featureDim)
    {
        bool batched = source.Rank == 3;
        int batch = batched ? source.Shape[0] : 1;
        int seqLen = source.Shape[batched ? 1 : 0];
        int width = source.Shape[batched ? 2 : 1];
        if (featureDim > width)
        {
            throw new ArgumentOutOfRangeException(nameof(featureDim),
                $"The tensor has {width} features per position; {featureDim} were requested.");
        }

        var engine = AiDotNetEngine.Current;
        int copyLen = Math.Min(seqLen, maxLen);
        Tensor<T> result = source;
        if (copyLen != seqLen || featureDim != width)
        {
            result = batched
                ? engine.TensorSlice(source, new[] { 0, 0, 0 }, new[] { batch, copyLen, featureDim })
                : engine.TensorSlice(source, new[] { 0, 0 }, new[] { copyLen, featureDim });
        }

        if (copyLen < maxLen)
        {
            int padLen = maxLen - copyLen;
            var pad = batched
                ? new Tensor<T>(new[] { batch, padLen, featureDim })
                : new Tensor<T>(new[] { padLen, featureDim });
            result = engine.TensorConcatenate(new[] { result, pad }, batched ? 1 : 0);
        }

        return result;
    }

    /// <summary>
    /// Slices or zero-pads the first <c>min(length, targetLen)</c> labels of each row of a rank-1 <c>[length]</c>
    /// or rank-2 <c>[batch, length]</c> tensor to <c>[targetLen]</c> or <c>[batch, targetLen]</c>.
    /// </summary>
    internal static Tensor<T> FitLabels<T>(Tensor<T> labels, int targetLen)
    {
        bool batched = labels.Rank == 2;
        int batch = batched ? labels.Shape[0] : 1;
        int length = labels.Shape[batched ? 1 : 0];
        var engine = AiDotNetEngine.Current;
        int copyLen = Math.Min(length, targetLen);
        Tensor<T> result = labels;
        if (copyLen != length)
        {
            result = batched
                ? engine.TensorSlice(labels, new[] { 0, 0 }, new[] { batch, copyLen })
                : engine.TensorSlice(labels, new[] { 0 }, new[] { copyLen });
        }

        if (copyLen < targetLen)
        {
            int padLen = targetLen - copyLen;
            var pad = batched
                ? new Tensor<T>(new[] { batch, padLen })
                : new Tensor<T>(new[] { padLen });
            result = engine.TensorConcatenate(new[] { result, pad }, batched ? 1 : 0);
        }

        return result;
    }
}
