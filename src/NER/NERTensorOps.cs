namespace AiDotNet.NER;

/// <summary>
/// Whole-row copies for the NER models' sequence padding and truncation.
/// </summary>
internal static class NERTensorOps
{
    /// <summary>
    /// Copies the first <c>min(seqLen, maxLen)</c> positions and the first <paramref name="featureDim"/> features of
    /// a rank-2 <c>[seqLen, features]</c> or rank-3 <c>[batch, seqLen, features]</c> tensor into a zero tensor of
    /// <c>[maxLen, featureDim]</c> or <c>[batch, maxLen, featureDim]</c>: it pads short sequences and truncates long
    /// ones, one contiguous row at a time.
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

        var values = ContiguousValues(source);
        var result = new T[batch * maxLen * featureDim];
        int copyLen = Math.Min(seqLen, maxLen);
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < copyLen; s++)
            {
                values.Slice(((b * seqLen) + s) * width, featureDim)
                    .CopyTo(result.AsSpan(((b * maxLen) + s) * featureDim, featureDim));
            }
        }

        return new Tensor<T>(result, batched ? new[] { batch, maxLen, featureDim } : new[] { maxLen, featureDim });
    }

    /// <summary>
    /// Copies the first <c>min(length, targetLen)</c> labels of each row of a rank-1 <c>[length]</c> or rank-2
    /// <c>[batch, length]</c> tensor into a zero tensor of <c>[targetLen]</c> or <c>[batch, targetLen]</c>.
    /// </summary>
    internal static Tensor<T> FitLabels<T>(Tensor<T> labels, int targetLen)
    {
        bool batched = labels.Rank == 2;
        int batch = batched ? labels.Shape[0] : 1;
        int length = labels.Shape[batched ? 1 : 0];
        var values = ContiguousValues(labels);
        var result = new T[batch * targetLen];
        int copyLen = Math.Min(length, targetLen);
        for (int b = 0; b < batch; b++)
        {
            values.Slice(b * length, copyLen).CopyTo(result.AsSpan(b * targetLen, copyLen));
        }

        return new Tensor<T>(result, batched ? new[] { batch, targetLen } : new[] { targetLen });
    }

    // The tensor's logical values in row-major order: its own storage when contiguous (no copy, so truncating a long
    // sequence reads only the retained rows), otherwise one materialized copy of the view.
    private static ReadOnlySpan<T> ContiguousValues<T>(Tensor<T> tensor)
        => tensor.TryGetContiguousSpan(out var span) ? span : tensor.ToArray();
}
