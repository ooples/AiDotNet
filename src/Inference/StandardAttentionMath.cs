namespace AiDotNet.Inference;

/// <summary>
/// The reference scaled dot-product attention the cached attention layers fall back to when no fused kernel applies.
/// </summary>
/// <remarks>
/// The scores, softmax and weighted sum run on flat double arrays: per query row, the dot products accumulate over the
/// head dimension in order, the softmax subtracts the row maximum, and each weight is exp(score − max) / Σexp. For
/// double this is the same arithmetic, in the same order, as the per-element loops it replaces; for float it is
/// computed at higher precision and rounded once.
/// </remarks>
internal static class StandardAttentionMath
{
    /// <summary>
    /// Computes softmax(Q·Kᵀ / √d)·V for tensors shaped [batch, heads, seq, headDim]. With a causal mask, query row i
    /// sees key positions up to seqLenKV − seqLenQ + i.
    /// </summary>
    public static Tensor<T> Compute<T>(Tensor<T> query, Tensor<T> key, Tensor<T> value, bool useCausalMask)
    {
        int batchSize = query.Shape[0];
        int numHeads = query.Shape[1];
        int seqLenQ = query.Shape[2];
        int seqLenKV = key.Shape[2];
        int headDim = query.Shape[3];

        var q = ConversionsHelper.ToDoubles<T>(query.ToArray());
        var k = ConversionsHelper.ToDoubles<T>(key.ToArray());
        var v = ConversionsHelper.ToDoubles<T>(value.ToArray());
        double scale = 1.0 / Math.Sqrt(headDim);
        var output = new double[batchSize * numHeads * seqLenQ * headDim];
        var weights = new double[seqLenKV];

        for (int bh = 0; bh < batchSize * numHeads; bh++)
        {
            int qBase = bh * seqLenQ * headDim;
            int kvBase = bh * seqLenKV * headDim;
            for (int i = 0; i < seqLenQ; i++)
            {
                int queryPos = seqLenKV - seqLenQ + i;
                int qRow = qBase + i * headDim;
                double maxScore = double.NegativeInfinity;
                for (int j = 0; j < seqLenKV; j++)
                {
                    if (useCausalMask && j > queryPos)
                    {
                        weights[j] = double.NegativeInfinity;
                        continue;
                    }

                    int kRow = kvBase + j * headDim;
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++)
                    {
                        dot += q[qRow + d] * k[kRow + d];
                    }

                    weights[j] = dot * scale;
                    if (weights[j] > maxScore)
                        maxScore = weights[j];
                }

                double sumExp = 0.0;
                for (int j = 0; j < seqLenKV; j++)
                {
                    weights[j] = Math.Exp(weights[j] - maxScore);
                    sumExp += weights[j];
                }

                // The row maximum contributes exp(0) = 1, so sumExp ≥ 1 and the division needs no guard.
                int outRow = qBase + i * headDim;
                for (int d = 0; d < headDim; d++)
                {
                    double sum = 0.0;
                    for (int j = 0; j < seqLenKV; j++)
                    {
                        sum += weights[j] / sumExp * v[kvBase + j * headDim + d];
                    }

                    output[outRow + d] = sum;
                }
            }
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(output), new[] { batchSize, numHeads, seqLenQ, headDim });
    }
}
