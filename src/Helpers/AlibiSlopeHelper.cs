namespace AiDotNet.Helpers;

/// <summary>
/// Per-head ALiBi slopes (Press et al., 2022), shared by every attention path that applies an ALiBi bias.
/// </summary>
/// <remarks>
/// For a power-of-two head count <c>n</c> the slopes are the geometric sequence <c>2^(-8(i+1)/n)</c>. For any other
/// head count the paper (and <c>get_slopes</c> in the reference repository, <c>build_alibi_tensor</c> in the
/// Hugging Face BLOOM, MPT and Falcon models) takes the slopes of the largest power of two <c>c &lt;= n</c> and appends
/// every other slope of <c>2c</c> for the remaining <c>n - c</c> heads:
/// <code>slopes(c) + slopes(2c)[0::2][: n - c]</code>
/// </remarks>
internal static class AlibiSlopeHelper
{
    /// <summary>Computes the ALiBi slope of every head, in head order.</summary>
    /// <param name="numHeads">The number of attention heads (must be positive).</param>
    internal static double[] ComputeSlopes(int numHeads)
    {
        if (numHeads <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(numHeads), "numHeads must be greater than zero.");
        }

        int closest = 1;
        while (closest * 2 <= numHeads)
        {
            closest *= 2;
        }

        var slopes = new double[numHeads];
        for (int i = 0; i < closest; i++)
        {
            slopes[i] = Math.Pow(2.0, -8.0 * (i + 1) / closest);
        }

        // Every other slope of slopes(2 * closest), starting from the first: 2^(-8(2k+1) / (2 * closest)).
        for (int k = 0; k < numHeads - closest; k++)
        {
            slopes[closest + k] = Math.Pow(2.0, -4.0 * (2 * k + 1) / closest);
        }

        return slopes;
    }

    /// <summary>Computes the ALiBi slopes as single-precision values for the fused float kernels.</summary>
    internal static float[] ComputeSlopesSingle(int numHeads)
    {
        var slopes = ComputeSlopes(numHeads);
        var result = new float[slopes.Length];
        for (int h = 0; h < slopes.Length; h++)
        {
            result[h] = (float)slopes[h];
        }

        return result;
    }
}
