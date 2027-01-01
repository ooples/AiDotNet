namespace AiDotNet.Initialization;

/// <summary>
/// Orthogonal initialization strategy for RNNs, LSTMs, and deep networks.
/// </summary>
/// <remarks>
/// <para>
/// Orthogonal initialization creates a random orthogonal matrix, which preserves
/// gradient norms across layers. This prevents vanishing/exploding gradients in
/// deep networks and recurrent architectures.
/// </para>
/// <para><b>For Beginners:</b> Use this for RNNs, LSTMs, and very deep networks.
/// It helps gradients flow smoothly through many layers without vanishing or exploding.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class OrthogonalInitializationStrategy<T> : InitializationStrategyBase<T>
{
    private readonly double _gain;

    /// <summary>
    /// Creates an orthogonal initialization strategy.
    /// </summary>
    /// <param name="gain">Scaling factor. Default 1.0. Use sqrt(2) for ReLU.</param>
    public OrthogonalInitializationStrategy(double gain = 1.0)
    {
        _gain = gain;
    }

    /// <inheritdoc />
    public override bool IsLazy => false;

    /// <inheritdoc />
    public override bool LoadFromExternal => false;

    /// <inheritdoc />
    public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
    {
        // Generate random matrix and orthogonalize via column-major Gram-Schmidt using a pooled buffer
        // so large conv/linear layers do not fragment the LOH with multi-hundred-MB double[] arrays.
        int rows = Math.Max(inputSize, outputSize);
        int cols = Math.Min(inputSize, outputSize);
        int total = rows * cols;
        var pool = System.Buffers.ArrayPool<double>.Shared;
        double[] flat = pool.Rent(total);
        try
        {
            for (int i = 0; i < total; i++)
                flat[i] = SampleGaussian(0, 1.0);

            // Column-major layout: column c lives contiguously at flat[c * rows .. (c + 1) * rows].
            // Each previous column is already unit-normalized, so projection is simply dot(col_c, col_prev).
            for (int c = 0; c < cols; c++)
            {
                int colOffset = c * rows;
                for (int prev = 0; prev < c; prev++)
                {
                    int prevOffset = prev * rows;
                    double dot = 0;
                    for (int r = 0; r < rows; r++)
                        dot += flat[colOffset + r] * flat[prevOffset + r];

                    if (Math.Abs(dot) > 1e-12)
                    {
                        for (int r = 0; r < rows; r++)
                            flat[colOffset + r] -= dot * flat[prevOffset + r];
                    }
                }

                // Normalize column to unit length
                double colNormSq = 0;
                for (int r = 0; r < rows; r++)
                {
                    double v = flat[colOffset + r];
                    colNormSq += v * v;
                }
                double colNorm = Math.Sqrt(colNormSq);
                if (colNorm > 1e-10)
                {
                    double invNorm = 1.0 / colNorm;
                    for (int r = 0; r < rows; r++)
                        flat[colOffset + r] *= invNorm;
                }
            }

            // Apply gain and copy to tensor
            if (Math.Abs(_gain - 1.0) > 1e-12)
            {
                for (int i = 0; i < total; i++)
                    flat[i] *= _gain;
            }

            var span = weights.AsWritableSpan();
            int len = Math.Min(span.Length, total);
            // flat stores `cols` orthonormal vectors of length `rows` at flat[c * rows + r].
            // Wide 2D weight tensors [rows < cols] already want those `cols` vectors as their rows
            // (no transpose); tall/square tensors [rows >= cols] want them as their columns (transpose).
            bool transposeToRowMajor = weights.Rank == 2
                ? weights.Shape[0] >= weights.Shape[1]
                : inputSize >= outputSize;
            if (transposeToRowMajor)
            {
                double[] rowMajor = pool.Rent(total);
                try
                {
                    for (int r = 0; r < rows; r++)
                    {
                        int rowOffset = r * cols;
                        for (int c = 0; c < cols; c++)
                            rowMajor[rowOffset + c] = flat[c * rows + r];
                    }
                    ConversionsHelper.FromDoubles<T>(rowMajor.AsSpan(0, len), span.Slice(0, len));
                }
                finally
                {
                    pool.Return(rowMajor);
                }
            }
            else
            {
                ConversionsHelper.FromDoubles<T>(flat.AsSpan(0, len), span.Slice(0, len));
            }
            // Zero any remaining elements
            span.Slice(len).Fill(NumOps.Zero);
        }
        finally
        {
            pool.Return(flat);
        }
    }

    /// <inheritdoc />
    public override void InitializeBiases(Tensor<T> biases)
    {
        ZeroInitializeBiases(biases);
    }
}
