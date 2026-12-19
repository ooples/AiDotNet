using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.FeatureSelectors;

/// <summary>
/// Provides common helper methods for feature selection algorithms.
/// </summary>
/// <typeparam name="T">The data type used for calculations (typically float or double).</typeparam>
/// <typeparam name="TInput">The input data type (Matrix, Tensor, etc.).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This class contains shared functionality that different feature selection methods
/// can use. It helps avoid duplicating code and keeps the feature selectors more focused on their
/// specific selection strategies rather than common data handling tasks.
/// </para>
/// </remarks>
public static class FeatureSelectorHelper<T, TInput>
{
    /// <summary>
    /// Provides operations for numeric calculations with type T.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> This is a helper object that knows how to perform math operations 
    /// on the specific number type you're using (like float or double).
    /// </remarks>
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private static bool IsDenseHost(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// Extracts a feature vector from the input data.
    /// </summary>
    /// <param name="input">The input data containing all features.</param>
    /// <param name="featureIndex">The index of the feature to extract.</param>
    /// <param name="numSamples">The number of samples in the input data.</param>
    /// <param name="higherDimensionStrategy">Strategy to use for higher-dimensional data.</param>
    /// <param name="dimensionWeights">Weights to use for WeightedSum strategy.</param>
    /// <returns>A vector containing the values of the specified feature across all samples.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a single column of data from your dataset.
    /// 
    /// Imagine your data as a spreadsheet with rows representing different examples (houses, patients, etc.)
    /// and columns representing different characteristics (price, size, age, etc.). This method
    /// pulls out one entire column so you can analyze just that specific characteristic.
    /// </para>
    /// </remarks>
    public static Vector<T> ExtractFeatureVector(
        TInput input,
        int featureIndex,
        int numSamples,
        FeatureExtractionStrategy higherDimensionStrategy,
        Dictionary<int, T> dimensionWeights)
    {
        if (input is Matrix<T> matrix)
        {
            return matrix.GetColumn(featureIndex);
        }
        else if (input is Tensor<T> tensor)
        {
            if (numSamples == 0)
            {
                return new Vector<T>(0);
            }

            if (tensor.Rank < 2)
            {
                throw new ArgumentException("Tensor must have at least 2 dimensions to extract features");
            }

            var engine = AiDotNetEngine.Current;
            if (engine.GetType() == typeof(CpuEngine) && IsDenseHost(tensor)
                && numSamples > 0 && numSamples <= tensor.Shape[0]
                && featureIndex >= 0 && featureIndex < tensor.Shape[1])
            {
                int numFeatures = tensor.Shape[1];
                int totalSamples = tensor.Shape[0];
                int trailingCount = tensor.Length / (totalSamples * numFeatures);
                if (tensor.Rank == 2)
                {
                    var result = new Vector<T>(numSamples);
                    ref T srcRef = ref MemoryMarshal.GetReference(tensor.AsSpan());
                    ref T dstRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                    for (int s = 0; s < numSamples; s++)
                    {
                        Unsafe.Add(ref dstRef, s) = Unsafe.Add(ref srcRef, s * numFeatures + featureIndex);
                    }

                    return result;
                }

                if (trailingCount > 0)
                {
                    int sampleStride = numFeatures * trailingCount;
                    int featOffset = featureIndex * trailingCount;
                    if (higherDimensionStrategy == FeatureExtractionStrategy.Flatten)
                    {
                        var result = new Vector<T>(numSamples);
                        ref T srcRef = ref MemoryMarshal.GetReference(tensor.AsSpan());
                        ref T dstRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
                        for (int s = 0; s < numSamples; s++)
                        {
                            Unsafe.Add(ref dstRef, s) = Unsafe.Add(ref srcRef, s * sampleStride + featOffset);
                        }

                        return result;
                    }

                    if ((typeof(T) == typeof(double) || typeof(T) == typeof(float))
                        && (higherDimensionStrategy == FeatureExtractionStrategy.Mean
                            || higherDimensionStrategy == FeatureExtractionStrategy.Max))
                    {
                        return ExtractReducedFeatureCpu(tensor, numSamples, sampleStride, featOffset, trailingCount, higherDimensionStrategy);
                    }
                }
            }

            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

            // [numSamples, d2, d3, ...]: this feature's values for the first numSamples samples
            var slab = engine.TensorNarrow(tensor.GetSliceAlongDimension(featureIndex, 1), 0, 0, numSamples);
            if (tensor.Rank == 2)
            {
                return slab.ToVector();
            }

            // Handle higher-dimension tensors with configurable feature extraction strategy
            return ReduceFeatureSlab(engine, slab, higherDimensionStrategy, dimensionWeights).ToVector();
        }
        else
        {
            throw new InvalidOperationException($"Unsupported input type: {input?.GetType().Name ?? "null"}");
        }
    }

    /// <summary>
    /// Collapses each sample's trailing dimensions of a [samples, d2, d3, ...] feature slab to one value
    /// with the configured strategy: mean, max, the first element, or a weighted sum whose weight at each
    /// position is the product of the per-dimension weights for its indices (1 where no weight is given).
    /// </summary>
    private static Tensor<T> ReduceFeatureSlab(
        IEngine engine,
        Tensor<T> slab,
        FeatureExtractionStrategy strategy,
        Dictionary<int, T> weights)
    {
        int samples = slab.Shape[0];
        int trailingRank = slab.Rank - 1;
        var axes = Enumerable.Range(1, trailingRank).ToArray();
        int trailingCount = slab.Length / Math.Max(samples, 1);
        bool hasTrailing = Enumerable.Range(1, trailingRank).All(d => slab.Shape[d] > 0);

        switch (strategy)
        {
            case FeatureExtractionStrategy.Mean:
                if (!hasTrailing)
                {
                    throw new InvalidOperationException("No elements found when calculating mean feature");
                }

                return engine.ReduceMean(slab, axes, false);

            case FeatureExtractionStrategy.Max:
                if (!hasTrailing)
                {
                    throw new InvalidOperationException("No elements found when calculating max feature");
                }

                return engine.ReduceMax(slab, axes, false);

            case FeatureExtractionStrategy.Flatten:
                return slab.Reshape(new[] { samples, trailingCount }).GetSliceAlongDimension(0, 1);

            case FeatureExtractionStrategy.WeightedSum:
            {
                if (weights == null || weights.Count == 0)
                {
                    throw new InvalidOperationException("Weights must be provided for weighted sum feature extraction");
                }

                T one = _numOps.One;
                Tensor<T>? positionWeights = null;
                for (int d = 1; d <= trailingRank; d++)
                {
                    var dimensionWeights = Tensor<T>.FromVector(new Vector<T>(Enumerable.Range(0, slab.Shape[d])
                        .Select(i => weights.TryGetValue(i, out var w) && w is not null ? w : one)));
                    positionWeights = positionWeights is null
                        ? dimensionWeights
                        : engine.TensorOuter(positionWeights, dimensionWeights).Reshape(new[] { positionWeights.Length * dimensionWeights.Length });
                }

                var trailingShape = new int[slab.Rank];
                trailingShape[0] = 1;
                for (int d = 1; d < slab.Rank; d++)
                {
                    trailingShape[d] = slab.Shape[d];
                }

                var fullWeights = positionWeights is null
                    ? new Tensor<T>(trailingShape)
                    : engine.TensorBroadcastTo(positionWeights.Reshape(trailingShape), slab._shape);
                return engine.ReduceSum(engine.TensorMultiply(slab, fullWeights), axes, false);
            }

            default:
                throw new InvalidOperationException($"Unsupported feature extraction strategy: {strategy}");
        }
    }

    /// <summary>
    /// Creates a subset of features from the original input data.
    /// </summary>
    /// <param name="originalData">The original input data.</param>
    /// <param name="featureIndices">Indices of features to include in the subset.</param>
    /// <returns>A new input object containing only the specified features.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a temporary working version of your dataset
    /// that includes only specific columns (features) for analysis.
    /// 
    /// Think of it like creating a smaller spreadsheet that only has the columns
    /// you're currently interested in. This makes it easier to analyze just those
    /// features without getting distracted by other data.
    /// </para>
    /// </remarks>
    public static TInput CreateFeatureSubset(
        TInput originalData,
        List<int> featureIndices)
    {
        // Handle different input types
        if (originalData is Matrix<T> matrix)
        {
            return (TInput)(object)SelectMatrixColumns(matrix, featureIndices);
        }
        else if (originalData is Tensor<T> tensor)
        {
            // For tensor inputs, create a new tensor with selected features.
            // Pre-fix this took `(int[])tensor._shape` which on TensorShape's
            // operator-cast returns a reference to the underlying array, then
            // `newShape[1] = ...` mutated the SOURCE tensor's shape — every
            // subsequent `tensor[i, j]` indexing failed because the tensor's
            // declared columns had shrunk to the subset count. Allocate a
            // fresh array and copy the dims to keep source untouched.
            return (TInput)(object)SelectTensorFeatures(tensor, featureIndices);
        }
        else
        {
            throw new InvalidOperationException($"Unsupported input type: {originalData?.GetType().Name ?? "null"}");
        }
    }

    /// <summary>
    /// Creates a new data structure containing only the selected features.
    /// </summary>
    /// <param name="originalData">The original input data.</param>
    /// <param name="selectedFeatureIndices">The indices of features to include.</param>
    /// <returns>A new data structure with only the selected features.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a simplified version of your dataset.
    /// 
    /// After determining which features are most important and independent, this method
    /// creates a new dataset that contains only those important features. Think of it as
    /// creating a streamlined version of your spreadsheet with only the most relevant columns.
    /// </para>
    /// </remarks>
    public static TInput CreateFilteredData(TInput originalData, List<int> selectedFeatureIndices)
    {
        if (originalData is Matrix<T> matrix)
        {
            // Handle empty matrix (0 rows) - return an empty matrix with the correct column count
            if (matrix.Rows == 0)
            {
                return (TInput)(object)new Matrix<T>(0, selectedFeatureIndices.Count);
            }

            return (TInput)(object)SelectMatrixColumns(matrix, selectedFeatureIndices);
        }
        else if (originalData is Tensor<T> tensor)
        {
            // Create a new tensor with only the selected features.
            return (TInput)(object)SelectTensorFeatures(tensor, selectedFeatureIndices);
        }
        else
        {
            throw new InvalidOperationException($"Unsupported input type: {originalData?.GetType().Name ?? "null"}");
        }
    }

    /// <summary>
    /// Copies a feature from the source tensor to the destination tensor.
    /// </summary>
    /// <param name="source">The source tensor.</param>
    /// <param name="destination">The destination tensor.</param>
    /// <param name="sampleIndex">The sample index.</param>
    /// <param name="sourceFeatureIndex">The feature index in the source tensor.</param>
    /// <param name="destFeatureIndex">The feature index in the destination tensor.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method copies data from one structure to another.
    /// 
    /// When creating a simplified dataset with only selected features, we need to copy
    /// the values from the original dataset to the new one. This method handles that
    /// copying process for different types of data structures.
    /// </para>
    /// </remarks>
    public static void CopyFeature(Tensor<T> source, Tensor<T> destination, int sampleIndex, int sourceFeatureIndex, int destFeatureIndex)
    {
        if (source.Rank == 2)
        {
            destination[sampleIndex, destFeatureIndex] = source[sampleIndex, sourceFeatureIndex];
        }
        else if (source.Rank == 3 || source.Rank == 4)
        {
            // A feature is the trailing block of one sample, so both tensors must agree on the trailing shape and
            // every coordinate must lie on its own axis: a flat offset alone would silently land in another
            // sample or feature.
            if (destination.Rank != source.Rank)
                throw new ArgumentException(
                    $"The destination has rank {destination.Rank}, but the source has rank {source.Rank}.", nameof(destination));
            for (int d = 2; d < source.Rank; d++)
            {
                if (source.Shape[d] != destination.Shape[d])
                    throw new ArgumentException(
                        $"The destination's dimension {d} is {destination.Shape[d]}, but the source's is {source.Shape[d]}.", nameof(destination));
            }

            if ((uint)sampleIndex >= (uint)source.Shape[0] || (uint)sampleIndex >= (uint)destination.Shape[0])
                throw new ArgumentOutOfRangeException(nameof(sampleIndex));
            if ((uint)sourceFeatureIndex >= (uint)source.Shape[1])
                throw new ArgumentOutOfRangeException(nameof(sourceFeatureIndex));
            if ((uint)destFeatureIndex >= (uint)destination.Shape[1])
                throw new ArgumentOutOfRangeException(nameof(destFeatureIndex));

            if (IsDenseHost(source) && IsDenseHost(destination) && source.Length > 0)
            {
                int srcFeatures = source.Shape[1];
                int dstFeatures = destination.Shape[1];
                int trailingCount = source.Length / (source.Shape[0] * srcFeatures);
                if (trailingCount > 0)
                {
                    int srcOffset = (sampleIndex * srcFeatures + sourceFeatureIndex) * trailingCount;
                    int dstOffset = (sampleIndex * dstFeatures + destFeatureIndex) * trailingCount;
                    source.AsSpan().Slice(srcOffset, trailingCount)
                        .CopyTo(destination.AsWritableSpan().Slice(dstOffset, trailingCount));
                    return;
                }
            }

            // Fix sample and feature, leaving the complete trailing dimensions.
            // TensorCopy writes through the destination view's live storage and offset.
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                using var from = source.SubTensor(sampleIndex, sourceFeatureIndex);
                using var to = destination.SubTensor(sampleIndex, destFeatureIndex);
                AiDotNetEngine.Current.TensorCopy(from, to);
            }
        }
        else
        {
            throw new NotSupportedException($"Feature copying for tensors with rank {source.Rank} is not currently supported");
        }
    }

    private static Vector<T> ExtractReducedFeatureCpu(
        Tensor<T> tensor,
        int numSamples,
        int sampleStride,
        int featOffset,
        int trailingCount,
        FeatureExtractionStrategy strategy)
    {
        var result = new Vector<T>(numSamples);
        if (typeof(T) == typeof(double))
        {
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (strategy == FeatureExtractionStrategy.Mean)
            {
                double inv = 1.0 / trailingCount;
                for (int s = 0; s < numSamples; s++)
                {
                    int off = s * sampleStride + featOffset;
                    double sum = 0.0;
                    for (int k = 0; k < trailingCount; k++)
                    {
                        sum += Unsafe.Add(ref srcRef, off + k);
                    }

                    Unsafe.Add(ref dstRef, s) = sum * inv;
                }
            }
            else
            {
                for (int s = 0; s < numSamples; s++)
                {
                    int off = s * sampleStride + featOffset;
                    double max = Unsafe.Add(ref srcRef, off);
                    for (int k = 1; k < trailingCount; k++)
                    {
                        double v = Unsafe.Add(ref srcRef, off + k);
                        if (v > max || double.IsNaN(v))
                        {
                            max = v;
                        }
                    }

                    Unsafe.Add(ref dstRef, s) = max;
                }
            }
        }
        else
        {
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(tensor.AsSpan()));
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
            if (strategy == FeatureExtractionStrategy.Mean)
            {
                float inv = 1.0f / trailingCount;
                for (int s = 0; s < numSamples; s++)
                {
                    int off = s * sampleStride + featOffset;
                    float sum = 0.0f;
                    for (int k = 0; k < trailingCount; k++)
                    {
                        sum += Unsafe.Add(ref srcRef, off + k);
                    }

                    Unsafe.Add(ref dstRef, s) = sum * inv;
                }
            }
            else
            {
                for (int s = 0; s < numSamples; s++)
                {
                    int off = s * sampleStride + featOffset;
                    float max = Unsafe.Add(ref srcRef, off);
                    for (int k = 1; k < trailingCount; k++)
                    {
                        float v = Unsafe.Add(ref srcRef, off + k);
                        if (v > max || float.IsNaN(v))
                        {
                            max = v;
                        }
                    }

                    Unsafe.Add(ref dstRef, s) = max;
                }
            }
        }

        return result;
    }

    private static Matrix<T> SelectMatrixColumns(Matrix<T> matrix, List<int> featureIndices)
    {
        int rows = matrix.Rows;
        int srcCols = matrix.Columns;
        int dstCols = featureIndices.Count;
        if (rows == 0 || dstCols == 0)
        {
            var selectedColumns = featureIndices.Select(i => matrix.GetColumn(i)).ToArray();
            return Matrix<T>.FromColumns(selectedColumns);
        }

        int[] idxBuf = ArrayPool<int>.Shared.Rent(dstCols);
        try
        {
            for (int j = 0; j < dstCols; j++)
            {
                int col = featureIndices[j];
                if ((uint)col >= (uint)srcCols)
                {
                    throw new ArgumentOutOfRangeException(nameof(featureIndices), $"Column index {col} is out of range.");
                }

                idxBuf[j] = col;
            }

            var result = new Matrix<T>(rows, dstCols);
            ref T srcRef = ref MemoryMarshal.GetReference(matrix.AsSpan());
            ref T dstRef = ref MemoryMarshal.GetReference(result.AsWritableSpan());
            for (int r = 0; r < rows; r++)
            {
                int srcRow = r * srcCols;
                int dstRow = r * dstCols;
                for (int j = 0; j < dstCols; j++)
                {
                    Unsafe.Add(ref dstRef, dstRow + j) = Unsafe.Add(ref srcRef, srcRow + idxBuf[j]);
                }
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(idxBuf);
        }
    }

    private static Tensor<T> SelectTensorFeatures(Tensor<T> tensor, List<int> featureIndices)
    {
        int rank = tensor._shape.Length;
        int[] newShape = new int[rank];
        for (int d = 0; d < rank; d++) newShape[d] = tensor._shape[d];
        int dstFeatures = featureIndices.Count;
        newShape[1] = dstFeatures;

        var resultTensor = new Tensor<T>(newShape);
        int numSamples = tensor.Shape[0];
        if (numSamples == 0 || dstFeatures == 0)
        {
            return resultTensor;
        }

        if (IsDenseHost(tensor) && (rank == 2 || rank == 3 || rank == 4))
        {
            int srcFeatures = tensor.Shape[1];
            int trailingCount = srcFeatures > 0 ? tensor.Length / (numSamples * srcFeatures) : 0;
            if (trailingCount > 0)
            {
                int[] idxBuf = ArrayPool<int>.Shared.Rent(dstFeatures);
                try
                {
                    for (int j = 0; j < dstFeatures; j++)
                    {
                        int col = featureIndices[j];
                        if ((uint)col >= (uint)srcFeatures)
                        {
                            throw new ArgumentOutOfRangeException(nameof(featureIndices), $"Feature index {col} is out of range.");
                        }

                        idxBuf[j] = col;
                    }

                    if (trailingCount == 1)
                    {
                        ref T srcRef = ref MemoryMarshal.GetReference(tensor.AsSpan());
                        ref T dstRef = ref MemoryMarshal.GetReference(resultTensor.AsWritableSpan());
                        for (int i = 0; i < numSamples; i++)
                        {
                            int srcRow = i * srcFeatures;
                            int dstRow = i * dstFeatures;
                            for (int j = 0; j < dstFeatures; j++)
                            {
                                Unsafe.Add(ref dstRef, dstRow + j) = Unsafe.Add(ref srcRef, srcRow + idxBuf[j]);
                            }
                        }
                    }
                    else
                    {
                        var srcSpan = tensor.AsSpan();
                        var dstSpan = resultTensor.AsWritableSpan();
                        int srcSampleStride = srcFeatures * trailingCount;
                        int dstSampleStride = dstFeatures * trailingCount;
                        for (int i = 0; i < numSamples; i++)
                        {
                            int srcBase = i * srcSampleStride;
                            int dstBase = i * dstSampleStride;
                            for (int j = 0; j < dstFeatures; j++)
                            {
                                srcSpan.Slice(srcBase + idxBuf[j] * trailingCount, trailingCount)
                                    .CopyTo(dstSpan.Slice(dstBase + j * trailingCount, trailingCount));
                            }
                        }
                    }

                    return resultTensor;
                }
                finally
                {
                    ArrayPool<int>.Shared.Return(idxBuf);
                }
            }
        }

        // Copy the selected features to the result tensor
        for (int i = 0; i < numSamples; i++)
        {
            for (int j = 0; j < dstFeatures; j++)
            {
                CopyFeature(tensor, resultTensor, i, featureIndices[j], j);
            }
        }

        return resultTensor;
    }

    // The remaining methods from CorrelationFeatureSelector would be moved here:
    // - CalculateMeanFeature
    // - CalculateMeanRecursive
    // - CalculateMaxFeature
    // - CalculateMaxRecursive
    // - GetFirstElement
    // - CalculateWeightedSum
    // - CalculateWeightedSumRecursive
    // - CopyFeature

    // For brevity, I'm not showing all implementations here, but they would be 
    // the same as in the CorrelationFeatureSelector class, just moved to this helper class
}
