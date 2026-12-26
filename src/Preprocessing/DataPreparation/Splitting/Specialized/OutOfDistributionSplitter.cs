using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DataPreparation.Splitting.Specialized;

/// <summary>
/// Out-of-Distribution (OOD) splitter that places outlier samples in the test set.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This splitter identifies samples that are "unusual" or
/// "outliers" compared to the bulk of the data, and places them in the test set.
/// This helps evaluate how well your model handles edge cases.
/// </para>
/// <para>
/// <b>How It Works:</b>
/// 1. Compute the centroid (average) of all samples
/// 2. Calculate each sample's distance from the centroid
/// 3. Place the most distant samples (outliers) in the test set
/// </para>
/// <para>
/// <b>When to Use:</b>
/// - Testing model robustness to unusual inputs
/// - Evaluating edge case handling
/// - Safety-critical applications where OOD detection matters
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class OutOfDistributionSplitter<T> : DataSplitterBase<T>
{
    private readonly double _testSize;
    private readonly double _oodPercentile;

    /// <summary>
    /// Creates a new Out-of-Distribution splitter.
    /// </summary>
    /// <param name="testSize">Proportion for test set. Default is 0.2 (20%).</param>
    /// <param name="oodPercentile">Percentile threshold for OOD samples (0-1). Default is 0.9 (top 10% most distant).</param>
    /// <param name="randomSeed">Seed for repeatable splits, or null (the default) to draw a random one, which <see cref="DataSplitterBase{T}.UsedSeed"/> reports.</param>
    public OutOfDistributionSplitter(
        double testSize = 0.2,
        double oodPercentile = 0.9,
        int? randomSeed = null)
        : base(shuffle: true, randomSeed)
    {
        if (testSize <= 0 || testSize >= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(testSize), "Test size must be between 0 and 1.");
        }

        if (oodPercentile < 0 || oodPercentile > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(oodPercentile), "OOD percentile must be between 0 and 1.");
        }

        _testSize = testSize;
        _oodPercentile = oodPercentile;
    }

    /// <inheritdoc/>
    internal override bool ReadsFeatureValues => true;

    /// <inheritdoc/>
    public override string Description => $"Out-of-Distribution split ({_testSize * 100:F0}% test, top {(1 - _oodPercentile) * 100:F0}% OOD)";

    /// <inheritdoc/>
    public override DataSplitResult<T> Split(Matrix<T> X, Vector<T>? y = null)
    {
        ValidateInputs(X, y);

        int nSamples = X.Rows;
        int targetTestSize = Math.Max(1, (int)(nSamples * _testSize));

        // Mahalanobis-like distance for each sample: centroid distance with per-feature standardization
        // (population standard deviation, 1 where it is below 1e-10)
        var distances = PreprocessingTensorOps.CentroidDistances(X, standardize: true);

        // Sort by distance (most distant = OOD)
        var sortedIndices = PreprocessingTensorOps.StableOrder(distances, descending: true);

        // OOD samples go to test, others can go to either based on testSize
        int oodCount = (int)((1 - _oodPercentile) * nSamples);

        var testIndices = new List<int>();
        var trainIndices = new List<int>();

        // First, add OOD samples to test
        foreach (int idx in sortedIndices.Take(oodCount))
        {
            if (testIndices.Count < targetTestSize)
            {
                testIndices.Add(idx);
            }
            else
            {
                trainIndices.Add(idx);
            }
        }

        // Then add remaining samples
        var remainingIndices = sortedIndices.Skip(oodCount).ToArray();
        ShuffleIndices(remainingIndices);

        foreach (int idx in remainingIndices)
        {
            if (testIndices.Count < targetTestSize)
            {
                testIndices.Add(idx);
            }
            else
            {
                trainIndices.Add(idx);
            }
        }

        return BuildResult(X, y, trainIndices.ToArray(), testIndices.ToArray());
    }
}
