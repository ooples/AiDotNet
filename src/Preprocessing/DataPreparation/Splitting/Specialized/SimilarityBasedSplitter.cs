using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DataPreparation.Splitting.Specialized;

/// <summary>
/// Similarity-based splitter that splits data based on sample similarity scores.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This splitter uses similarity between samples to create splits.
/// Samples that are very similar to training data are placed in the test set to evaluate
/// interpolation, while dissimilar samples test extrapolation capability.
/// </para>
/// <para>
/// <b>Modes:</b>
/// - Interpolation Test: Test samples similar to training (tests within-distribution generalization)
/// - Extrapolation Test: Test samples dissimilar to training (tests out-of-distribution performance)
/// </para>
/// <para>
/// <b>When to Use:</b>
/// - When you want to specifically test interpolation vs extrapolation
/// - For robustness evaluation
/// - When similarity structure in data is meaningful
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class SimilarityBasedSplitter<T> : DataSplitterBase<T>
{
    private readonly double _testSize;
    private readonly double _threshold;
    private readonly bool _testSimilar;

    /// <summary>
    /// Creates a new similarity-based splitter.
    /// </summary>
    /// <param name="testSize">Proportion for test set. Default is 0.2 (20%).</param>
    /// <param name="threshold">Similarity threshold (0-1). Default is 0.5.</param>
    /// <param name="testSimilar">If true, similar samples go to test; if false, dissimilar go to test. Default is false.</param>
    /// <param name="shuffle">Whether to shuffle before splitting. Default is true.</param>
    /// <param name="randomSeed">Seed for repeatable splits, or null (the default) to draw a random one, which <see cref="DataSplitterBase{T}.UsedSeed"/> reports.</param>
    public SimilarityBasedSplitter(
        double testSize = 0.2,
        double threshold = 0.5,
        bool testSimilar = false,
        bool shuffle = true,
        int? randomSeed = null)
        : base(shuffle, randomSeed)
    {
        if (testSize <= 0 || testSize >= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(testSize), "Test size must be between 0 and 1.");
        }

        if (threshold < 0 || threshold > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(threshold), "Threshold must be between 0 and 1.");
        }

        _testSize = testSize;
        _threshold = threshold;
        _testSimilar = testSimilar;
    }

    /// <inheritdoc/>
    internal override bool ReadsFeatureValues => true;

    /// <inheritdoc/>
    public override string Description => $"Similarity-Based split ({(_testSimilar ? "similar" : "dissimilar")} test, {_testSize * 100:F0}%)";

    /// <inheritdoc/>
    public override DataSplitResult<T> Split(Matrix<T> X, Vector<T>? y = null)
    {
        ValidateInputs(X, y);

        int nSamples = X.Rows;
        int targetTestSize = Math.Max(1, (int)(nSamples * _testSize));

        // Compute pairwise cosine similarities (0 when either norm is 0; the diagonal is excluded below)
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        // In double as master did (a narrow T overflows the dot products and norm products), on unit rows; a pair
        // with a zero or NaN norm and the diagonal are selected out (not multiplied by 0) so NaN cannot leak.
        var x = Tensor<T>.FromMatrix(X).Cast<double>();
        var norms = engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(x, x), new[] { 1 }, true)); // [n, 1]
        var rowValid = engine.TensorGreaterThan(norms, 0.0);
        var safeNorms = engine.TensorWhere(rowValid, norms, PreprocessingTensorOps.Filled(new[] { nSamples, 1 }, 1.0));
        var unit = engine.TensorDivide(x, engine.TensorBroadcastTo(safeNorms, new[] { nSamples, X.Columns }));
        var cosines = engine.TensorMatMul(unit, engine.TensorTranspose(unit));
        var offDiagonal = PreprocessingTensorOps.OneMinus(engine.TensorEye<double>(nSamples));
        var keep = engine.TensorMultiply(engine.TensorMatMul(rowValid, engine.TensorTranspose(rowValid)), offDiagonal);
        var similarities = engine.TensorWhere(keep, cosines, new Tensor<double>(new[] { nSamples, nSamples }));

        // Calculate average similarity to every other sample
        var avgSimilarity = engine.TensorDivideScalar(
            engine.ReduceSum(similarities, new[] { 1 }, false), (double)(nSamples - 1));

        // Sort by similarity (most similar first when testing on similar samples)
        var sortedIndices = PreprocessingTensorOps.StableOrder(avgSimilarity, descending: _testSimilar);

        if (_shuffle)
        {
            // Partial shuffle to maintain overall ordering while adding randomness
            for (int i = 0; i < sortedIndices.Length - 1; i++)
            {
                if (_random.NextDouble() < 0.2) // 20% chance to swap with neighbor
                {
                    (sortedIndices[i], sortedIndices[i + 1]) = (sortedIndices[i + 1], sortedIndices[i]);
                }
            }
        }

        // First targetTestSize samples go to test (most similar/dissimilar based on mode)
        var testIndices = sortedIndices.Take(targetTestSize).ToArray();
        var trainIndices = sortedIndices.Skip(targetTestSize).ToArray();

        return BuildResult(X, y, trainIndices, testIndices);
    }
}
