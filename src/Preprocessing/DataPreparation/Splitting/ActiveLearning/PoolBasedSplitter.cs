using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DataPreparation.Splitting.ActiveLearning;

/// <summary>
/// Pool-based active learning splitter that maintains labeled and unlabeled pools.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> In pool-based active learning, we start with a small labeled dataset
/// and a large pool of unlabeled data. The model queries samples from the unlabeled pool
/// that it is most uncertain about, and an oracle (human expert) provides labels.
/// </para>
/// <para>
/// <b>How It Works:</b>
/// 1. Start with a small initial labeled set (seed)
/// 2. The rest becomes the unlabeled pool
/// 3. Model queries uncertain samples from the pool
/// 4. Oracle labels them, moving them to the labeled set
/// </para>
/// <para>
/// <b>When to Use:</b>
/// - Limited labeling budget
/// - Expensive manual annotation
/// - Interactive machine learning
/// - Iterative model improvement
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PoolBasedSplitter<T> : DataSplitterBase<T>
{
    private readonly double _initialLabeledRatio;
    private readonly int _minLabeledSamples;
    private readonly SelectionStrategy _strategy;

    /// <summary>
    /// Strategy for selecting initial labeled samples.
    /// </summary>
    public enum SelectionStrategy
    {
        /// <summary>Select randomly from the pool.</summary>
        Random,
        /// <summary>Select diverse samples using clustering.</summary>
        Diverse,
        /// <summary>Ensure class balance in initial set (requires labels).</summary>
        Stratified
    }

    /// <summary>
    /// Creates a new pool-based active learning splitter.
    /// </summary>
    /// <param name="initialLabeledRatio">Ratio of samples to start as labeled. Default is 0.1 (10%).</param>
    /// <param name="minLabeledSamples">Minimum number of labeled samples. Default is 10.</param>
    /// <param name="strategy">Strategy for selecting initial labeled samples. Default is Random.</param>
    /// <param name="shuffle">Whether to shuffle before splitting. Default is true.</param>
    /// <param name="randomSeed">Seed for repeatable splits, or null (the default) to draw a random one, which <see cref="DataSplitterBase{T}.UsedSeed"/> reports.</param>
    public PoolBasedSplitter(
        double initialLabeledRatio = 0.1,
        int minLabeledSamples = 10,
        SelectionStrategy strategy = SelectionStrategy.Random,
        bool shuffle = true,
        int? randomSeed = null)
        : base(shuffle, randomSeed)
    {
        if (initialLabeledRatio <= 0 || initialLabeledRatio >= 1)
        {
            throw new ArgumentOutOfRangeException(nameof(initialLabeledRatio),
                "Initial labeled ratio must be between 0 and 1.");
        }

        if (minLabeledSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(minLabeledSamples),
                "Minimum labeled samples must be at least 1.");
        }

        _initialLabeledRatio = initialLabeledRatio;
        _minLabeledSamples = minLabeledSamples;
        _strategy = strategy;
    }

    /// <inheritdoc/>
    internal override bool ReadsFeatureValues => _strategy == SelectionStrategy.Diverse;

    /// <inheritdoc/>
    public override string Description => $"Pool-Based Active Learning ({_strategy}, {_initialLabeledRatio * 100:F0}% initial)";

    /// <inheritdoc/>
    public override bool RequiresLabels => _strategy == SelectionStrategy.Stratified;

    /// <inheritdoc/>
    public override DataSplitResult<T> Split(Matrix<T> X, Vector<T>? y = null)
    {
        ValidateInputs(X, y);

        int nSamples = X.Rows;
        int labeledSize = Math.Max(_minLabeledSamples, (int)(nSamples * _initialLabeledRatio));
        labeledSize = Math.Min(labeledSize, nSamples - 1); // Keep at least 1 for unlabeled pool

        int[] labeledIndices;
        int[] unlabeledIndices;

        switch (_strategy)
        {
            case SelectionStrategy.Stratified when y != null:
                (labeledIndices, unlabeledIndices) = SelectStratified(y, nSamples, labeledSize);
                break;
            case SelectionStrategy.Diverse:
                (labeledIndices, unlabeledIndices) = SelectDiverse(X, nSamples, labeledSize);
                break;
            default:
                (labeledIndices, unlabeledIndices) = SelectRandom(nSamples, labeledSize);
                break;
        }

        // Labeled = Train, Unlabeled = Test (pool for querying)
        return BuildResult(X, y, labeledIndices, unlabeledIndices);
    }

    private (int[] labeled, int[] unlabeled) SelectRandom(int nSamples, int labeledSize)
    {
        var indices = GetShuffledIndices(nSamples);
        var labeled = indices.Take(labeledSize).ToArray();
        var unlabeled = indices.Skip(labeledSize).ToArray();
        return (labeled, unlabeled);
    }

    private (int[] labeled, int[] unlabeled) SelectStratified(Vector<T> y, int nSamples, int labeledSize)
    {
        var groups = GroupByLabel(y);
        var labeled = new List<int>();
        var unlabeled = new List<int>();

        int nClasses = groups.Count;
        int perClass = Math.Max(1, labeledSize / nClasses);

        foreach (var kvp in groups)
        {
            var classIndices = kvp.Value.ToArray();
            if (_shuffle)
            {
                ShuffleIndices(classIndices);
            }

            int take = Math.Min(perClass, classIndices.Length);
            for (int i = 0; i < take; i++)
            {
                labeled.Add(classIndices[i]);
            }
            for (int i = take; i < classIndices.Length; i++)
            {
                unlabeled.Add(classIndices[i]);
            }
        }

        return (labeled.ToArray(), unlabeled.ToArray());
    }

    private (int[] labeled, int[] unlabeled) SelectDiverse(Matrix<T> X, int nSamples, int labeledSize)
    {
        // Simple diverse selection using max-min distance
        var points = Tensor<T>.FromMatrix(X);

        // Start with a random sample
        UsedSeed = _randomSeed;
        int first = _random.Next(nSamples);

        // Half and BFloat16 coordinates are compared in float: the difference of two finite Half coordinates
        // (60000 - -60000) overflows to inf, and inf / inf distances are NaN, which rank below every selected row
        var labeled = PreprocessingTensorOps.IsNarrowFloat<T>()
            ? SelectFarthest(points.Cast<float>(), first, labeledSize)
            : SelectFarthest(points, first, labeledSize);
        var unlabeled = new HashSet<int>(Enumerable.Range(0, nSamples));
        unlabeled.ExceptWith(labeled);
        return (labeled.ToArray(), unlabeled.ToArray());
    }

    /// <summary>
    /// Greedy max-min selection starting from <paramref name="first"/>: each step takes the unselected row farthest
    /// from its nearest selected row (ties go to the lowest index) until <paramref name="labeledSize"/> are selected.
    /// </summary>
    private static List<int> SelectFarthest<TC>(Tensor<TC> points, int first, int labeledSize)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<TC>();
        int nSamples = points.Shape[0];
        var labeled = new List<int> { first };

        // Distance from every sample to its nearest selected sample; selected samples are marked -1
        var minDistance = DistancesTo(engine, points, first);
        var isLabeled = new int[nSamples];
        isLabeled[first] = 1;
        var minusOne = PreprocessingTensorOps.Filled(new[] { nSamples }, ops.Negate(ops.One));

        // Greedily select farthest points (ties go to the lowest index)
        while (labeled.Count < labeledSize && labeled.Count < nSamples)
        {
            var labeledMask = new Tensor<int>(isLabeled, new[] { nSamples }).Cast<TC>();
            var candidates = engine.TensorWhere(labeledMask, minusOne, minDistance);
            int bestCandidate = PreprocessingTensorOps.FirstArgMax(candidates);

            labeled.Add(bestCandidate);
            isLabeled[bestCandidate] = 1;
            minDistance = engine.TensorMin(minDistance, DistancesTo(engine, points, bestCandidate));
        }

        return labeled;
    }

    /// <summary>
    /// The Euclidean distance from every row of <paramref name="points"/> to row <paramref name="row"/>, scaled so the
    /// squared differences cannot overflow (master summed them in double).
    /// </summary>
    private static Tensor<TC> DistancesTo<TC>(AiDotNet.Tensors.Engines.IEngine engine, Tensor<TC> points, int row)
    {
        int n = points.Shape[0];
        int p = points.Shape[1];
        var reference = engine.TensorBroadcastTo(PreprocessingTensorOps.RowVector(points, row), new[] { n, p });
        return PreprocessingTensorOps.RowNorms(engine.TensorSubtract(points, reference));
    }
}
