using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TreeBased;

/// <summary>
/// Implements the Isolation Forest algorithm for anomaly detection.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Isolation Forest is an efficient algorithm for detecting anomalies.
/// The key insight is that anomalies are "few and different" - they are easier to isolate
/// from the rest of the data.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Building a "forest" of random isolation trees
/// 2. Each tree randomly partitions the data by selecting random features and split points
/// 3. Anomalies tend to be isolated in fewer steps (closer to the root of the tree)
/// 4. Normal points require more splits to isolate (deeper in the tree)
/// </para>
/// <para>
/// <b>When to use:</b> Isolation Forest is particularly effective for:
/// - High-dimensional data
/// - Large datasets (it scales linearly)
/// - When you don't know the distribution of your data
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Number of trees: 100 (provides stable results)
/// - Max samples: 256 (balances speed and accuracy)
/// - Contamination: none, so the method's own cut-off labels the rows
/// </para>
/// <para>
/// Reference: Liu, F. T., Ting, K. M., and Zhou, Z. H. (2008). "Isolation Forest."
/// In: ICDM '08. Eighth IEEE International Conference on Data Mining.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Isolation Forest", "https://doi.org/10.1109/ICDM.2008.17", Year = 2008, Authors = "Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou")]
public partial class IsolationForest<T> : AnomalyDetectorBase<T>
{
    private protected override bool HasOwnThreshold => true;

    // scikit-learn's contamination='auto': offset_ = -0.5.
    private protected override double OwnThreshold => 0.5;

    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private int _numTrees;
    private int _maxSamples;
    private double _maxFeatures;
    private bool _bootstrap;
    // 0 when the number of rows per tree is given by _maxSamples
    private double _maxSamplesFraction;

    // The trees of the forest in one set of arrays, node by node. _treeRoots[t] is the root of tree t. A node is a
    // leaf when _splitFeatures is negative; _pathLengths is then its depth plus c(size). A row goes left when its
    // value is at most the split value, and to _missingChildren when the value is missing (NaN).
    private int[]? _treeRoots;
    private int[]? _splitFeatures;
    private double[]? _splitValues;
    private int[]? _leftChildren;
    private int[]? _rightChildren;
    private int[]? _missingChildren;
    private double[]? _pathLengths;

    // The trees of a file of version 0, null otherwise
    private List<IsolationTree>? _trees;

    // c(samples per tree), the normalization of the path lengths
    private double _averagePathLength;

    // Version 1: a constant feature no longer ends a branch, so older thresholds do not apply.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>Its trees score as they did; only how trees are built has changed.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        var trees = _trees;
        if (trees is not { Count: > 0 })
            throw new System.IO.InvalidDataException("IsolationForest: the file has no trees.");
        var features = new List<int>();
        var thresholds = new List<double>();
        var left = new List<int>();
        var right = new List<int>();
        var lengths = new List<double>();

        int Add(IsolationTree node, int depth)
        {
            int index = features.Count;
            features.Add(node.IsExternal ? -1 : node.SplitFeature);
            // A row went left below the split value; now it goes left up to and including it
            thresholds.Add(node.IsExternal ? 0.0 : NextBelow(NumOps.ToDouble(node.SplitValue)));
            lengths.Add(node.IsExternal ? depth + AveragePathLength(node.Size) : 0.0);
            left.Add(0);
            right.Add(0);
            if (node.IsExternal) return index;
            left[index] = Add(node.Left ?? throw new System.IO.InvalidDataException("IsolationForest: a node has no children."), depth + 1);
            right[index] = Add(node.Right ?? throw new System.IO.InvalidDataException("IsolationForest: a node has no children."), depth + 1);
            return index;
        }

        _treeRoots = trees.Select(tree => Add(tree, 0)).ToArray();
        _splitFeatures = features.ToArray();
        _splitValues = thresholds.ToArray();
        _leftChildren = left.ToArray();
        _rightChildren = right.ToArray();
        // A missing value was not below the split value
        _missingChildren = right.ToArray();
        _pathLengths = lengths.ToArray();
        _numTrees = trees.Count;
        _trees = null;
        AllowForRounding();
    }

    // The largest double below the value.
    private static double NextBelow(double value)
        => value == 0.0 ? -double.Epsilon : BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(value) + (value > 0.0 ? -1 : 1));

    private int _inputDim;

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _numTrees;

    /// <summary>
    /// Gets the number of samples used to train each tree.
    /// </summary>
    public int MaxSamples => _maxSamples;

    /// <summary>Gets the share of the features each tree may split on.</summary>
    public double MaxFeatures => _maxFeatures;

    /// <summary>Gets whether a tree's rows are drawn with replacement.</summary>
    public bool Bootstrap => _bootstrap;

    /// <summary>Gets the rows per tree as a share of the training rows, or null when MaxSamples applies.</summary>
    public double? MaxSamplesFraction => _maxSamplesFraction > 0.0 ? _maxSamplesFraction : null;

    /// <summary>
    /// Creates a new Isolation Forest anomaly detector.
    /// </summary>
    /// <param name="numTrees">
    /// The number of isolation trees in the forest. Default is 100 (industry standard).
    /// More trees provide more stable results but increase computation time.
    /// The original paper suggests 100 trees are typically sufficient.
    /// </param>
    /// <param name="maxSamples">
    /// The number of samples to draw from X to train each tree. Default is 256 (industry standard).
    /// Smaller values make the algorithm faster and can improve detection of local anomalies.
    /// The original paper recommends 256 as a good default.
    /// </param>
    /// <param name="contamination">
    /// The share of training rows to flag. Null (the default) flags by a score above 0.5, scikit-learn's 'auto', instead.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    /// <param name="maxFeatures">
    /// The share of the features each tree may split on, drawn at random per tree. Default is 1 (all features).
    /// </param>
    /// <param name="bootstrap">
    /// Whether a tree's rows are drawn with replacement. Default is false.
    /// </param>
    /// <param name="maxSamplesFraction">
    /// The rows per tree as a share of the training rows. When set it replaces <paramref name="maxSamples"/>.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The default values work well for most cases:
    /// - 100 trees provide stable results
    /// - 256 samples per tree balance speed and accuracy
    /// - 10% contamination is a reasonable starting assumption
    ///
    /// If you're unsure, start with defaults and adjust based on results.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when numTrees or maxSamples are less than 1.
    /// </exception>
    public IsolationForest(
        int numTrees = 100,
        int maxSamples = 256,
        double? contamination = null,
        int randomSeed = 42,
        double maxFeatures = 1.0,
        bool bootstrap = false,
        double? maxSamplesFraction = null)
        : base(contamination, randomSeed)
    {
        if (numTrees < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numTrees),
                "Number of trees must be at least 1. Recommended value is 100.");
        }

        if (maxSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxSamples),
                "Max samples must be at least 1. Recommended value is 256.");
        }

        if (!(maxFeatures > 0.0 && maxFeatures <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(maxFeatures),
                "Max features must be above 0 and at most 1. Recommended value is 1.");
        }

        if (maxSamplesFraction is double fraction && !(fraction > 0.0 && fraction <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(maxSamplesFraction),
                "Max samples fraction must be above 0 and at most 1.");
        }

        _maxFeatures = maxFeatures;
        _bootstrap = bootstrap;
        _maxSamplesFraction = maxSamplesFraction ?? 0.0;
        _numTrees = numTrees;
        _maxSamples = maxSamples;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Missing values (NaN) are accepted, as in scikit-learn: a split sends them to one side, chosen at random where
    /// training rows were missing and otherwise the side that received more training rows. Infinity is refused.
    /// Fitting again on the same data gives the same forest.
    /// </remarks>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        int samples = _maxSamplesFraction > 0.0 ? (int)(_maxSamplesFraction * n) : Math.Min(_maxSamples, n);
        if (samples < 2)
        {
            throw new ArgumentException(
                $"Isolation Forest requires at least 2 samples. Got {samples} per tree from {n} rows.",
                nameof(X));
        }

        var values = ValuesWithoutInfinity(X);
        var random = RandomHelper.CreateSeededRandom(_randomSeed);
        int maxDepth = (int)Math.Ceiling(Math.Log(samples) / Math.Log(2));
        const int MaxEstimatedTreeDepthShift = 20;
        const long MaxEstimatedForestNodes = 1L << 22;
        long maxNodesPerTree = Math.Min(2L * samples, 1L << Math.Min(maxDepth + 1, MaxEstimatedTreeDepthShift));
        int estNodes = (int)Math.Min((long)_numTrees * maxNodesPerTree, MaxEstimatedForestNodes);
        var builder = new ForestBuilder(values, d, maxDepth, random,
            Math.Max(1, (int)(_maxFeatures * d)), estNodes);
        var roots = new int[_numTrees];
        var rows = new int[n];
        for (int i = 0; i < n; i++)
        {
            rows[i] = i;
        }

        var sample = new int[samples];
        int[]? seenStamp = _bootstrap ? new int[n] : null;
        int[]? uniqueBuf = _bootstrap ? new int[samples] : null;
        for (int t = 0; t < roots.Length; t++)
        {
            BuildCancellation.ThrowIfRequested();
            if (_bootstrap)
            {
                int stamp = t + 1;
                int uniqueCount = 0;
                for (int i = 0; i < samples; i++)
                {
                    int idx = random.Next(n);
                    if (seenStamp![idx] != stamp)
                    {
                        seenStamp[idx] = stamp;
                        uniqueBuf![uniqueCount++] = idx;
                    }
                }

                // scikit-learn turns a bootstrap sample into row weights, so a row drawn twice counts once in a tree's nodes
                var uniqueRows = new int[uniqueCount];
                Array.Copy(uniqueBuf!, uniqueRows, uniqueCount);
                roots[t] = builder.AddTree(uniqueRows);
            }
            else
            {
                // The first steps of a Fisher-Yates shuffle draw the sample without replacement
                for (int i = 0; i < samples; i++)
                {
                    int j = random.Next(i, n);
                    (rows[i], rows[j]) = (rows[j], rows[i]);
                    sample[i] = rows[i];
                }

                roots[t] = builder.AddTree(sample);
            }
        }

        _treeRoots = roots;
        _splitFeatures = builder.SplitFeatures.ToArray();
        _splitValues = builder.SplitValues.ToArray();
        _leftChildren = builder.LeftChildren.ToArray();
        _rightChildren = builder.RightChildren.ToArray();
        _missingChildren = builder.MissingChildren.ToArray();
        _pathLengths = builder.PathLengths.ToArray();
        _averagePathLength = AveragePathLength(samples);
        _inputDim = d;

        SetThresholdFromContamination(Score(values, n));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        if (X.Columns != _inputDim)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_inputDim} features.",
                nameof(X));
        }

        return Score(ValuesWithoutInfinity(X), X.Rows);
    }

    // Anomaly score s(x) = 2^(-E(h(x)) / c(samples)) of every row; each row walks all the trees on its own.
    private Vector<T> Score(double[] values, int n)
    {
        var roots = _treeRoots ?? throw new InvalidOperationException("Model not properly fitted.");
        var features = _splitFeatures ?? throw new InvalidOperationException("Model not properly fitted.");
        var thresholds = _splitValues ?? throw new InvalidOperationException("Model not properly fitted.");
        var left = _leftChildren ?? throw new InvalidOperationException("Model not properly fitted.");
        var right = _rightChildren ?? throw new InvalidOperationException("Model not properly fitted.");
        var missing = _missingChildren ?? throw new InvalidOperationException("Model not properly fitted.");
        var lengths = _pathLengths ?? throw new InvalidOperationException("Model not properly fitted.");

        int d = _inputDim;
        double scale = roots.Length * _averagePathLength;
        var scores = new double[n];
        CpuParallelSettings.ParallelForOrSerial(0, n, (long)n * roots.Length * 8, i =>
        {
            int offset = i * d;
            double total = 0.0;
            foreach (int root in roots)
            {
                int node = root;
                int feature = features[node];
                while (feature >= 0)
                {
                    double value = values[offset + feature];
                    node = value <= thresholds[node] ? left[node]
                        : double.IsNaN(value) ? missing[node] : right[node];
                    feature = features[node];
                }

                // Relative to c(samples): identical rows then score exactly 0.5, with no rounding above the cut-off
                total += lengths[node] - _averagePathLength;
            }

            scores[i] = Math.Pow(2.0, -1.0 - total / scale);
        });
        return RowDistances.ToVector<T>(scores);
    }

    [AiDotNet.Attributes.ScalarKernel("Copies Matrix<T> to flat double[] via block copy for double and scalar fallback for other T.")]
    private static double[] ValuesWithoutInfinity(Matrix<T> X)
    {
        int rows = X.Rows;
        int cols = X.Columns;
        var values = new double[rows * cols];
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            for (int r = 0; r < rows; r++)
            {
                var src = X.GetRowReadOnlySpan(r);
                var dst = values.AsSpan(r * cols, cols);
                System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src)), cols).CopyTo(dst);
            }
        }
        else
#endif
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            for (int r = 0; r < rows; r++)
            {
                var src = X.GetRowReadOnlySpan(r);
                int offset = r * cols;
                for (int c = 0; c < cols; c++) values[offset + c] = numOps.ToDouble(src[c]);
            }
        }

        foreach (double value in values)
        {
            if (double.IsInfinity(value))
            {
                throw new ArgumentException(
                    "The data contains infinity. Replace it with a number, or with NaN for a missing value.", nameof(X));
            }
        }

        return values;
    }

    /// <summary>
    /// Calculates the average path length of unsuccessful search in a Binary Search Tree.
    /// This is used for normalizing the path lengths.
    /// </summary>
    /// <param name="n">The number of data points.</param>
    /// <returns>The average path length c(n).</returns>
    private static double AveragePathLength(int n)
    {
        if (n <= 2) return n <= 1 ? 0 : 1;

        // c(n) = 2H(n-1) - 2(n-1)/n
        // where H(i) is the harmonic number, about ln(i) + the Euler-Mascheroni constant
        double harmonicNumber = Math.Log(n - 1.0) + 0.57721566490153286;
        return 2.0 * harmonicNumber - 2.0 * (n - 1.0) / n;
    }

    // A node of the trees in files of version 0
    private class IsolationTree
    {
        public bool IsExternal { get; set; }
        public int Size { get; set; }
        public int SplitFeature { get; set; }
        public T SplitValue { get; set; } = MathHelper.GetNumericOperations<T>().Zero;
        public IsolationTree? Left { get; set; }
        public IsolationTree? Right { get; set; }
    }

    // Grows isolation trees into the flat node arrays.
    private sealed class ForestBuilder
    {
        private readonly double[] _values;
        private readonly int _d;
        private readonly int _maxDepth;
        private readonly Random _random;
        private readonly int[] _features;
        private readonly int _treeFeatures;

        public List<int> SplitFeatures { get; }
        public List<double> SplitValues { get; }
        public List<int> LeftChildren { get; }
        public List<int> RightChildren { get; }
        public List<int> MissingChildren { get; }
        public List<double> PathLengths { get; }

        private const int DefaultInitialNodeCapacity = 64;

        public ForestBuilder(double[] values, int d, int maxDepth, Random random, int treeFeatures, int initialCapacity = DefaultInitialNodeCapacity)
        {
            _values = values;
            _d = d;
            _maxDepth = maxDepth;
            _random = random;
            _treeFeatures = treeFeatures;
            SplitFeatures = new List<int>(initialCapacity);
            SplitValues = new List<double>(initialCapacity);
            LeftChildren = new List<int>(initialCapacity);
            RightChildren = new List<int>(initialCapacity);
            MissingChildren = new List<int>(initialCapacity);
            PathLengths = new List<double>(initialCapacity);
            _features = new int[d];
            for (int j = 0; j < d; j++)
            {
                _features[j] = j;
            }
        }

        // Grows one tree on the given rows (reordered in place) and returns its root node.
        public int AddTree(int[] rows)
        {
            // The tree splits on the first _treeFeatures entries only
            for (int i = 0; _treeFeatures < _d && i < _treeFeatures; i++)
            {
                int j = _random.Next(i, _d);
                (_features[i], _features[j]) = (_features[j], _features[i]);
            }

            return AddNode(rows, 0, rows.Length, 0, 0);
        }

        // The first `constants` entries of _features are the features already found constant above this node.
        // They are constant in every node below too, and a child only reorders the entries after them.
        private int AddNode(int[] rows, int start, int end, int depth, int constants)
        {
            int node = SplitFeatures.Count;
            SplitFeatures.Add(-1);
            SplitValues.Add(0.0);
            LeftChildren.Add(-1);
            RightChildren.Add(-1);
            MissingChildren.Add(-1);
            PathLengths.Add(0.0);

            int size = end - start;
            if (depth < _maxDepth && size > 1)
            {
                // Draw among the features that still vary (scikit-learn's random splitter; Liu et al. stop only when
                // all rows are equal). Drawing a constant feature removes it and draws again.
                while (constants < _treeFeatures)
                {
                    int drawn = _random.Next(constants, _treeFeatures);
                    int feature = _features[drawn];
                    var (low, high, missingCount) = Extent(rows, start, end, feature);
                    bool onlyMissing = missingCount == size;
                    if (onlyMissing || (low == high && missingCount == 0))
                    {
                        (_features[drawn], _features[constants]) = (_features[constants], feature);
                        constants++;
                        continue;
                    }

                    // The split value lies in [low, high), so both sides receive a row
                    double fraction = _random.NextDouble();
                    double split = low * (1.0 - fraction) + high * fraction;
                    if (!(split >= low && split < high))
                    {
                        split = low;
                    }

                    // With a single present value only "missing right" leaves a row on both sides; scikit-learn draws the
                    // side all the same and stops at this node when it is the left
                    bool missingLeft = missingCount > 0 && _random.Next(2) == 0;
                    if (missingLeft && low == high)
                    {
                        break;
                    }

                    int middle = Partition(rows, start, end, feature, split, missingLeft);
                    if (missingCount == 0)
                    {
                        missingLeft = middle - start > end - middle;
                    }

                    int left = AddNode(rows, start, middle, depth + 1, constants);
                    int right = AddNode(rows, middle, end, depth + 1, constants);
                    SplitFeatures[node] = feature;
                    SplitValues[node] = split;
                    LeftChildren[node] = left;
                    RightChildren[node] = right;
                    MissingChildren[node] = missingLeft ? left : right;
                    return node;
                }
            }

            PathLengths[node] = depth + AveragePathLength(size);
            return node;
        }

        private (double Low, double High, int Missing) Extent(int[] rows, int start, int end, int feature)
        {
            double low = double.PositiveInfinity;
            double high = double.NegativeInfinity;
            int missing = 0;
            for (int i = start; i < end; i++)
            {
                double value = _values[rows[i] * _d + feature];
                if (double.IsNaN(value))
                {
                    missing++;
                    continue;
                }

                if (value < low) low = value;
                if (value > high) high = value;
            }

            return (low, high, missing);
        }

        private int Partition(int[] rows, int start, int end, int feature, double split, bool missingLeft)
        {
            int middle = start;
            for (int i = start; i < end; i++)
            {
                double value = _values[rows[i] * _d + feature];
                if (value <= split || (missingLeft && double.IsNaN(value)))
                {
                    (rows[i], rows[middle]) = (rows[middle], rows[i]);
                    middle++;
                }
            }

            return middle;
        }
    }
}
