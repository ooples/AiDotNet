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
/// - Contamination: 0.1 (10%)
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
    // Not readonly: an ensemble builds this detector in Fit, so a fresh instance must learn its configuration from the saved state.
    private int _numTrees;
    private int _maxSamples;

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

    // c(samples per tree), the normalization of the path lengths
    private double _averagePathLength;

    // Version 1: a constant feature no longer ends a branch, so older thresholds do not apply.
    private protected override int ScoringVersion => 1;

    private int _inputDim;

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _numTrees;

    /// <summary>
    /// Gets the number of samples used to train each tree.
    /// </summary>
    public int MaxSamples => _maxSamples;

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
    /// The expected proportion of anomalies in the data. Default is 0.1 (10%).
    /// Used to set the decision threshold after fitting.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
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
        double contamination = 0.1,
        int randomSeed = 42)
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
        int samples = Math.Min(_maxSamples, n);
        if (samples < 2)
        {
            throw new ArgumentException(
                $"Isolation Forest requires at least 2 samples. Got {n} samples with maxSamples={_maxSamples}.",
                nameof(X));
        }

        var values = ValuesWithoutInfinity(X);
        var random = RandomHelper.CreateSeededRandom(_randomSeed);
        var builder = new ForestBuilder(values, d, (int)Math.Ceiling(Math.Log(samples) / Math.Log(2)), random);
        var roots = new int[_numTrees];
        var rows = new int[n];
        for (int i = 0; i < n; i++)
        {
            rows[i] = i;
        }

        var sample = new int[samples];
        for (int t = 0; t < roots.Length; t++)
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
        var scores = new T[n];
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

                total += lengths[node];
            }

            scores[i] = NumOps.FromDouble(Math.Pow(2.0, -total / scale));
        });
        return new Vector<T>(scores);
    }

    private static double[] ValuesWithoutInfinity(Matrix<T> X)
    {
        var values = AnomalyTensorOps.ToDoubles(AnomalyTensorOps.ToTensor(X));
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

    // Grows isolation trees into the flat node arrays.
    private sealed class ForestBuilder
    {
        private readonly double[] _values;
        private readonly int _d;
        private readonly int _maxDepth;
        private readonly Random _random;
        private readonly int[] _features;

        public List<int> SplitFeatures { get; } = new List<int>();
        public List<double> SplitValues { get; } = new List<double>();
        public List<int> LeftChildren { get; } = new List<int>();
        public List<int> RightChildren { get; } = new List<int>();
        public List<int> MissingChildren { get; } = new List<int>();
        public List<double> PathLengths { get; } = new List<double>();

        public ForestBuilder(double[] values, int d, int maxDepth, Random random)
        {
            _values = values;
            _d = d;
            _maxDepth = maxDepth;
            _random = random;
            _features = new int[d];
            for (int j = 0; j < d; j++)
            {
                _features[j] = j;
            }
        }

        // Grows one tree on the given rows (reordered in place) and returns its root node.
        public int AddTree(int[] rows) => AddNode(rows, 0, rows.Length, 0, 0);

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
                while (constants < _d)
                {
                    int drawn = _random.Next(constants, _d);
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

                    // With a single present value the split separates the missing rows from the others
                    bool missingLeft = missingCount > 0 && low < high && _random.Next(2) == 0;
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
