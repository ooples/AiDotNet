using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Online;

/// <summary>
/// Implements the Hoeffding Tree (Very Fast Decision Tree) for online classification.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Hoeffding Tree is a decision tree that can be built incrementally
/// from streaming data. It uses the Hoeffding bound to determine when enough samples have been
/// seen to make a confident split decision.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Start with a single leaf node</item>
/// <item>As samples arrive, update statistics at each leaf</item>
/// <item>When enough samples are seen, use Hoeffding bound to decide if the best split is significantly better</item>
/// <item>If yes, split the leaf into internal node with two children</item>
/// <item>Repeat for all leaves as new samples arrive</item>
/// </list>
/// </para>
///
/// <para><b>The Hoeffding bound:</b>
/// With probability (1 - δ), the true best attribute is within ε of the observed best,
/// where ε = sqrt(R² * ln(1/δ) / (2n)) and n is the number of samples.</para>
///
/// <para><b>Advantages:</b>
/// <list type="bullet">
/// <item>Constant memory per node (bounded statistics)</item>
/// <item>Processes each sample only once</item>
/// <item>Converges to batch decision tree with enough samples</item>
/// <item>Suitable for infinite data streams</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Domingos &amp; Hulten, "Mining High-Speed Data Streams" (2000)</para>
/// </remarks>
/// <example>
/// <code>
/// // Create Hoeffding tree for incremental stream classification
/// var options = new HoeffdingTreeOptions&lt;double&gt;();
///
/// // Prepare streaming data batch
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train incrementally, splitting nodes when Hoeffding bound is satisfied
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new HoeffdingTreeClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Mining High-Speed Data Streams", "https://doi.org/10.1145/347090.347107", Year = 2000, Authors = "Pedro Domingos, Geoff Hulten")]
public partial class HoeffdingTreeClassifier<T> : ClassifierBase<T>, IOnlineClassifier<T>
{

    // Its own comment: "Tree-based model - structure cannot be set from flat parameters".
    private readonly HoeffdingTreeOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    private readonly Random _random;
    private HoeffdingNode? _root;
    private readonly List<T> _knownClasses;

    /// <summary>
    /// Gets the total number of samples the model has seen.
    /// </summary>
    public long SamplesSeen { get; private set; }

    /// <summary>
    /// Gets whether the model has seen at least one sample.
    /// </summary>
    public bool IsWarm => SamplesSeen > 0;

    /// <summary>
    /// Represents a node in the Hoeffding tree.
    /// </summary>
    private class HoeffdingNode
    {
        public bool IsLeaf { get; set; } = true;
        public int Depth { get; set; }

        // Leaf statistics: the class weights seen at the leaf. A leaf made by a streaming split starts from the
        // weights its parent's Gaussian estimators assigned to its side, so they need not be whole numbers.
        public Dictionary<int, double> ClassCounts { get; } = new();
        public double TotalCount { get; set; }

        // Streaming state (river's HTLeaf): whether the leaf may still split, the weight seen at the last split
        // attempt, and per feature a Gaussian estimator of each class's values (river's GaussianSplitter).
        public bool Active { get; set; } = true;
        public double LastSplitAttemptAt { get; set; }
        public Dictionary<int, Dictionary<int, GaussianObserver>>? Splitters { get; set; }

        // Split information (for internal nodes)
        public int SplitFeature { get; set; } = -1;
        public double SplitThreshold { get; set; }
        public HoeffdingNode? Left { get; set; }
        public HoeffdingNode? Right { get; set; }

        // Feature statistics (for leaves)
        public Dictionary<int, FeatureStats>? FeatureStatistics { get; set; }
    }

    /// <summary>
    /// Statistics for a single feature at a node.
    /// </summary>
    private class FeatureStats
    {
        public double Min { get; set; } = double.MaxValue;
        public double Max { get; set; } = double.MinValue;
        /// <summary>
        /// When true, Min/Max range is frozen (established during batch pass 1).
        /// Bin assignments use the stable range without shifting boundaries.
        /// </summary>
        public bool RangeFrozen { get; set; }
        public Dictionary<int, BinStats>? BinsByClass { get; set; }
    }

    /// <summary>
    /// Statistics for feature bins per class.
    /// </summary>
    private class BinStats
    {
        public long[] Counts { get; set; } = Array.Empty<long>();
    }

    /// <summary>
    /// A weighted Gaussian estimate of one class's values of one feature, with the smallest and largest value seen
    /// (river's GaussianSplitter keeps one per class; its variance uses ddof = 1).
    /// </summary>
    private sealed class GaussianObserver
    {
        public double Weight { get; set; }
        public double Mean { get; set; }
        public double SumSquares { get; set; }
        public double Min { get; set; }
        public double Max { get; set; }

        public void Update(double value, double weight)
        {
            if (Weight <= 0)
            {
                Min = value;
                Max = value;
            }
            else
            {
                if (value < Min) Min = value;
                if (value > Max) Max = value;
            }

            double oldMean = Mean;
            Weight += weight;
            Mean = oldMean + weight / Weight * (value - oldMean);
            SumSquares += weight * (value - oldMean) * (value - Mean);
        }

        // The normal CDF at x; a zero standard deviation gives 0, as river's estimator does.
        public double Cdf(double x)
        {
            double variance = Weight > 1 ? SumSquares / (Weight - 1) : 0;
            double sigma = Math.Sqrt(Math.Max(variance, 0));
            if (sigma <= 0)
            {
                return 0;
            }

            return 0.5 * (1.0 + Erf((x - Mean) / (sigma * Math.Sqrt(2.0))));
        }
    }

    // erf(x) = 2/sqrt(pi) * exp(-x^2) * sum_n 2^n x^(2n+1) / (1*3*...*(2n+1)): every term is positive, so the
    // sum carries no cancellation and is accurate to a few ulps (erf is +-1 to double precision beyond |x| = 6).
    private static double Erf(double x)
    {
        double ax = Math.Abs(x);
        if (ax >= 6.0)
        {
            return x < 0 ? -1.0 : 1.0;
        }

        double x2 = ax * ax;
        double term = ax;
        double sum = ax;
        for (int n = 1; n < 500; n++)
        {
            term *= 2.0 * x2 / (2 * n + 1);
            sum += term;
            if (term < sum * 1e-17)
            {
                break;
            }
        }

        double result = 2.0 / Math.Sqrt(Math.PI) * Math.Exp(-x2) * sum;
        result = Math.Min(result, 1.0);
        return x < 0 ? -result : result;
    }

    /// <summary>
    /// Creates a new Hoeffding Tree classifier.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public HoeffdingTreeClassifier(HoeffdingTreeOptions<T>? options = null)
        : base(options)
    {
        _options = options ?? new HoeffdingTreeOptions<T>();

        if (_options.GracePeriod <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "GracePeriod must be > 0.");
        if (_options.NumBins <= 1)
            throw new ArgumentOutOfRangeException(nameof(options), "NumBins must be > 1.");

        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
        _knownClasses = new List<T>();
        _root = CreateLeaf(0);
    }

    /// <inheritdoc />

    /// <summary>
    /// Updates the model with a single training sample.
    /// </summary>
    public void PartialFit(Vector<T> features, T label) => PartialFit(features, label, 0);

    /// <summary>
    /// Updates the model with a single training sample; every leaf splits on the best of
    /// <paramref name="splitFeatures"/> features drawn for that leaf, or of all features when it is 0.
    /// </summary>
    internal void PartialFit(Vector<T> features, T label, int splitFeatures)
    {
        var root = _root ?? throw new InvalidOperationException("Root node has not been initialized.");

        if (NumFeatures == 0)
        {
            NumFeatures = features.Length;
        }
        else if (features.Length != NumFeatures)
        {
            throw new ArgumentException(
                $"Expected feature length {NumFeatures} but got {features.Length}.",
                nameof(features));
        }

        // Register new class if needed
        int classIdx = GetOrCreateClassIndex(label);

        // Sort sample to appropriate leaf
        var leaf = SortToLeaf(root, features);

        // Update the leaf's class weights and, while it may still split, its Gaussian estimators
        LearnAtLeaf(leaf, features, classIdx, 1.0, StreamingCandidates(root, features, splitFeatures));
        SamplesSeen++;

        // As river's VFDT: a leaf at the depth limit stops growing; otherwise it attempts a split each time the
        // weight it has seen grows by a grace period since its last attempt.
        if (leaf.Active)
        {
            if (_options.MaxDepth > 0 && leaf.Depth >= _options.MaxDepth)
            {
                Deactivate(leaf);
            }
            else
            {
                double weightSeen = leaf.TotalCount;
                if (weightSeen - leaf.LastSplitAttemptAt >= _options.GracePeriod)
                {
                    AttemptSplit(leaf);
                    leaf.LastSplitAttemptAt = weightSeen;
                }
            }
        }
    }

    /// <summary>
    /// Updates the model with a batch of training samples.
    /// </summary>
    public void PartialFit(Matrix<T> features, Vector<T> labels)
    {
        if (features.Rows != labels.Length)
            throw new ArgumentException(
                $"Feature rows ({features.Rows}) must match label count ({labels.Length}).",
                nameof(labels));

        var labelValues = labels.ToArray();
        for (int i = 0; i < features.Rows; i++)
        {
            PartialFit(features.GetRow(i), labelValues[i]);
        }
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        // The batch is validated before a fresh model registers its classes, so a rejected batch leaves no labels.
        if (x.Rows != y.Length)
            throw new ArgumentException($"Feature rows ({x.Rows}) must match label count ({y.Length}).", nameof(y));

        // Batch training: one streaming pass (the splits the Hoeffding bound already supports), then every leaf is
        // grown greedily from the rows that reach it, since the whole batch has been seen.
        // A fresh model registers the batch's classes in sorted order first, so ClassLabels (and the probability
        // columns) are sorted as scikit-learn's classes_, not in the order the rows happen to show them.
        if (_knownClasses.Count == 0)
        {
            foreach (var label in ExtractClassLabels(y).ToArray())
            {
                GetOrCreateClassIndex(label);
            }
        }

        PartialFit(x, y);
        GrowBatch(x, y);
    }

    /// <summary>
    /// Grows every leaf greedily from the rows of a batch that reach it. A child of a split used to be left with
    /// class counts estimated from its parent's bins and no feature statistics of its own, so it could never be
    /// split again: a batch fit stopped at the first split it made and told at most two classes apart.
    /// </summary>
    /// <param name="x">The rows of the batch.</param>
    /// <param name="y">Their labels.</param>
    /// <param name="splitFeatures">How many features to draw for each split, or 0 to consider all of them.</param>
    internal void GrowBatch(Matrix<T> x, Vector<T> y, int splitFeatures = 0)
    {
        if (_root is null || x.Rows == 0 || NumFeatures == 0 || x.Columns != NumFeatures || x.Rows != y.Length)
        {
            return;
        }

        var labelValues = y.ToArray();
        var classIndices = new int[labelValues.Length];
        for (int i = 0; i < labelValues.Length; i++)
        {
            classIndices[i] = GetOrCreateClassIndex(labelValues[i]);
        }

        double[] values = Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        var rows = new int[x.Rows];
        for (int i = 0; i < rows.Length; i++) rows[i] = i;
        GrowFromRows(_root, x, values, classIndices, rows, splitFeatures, RootPath);
    }

    // The place of a node in the tree: the root is 1, and the children of node n are 2n (left) and 2n + 1 (right).
    private const ulong RootPath = 1;

    // The features the leaf at this place may split on: all of them (null), or a random draw of count usable ones. The
    // draw follows from the tree's seed and the place alone, so a leaf keeps its features for as long as it grows.
    private int[]? SplitCandidates(ulong path, int count, Func<int, bool>? usable)
    {
        if (count <= 0 || count >= NumFeatures) return null;

        var random = RandomHelper.CreateSeededRandom(FitSeed.Derive(
            _options.Seed ?? 0, "leaf/" + path.ToString(System.Globalization.CultureInfo.InvariantCulture)));
        var pool = new int[NumFeatures];
        for (int i = 0; i < pool.Length; i++) pool[i] = i;
        var drawn = new List<int>(count);
        for (int i = 0; i < pool.Length && drawn.Count < count; i++)
        {
            int j = random.Next(i, pool.Length);
            (pool[i], pool[j]) = (pool[j], pool[i]);
            if (usable is null || usable(pool[i])) drawn.Add(pool[i]);
        }

        drawn.Sort();
        return drawn.ToArray();
    }

    private int[]? StreamingCandidates(HoeffdingNode root, Vector<T> features, int count)
    {
        if (count <= 0 || count >= NumFeatures) return null;

        double[] values = HostDoubles.Of(features);
        ulong path = RootPath;
        for (var node = root; !node.IsLeaf;)
        {
            bool left = values[node.SplitFeature] <= node.SplitThreshold;
            path = unchecked(2 * path + (left ? 0UL : 1UL));
            node = (left ? node.Left : node.Right) ?? throw new InvalidOperationException("A split has no child node.");
        }

        return SplitCandidates(path, count, usable: null);
    }

    // Rebuilds a leaf's statistics from exactly the rows that reach it, splits it on the best candidate, and does
    // the same for each child with its share of the rows.
    private void GrowFromRows(
        HoeffdingNode node, Matrix<T> x, double[] values, int[] classIndices, int[] rows, int splitFeatures, ulong path)
    {
        if (rows.Length == 0)
        {
            return;
        }

        if (node.IsLeaf)
        {
            // Bins span the range of the rows that reach this leaf, fixed before any row is binned, so every
            // row is binned against the same boundaries and a deeper leaf gets thresholds as fine as its rows.
            node.ClassCounts.Clear();
            node.TotalCount = 0;
            node.Splitters = null;
            InitializeFeatureStats(node, NumFeatures);
            if (node.FeatureStatistics is not null)
            {
                int columns = x.Columns;
                foreach (var entry in node.FeatureStatistics)
                {
                    double low = double.PositiveInfinity, high = double.NegativeInfinity;
                    foreach (int row in rows)
                    {
                        double value = values[row * columns + entry.Key];
                        low = Math.Min(low, value);
                        high = Math.Max(high, value);
                    }

                    entry.Value.Min = low;
                    entry.Value.Max = high;
                    entry.Value.RangeFrozen = true;
                }
            }

            // A feature with one value here cannot split, so it does not take up a place in the draw.
            var rebuilt = node.FeatureStatistics;
            var candidates = SplitCandidates(path, splitFeatures,
                f => rebuilt is null || rebuilt[f].Max - rebuilt[f].Min >= 1e-10);
            foreach (int row in rows)
            {
                UpdateLeafStats(node, x.GetRow(row), classIndices[row], candidates);
            }

            ForceBestSplit(node, candidates);
            if (node.IsLeaf)
            {
                return;
            }

            // The gain was estimated from bins; the rows are routed by the threshold itself. A split that sends
            // every row one way separates nothing, so the node stays a leaf.
            var (leftRows, rightRows) = PartitionRows(node, values, x.Columns, rows);
            if (leftRows.Length == 0 || rightRows.Length == 0)
            {
                node.IsLeaf = true;
                node.Left = null;
                node.Right = null;
                node.FeatureStatistics = rebuilt;
                return;
            }

            GrowChild(node.Left, x, values, classIndices, leftRows, splitFeatures, unchecked(2 * path));
            GrowChild(node.Right, x, values, classIndices, rightRows, splitFeatures, unchecked(2 * path + 1));
            return;
        }

        var (left, right) = PartitionRows(node, values, x.Columns, rows);
        GrowChild(node.Left, x, values, classIndices, left, splitFeatures, unchecked(2 * path));
        GrowChild(node.Right, x, values, classIndices, right, splitFeatures, unchecked(2 * path + 1));
    }

    private void GrowChild(
        HoeffdingNode? child, Matrix<T> x, double[] values, int[] classIndices, int[] rows, int splitFeatures, ulong path)
    {
        if (child is not null)
        {
            GrowFromRows(child, x, values, classIndices, rows, splitFeatures, path);
        }
    }

    // The rows a split sends left (value at or below the threshold, as prediction routes them) and right.
    private static (int[] Left, int[] Right) PartitionRows(HoeffdingNode node, double[] values, int columns, int[] rows)
    {
        var left = new List<int>(rows.Length);
        var right = new List<int>(rows.Length);
        foreach (int row in rows)
        {
            if (values[row * columns + node.SplitFeature] <= node.SplitThreshold)
            {
                left.Add(row);
            }
            else
            {
                right.Add(row);
            }
        }

        return (left.ToArray(), right.ToArray());
    }

    /// <summary>
    /// Performs the best split on a leaf node if it has positive information gain,
    /// without requiring the Hoeffding bound to be satisfied.
    /// </summary>
    private void ForceBestSplit(HoeffdingNode leaf, int[]? candidates)
    {
        if (_options.MaxDepth > 0 && leaf.Depth >= _options.MaxDepth)
            return;

        if (leaf.FeatureStatistics is null || NumFeatures == 0)
            return;

        var splitCandidates = new List<(int Feature, double Threshold, double Gain)>();
        double currentEntropy = CalculateEntropy(leaf.ClassCounts, leaf.TotalCount);

        int considered = candidates?.Length ?? NumFeatures;
        for (int k = 0; k < considered; k++)
        {
            int f = candidates is null ? k : candidates[k];
            var stats = leaf.FeatureStatistics[f];
            if (Math.Abs(stats.Max - stats.Min) < 1e-10) continue;

            for (int b = 1; b < _options.NumBins; b++)
            {
                double threshold = stats.Min + (stats.Max - stats.Min) * b / _options.NumBins;
                double gain = CalculateInformationGain(leaf, f, threshold, currentEntropy);
                splitCandidates.Add((f, threshold, gain));
            }
        }

        if (splitCandidates.Count == 0) return;

        splitCandidates.Sort((a, b) => b.Gain.CompareTo(a.Gain));
        var best = splitCandidates[0];

        // Split if the best candidate has positive information gain
        if (best.Gain > 1e-10)
        {
            PerformSplit(leaf, best.Feature, best.Threshold);
        }
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (NumFeatures > 0 && input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Expected feature length {NumFeatures} but got {input.Columns}.",
                nameof(input));
        }

        var predictions = new T[input.Rows];

        for (int i = 0; i < input.Rows; i++)
        {
            predictions[i] = PredictSingle(input.GetRow(i));
        }

        return Vector<T>.Wrap(predictions);
    }

    private T PredictSingle(Vector<T> features)
    {
        if (_root is null || !IsWarm)
        {
            if (_knownClasses.Count == 0)
                throw new InvalidOperationException("No known classes available. The classifier must be trained first.");
            return _knownClasses[0];
        }

        var leaf = SortToLeaf(_root, features);
        return GetMajorityClass(leaf);
    }

    private HoeffdingNode SortToLeaf(HoeffdingNode node, Vector<T> features)
    {
        if (node.IsLeaf)
        {
            return node;
        }

        double value = NumOps.ToDouble(features[node.SplitFeature]);
        if (value <= node.SplitThreshold)
        {
            var left = node.Left ?? throw new InvalidOperationException("Left child node has not been initialized.");
            return SortToLeaf(left, features);
        }
        else
        {
            var right = node.Right ?? throw new InvalidOperationException("Right child node has not been initialized.");
            return SortToLeaf(right, features);
        }
    }

    private T GetMajorityClass(HoeffdingNode node)
    {
        if (node.ClassCounts.Count == 0)
        {
            if (_knownClasses.Count == 0)
                throw new InvalidOperationException("No known classes available. The classifier must be trained first.");
            return _knownClasses[0];
        }

        int majorityIdx = 0;
        double maxCount = 0;
        foreach (var kv in node.ClassCounts)
        {
            if (kv.Value > maxCount)
            {
                maxCount = kv.Value;
                majorityIdx = kv.Key;
            }
        }
        if (majorityIdx >= _knownClasses.Count)
            throw new InvalidOperationException("Majority class index is out of range. The classifier may not be properly trained.");
        return _knownClasses[majorityIdx];
    }

    private HoeffdingNode CreateLeaf(int depth)
    {
        return new HoeffdingNode
        {
            IsLeaf = true,
            Depth = depth
        };
    }

    private void InitializeFeatureStats(HoeffdingNode node, int numFeatures)
    {
        node.FeatureStatistics = new Dictionary<int, FeatureStats>();
        for (int f = 0; f < numFeatures; f++)
        {
            node.FeatureStatistics[f] = new FeatureStats
            {
                BinsByClass = new Dictionary<int, BinStats>()
            };
        }
    }

    private int GetOrCreateClassIndex(T label)
    {
        // Known classes are stored in first-seen order; equality test against all of them at once
        if (_knownClasses.Count > 0)
        {
            var matches = Engine.TensorEquals(Vector<T>.Wrap(_knownClasses.ToArray()).AsTensor(), label);
            if (NumOps.Compare(Engine.TensorSum(matches), NumOps.Zero) != 0)
            {
                return Engine.TensorArgMax(matches.Reshape(1, _knownClasses.Count), 1).ToArray()[0];
            }
        }

        _knownClasses.Add(label);
        NumClasses = _knownClasses.Count;
        ClassLabels = Vector<T>.Wrap(_knownClasses.ToArray());
        return _knownClasses.Count - 1;
    }

    private void UpdateLeafStats(HoeffdingNode leaf, Vector<T> features, int classIdx, int[]? candidates)
    {
        // Update class count
        if (!leaf.ClassCounts.ContainsKey(classIdx))
        {
            leaf.ClassCounts[classIdx] = 0;
        }
        leaf.ClassCounts[classIdx]++;
        leaf.TotalCount++;

        // Update feature statistics
        if (leaf.FeatureStatistics is null)
        {
            InitializeFeatureStats(leaf, features.Length);
        }

        var featureStatistics = leaf.FeatureStatistics ?? throw new InvalidOperationException("FeatureStatistics has not been initialized.");
        double[] values = HostDoubles.Of(features);
        int considered = candidates?.Length ?? values.Length;
        for (int k = 0; k < considered; k++)
        {
            int f = candidates is null ? k : candidates[k];
            double value = values[f];
            var stats = featureStatistics[f];

            // Update min/max range — used for BOTH bin assignment and split threshold mapping.
            // When RangeFrozen is true (batch pass 2), the range was established in pass 1
            // and must not change, ensuring all samples use consistent bin boundaries.
            if (!stats.RangeFrozen)
            {
                stats.Min = Math.Min(stats.Min, value);
                stats.Max = Math.Max(stats.Max, value);
            }

            var binsByClass = stats.BinsByClass ?? throw new InvalidOperationException("BinsByClass has not been initialized.");
            if (!binsByClass.ContainsKey(classIdx))
            {
                stats.BinsByClass[classIdx] = new BinStats
                {
                    Counts = new long[_options.NumBins]
                };
            }

            // Assign to bin using the same Min/Max range that CalculateInformationGain uses
            int binIdx = GetBinIndex(value, stats.Min, stats.Max);
            stats.BinsByClass[classIdx].Counts[binIdx]++;
        }
    }

    private int GetBinIndex(double value, double min, double max)
    {
        if (Math.Abs(max - min) < 1e-10)
        {
            return 0;
        }

        // Bin b holds the values above threshold b and up to threshold b + 1, where threshold b is
        // min + (max - min) * b / NumBins: the split at threshold b sends exactly the bins below b to the left.
        double position = (value - min) / (max - min) * _options.NumBins;
        double nearest = Math.Round(position);
        if (Math.Abs(position - nearest) < 1e-9)
        {
            position = nearest;
        }

        int bin = (int)Math.Ceiling(position) - 1;
        return Math.Max(0, Math.Min(_options.NumBins - 1, bin));
    }

    // Updates a leaf with one sample: its class weights, and while it is active the Gaussian estimator of the
    // sample's class for every feature (river's HTLeaf.learn_one).
    [AiDotNet.Attributes.ScalarKernel("Streams one sample into per-feature, per-class Gaussian estimators; each feature updates a separate estimator.")]
    private void LearnAtLeaf(HoeffdingNode leaf, Vector<T> features, int classIdx, double weight, int[]? candidates)
    {
        leaf.ClassCounts.TryGetValue(classIdx, out double current);
        leaf.ClassCounts[classIdx] = current + weight;
        leaf.TotalCount += weight;

        if (!leaf.Active)
        {
            return;
        }

        leaf.Splitters ??= new Dictionary<int, Dictionary<int, GaussianObserver>>();
        int considered = candidates?.Length ?? features.Length;
        for (int k = 0; k < considered; k++)
        {
            int f = candidates is null ? k : candidates[k];
            if (!leaf.Splitters.TryGetValue(f, out var perClass))
            {
                perClass = new Dictionary<int, GaussianObserver>();
                leaf.Splitters[f] = perClass;
            }

            if (!perClass.TryGetValue(classIdx, out var observer))
            {
                observer = new GaussianObserver();
                perClass[classIdx] = observer;
            }

            observer.Update(NumOps.ToDouble(features[f]), weight);
        }
    }

    private static void Deactivate(HoeffdingNode leaf)
    {
        leaf.Active = false;
        leaf.Splitters = null;
    }

    // A split candidate (river's BranchFactory): feature -1 is the null split, which keeps the leaf as it is.
    private sealed class SplitSuggestion
    {
        public double Merit { get; set; } = double.NegativeInfinity;
        public int Feature { get; set; } = -1;
        public double Threshold { get; set; }
        public Dictionary<int, double>? Left { get; set; }
        public Dictionary<int, double>? Right { get; set; }
    }

    /// <summary>
    /// River's VFDT split attempt: each feature proposes its best of the GaussianSplitter's candidate thresholds
    /// by information gain, a null split is added (merit pre-pruning), and the leaf splits on the best proposal
    /// when it beats the runner-up by the Hoeffding bound (range log2 of the classes seen at the leaf) or the bound
    /// has fallen below the tie threshold. Choosing the null split stops the leaf from growing.
    /// </summary>
    private void AttemptSplit(HoeffdingNode leaf)
    {
        if (IsPure(leaf))
        {
            return;
        }

        var suggestions = new List<SplitSuggestion>();
        double majority = leaf.ClassCounts.Count > 0 ? leaf.ClassCounts.Values.Max() : 0;
        if (majority > 0 && majority / leaf.TotalCount > MaxShareToSplit)
        {
            // The majority class dominates the leaf: only the null split is proposed.
            suggestions.Add(new SplitSuggestion());
        }
        else
        {
            suggestions.Add(new SplitSuggestion());
            if (leaf.Splitters is not null)
            {
                foreach (var entry in leaf.Splitters)
                {
                    suggestions.Add(BestGaussianSplit(leaf.ClassCounts, entry.Key, entry.Value));
                }
            }
        }

        // Stable ascending sort by merit, as Python's list.sort: among equal merits the later proposal is best.
        var sorted = suggestions.OrderBy(s => s.Merit).ToList();
        bool shouldSplit;
        if (sorted.Count < 2)
        {
            shouldSplit = sorted.Count > 0;
        }
        else
        {
            int classesSeen = Math.Max(leaf.ClassCounts.Count, 2);
            double range = Math.Log(classesSeen) / Math.Log(2.0);
            double bound = Math.Sqrt(range * range * Math.Log(1.0 / _options.Delta) / (2.0 * leaf.TotalCount));
            var best = sorted[sorted.Count - 1];
            var second = sorted[sorted.Count - 2];
            shouldSplit = best.Merit - second.Merit > bound || bound < _options.TieThreshold;
        }

        if (!shouldSplit)
        {
            return;
        }

        var decision = sorted[sorted.Count - 1];
        if (decision.Feature < 0 || decision.Left is null || decision.Right is null)
        {
            Deactivate(leaf);
            return;
        }

        leaf.IsLeaf = false;
        leaf.SplitFeature = decision.Feature;
        leaf.SplitThreshold = decision.Threshold;
        leaf.Left = CreateStreamingLeaf(leaf.Depth + 1, decision.Left);
        leaf.Right = CreateStreamingLeaf(leaf.Depth + 1, decision.Right);
        leaf.Splitters = null;
        leaf.FeatureStatistics = null;
    }

    // River's default max_share_to_split: a leaf whose majority class holds more than this share does not split.
    private const double MaxShareToSplit = 0.99;

    // River's default min_branch_fraction: a split must send more than this share of the weight to two branches.
    private const double MinBranchFraction = 0.01;

    // River's GaussianSplitter.n_splits: candidate thresholds evenly spaced strictly inside the observed range.
    private const int GaussianSplitPoints = 10;

    private HoeffdingNode CreateStreamingLeaf(int depth, Dictionary<int, double> initialStats)
    {
        var node = CreateLeaf(depth);
        double total = 0;
        foreach (var kv in initialStats)
        {
            node.ClassCounts[kv.Key] = kv.Value;
            total += kv.Value;
        }

        node.TotalCount = total;
        node.LastSplitAttemptAt = total;
        return node;
    }

    private static bool IsPure(HoeffdingNode leaf)
    {
        int nonZero = 0;
        foreach (double weight in leaf.ClassCounts.Values)
        {
            if (weight != 0 && ++nonZero == 2)
            {
                return false;
            }
        }

        return true;
    }

    // River's GaussianSplitter.best_evaluated_split_suggestion for one feature.
    private static SplitSuggestion BestGaussianSplit(Dictionary<int, double> preSplit, int feature, Dictionary<int, GaussianObserver> perClass)
    {
        var best = new SplitSuggestion();
        double min = double.PositiveInfinity, max = double.NegativeInfinity;
        foreach (var observer in perClass.Values)
        {
            if (observer.Min < min) min = observer.Min;
            if (observer.Max > max) max = observer.Max;
        }

        if (double.IsPositiveInfinity(min))
        {
            return best;
        }

        double binSize = (max - min) / (GaussianSplitPoints + 1.0);
        double preEntropy = DistributionEntropy(preSplit);
        for (int i = 0; i < GaussianSplitPoints; i++)
        {
            double splitValue = min + binSize * (i + 1);
            if (!(min < splitValue && splitValue < max))
            {
                continue;
            }

            var left = new Dictionary<int, double>();
            var right = new Dictionary<int, double>();
            foreach (var entry in perClass)
            {
                var observer = entry.Value;
                if (splitValue < observer.Min)
                {
                    right[entry.Key] = observer.Weight;
                }
                else if (splitValue >= observer.Max)
                {
                    left[entry.Key] = observer.Weight;
                }
                else
                {
                    double leftWeight = observer.Cdf(splitValue) * observer.Weight;
                    left[entry.Key] = leftWeight;
                    right[entry.Key] = observer.Weight - leftWeight;
                }
            }

            double merit = InfoGainMerit(preEntropy, left, right);
            if (merit > best.Merit)
            {
                best = new SplitSuggestion { Merit = merit, Feature = feature, Threshold = splitValue, Left = left, Right = right };
            }
        }

        return best;
    }

    // River's InfoGainSplitCriterion.merit_of_split for a binary split.
    private static double InfoGainMerit(double preEntropy, Dictionary<int, double> left, Dictionary<int, double> right)
    {
        double leftWeight = left.Values.Sum();
        double rightWeight = right.Values.Sum();
        double total = leftWeight + rightWeight;
        int branches = 0;
        if (total > 0)
        {
            if (leftWeight / total > MinBranchFraction) branches++;
            if (rightWeight / total > MinBranchFraction) branches++;
        }

        if (branches < 2)
        {
            return double.NegativeInfinity;
        }

        double postEntropy = (leftWeight * DistributionEntropy(left) + rightWeight * DistributionEntropy(right)) / total;
        return preEntropy - postEntropy;
    }

    // Entropy in bits of a weighted class distribution, computed as river does.
    private static double DistributionEntropy(Dictionary<int, double> distribution)
    {
        double entropy = 0, sum = 0;
        foreach (double d in distribution.Values)
        {
            if (d > 0)
            {
                entropy -= d * Log2(d);
                sum += d;
            }
        }

        return sum > 0 ? (entropy + sum * Log2(sum)) / sum : 0;
    }

    private static double Log2(double value)
    {
#if AIDN_LEGACY_TFM
        return Math.Log(value) / Math.Log(2.0);
#else
        return Math.Log2(value);
#endif
    }

    private double CalculateEntropy(Dictionary<int, double> classCounts, double total)
    {
        if (total == 0) return 0;

        double entropy = 0;
        foreach (var count in classCounts.Values)
        {
            if (count > 0)
            {
                double p = (double)count / total;
                entropy -= p * (Math.Log(p) / Math.Log(2));
            }
        }
        return entropy;
    }

    private double CalculateInformationGain(HoeffdingNode leaf, int feature, double threshold,
        double currentEntropy)
    {
        var leafFeatureStats = leaf.FeatureStatistics ?? throw new InvalidOperationException("FeatureStatistics has not been initialized.");
        var stats = leafFeatureStats[feature];
        var leftCounts = new Dictionary<int, double>();
        var rightCounts = new Dictionary<int, double>();
        long leftTotal = 0, rightTotal = 0;

        // Estimate split using bin statistics
        int splitBin = GetBinIndex(threshold, stats.Min, stats.Max);

        var statsBinsByClass = stats.BinsByClass ?? throw new InvalidOperationException("BinsByClass has not been initialized.");
        foreach (var kvp in statsBinsByClass)
        {
            int classIdx = kvp.Key;
            var bins = kvp.Value.Counts;

            long leftCount = 0, rightCount = 0;
            for (int b = 0; b <= splitBin; b++)
            {
                leftCount += bins[b];
            }
            for (int b = splitBin + 1; b < bins.Length; b++)
            {
                rightCount += bins[b];
            }

            if (leftCount > 0) leftCounts[classIdx] = leftCount;
            if (rightCount > 0) rightCounts[classIdx] = rightCount;
            leftTotal += leftCount;
            rightTotal += rightCount;
        }

        if (leftTotal == 0 || rightTotal == 0)
        {
            return 0;
        }

        long total = leftTotal + rightTotal;
        double leftWeight = (double)leftTotal / total;
        double rightWeight = (double)rightTotal / total;

        double leftEntropy = CalculateEntropy(leftCounts, leftTotal);
        double rightEntropy = CalculateEntropy(rightCounts, rightTotal);

        return currentEntropy - leftWeight * leftEntropy - rightWeight * rightEntropy;
    }

    private void PerformSplit(HoeffdingNode leaf, int feature, double threshold)
    {
        leaf.IsLeaf = false;
        leaf.SplitFeature = feature;
        leaf.SplitThreshold = threshold;

        leaf.Left = CreateLeaf(leaf.Depth + 1);
        leaf.Right = CreateLeaf(leaf.Depth + 1);

        InitializeFeatureStats(leaf.Left, NumFeatures);
        InitializeFeatureStats(leaf.Right, NumFeatures);

        // Copy parent's feature ranges to children so they can compute valid bin indices
        // without needing to see data again (batch replay won't feed data past this point).
        if (leaf.FeatureStatistics is not null)
        {
            foreach (var kvp in leaf.FeatureStatistics)
            {
                int f = kvp.Key;
                var parentStats = kvp.Value;
                if (leaf.Left.FeatureStatistics is not null && leaf.Left.FeatureStatistics.ContainsKey(f))
                {
                    leaf.Left.FeatureStatistics[f].Min = parentStats.Min;
                    leaf.Left.FeatureStatistics[f].Max = parentStats.Max;
                    leaf.Left.FeatureStatistics[f].RangeFrozen = parentStats.RangeFrozen;
                }
                if (leaf.Right.FeatureStatistics is not null && leaf.Right.FeatureStatistics.ContainsKey(f))
                {
                    leaf.Right.FeatureStatistics[f].Min = parentStats.Min;
                    leaf.Right.FeatureStatistics[f].Max = parentStats.Max;
                    leaf.Right.FeatureStatistics[f].RangeFrozen = parentStats.RangeFrozen;
                }
            }
        }

        // Distribute parent's class counts to children based on the split.
        // In streaming mode, new samples populate children naturally. In batch mode
        // (after a forced split), no more data arrives, so children need initial counts
        // to make predictions. We estimate counts from the bin statistics.
        if (leaf.FeatureStatistics is not null && leaf.FeatureStatistics.ContainsKey(feature))
        {
            var stats = leaf.FeatureStatistics[feature];
            int splitBin = GetBinIndex(threshold, stats.Min, stats.Max);

            if (stats.BinsByClass is not null)
            {
                foreach (var kvp in stats.BinsByClass)
                {
                    int classIdx = kvp.Key;
                    var bins = kvp.Value.Counts;

                    long leftCount = 0, rightCount = 0;
                    for (int b = 0; b <= splitBin && b < bins.Length; b++)
                        leftCount += bins[b];
                    for (int b = splitBin + 1; b < bins.Length; b++)
                        rightCount += bins[b];

                    if (leftCount > 0)
                    {
                        leaf.Left.ClassCounts[classIdx] = leftCount;
                        leaf.Left.TotalCount += leftCount;
                    }
                    if (rightCount > 0)
                    {
                        leaf.Right.ClassCounts[classIdx] = rightCount;
                        leaf.Right.TotalCount += rightCount;
                    }
                }
            }
        }

        // Clear leaf statistics (no longer needed)
        leaf.FeatureStatistics = null;
    }

    /// <summary>
    /// Returns a fresh instance — tree structure cannot be reconstructed from flat parameters.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
        => new HoeffdingTreeClassifier<T>(_options);

    private static Dictionary<string, object?> SerializeNode(HoeffdingNode node)
    {
        var dict = new Dictionary<string, object?>
        {
            ["IsLeaf"] = node.IsLeaf,
            ["Depth"] = node.Depth,
            ["TotalCount"] = node.TotalCount,
            ["SplitFeature"] = node.SplitFeature,
            ["SplitThreshold"] = node.SplitThreshold,
            ["ClassCounts"] = node.ClassCounts.ToDictionary(kv => kv.Key.ToString(), kv => (object)kv.Value)
        };

        if (node.FeatureStatistics is not null)
        {
            var fsDict = new Dictionary<string, object?>();
            foreach (var kvp in node.FeatureStatistics)
            {
                var featureDict = new Dictionary<string, object?>
                {
                    ["Min"] = kvp.Value.Min,
                    ["Max"] = kvp.Value.Max,
                    ["RangeFrozen"] = kvp.Value.RangeFrozen
                };

                if (kvp.Value.BinsByClass is not null)
                {
                    var binsDict = new Dictionary<string, object?>();
                    foreach (var bc in kvp.Value.BinsByClass)
                    {
                        binsDict[bc.Key.ToString()] = bc.Value.Counts;
                    }
                    featureDict["BinsByClass"] = binsDict;
                }

                fsDict[kvp.Key.ToString()] = featureDict;
            }
            dict["FeatureStatistics"] = fsDict;
        }

        if (node.Left is not null)
            dict["Left"] = SerializeNode(node.Left);
        if (node.Right is not null)
            dict["Right"] = SerializeNode(node.Right);

        return dict;
    }

    private static HoeffdingNode DeserializeNode(JObject jObj)
    {
        var node = new HoeffdingNode
        {
            IsLeaf = jObj["IsLeaf"]?.ToObject<bool>() ?? true,
            Depth = jObj["Depth"]?.ToObject<int>() ?? 0,
            TotalCount = jObj["TotalCount"]?.ToObject<long>() ?? 0,
            SplitFeature = jObj["SplitFeature"]?.ToObject<int>() ?? -1,
            SplitThreshold = jObj["SplitThreshold"]?.ToObject<double>() ?? 0
        };

        var ccObj = jObj["ClassCounts"] as JObject;
        if (ccObj is not null)
        {
            foreach (var prop in ccObj.Properties())
            {
                if (int.TryParse(prop.Name, out int classIdx))
                {
                    node.ClassCounts[classIdx] = prop.Value.ToObject<long>();
                }
            }
        }

        if (jObj["FeatureStatistics"] is JObject fsObj)
        {
            node.FeatureStatistics = new Dictionary<int, FeatureStats>();
            foreach (var prop in fsObj.Properties())
            {
                if (int.TryParse(prop.Name, out int featureIdx) && prop.Value is JObject featureObj)
                {
                    var stats = new FeatureStats
                    {
                        Min = featureObj["Min"]?.ToObject<double>() ?? double.MaxValue,
                        Max = featureObj["Max"]?.ToObject<double>() ?? double.MinValue,
                        RangeFrozen = featureObj["RangeFrozen"]?.ToObject<bool>() ?? false
                    };

                    if (featureObj["BinsByClass"] is JObject binsObj)
                    {
                        stats.BinsByClass = new Dictionary<int, BinStats>();
                        foreach (var binProp in binsObj.Properties())
                        {
                            if (int.TryParse(binProp.Name, out int binClassIdx))
                            {
                                stats.BinsByClass[binClassIdx] = new BinStats
                                {
                                    Counts = binProp.Value.ToObject<long[]>() ?? Array.Empty<long>()
                                };
                            }
                        }
                    }

                    node.FeatureStatistics[featureIdx] = stats;
                }
            }
        }

        if (jObj["Left"] is JObject leftObj)
            node.Left = DeserializeNode(leftObj);
        if (jObj["Right"] is JObject rightObj)
            node.Right = DeserializeNode(rightObj);

        if (!node.IsLeaf && node.Left is null && node.Right is null)
            throw new InvalidOperationException(
                $"Deserialization failed: non-leaf node at depth {node.Depth} has no children.");

        return node;
    }
}
