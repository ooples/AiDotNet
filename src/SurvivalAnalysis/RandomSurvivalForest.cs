using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using AiDotNet.Models.Options;

namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Implements Random Survival Forest for survival analysis using ensemble of survival trees.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Random Survival Forest extends Random Forest to handle survival data.
/// Instead of predicting classes or values, it predicts survival curves. Each tree uses log-rank
/// statistics to find splits that maximize survival difference between groups.</para>
///
/// <para><b>How it works:</b>
/// <list type="number">
/// <item>Build many survival trees using bootstrap samples</item>
/// <item>At each node, select random features and find the split that maximizes log-rank statistic</item>
/// <item>Store survival estimates at each terminal node</item>
/// <item>Average survival curves from all trees for prediction</item>
/// </list>
/// </para>
///
/// <para><b>Key advantages:</b>
/// <list type="bullet">
/// <item>Handles non-linear relationships and interactions automatically</item>
/// <item>Provides variable importance through permutation</item>
/// <item>Robust to outliers and doesn't require proportional hazards assumption</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Ishwaran et al., "Random Survival Forests" (2008)</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <example>
/// <code>
/// // age and treatment arm per patient
/// var features = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// // months each patient was observed
/// var times = new Vector&lt;double&gt;(new double[] { 5.0, 12.0, 3.0, 18.0, 9.0, 21.0 });
/// // 1 = the event happened; 0 = censored, still fine when the study ended or lost to follow-up
/// var events = new Vector&lt;int&gt;(new int[] { 1, 0, 1, 0, 1, 1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RandomSurvivalForest&lt;double&gt;(new RandomSurvivalForestOptions { NumTrees = 100, MaxDepth = 10 }))
///     .Build(features, times, events);
///
/// var risk = result.Predict(features);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.SurvivalModel)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Random Survival Forests", "https://doi.org/10.1214/08-AOAS169", Year = 2008, Authors = "Hemant Ishwaran, Udaya B. Kogalur, Eugene H. Blackstone, Michael S. Lauer")]
public partial class RandomSurvivalForest<T> : SurvivalModelBase<T>
{
    private readonly RandomSurvivalForestOptions _options;

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _options.NumTrees;

    /// <summary>
    /// Gets the maximum depth of each tree.
    /// </summary>
    public int MaxDepth => _options.MaxDepth;

    /// <summary>
    /// Gets the minimum samples per leaf.
    /// </summary>
    public int MinSamplesLeaf => _options.MinSamplesLeaf;

    /// <summary>
    /// Gets the number of features to consider at each split: the setting, or after training the number that was used.
    /// </summary>
    public int MaxFeatures { get; private set; }

    /// <summary>
    /// Gets whether each tree is grown on a bootstrap sample (true, as in Ishwaran et al.) or on the full data.
    /// </summary>
    public bool Bootstrap => _options.Bootstrap;

    /// <summary>
    /// The survival trees.
    /// </summary>
    [FittedParameter]
    private List<SurvivalTree>? _trees;

    /// <summary>
    /// Nelson-Aalen cumulative hazard of every terminal node at the training event times, one row per leaf. Only a forest
    /// from a file saved before the leaves kept their steps has it.
    /// </summary>
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Matrix<T>? _leafCumulativeHazards;

    /// <summary>
    /// Kaplan-Meier survival of every terminal node at the training event times, one row per leaf. Only a forest from a
    /// file saved before the leaves kept their steps has it.
    /// </summary>
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Matrix<T>? _leafSurvival;

    // A forest has either the whole curves above or the steps below, and neither without an event in the training rows.
    // The absent ones are Conditional, or the forest would count as not fitted and could not be saved or copied.
    // The curves of the leaves, kept only where they change: leaf i has the steps _leafStarts[i] to _leafStarts[i + 1] - 1.
    // A leaf holds a few rows, so its curves have a few steps, while the training data can have an event time per row.
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private int[]? _leafStarts;

    /// <summary>The position of each step among the training event times.</summary>
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private int[]? _leafStepTimes;

    /// <summary>The cumulative hazard from each step on.</summary>
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _leafStepHazards;

    /// <summary>The survival from each step on.</summary>
    [FittedParameter(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _leafStepSurvival;

    /// <summary>
    /// Creates a new Random Survival Forest.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public RandomSurvivalForest(RandomSurvivalForestOptions? options = null)
        : base(options ?? new RandomSurvivalForestOptions())
    {
        _options = (RandomSurvivalForestOptions)SurvivalOptions;
        MaxFeatures = _options.MaxFeatures;
    }

    /// <summary>
    /// Fits the Random Survival Forest.
    /// </summary>
    public override void FitSurvival(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        int previousFeatures = NumFeatures;
        try
        {
            base.FitSurvival(x, times, events);
        }
        catch (OperationCanceledException)
        {
            NumFeatures = previousFeatures;
            throw;
        }
    }

    /// <inheritdoc/>
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        var random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        var engine = AiDotNetEngine.Current;
        int n = x.Rows;
        int p = x.Columns;

        // From the setting, not from an earlier training, whose data may have had another number of features.
        int maxFeatures = Math.Min(_options.MaxFeatures > 0 ? _options.MaxFeatures : DefaultMaxFeatures(p), p);

        // Build trees
        var trees = new List<SurvivalTree>();
        var columns = new double[p][];
        for (int column = 0; column < p; column++)
        {
            columns[column] = Ranks(x.GetColumn(column).ToArray());
        }

        T[] observedTimes = times.ToArray();
        double[] timeRanks = Ranks(observedTimes);
        int[] eventFlags = events.ToArray();
        int[] eventRows = Enumerable.Range(0, n).Where(row => eventFlags[row] != 0)
            .GroupBy(row => timeRanks[row]).OrderBy(group => group.Key).Select(group => group.First()).ToArray();
        var trainedEventTimes = new Vector<T>(Array.ConvertAll(eventRows, row => observedTimes[row]));

        var growing = new Growing(x, columns, timeRanks, eventFlags, Array.ConvertAll(eventRows, row => timeRanks[row]), random, maxFeatures, n);
        for (int t = 0; t < NumTrees; t++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var rows = new int[n];
            if (Bootstrap)
            {
                for (int i = 0; i < n; i++) rows[i] = random.Next(n);
            }
            else
            {
                for (int i = 0; i < n; i++) rows[i] = i;
            }

            trees.Add(BuildTree(growing, rows));
        }

        AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
        UsedSeed = usedSeed;
        MaxFeatures = maxFeatures;
        _trees = trees;
        TrainedEventTimes = trainedEventTimes;
        _leafCumulativeHazards = null;
        _leafSurvival = null;
        if (TrainedEventTimes.Length > 0)
        {
            _leafStarts = growing.LeafStarts.ToArray();
            _leafStepTimes = growing.StepTimes.ToArray();
            _leafStepHazards = ToVector(growing.StepHazards);
            _leafStepSurvival = ToVector(growing.StepSurvival);

            BaselineSurvivalFunction = MeanSurvival(x, growing);
        }
        else
        {
            _leafStarts = null;
            _leafStepTimes = null;
            _leafStepHazards = null;
            _leafStepSurvival = null;
        }
    }

    /// <summary>True for a forest from a file saved when the square root was rounded up. It keeps that when trained again.</summary>
    private bool _roundsFeaturesUp;

    private int DefaultMaxFeatures(int features)
        => Math.Max(1, (int)(_roundsFeaturesUp ? Math.Ceiling(Math.Sqrt(features)) : Math.Sqrt(features)));

    /// <summary>
    /// The rank of each value among the distinct values, 0 for the smallest. The trees need only the order of values and
    /// times, and ranks keep it exactly for every number type, where a conversion to double could make two values equal.
    /// </summary>
    /// <remarks>
    /// A missing value goes right at every split, so it ranks behind all others, together with positive infinity.
    /// </remarks>
    private static double[] Ranks(T[] values)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        bool IsLast(T value) => numOps.IsNaN(value) || (numOps.IsInfinity(value) && numOps.GreaterThan(value, numOps.Zero));
        int Compare(T a, T b)
        {
            bool aLast = IsLast(a), bLast = IsLast(b);
            if (aLast || bLast) return aLast.CompareTo(bLast);
            return numOps.LessThan(a, b) ? -1 : numOps.GreaterThan(a, b) ? 1 : 0;
        }

        var sorted = (T[])values.Clone();
        var order = new int[values.Length];
        for (int i = 0; i < order.Length; i++) order[i] = i;
        Array.Sort(sorted, order, Comparer<T>.Create(Compare));
        var ranks = new double[values.Length];
        for (int i = 1; i < order.Length; i++)
        {
            ranks[order[i]] = ranks[order[i - 1]] + (Compare(sorted[i - 1], sorted[i]) == 0 ? 0 : 1);
        }

        return ranks;
    }

    /// <summary>The training data in columns and the leaves found so far.</summary>
    private sealed class Growing
    {
        public Growing(Matrix<T> features, double[][] columns, double[] times, int[] events, double[] eventTimes, Random random, int maxFeatures, int maxRows)
        {
            Features = features;
            Columns = columns;
            Times = times;
            Events = events;
            EventTimes = eventTimes;
            Random = random;
            MaxFeatures = maxFeatures;
            FeatureKeys = new int[columns.Length];
            FeatureOrder = new int[columns.Length];
            ValuesBuf = new double[maxRows];
            OrderBuf = new int[maxRows];
            BestOrderBuf = new int[maxRows];
            TimesBuf = new double[maxRows];
            EventsBuf = new int[maxRows];
            LeafStepsBuf = new int[maxRows];
        }

        /// <summary>The feature values, [rows, features].</summary>
        public Matrix<T> Features { get; }
        public Random Random { get; }
        public int MaxFeatures { get; }

        /// <summary>The ranks of the values of each feature.</summary>
        public double[][] Columns { get; }

        /// <summary>The ranks of the observed times.</summary>
        public double[] Times { get; }

        public int[] Events { get; }

        /// <summary>The ranks of the distinct event times of the whole training data, at which every leaf's curves are stored.</summary>
        public double[] EventTimes { get; }

        // Reusable scratch buffers to eliminate per-node / per-feature allocations during tree building.
        public int[] FeatureKeys { get; }
        public int[] FeatureOrder { get; }
        public double[] ValuesBuf { get; }
        public int[] OrderBuf { get; }
        public int[] BestOrderBuf { get; }
        public double[] TimesBuf { get; }
        public int[] EventsBuf { get; }
        public int[] LeafStepsBuf { get; }

        /// <summary>Where the steps of each leaf begin, and the end of the last.</summary>
        public List<int> LeafStarts { get; } = new() { 0 };

        public List<int> StepTimes { get; } = new();

        public List<double> StepHazards { get; } = new();

        public List<double> StepSurvival { get; } = new();
    }

    /// <summary>
    /// Grows a tree on the given rows: each node tries a random selection of features and takes the split with the
    /// largest log-rank statistic (<see cref="LogRankSplitRule"/>).
    /// </summary>
    /// <remarks>
    /// The nodes that wait for their split are on a list of their own, as in scikit-survival: without a depth limit a tree
    /// can grow deeper than the call stack.
    /// </remarks>
    private SurvivalTree BuildTree(Growing growing, int[] rows)
    {
        var root = new SurvivalTree();
        var waiting = new Stack<(SurvivalTree Node, int[] Rows, int Depth)>();
        waiting.Push((root, rows, 0));
        while (waiting.Count > 0)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var (node, nodeRows, depth) = waiting.Pop();
            if (Split(growing, node, nodeRows, depth) is not { } children) continue;
            node.Left = new SurvivalTree();
            node.Right = new SurvivalTree();
            waiting.Push((node.Right, children.Right, depth + 1));
            waiting.Push((node.Left, children.Left, depth + 1));
        }

        return root;
    }

    /// <summary>Makes a node a split and returns the rows of its two sides, or makes it a leaf and returns null.</summary>
    private (int[] Left, int[] Right)? Split(Growing growing, SurvivalTree node, int[] rows, int depth)
    {
        int n = rows.Length;

        // A node without events cannot be split by the log-rank statistic.
        bool hasEvent = false;
        for (int i = 0; i < n; i++)
        {
            if (growing.Events[rows[i]] != 0)
            {
                hasEvent = true;
                break;
            }
        }

        if (depth >= MaxDepth || n / 2 < MinSamplesLeaf || !hasEvent)
        {
            MakeLeaf(growing, node, rows);
            return null;
        }

        // Exact same RNG sequence and stable tie-breaking as Enumerable.Range(0, p).OrderBy(_ => Random.Next()).Take(MaxFeatures)
        int numFeatures = growing.Columns.Length;
        var featureKeys = growing.FeatureKeys;
        var featureOrder = growing.FeatureOrder;
        for (int f = 0; f < numFeatures; f++)
        {
            featureKeys[f] = growing.Random.Next();
            featureOrder[f] = f;
        }

        Array.Sort(featureOrder, (a, b) =>
        {
            int c = featureKeys[a].CompareTo(featureKeys[b]);
            return c != 0 ? c : a.CompareTo(b);
        });

        // Precompute node-level survival counts/hazards ONCE for all candidate features at this node.
        var nodeTimes = new double[n];
        var nodeEvents = new int[n];
        for (int i = 0; i < n; i++)
        {
            int r = rows[i];
            nodeTimes[i] = growing.Times[r];
            nodeEvents[i] = growing.Events[r];
        }

        var nodeCtx = LogRankSplitRule.PrepareNode(nodeTimes, nodeEvents);
        if (!nodeCtx.HasVariance)
        {
            MakeLeaf(growing, node, rows);
            return null;
        }

        var valuesBuf = growing.ValuesBuf;
        var orderBuf = growing.OrderBuf;
        var bestOrderBuf = growing.BestOrderBuf;
        var timesBuf = growing.TimesBuf;
        var eventsBuf = growing.EventsBuf;

        LogRankSplit? best = null;
        int bestFeature = -1;
        int takeFeatures = growing.MaxFeatures;
        for (int fi = 0; fi < takeFeatures; fi++)
        {
            int feature = featureOrder[fi];
            double[] column = growing.Columns[feature];
            for (int i = 0; i < n; i++)
            {
                int r = rows[i];
                valuesBuf[i] = column[r];
                orderBuf[i] = r;
            }

            Array.Sort(valuesBuf, orderBuf, 0, n);
            for (int i = 0; i < n; i++)
            {
                int r = orderBuf[i];
                timesBuf[i] = growing.Times[r];
                eventsBuf[i] = growing.Events[r];
            }

            var split = LogRankSplitRule.FindBest(nodeCtx, valuesBuf, timesBuf, eventsBuf, n, MinSamplesLeaf);

            // The first of equally good features wins; the share allows for rounding.
            if (split is LogRankSplit found && (best is not LogRankSplit current || found.Statistic > current.Statistic * (1 + 1e-10)))
            {
                best = split;
                bestFeature = feature;
                Array.Copy(orderBuf, bestOrderBuf, n);
            }
        }

        if (best is not LogRankSplit chosen)
        {
            MakeLeaf(growing, node, rows);
            return null;
        }

        // The midpoint, halved before adding so that it stays in range. It can round to the value on the right, or be
        // unusable next to a missing or infinite one; the value on the left then separates the same rows.
        T left = growing.Features[bestOrderBuf[chosen.LeftCount - 1], bestFeature];
        T right = growing.Features[bestOrderBuf[chosen.LeftCount], bestFeature];
        T two = NumOps.FromDouble(2.0);
        T threshold = NumOps.Add(NumOps.Divide(left, two), NumOps.Divide(right, two));
        if (!NumOps.GreaterThanOrEquals(threshold, left) || !NumOps.LessThan(threshold, right))
        {
            threshold = left;
        }

        var leftRows = new int[chosen.LeftCount];
        var rightRows = new int[n - chosen.LeftCount];
        Array.Copy(bestOrderBuf, leftRows, leftRows.Length);
        Array.Copy(bestOrderBuf, leftRows.Length, rightRows, 0, rightRows.Length);
        node.IsLeaf = false;
        node.SplitFeature = bestFeature;
        node.SplitThreshold = threshold;
        return (leftRows, rightRows);
    }

    /// <summary>
    /// The ensemble survival averaged over the training subjects. Each leaf counts once, weighted by the subjects that reach
    /// it, so the work doesn't grow with subjects times event times.
    /// </summary>
    private Vector<T> MeanSurvival(Matrix<T> x, Growing growing)
    {
        var trees = _trees ?? throw new InvalidOperationException("_trees is null where it is required.");
        var reached = new int[growing.LeafStarts.Count - 1];
        for (int row = 0; row < x.Rows; row++)
        {
            foreach (var tree in trees) reached[LeafOf(tree, x.GetRowReadOnlySpan(row))]++;
        }

        var drops = new double[growing.EventTimes.Length];
        for (int leaf = 0; leaf < reached.Length; leaf++)
        {
            double before = 1.0;
            for (int step = growing.LeafStarts[leaf]; step < growing.LeafStarts[leaf + 1]; step++)
            {
                double after = growing.StepSurvival[step];
                drops[growing.StepTimes[step]] += reached[leaf] * (before - after);
                before = after;
            }
        }

        double paths = (double)x.Rows * trees.Count;
        double dropped = 0.0;
        var mean = new double[drops.Length];
        for (int k = 0; k < mean.Length; k++)
        {
            dropped += drops[k];
            mean[k] = Math.Max(0.0, 1.0 - dropped / paths);
        }

        return new Vector<double>(mean).AsTensor().Cast<T>().ToVector();
    }

    private Vector<T> ToVector(List<double> values) => new Vector<double>(values.ToArray()).AsTensor().Cast<T>().ToVector();

    /// <summary>Makes a terminal node with the Nelson-Aalen and Kaplan-Meier curves of its rows.</summary>
    private void MakeLeaf(Growing growing, SurvivalTree node, int[] rows)
    {
        node.IsLeaf = true;
        node.SplitThreshold = NumOps.Zero;
        node.LeafIndex = -1;
        if (growing.EventTimes.Length == 0) return;

        // The curves change only at the leaf's own event times.
        int n = rows.Length;
        var times = new double[n];
        var events = new int[n];
        var stepsBuf = growing.LeafStepsBuf;
        int stepCount = 0;
        for (int i = 0; i < n; i++)
        {
            int r = rows[i];
            double t = growing.Times[r];
            int ev = growing.Events[r];
            times[i] = t;
            events[i] = ev;
            if (ev != 0)
            {
                stepsBuf[stepCount++] = Array.BinarySearch(growing.EventTimes, t);
            }
        }

        int uniqueSteps = 0;
        if (stepCount > 0)
        {
            Array.Sort(stepsBuf, 0, stepCount);
            uniqueSteps = 1;
            for (int i = 1; i < stepCount; i++)
            {
                if (stepsBuf[i] != stepsBuf[uniqueSteps - 1])
                {
                    stepsBuf[uniqueSteps++] = stepsBuf[i];
                }
            }
        }

        var leafEventTimes = new double[uniqueSteps];
        for (int i = 0; i < uniqueSteps; i++) leafEventTimes[i] = growing.EventTimes[stepsBuf[i]];
        var (hazard, survival) = SurvivalForestCurves.Leaf(times, events, leafEventTimes);
        for (int i = 0; i < uniqueSteps; i++) growing.StepTimes.Add(stepsBuf[i]);
        growing.StepHazards.AddRange(hazard);
        growing.StepSurvival.AddRange(survival);
        growing.LeafStarts.Add(growing.StepTimes.Count);
        node.LeafIndex = growing.LeafStarts.Count - 2;
    }

    /// <summary>
    /// Predicts survival probabilities at specified times.
    /// </summary>
    public override Matrix<T> PredictSurvivalProbability(Matrix<T> x, Vector<T> times)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        // The trees split on training-covariate indices, so an extra leading column shifts every
        // split onto the wrong feature. Predict and PredictHazardRatio both route through here.
        return PredictSurvivalProbabilityInternal(ExtractCovariates(x), times);
    }

    /// <summary>
    /// Predicts the ensemble cumulative hazard H_e(t | x) at the specified times.
    /// </summary>
    /// <remarks>
    /// <para>The ensemble cumulative hazard is the average over the trees of the Nelson-Aalen estimate in
    /// the terminal node the subject falls into (Ishwaran et al. 2008, equation 3).</para>
    /// </remarks>
    public override Matrix<T> PredictCumulativeHazard(Vector<T> times, Matrix<T>? features = null)
    {
        EnsureFitted();

        var covariates = features is null
            ? new Matrix<T>(1, NumFeatures > 0 ? NumFeatures : 1)
            : ExtractCovariates(features);
        return StepLookup(EnsembleCurve(covariates, survival: false), covariates.Rows, times, NumOps.Zero);
    }

    private Matrix<T> PredictSurvivalProbabilityInternal(Matrix<T> x, Vector<T> times)
    {
        // Average of the terminal-node Kaplan-Meier curves, as a step function of time.
        return StepLookup(EnsembleCurve(x, survival: true), x.Rows, times, NumOps.One);
    }

    /// <summary>
    /// The mean over the trees of the curve in the leaf that each subject reaches, at the training event times, [n, K].
    /// Null when the forest has no leaf curves because no training subject had the event.
    /// </summary>
    private Tensor<T>? EnsembleCurve(Matrix<T> x, bool survival)
    {
        int k = TrainedEventTimes?.Length ?? 0;
        if (k == 0 || x.Rows == 0 || !HasLeafCurves)
            return null;

        var mean = new Matrix<T>(x.Rows, k);
        var values = mean.AsWritableSpan();
        for (int i = 0; i < x.Rows; i++) EnsembleCurveOf(x.GetRowReadOnlySpan(i), survival, values.Slice(i * k, k));
        return Tensor<T>.FromMatrix(mean);
    }

    private T Mortality(ReadOnlySpan<T> subject, Span<T> curve)
    {
        EnsembleCurveOf(subject, survival: false, curve);
        return NumOps.Sum(curve);
    }

    private bool HasLeafCurves => _leafStarts is not null || _leafSurvival is not null;

    /// <summary>The mean over the trees of the curve in the leaf that one subject reaches.</summary>
    [AiDotNet.Attributes.ScalarKernel("One vector call per constant stretch of a leaf's step curve.")]
    private void EnsembleCurveOf(ReadOnlySpan<T> subject, bool survival, Span<T> sum)
    {
        var trees = _trees ?? throw new InvalidOperationException("_trees is null where it is required.");
        sum.Clear();
        if (_leafStarts is { } starts)
        {
            var stepTimes = _leafStepTimes ?? throw new InvalidOperationException("The steps of the leaf curves are missing.");
            var curve = (survival ? _leafStepSurvival : _leafStepHazards)
                ?? throw new InvalidOperationException("The values of the leaf curves are missing.");
            T before = survival ? NumOps.One : NumOps.Zero;
            foreach (var tree in trees)
            {
                int leaf = LeafOf(tree, subject);
                T value = before;
                int at = 0;
                for (int step = starts[leaf]; step < starts[leaf + 1]; step++)
                {
                    int next = stepTimes[step];
                    NumOps.AddScalar(sum.Slice(at, next - at), value, sum.Slice(at, next - at));
                    value = curve[step];
                    at = next;
                }

                NumOps.AddScalar(sum.Slice(at), value, sum.Slice(at));
            }
        }
        else
        {
            var leafCurves = (survival ? _leafSurvival : _leafCumulativeHazards)
                ?? throw new InvalidOperationException("The curves of the leaves are missing.");
            foreach (var tree in trees) NumOps.Add(sum, leafCurves.GetRowReadOnlySpan(LeafOf(tree, subject)), sum);
        }

        NumOps.DivideScalar(sum, NumOps.FromDouble(trees.Count), sum);
    }

    /// <summary>The leaf a subject reaches. A value at or below the threshold goes left; a missing one goes right.</summary>
    [AiDotNet.Attributes.ScalarKernel("Walks one path down a tree: which value is compared next depends on the comparison before it.")]
    private int LeafOf(SurvivalTree tree, ReadOnlySpan<T> subject)
    {
        var node = tree;
        while (!node.IsLeaf)
        {
            var next = NumOps.LessThanOrEquals(subject[node.SplitFeature], node.SplitThreshold) ? node.Left : node.Right;
            node = next ?? throw new InvalidOperationException("A split of the survival tree lacks one of its branches.");
        }

        return node.LeafIndex;
    }

    /// <summary>
    /// Evaluates curves stored at the training event times as right-continuous step functions:
    /// the value at the last event time at or before each query time, or <paramref name="before"/>
    /// before the first event time.
    /// </summary>
    private Matrix<T> StepLookup(Tensor<T>? curves, int n, Vector<T> times, T before)
    {
        var engine = AiDotNetEngine.Current;
        var eventTimes = TrainedEventTimes;
        if (curves is null || eventTimes is null || eventTimes.Length == 0)
            return Tensor<T>.CreateDefault(new[] { n, times.Length }, before).ToMatrix();

        var padded = engine.Concat(new[] { Tensor<T>.CreateDefault(new[] { n, 1 }, before), curves }, 1);
        var columns = engine.TensorSearchSorted(eventTimes.AsTensor(), times.AsTensor(), right: true);
        return engine.TensorIndexSelect(padded, columns, 1).ToMatrix();
    }

    /// <summary>
    /// Predicts the ensemble mortality (higher = higher risk).
    /// </summary>
    /// <remarks>
    /// <para>Ensemble mortality is the ensemble cumulative hazard summed over the training event times,
    /// M_e(x) = sum_j H_e(t_j | x) (Ishwaran et al. 2008, Section 4.1); it is the expected number of deaths
    /// for a subject like x and is what scikit-survival's RandomSurvivalForest.predict returns.</para>
    /// </remarks>
    public override Vector<T> PredictHazardRatio(Matrix<T> x)
    {
        EnsureFitted();

        var covariates = ExtractCovariates(x);
        if (TrainedEventTimes is null || TrainedEventTimes.Length == 0)
            return new Vector<T>(covariates.Rows);

        if (!HasLeafCurves)
            return new Vector<T>(covariates.Rows);

        // One subject at a time: a table of subjects by event times can be larger than the training data by far.
        var curve = new T[TrainedEventTimes.Length];
        var mortalities = new T[covariates.Rows];
        for (int i = 0; i < covariates.Rows; i++)
        {
            mortalities[i] = Mortality(covariates.GetRowReadOnlySpan(i), curve);
        }

        return new Vector<T>(mortalities);
    }

    /// <summary>
    /// Gets the baseline survival function.
    /// </summary>
    public override Vector<T> GetBaselineSurvival(Vector<T> times)
    {
        EnsureFitted();

        if (BaselineSurvivalFunction is null || TrainedEventTimes is null)
            return new Vector<T>(times.Length);

        // Value at the last event time at or before each query time, 1 before the first event.
        var engine = AiDotNetEngine.Current;
        var padded = engine.Concat(
            new[] { Tensor<T>.CreateDefault(new[] { 1 }, NumOps.One), BaselineSurvivalFunction.AsTensor() }, 0);
        var positions = engine.TensorSearchSorted(TrainedEventTimes.AsTensor(), times.AsTensor(), right: true);
        return engine.TensorIndexSelect(padded, positions, 0).ToVector();
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        state.ResetWhenAbsent("RandomSurvivalForest._roundsFeaturesUp", () => _roundsFeaturesUp = true);

        // A file from before the leaves kept their steps has the whole curves instead.
        state.ResetWhenAbsent("RandomSurvivalForest._leafStarts", () => _leafStarts = null);
        state.ResetWhenAbsent("RandomSurvivalForest._leafStepTimes", () => _leafStepTimes = null);
        state.ResetWhenAbsent("RandomSurvivalForest._leafStepHazards", () => _leafStepHazards = null);
        state.ResetWhenAbsent("RandomSurvivalForest._leafStepSurvival", () => _leafStepSurvival = null);
        state.ResetWhenAbsent("RandomSurvivalForest._leafCumulativeHazards", () => _leafCumulativeHazards = null);
        state.ResetWhenAbsent("RandomSurvivalForest._leafSurvival", () => _leafSurvival = null);
    }

    /// <summary>
    /// Predicts what <see cref="SurvivalModelOptions.PredictionType"/> asks for: the median survival time by default.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input) => PredictAsConfigured(input);

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        return new RandomSurvivalForest<T>(new RandomSurvivalForestOptions(_options));
    }

    /// <summary>
    /// Internal survival tree node. Terminal nodes point at their row of the forest's leaf curves.
    /// </summary>
    /// <remarks>
    /// In the parameter vector a tree is JSON: nested nodes as in older files, whose vectors must keep their length, and flat
    /// lists in preorder for a tree that would pass the JSON reader's limit of 64 levels.
    /// </remarks>
    [JsonConverter(typeof(SurvivalTreeConverter))]
    private class SurvivalTree : ISavedSurvivalTree
    {
        public bool IsLeaf { get; set; }
        public int SplitFeature { get; set; }
        public T SplitThreshold { get; set; } = MathHelper.GetNumericOperations<T>().Zero;
        public SurvivalTree? Left { get; set; }
        public SurvivalTree? Right { get; set; }
        public int LeafIndex { get; set; }

        // The list of trees is a level of its own.
        private const int MostNestedLevels = 63;

        private bool HasMoreLevelsThan(int levels)
        {
            var waiting = new Stack<(SurvivalTree Node, int Level)>();
            waiting.Push((this, 1));
            while (waiting.Count > 0)
            {
                var (node, level) = waiting.Pop();
                if (level > levels) return true;
                if (node.Right is { } right) waiting.Push((right, level + 1));
                if (node.Left is { } left) waiting.Push((left, level + 1));
            }

            return false;
        }

        private static void WriteNested(SurvivalTree? node, JsonWriter writer, JsonSerializer serializer)
        {
            if (node is null)
            {
                writer.WriteNull();
                return;
            }

            writer.WriteStartObject();
            writer.WritePropertyName(nameof(IsLeaf));
            writer.WriteValue(node.IsLeaf);
            writer.WritePropertyName(nameof(SplitFeature));
            writer.WriteValue(node.SplitFeature);
            writer.WritePropertyName(nameof(SplitThreshold));
            serializer.Serialize(writer, node.SplitThreshold);
            writer.WritePropertyName(nameof(Left));
            WriteNested(node.Left, writer, serializer);
            writer.WritePropertyName(nameof(Right));
            WriteNested(node.Right, writer, serializer);
            writer.WritePropertyName(nameof(LeafIndex));
            writer.WriteValue(node.LeafIndex);
            writer.WriteEndObject();
        }

        void ISavedSurvivalTree.Write(JsonWriter writer, JsonSerializer serializer)
        {
            if (!HasMoreLevelsThan(MostNestedLevels))
            {
                WriteNested(this, writer, serializer);
                return;
            }

            // A leaf has the feature -1 and an entry in leaves, a split a feature and an entry in thresholds.
            var features = new List<int>();
            var thresholds = new List<T>();
            var leaves = new List<int>();
            var waiting = new Stack<SurvivalTree>();
            waiting.Push(this);
            while (waiting.Count > 0)
            {
                var node = waiting.Pop();
                if (node.IsLeaf || node.Left is null || node.Right is null)
                {
                    features.Add(-1);
                    leaves.Add(node.LeafIndex);
                    continue;
                }

                features.Add(node.SplitFeature);
                thresholds.Add(node.SplitThreshold);
                waiting.Push(node.Right);
                waiting.Push(node.Left);
            }

            writer.WriteStartObject();
            writer.WritePropertyName("Features");
            serializer.Serialize(writer, features.ToArray());
            writer.WritePropertyName("Thresholds");
            serializer.Serialize(writer, thresholds.ToArray());
            writer.WritePropertyName("Leaves");
            serializer.Serialize(writer, leaves.ToArray());
            writer.WriteEndObject();
        }

        void ISavedSurvivalTree.Read(JsonReader reader, JsonSerializer serializer)
        {
            int[]? features = null, leaves = null;
            T[]? thresholds = null;
            while (reader.Read() && reader.TokenType != JsonToken.EndObject)
            {
                if (reader.TokenType != JsonToken.PropertyName) continue;
                string? name = (string?)reader.Value;
                if (name == nameof(SplitThreshold) && typeof(T) == typeof(decimal))
                {
                    // Read() would parse the number as a double and lose its last digits.
                    decimal exact = reader.ReadAsDecimal()
                        ?? throw new JsonSerializationException("The saved survival tree has a split without a threshold.");
                    SplitThreshold = (T)(object)exact;
                    continue;
                }

                reader.Read();
                switch (name)
                {
                    case "Features": features = serializer.Deserialize<int[]>(reader); break;
                    case "Thresholds": thresholds = serializer.Deserialize<T[]>(reader); break;
                    case "Leaves": leaves = serializer.Deserialize<int[]>(reader); break;
                    // Nested nodes.
                    case nameof(IsLeaf): IsLeaf = serializer.Deserialize<bool>(reader); break;
                    case nameof(SplitFeature): SplitFeature = serializer.Deserialize<int>(reader); break;
                    case nameof(SplitThreshold):
                        if (serializer.Deserialize<T>(reader) is { } threshold) SplitThreshold = threshold;
                        break;
                    case nameof(Left): Left = serializer.Deserialize<SurvivalTree>(reader); break;
                    case nameof(Right): Right = serializer.Deserialize<SurvivalTree>(reader); break;
                    case nameof(LeafIndex): LeafIndex = serializer.Deserialize<int>(reader); break;
                    default: reader.Skip(); break;
                }
            }

            if (features is null) return;
            if (thresholds is null || leaves is null || thresholds.Length + leaves.Length != features.Length
                || leaves.Length != thresholds.Length + 1)
            {
                throw new JsonSerializationException("The saved survival tree is incomplete.");
            }

            int split = 0, leaf = 0;
            var waiting = new Stack<SurvivalTree>();
            waiting.Push(this);
            foreach (int feature in features)
            {
                if (waiting.Count == 0) throw new JsonSerializationException("The saved survival tree has nodes without a parent.");
                var node = waiting.Pop();
                if (feature < 0)
                {
                    if (leaf == leaves.Length) throw new JsonSerializationException("The saved survival tree has too few leaves.");
                    node.IsLeaf = true;
                    node.LeafIndex = leaves[leaf++];
                    continue;
                }

                if (split == thresholds.Length) throw new JsonSerializationException("The saved survival tree has too few thresholds.");
                node.SplitFeature = feature;
                node.SplitThreshold = thresholds[split++];
                node.Left = new SurvivalTree();
                node.Right = new SurvivalTree();
                waiting.Push(node.Right);
                waiting.Push(node.Left);
            }
        }
    }
}

/// <summary>A tree that writes and reads its own saved form, whatever its number type.</summary>
internal interface ISavedSurvivalTree
{
    void Write(JsonWriter writer, JsonSerializer serializer);

    void Read(JsonReader reader, JsonSerializer serializer);
}

/// <summary>Leaves the saved form of a survival tree to the tree (<see cref="ISavedSurvivalTree"/>).</summary>
internal sealed class SurvivalTreeConverter : JsonConverter
{
    public override bool CanConvert(Type objectType) => typeof(ISavedSurvivalTree).IsAssignableFrom(objectType);

    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
    {
        if (value is ISavedSurvivalTree tree) tree.Write(writer, serializer);
        else writer.WriteNull();
    }

    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var tree = (ISavedSurvivalTree)(Activator.CreateInstance(objectType, nonPublic: true)
            ?? throw new JsonSerializationException($"Cannot construct {objectType.FullName}."));
        tree.Read(reader, serializer);
        return tree;
    }
}
