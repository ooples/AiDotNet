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
    /// Random generator for reproducibility.
    /// </summary>
    private Random _random = null!;

    /// <summary>
    /// The survival trees.
    /// </summary>
    [FittedParameter]
    private List<SurvivalTree>? _trees;

    /// <summary>
    /// Nelson-Aalen cumulative hazard of every terminal node at the training event times, one row per leaf.
    /// </summary>
    [FittedParameter]
    private Matrix<T>? _leafCumulativeHazards;

    /// <summary>
    /// Kaplan-Meier survival of every terminal node at the training event times, one row per leaf.
    /// </summary>
    [FittedParameter]
    private Matrix<T>? _leafSurvival;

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
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        var engine = AiDotNetEngine.Current;
        int n = x.Rows;
        int p = x.Columns;

        // From the setting, not from an earlier training, whose data may have had another number of features.
        MaxFeatures = Math.Min(_options.MaxFeatures > 0 ? _options.MaxFeatures : (int)Math.Ceiling(Math.Sqrt(p)), p);

        var features = Tensor<T>.FromMatrix(x);
        var timeTensor = times.AsTensor();
        var eventTensor = events.AsTensor().Cast<T>();

        // Store event times (sorted, unique, computed in T so they compare exactly with the data)
        TrainedEventTimes = UniqueEventTimes(engine, timeTensor, eventTensor).ToVector();

        // Build trees
        _trees = new List<SurvivalTree>();
        double[] values = features.Cast<double>().ToArray();
        var columns = new double[p][];
        for (int column = 0; column < p; column++)
        {
            columns[column] = new double[n];
            for (int row = 0; row < n; row++)
            {
                // A missing value goes right at every split, so it sorts behind all others
                double value = values[row * p + column];
                columns[column][row] = double.IsNaN(value) ? double.PositiveInfinity : value;
            }
        }

        var growing = new Growing(columns, timeTensor.Cast<double>().ToArray(), events.ToArray(),
            TrainedEventTimes.Length == 0 ? Array.Empty<double>() : TrainedEventTimes.AsTensor().Cast<double>().ToArray());
        for (int t = 0; t < NumTrees; t++)
        {
            int[] rows = Enumerable.Range(0, n).ToArray();
            if (Bootstrap)
            {
                for (int i = 0; i < n; i++) rows[i] = _random.Next(n);
            }

            _trees.Add(BuildTree(growing, rows, 0));
        }

        if (TrainedEventTimes.Length > 0)
        {
            _leafCumulativeHazards = ToMatrix(growing.LeafHazards);
            _leafSurvival = ToMatrix(growing.LeafSurvival);

            // Baseline survival: the ensemble survival averaged over the training subjects
            // Use internal method to avoid EnsureFitted() check during fitting
            var survivalProbs = Tensor<T>.FromMatrix(PredictSurvivalProbabilityInternal(x, TrainedEventTimes));
            BaselineSurvivalFunction = engine.ReduceMean(survivalProbs, new[] { 0 }, keepDims: false).ToVector();
        }
        else
        {
            _leafCumulativeHazards = null;
            _leafSurvival = null;
        }
    }

    /// <summary>The training data in columns and the leaves found so far.</summary>
    private sealed class Growing
    {
        public Growing(double[][] columns, double[] times, int[] events, double[] eventTimes)
        {
            Columns = columns;
            Times = times;
            Events = events;
            EventTimes = eventTimes;
        }

        public double[][] Columns { get; }

        public double[] Times { get; }

        public int[] Events { get; }

        /// <summary>The distinct event times of the whole training data, at which every leaf's curves are stored.</summary>
        public double[] EventTimes { get; }

        public List<double[]> LeafHazards { get; } = new();

        public List<double[]> LeafSurvival { get; } = new();
    }

    /// <summary>
    /// Grows a tree on the given rows: each node tries a random selection of features and takes the split with the
    /// largest log-rank statistic (<see cref="LogRankSplitRule"/>).
    /// </summary>
    private SurvivalTree BuildTree(Growing growing, int[] rows, int depth)
    {
        int n = rows.Length;

        // A node without events cannot be split by the log-rank statistic.
        if (depth >= MaxDepth || n / 2 < MinSamplesLeaf || !Array.Exists(rows, row => growing.Events[row] != 0))
        {
            return CreateLeaf(growing, rows);
        }

        int[] features = Enumerable.Range(0, growing.Columns.Length).OrderBy(_ => _random.Next()).Take(MaxFeatures).ToArray();
        LogRankSplit? best = null;
        int bestFeature = -1;
        int[] bestOrder = rows;
        foreach (int feature in features)
        {
            double[] column = growing.Columns[feature];
            double[] values = Array.ConvertAll(rows, row => column[row]);
            var order = (int[])rows.Clone();
            Array.Sort(values, order);
            var split = LogRankSplitRule.FindBest(values, Array.ConvertAll(order, row => growing.Times[row]),
                Array.ConvertAll(order, row => growing.Events[row]), MinSamplesLeaf);

            // The first of equally good features wins; the share allows for rounding.
            if (split is LogRankSplit found && (best is not LogRankSplit current || found.Statistic > current.Statistic * (1 + 1e-10)))
            {
                best = split;
                bestFeature = feature;
                bestOrder = order;
            }
        }

        if (best is not LogRankSplit chosen)
        {
            return CreateLeaf(growing, rows);
        }

        // In T the midpoint can round up to the value on the right, whose rows would then go left.
        double right = growing.Columns[bestFeature][bestOrder[chosen.LeftCount]];
        T threshold = NumOps.FromDouble(chosen.Threshold);
        if (!(NumOps.ToDouble(threshold) < right))
        {
            threshold = NumOps.FromDouble(chosen.LeftValue);
        }

        var leftRows = new int[chosen.LeftCount];
        var rightRows = new int[n - chosen.LeftCount];
        Array.Copy(bestOrder, leftRows, leftRows.Length);
        Array.Copy(bestOrder, leftRows.Length, rightRows, 0, rightRows.Length);
        return new SurvivalTree
        {
            IsLeaf = false,
            SplitFeature = bestFeature,
            SplitThreshold = threshold,
            Left = BuildTree(growing, leftRows, depth + 1),
            Right = BuildTree(growing, rightRows, depth + 1)
        };
    }

    /// <summary>One curve per row, in the model's number type.</summary>
    private static Matrix<T> ToMatrix(List<double[]> curves)
    {
        int width = curves[0].Length;
        var values = new double[curves.Count * width];
        for (int i = 0; i < curves.Count; i++) curves[i].CopyTo(values, i * width);
        return new Tensor<double>(values, new[] { curves.Count, width }).Cast<T>().ToMatrix();
    }

    /// <summary>Makes a terminal node with the Nelson-Aalen and Kaplan-Meier curves of its rows.</summary>
    private SurvivalTree CreateLeaf(Growing growing, int[] rows)
    {
        if (growing.EventTimes.Length == 0)
        {
            return new SurvivalTree { IsLeaf = true, LeafIndex = -1, SplitThreshold = NumOps.Zero };
        }

        var (hazard, survival) = SurvivalForestCurves.Leaf(Array.ConvertAll(rows, row => growing.Times[row]),
            Array.ConvertAll(rows, row => growing.Events[row]), growing.EventTimes);
        growing.LeafHazards.Add(hazard);
        growing.LeafSurvival.Add(survival);
        return new SurvivalTree { IsLeaf = true, LeafIndex = growing.LeafHazards.Count - 1, SplitThreshold = NumOps.Zero };
    }

    /// <summary>
    /// Sorted unique times of the observed events.
    /// </summary>
    private static Tensor<T> UniqueEventTimes(IEngine engine, Tensor<T> times, Tensor<T> events)
    {
        var observed = engine.TensorIndexSelect(times, Positions(engine, events), 0);
        // A single event time is already unique; TensorDiff needs two entries (its narrow is empty below that).
        if (observed.Length <= 1)
            return observed;

        var sorted = engine.TensorSort(observed, 0, false).Values;
        var isNew = engine.Concat(
            new[]
            {
                Tensor<T>.CreateDefault(new[] { 1 }, MathHelper.GetNumericOperations<T>().One),
                engine.TensorNotEquals(engine.TensorDiff(sorted, 1, 0), MathHelper.GetNumericOperations<T>().Zero),
            },
            0);
        return engine.TensorIndexSelect(sorted, Positions(engine, isNew), 0);
    }

    /// <summary>
    /// Positions of the non-zero entries of a 1-D tensor.
    /// </summary>
    private static Tensor<int> Positions(IEngine engine, Tensor<T> mask)
    {
        var coordinates = engine.TensorNonzero(mask);
        return engine.Reshape(coordinates, new[] { coordinates.Shape[0] });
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
        return StepLookup(EnsembleCurve(covariates, _leafCumulativeHazards), covariates.Rows, times, NumOps.Zero);
    }

    private Matrix<T> PredictSurvivalProbabilityInternal(Matrix<T> x, Vector<T> times)
    {
        // Average of the terminal-node Kaplan-Meier curves, as a step function of time.
        return StepLookup(EnsembleCurve(x, _leafSurvival), x.Rows, times, NumOps.One);
    }

    /// <summary>
    /// The mean over the trees of the curve in the leaf that each subject reaches, at the training event times, [n, K].
    /// Null when the forest has no leaf curves because no training subject had the event.
    /// </summary>
    private Tensor<T>? EnsembleCurve(Matrix<T> x, Matrix<T>? leafCurves)
    {
        var trees = _trees ?? throw new InvalidOperationException("_trees is null where it is required.");
        int k = TrainedEventTimes?.Length ?? 0;
        if (k == 0 || x.Rows == 0 || leafCurves is null)
            return null;

        var mean = new Matrix<T>(x.Rows, k);
        var values = mean.AsWritableSpan();
        T treeCount = NumOps.FromDouble(trees.Count);
        for (int i = 0; i < x.Rows; i++)
        {
            var subject = x.GetRowReadOnlySpan(i);
            var sum = values.Slice(i * k, k);
            foreach (var tree in trees)
            {
                NumOps.Add(sum, leafCurves.GetRowReadOnlySpan(LeafOf(tree, subject)), sum);
            }

            NumOps.DivideScalar(sum, treeCount, sum);
        }

        return Tensor<T>.FromMatrix(mean);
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

        var hazard = EnsembleCurve(covariates, _leafCumulativeHazards);
        if (hazard is null)
            return new Vector<T>(covariates.Rows);

        return AiDotNetEngine.Current.ReduceSum(hazard, new[] { 1 }, keepDims: false).ToVector();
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
    private class SurvivalTree
    {
        public bool IsLeaf { get; set; }
        public int SplitFeature { get; set; }
        public T SplitThreshold { get; set; } = MathHelper.GetNumericOperations<T>().Zero;
        public SurvivalTree? Left { get; set; }
        public SurvivalTree? Right { get; set; }
        public int LeafIndex { get; set; }
    }
}
