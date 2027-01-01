using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Quantile Regression Forests, an extension of Random Forests that can predict conditional quantiles
/// of the target variable, not just the conditional mean.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Quantile Regression Forests extend the Random Forests algorithm to estimate the full conditional distribution
/// of the response variable, not just its mean. This allows for prediction of any quantile of the response variable,
/// providing a more complete picture of the relationship between predictors and the response.
/// </para>
/// <para>
/// The algorithm works by building multiple decision trees on bootstrap samples of the training data, similar to
/// Random Forests. A quantile is then read from the conditional distribution Meinshausen (2006) defines: every
/// training observation is dropped down every tree, a new point gives each training observation the weight
/// <c>w_i(x) = (1/K) sum_t 1{X_i in leaf_t(x)} / #{j : X_j in leaf_t(x)}</c>, the conditional distribution is
/// <c>F(y | x) = sum_i w_i(x) 1{Y_i &lt;= y}</c>, and the alpha-quantile is <c>inf{y : F(y | x) &gt;= alpha}</c>.
/// The leaves keep every training target rather than their mean, which is what makes the quantiles consistent.
/// </para>
/// <para>
/// A trained forest, and so a saved one, therefore holds every training target and the leaf each observation reached in
/// each tree. It does not hold the training features.
/// </para>
/// <para>
/// <b>For Beginners:</b> While standard Random Forests tell you the average prediction, Quantile Regression Forests can tell you about
/// the entire range of possible outcomes. For example, they can predict not just the expected value, but also the
/// 10th percentile (a pessimistic scenario) or the 90th percentile (an optimistic scenario). This is particularly
/// useful when you need to understand the uncertainty in your predictions or when the relationship between variables
/// varies across different parts of the distribution.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Quantile Regression Forest for distributional predictions
/// var options = new QuantileRegressionForestsOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train to estimate conditional quantiles from tree ensemble
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new QuantileRegressionForests&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict quantile estimates for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Quantile Regression Forests", "https://jmlr.org/papers/v7/meinshausen06a.html", Year = 2006, Authors = "Nicolai Meinshausen")]
public partial class QuantileRegressionForests<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public QuantileRegressionForests()
        : this(new QuantileRegressionForestsOptions())
    {
    }

    /// <summary>
    /// Configuration options for the Quantile Regression Forests model.
    /// </summary>
    /// <value>
    /// Contains settings like number of trees, maximum depth, minimum samples to split, and maximum features.
    /// </value>
    private readonly QuantileRegressionForestsOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// The collection of decision trees that make up the forest.
    /// </summary>
    /// <value>
    /// A list of decision tree regression models.
    /// </value>
    private List<DecisionTreeRegression<T>> _trees;

    /// <summary>
    /// Random number generator used for bootstrap sampling.
    /// </summary>
    /// <value>
    /// An instance of the Random class.
    /// </value>
    private Random _random;

    // Meinshausen's weights need to know which training observations share a leaf with an input row, not their features:
    // the leaf number of every observation in the first tree, then in the second, and so on.
    private int[] _trainLeaves = Array.Empty<int>();

    /// <summary>
    /// The training targets. The prediction rule needs every one of them, so they are part of a saved model.
    /// </summary>
    private Vector<T> _trainY = new Vector<T>(0);

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    /// <value>
    /// The number of trees specified in the options.
    /// </value>
    public override int NumberOfTrees => _options.NumberOfTrees;

    /// <summary>
    /// Gets the maximum depth of the trees in the forest.
    /// </summary>
    /// <value>
    /// The maximum depth specified in the options.
    /// </value>
    public override int MaxDepth => _options.MaxDepth;

    /// <inheritdoc/>
    /// <remarks>
    /// With <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/> set, an input row reaches every leaf of a
    /// tree with the product of the sigmoid gates on its path rather than reaching one leaf, so Meinshausen's
    /// observation weights <c>w_i(x)</c>, and with them the conditional distribution <c>F(y | x)</c>, vary smoothly
    /// with <c>x</c>. Each quantile is still a training target, as in the hard forest.
    /// </remarks>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string featuresEntry = "QuantileRegressionForests._trainX";
        Matrix<T>? features = null;
        state.Declare(featuresEntry, () => features, value => features = value);
        state.ReadOnlyFromLegacyPayloads(featuresEntry);
        state.ResetWhenAbsent(featuresEntry, () => features = null);
        state.ResetWhenAbsent("QuantileRegressionForests._trainLeaves", () => _trainLeaves = Array.Empty<int>());
        state.ResetWhenAbsent("QuantileRegressionForests._trainY", () => _trainY = new Vector<T>(0));
        state.DeclareLayoutVersion("QuantileRegressionForests.$leaves", 1, saved =>
        {
            Matrix<T>? rows = features;
            features = null;
            if (saved >= 1 || _trees.Count == 0 || _trainLeaves.Length > 0) return;

            // Versions after 0.236.1 kept the training features at first; the leaves follow from them.
            if (rows is null || rows.Rows == 0 || rows.Rows != _trainY.Length)
            {
                throw SavedModelFormat.EarlierVersion(GetType(),
                    "Its quantiles were those of the trees' averages, far too narrow; the right ones need the training " +
                    "targets in every leaf, which the file does not hold.");
            }

            _trainLeaves = _trees.SelectMany(tree => tree.ApplyLeaves(rows, tree.NumberLeaves())).ToArray();
        });
    }

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _trees;

    /// <summary>
    /// Initializes a new instance of the QuantileRegressionForests class with the specified options.
    /// </summary>
    /// <param name="options">Configuration options for the Quantile Regression Forests model.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with the provided options and sets up the random number generator.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the Quantile Regression Forests model with your specified settings.
    /// The options control things like how many trees to build, how deep each tree can be, and how many
    /// features to consider at each split.
    /// </para>
    /// </remarks>
    public QuantileRegressionForests(QuantileRegressionForestsOptions options)
        : base(options)
    {
        _options = options;
        _trees = new List<DecisionTreeRegression<T>>();
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
    }

    private protected override bool AcceptsMissingFeatures => true;

    private protected override IReadOnlyList<DecisionTreeNode<T>> FittedTrees => RootsOf(_trees);

    private protected override void ReplaceFittedTrees(IReadOnlyList<DecisionTreeNode<T>> roots)
    {
        IReadOnlyList<DecisionTreeNode<T>> current = FittedTrees;
        if (_trainY.Length > 0 && !(roots.Count == current.Count && roots.Zip(current, TreeNodes.SameSplits).All(same => same)))
        {
            throw new NotSupportedException(
                "Other splits would move training observations between leaves, and a trained quantile forest does not keep " +
                "their features. Train the forest instead.");
        }

        ReplaceRoots(_trees, roots);
    }

    /// <summary>
    /// Asynchronously trains the Quantile Regression Forests model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <returns>A task that represents the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method builds multiple decision trees in parallel, each trained on a bootstrap sample of the training data.
    /// The steps are:
    /// 1. Clear any existing trees
    /// 2. For each tree:
    ///    a. Create a new decision tree with the specified options
    ///    b. Generate a bootstrap sample of the training data
    ///    c. Train the tree on the bootstrap sample
    /// 3. Calculate feature importances by averaging across all trees
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Training is the process where the model learns from your data. The algorithm builds multiple decision trees,
    /// each on a slightly different version of your data (created by random sampling with replacement). Each tree
    /// learns to predict the target variable based on the features. By building many trees and combining their
    /// predictions, the model can capture complex relationships and provide estimates of different quantiles
    /// (percentiles) of the target variable.
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        BuildCancellation.ThrowIfRequested();
        // Every fit starts its own stream from the seed in the options, so one seed always gives the same model.
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        // Every random draw happens here, in tree order, before any tree trains: the trees run in parallel,
        // and drawing from the shared generator inside them made the forest depend on thread scheduling.
        var seeds = Enumerable.Range(0, _options.NumberOfTrees).Select(_ => _random.Next()).ToArray();
        var bootstrapSamples = Enumerable.Range(0, _options.NumberOfTrees)
            .Select(_ => GetBootstrapSampleIndices(x.Rows)).ToArray();
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);

        var treeTasks = Enumerable.Range(0, _options.NumberOfTrees).Select(i => new Func<DecisionTreeRegression<T>>(() =>
        {
            BuildCancellation.ThrowIfRequested();
            // Every inherited tree option reaches the trees (MinImpurityDecrease was dropped)
            var tree = new DecisionTreeRegression<T>(_options.CreateMemberTreeOptions(seeds[i]));

            tree.TrainOnColumns(columns, target, bootstrapSamples[i]);

            return tree;
        }));

        var trees = await ParallelProcessingHelper.ProcessTasksInParallel(treeTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
        var leafTasks = trees.Select(tree => new Func<int[]>(() =>
        {
            BuildCancellation.ThrowIfRequested();
            return tree.ApplyLeaves(x, tree.NumberLeaves());
        }));
        var leaves = await ParallelProcessingHelper.ProcessTasksInParallel(leafTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
        _trees = trees;
        _trainLeaves = leaves.SelectMany(tree => tree).ToArray();
        _trainY = y.Clone();
        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously predicts a specific quantile of the target variable for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <param name="quantile">The quantile to predict, a value between 0 and 1.</param>
    /// <returns>A task that represents the asynchronous prediction operation, containing a vector of predicted quantile values.</returns>
    /// <exception cref="ArgumentException">Thrown when the quantile is not between 0 and 1.</exception>
    /// <remarks>
    /// <para>
    /// This method predicts the specified quantile of the conditional distribution for each input example.
    /// The steps are:
    /// 1. Validate that the quantile is between 0 and 1
    /// 2. Get predictions from all trees in parallel
    /// 3. For each input example:
    ///    a. Sort the predictions from all trees
    ///    b. Select the value at the position corresponding to the specified quantile
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This method predicts a specific percentile of the possible outcomes for each example in your input data.
    /// For instance, if you specify quantile=0.5, it predicts the median (middle value); if you specify quantile=0.9,
    /// it predicts the value below which 90% of the outcomes would fall. This is useful for understanding the range
    /// of possible outcomes and the uncertainty in your predictions.
    /// </para>
    /// </remarks>
    public async Task<Vector<T>> PredictQuantileAsync(Matrix<T> input, double quantile)
    {
        if (quantile < 0 || quantile > 1)
        {
            throw new ArgumentException("Quantile must be between 0 and 1", nameof(quantile));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        if (_trees.Count == 0 || _trainY.Length == 0)
        {
            throw new InvalidOperationException("The forest has no trees to take a quantile over; train it first.");
        }

        // Per tree: the leaf of every training observation and of every input row.
        // A soft forest places every input row in each leaf with its gate weight; a hard one in one leaf with weight 1.
        bool soft = UseSoftTree;
        int observations = _trainY.Length;
        var targets = DecisionTreeRegression<T>.ToDoubles(_trainY);
        var order = new int[targets.Length];
        var sortKeys = new double[targets.Length];
        for (int i = 0; i < targets.Length; i++)
        {
            order[i] = i;
            sortKeys[i] = targets[i];
        }
        Array.Sort(sortKeys, order);

        double[] rawQuantiles;
        if (!soft)
        {
            var hardTasks = _trees.Select(tree => new Func<(int[] Input, int Leaves)>(() =>
            {
                var numbers = tree.NumberLeaves();
                return (tree.ApplyLeaves(input, numbers), numbers.Count);
            }));
            var hardLeaves = await ParallelProcessingHelper.ProcessTasksInParallel(hardTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
            rawQuantiles = MeinshausenQuantilesHard(_trainLeaves, observations, hardLeaves, targets, order, input.Rows, quantile);
        }
        else
        {
            var leafTasks = _trees.Select((tree, t) => new Func<(int[] Train, List<(int Leaf, double Weight)>[] Input, int Leaves)>(() =>
            {
                var numbers = tree.NumberLeaves();
                var train = new int[observations];
                Array.Copy(_trainLeaves, t * observations, train, 0, observations);
                var rows = tree.SoftLeafWeights(input, numbers);
                return (train, rows, numbers.Count);
            }));
            var leaves = await ParallelProcessingHelper.ProcessTasksInParallel(leafTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
            rawQuantiles = MeinshausenQuantiles(leaves, targets, order, input.Rows, quantile);
        }

        return rawQuantiles.Length == 0
            ? new Vector<T>(0)
            : new Vector<double>(rawQuantiles).AsTensor().Cast<T>().ToVector();
    }

    /// <summary>
    /// Zero-list CSR fast path for hard-tree Meinshausen quantiles: avoids per-row List allocations and per-tree train-leaf copies.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Flat CSR leaf co-membership sweep over integer leaf ids followed by a cumulative quantile scan.")]
    private static double[] MeinshausenQuantilesHard(
        int[] trainLeaves, int observations, List<(int[] Input, int Leaves)> hardLeaves, double[] targets, int[] order,
        int rows, double quantile)
    {
        int n = targets.Length;
        int treeCount = hardLeaves.Count;
        double invTreeCount = 1.0 / treeCount;

        // Build flat CSR (offsets + members) per tree instead of List<int>[] per tree.
        var leafOffsets = new int[treeCount][];
        var leafMembers = new int[treeCount][];
        for (int t = 0; t < treeCount; t++)
        {
            int numLeaves = hardLeaves[t].Leaves;
            var offsets = new int[numLeaves + 1];
            int baseIdx = t * observations;
            for (int i = 0; i < observations; i++)
            {
                int leaf = trainLeaves[baseIdx + i];
                if (leaf >= 0) offsets[leaf + 1]++;
            }
            for (int l = 0; l < numLeaves; l++) offsets[l + 1] += offsets[l];

            var members = new int[offsets[numLeaves]];
            var cursor = new int[numLeaves];
            Array.Copy(offsets, cursor, numLeaves);
            for (int i = 0; i < observations; i++)
            {
                int leaf = trainLeaves[baseIdx + i];
                if (leaf >= 0) members[cursor[leaf]++] = i;
            }
            leafOffsets[t] = offsets;
            leafMembers[t] = members;
        }

        var result = new double[rows];
        var weights = new double[n];
        double lastTarget = targets[order[n - 1]];
        for (int row = 0; row < rows; row++)
        {
            Array.Clear(weights, 0, n);
            for (int t = 0; t < treeCount; t++)
            {
                int leaf = hardLeaves[t].Input[row];
                if (leaf < 0) continue;
                var offsets = leafOffsets[t];
                int start = offsets[leaf];
                int end = offsets[leaf + 1];
                int count = end - start;
                if (count == 0) continue;
                double share = invTreeCount / count;
                var members = leafMembers[t];
                for (int k = start; k < end; k++)
                {
                    weights[members[k]] += share;
                }
            }

            double cumulative = 0.0;
            double value = lastTarget;
            for (int j = 0; j < n; j++)
            {
                int idx = order[j];
                cumulative += weights[idx];
                if (cumulative >= quantile)
                {
                    value = targets[idx];
                    break;
                }
            }

            result[row] = value;
        }

        return result;
    }

    /// <summary>
    /// The alpha-quantile of Meinshausen's weighted conditional distribution for every input row.
    /// </summary>
    /// <param name="leaves">
    /// Per tree: the leaf of every training observation, the weighted leaves of every input row (one leaf of weight 1
    /// for a hard tree), and the leaf count.
    /// </param>
    /// <param name="targets">The training targets.</param>
    /// <param name="order">The training observations in ascending target order (stable).</param>
    /// <param name="rows">The number of input rows.</param>
    /// <param name="quantile">The quantile level alpha.</param>
    /// <returns>Per row, the smallest training target y with <c>F(y | x) &gt;= alpha</c>.</returns>
    [AiDotNet.Attributes.ScalarKernel("Per row and tree, a leaf co-membership count over integer leaf ids followed by a cumulative sweep that stops at the quantile; the leaf lookups are gathers over ints with no tensor form.")]
    private static double[] MeinshausenQuantiles(
        List<(int[] Train, List<(int Leaf, double Weight)>[] Input, int Leaves)> leaves, double[] targets, int[] order,
        int rows, double quantile)
    {
        int n = targets.Length;
        int treeCount = leaves.Count;

        // Per tree and leaf, the training observations in it (ascending index, as the hard sweep visited them).
        var members = leaves.Select(tree =>
        {
            var lists = new List<int>[tree.Leaves];
            for (int leaf = 0; leaf < lists.Length; leaf++) lists[leaf] = new List<int>();
            for (int i = 0; i < tree.Train.Length; i++)
            {
                int leaf = tree.Train[i];
                if (leaf >= 0) lists[leaf].Add(i);
            }

            return lists;
        }).ToArray();

        var result = new double[rows];
        var weights = new double[n];
        for (int row = 0; row < rows; row++)
        {
            Array.Clear(weights, 0, n);
            for (int t = 0; t < treeCount; t++)
            {
                foreach (var (leaf, gate) in leaves[t].Input[row])
                {
                    var inLeaf = leaf < 0 ? null : members[t][leaf];
                    if (inLeaf is null || inLeaf.Count == 0) continue;
                    double share = gate / (treeCount * (double)inLeaf.Count);
                    foreach (int i in inLeaf)
                    {
                        weights[i] += share;
                    }
                }
            }

            // inf{y : F(y | x) >= alpha}: sweep the targets in ascending order, accumulating their weights.
            double cumulative = 0.0;
            double value = targets[order[n - 1]];
            foreach (int i in order)
            {
                cumulative += weights[i];
                if (cumulative >= quantile)
                {
                    value = targets[i];
                    break;
                }
            }

            result[row] = value;
        }

        return result;
    }

    /// <summary>
    /// Asynchronously makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A task that represents the asynchronous prediction operation, containing a vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts the median (0.5 quantile) of the conditional distribution for each input example.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> After training, this method is used to make predictions on new data. By default, it predicts the median
    /// value (the middle of the distribution), which is often a good central estimate. If you need a different
    /// percentile, you can use the PredictQuantileAsync method instead.
    /// </para>
    /// </remarks>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        // For standard prediction, we'll use the median (0.5 quantile)
        return await PredictQuantileAsync(input, 0.5).ConfigureAwait(false);
    }

    /// <summary>
    /// Draws the row indices of one bootstrap sample (with replacement) from the forest's generator.
    /// </summary>
    /// <param name="numSamples">The number of training rows.</param>
    /// <returns>The sampled row indices.</returns>
    private int[] GetBootstrapSampleIndices(int numSamples)
    {
        var indices = new int[numSamples];
        for (int i = 0; i < numSamples; i++)
        {
            indices[i] = _random.Next(numSamples);
        }

        return indices;
    }

    /// <summary>
    /// Asynchronously calculates the importance of each feature in the model.
    /// </summary>
    /// <param name="numFeatures">The number of features in the input data.</param>
    /// <returns>A task that represents the asynchronous calculation operation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates feature importances by averaging the importances across all trees in the forest.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Feature importance tells you which input variables have the most influence on the predictions.
    /// In Quantile Regression Forests, this is calculated by averaging the feature importances from all
    /// the individual trees. Higher values indicate more important features.
    /// </para>
    /// </remarks>
    protected override async Task CalculateFeatureImportancesAsync(int numFeatures)
    {
        var importanceTasks = _trees.Select(tree => new Func<Vector<T>>(() => tree.FeatureImportances));
        var allImportances = await ParallelProcessingHelper.ProcessTasksInParallel(importanceTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);

        // Sum the trees in order; a tree with fewer importances contributes zero past its length.
        var total = Engine.FillZero<T>(numFeatures);
        foreach (var imp in allImportances)
        {
            int shared = Math.Min(imp.Length, numFeatures);
            var padded = shared == numFeatures
                ? imp.GetSubVector(0, numFeatures)
                : Vector<T>.Concatenate(imp.GetSubVector(0, shared), Engine.FillZero<T>(numFeatures - shared));
            total = Engine.Add(total, padded);
        }

        FeatureImportances = Engine.Divide(total, NumOps.FromDouble(_trees.Count));
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, number of trees, maximum depth,
    /// and feature importances.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Model metadata provides information about the model itself, rather than the predictions it makes.
    /// This includes details about how the model is configured (like how many trees it uses and how deep they are)
    /// and information about the importance of different features. This can help you understand which input
    /// variables are most influential in making predictions.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfTrees", _trees.Count },
                { "MaxDepth", _options.MaxDepth }
            }
        };

        // Add feature importances to AdditionalInfo if available
        if (FeatureImportances != null && FeatureImportances.Length > 0)
        {
            metadata.AdditionalInfo["FeatureImportances"] = FeatureImportances.ToList();
        }

        return metadata;
    }
}
