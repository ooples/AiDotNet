using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Random Forest Regression, an ensemble learning method that operates by constructing multiple
/// decision trees during training and outputting the average prediction of the individual trees.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Random Forest Regression combines multiple decision trees to improve prediction accuracy and control overfitting.
/// Each tree is trained on a bootstrap sample of the training data, and at each node, only a random subset of
/// features is considered for splitting. The final prediction is the average of predictions from all trees.
/// </para>
/// <para>
/// The algorithm's key strengths include robustness to outliers, good performance on high-dimensional data,
/// and the ability to capture non-linear relationships without requiring extensive hyperparameter tuning.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Think of Random Forest as a committee of decision trees, where each tree votes on the prediction.
/// By combining many trees, each trained slightly differently, the model becomes more robust and accurate
/// than any single tree. It's like asking multiple experts for their opinion and taking the average.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a random forest regression with ensemble of decision trees
/// var options = new RandomForestRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train the ensemble model
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RandomForestRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (averages predictions from all trees)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Random Forests", "https://doi.org/10.1023/A:1010933404324", Year = 2001, Authors = "Leo Breiman")]
public partial class RandomForestRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public RandomForestRegression()
        : this(new RandomForestRegressionOptions())
    {
    }

    /// <summary>
    /// Configuration options for the Random Forest regression model.
    /// </summary>
    /// <value>
    /// Contains settings like number of trees, maximum depth, minimum samples to split, and maximum features.
    /// </value>
    private RandomForestRegressionOptions _options;

    /// <summary>
    /// The collection of decision trees that make up the forest.
    /// </summary>
    /// <value>
    /// A list of decision tree regression models.
    /// </value>
    private List<DecisionTreeRegression<T>> _trees;

    /// <summary>
    /// Random number generator used for bootstrap sampling and feature selection.
    /// </summary>
    /// <value>
    /// An instance of the Random class.
    /// </value>
    private Random _random;

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    /// <value>
    /// The number of trees specified in the options.
    /// </value>
    public override int NumberOfTrees => _options.NumberOfTrees;

    /// <summary>Member trees are DecisionTreeRegression built from these options, so they predict as soft trees when
    /// UseSoftTree is set.</summary>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _trees;

    /// <summary>
    /// Gets the maximum depth of the trees in the forest.
    /// </summary>
    /// <value>
    /// The maximum depth specified in the options.
    /// </value>
    public override int MaxDepth => _options.MaxDepth;

    /// <summary>
    /// Initializes a new instance of the RandomForestRegression class with the specified options.
    /// </summary>
    /// <param name="options">Configuration options for the Random Forest regression model.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with the provided options and sets up the random number generator.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This constructor sets up the Random Forest model with your specified settings. The options control things
    /// like how many trees to build, how deep each tree can be, and how many features to consider at each split.
    /// </para>
    /// </remarks>
    public RandomForestRegression(RandomForestRegressionOptions options)
        : base(options)
    {
        _options = options;
        _trees = new List<DecisionTreeRegression<T>>();
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
    }

    private protected override bool AcceptsMissingFeatures => true;

    private protected override IReadOnlyList<DecisionTreeNode<T>> FittedTrees => RootsOf(_trees);

    private protected override void ReplaceFittedTrees(IReadOnlyList<DecisionTreeNode<T>> roots) => ReplaceRoots(_trees, roots);

    /// <summary>
    /// Asynchronously trains the Random Forest regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <returns>A task that represents the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method builds multiple decision trees in parallel, each trained on a bootstrap sample of the training data
    /// and considering a random subset of features at each split. The steps are:
    /// 1. Clear any existing trees
    /// 2. Calculate the number of features to consider at each split
    /// 3. For each tree:
    ///    a. Generate a bootstrap sample of the training data
    ///    b. Create a new decision tree with the specified options
    ///    c. Train the tree on the bootstrap sample
    /// 4. Calculate feature importances by averaging across all trees
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Training is the process where the model learns from your data. The algorithm builds multiple decision trees,
    /// each on a slightly different version of your data (created by random sampling with replacement). Each tree
    /// also considers only a random subset of features at each split, which helps to make the trees more diverse.
    /// By building many diverse trees and combining their predictions, the model can capture complex relationships
    /// and provide more robust predictions than a single tree.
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

        var numFeatures = x.Columns;
        var numSamples = x.Rows;

        // Pre-generate seeds for reproducibility (calling _random.Next() in parallel is non-deterministic)
        var seeds = Enumerable.Range(0, _options.NumberOfTrees).Select(_ => _random.Next()).ToArray();
        var bootstrapSamples = Enumerable.Range(0, _options.NumberOfTrees)
            .Select(_ => GetBootstrapSampleIndices(numSamples)).ToArray();

        // The trees train on the forest's own double columns over their bootstrap rows, converted once here: copying a
        // bootstrap matrix per tree and converting it again inside the tree was most of the forest's allocation, and
        // its contention on the allocator most of its stall.
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);

        // Started a limited number at a time: with every tree queued at once a large forest held all threads of the shared
        // pool until it was done, and other work of the same process (a web request) waited behind it.
        var treeTasks = Enumerable.Range(0, _options.NumberOfTrees).Select(i => new Func<DecisionTreeRegression<T>>(() =>
        {
            BuildCancellation.ThrowIfRequested();
            var tree = new DecisionTreeRegression<T>(_options.CreateMemberTreeOptions(seeds[i]));
            tree.TrainOnColumns(columns, target, bootstrapSamples[i]);

            return tree;
        }));

        _trees = await ParallelProcessingHelper.ProcessTasksInParallel(
            treeTasks, Math.Max(1, AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism)).ConfigureAwait(false);

        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A task that represents the asynchronous prediction operation, containing a vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method makes predictions by averaging the predictions from all trees in the forest.
    /// The steps are:
    /// 1. Get predictions from all trees in parallel
    /// 2. Average the predictions for each input example
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// After training, this method is used to make predictions on new data. It gets a prediction from each tree
    /// in the forest and then averages these predictions to produce the final result. This averaging helps to
    /// reduce the variance (randomness) in the predictions, making the model more stable and accurate than
    /// any single decision tree.
    /// </para>
    /// </remarks>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        var result = new T[input.Rows];
        var divisor = NumOps.FromDouble(_trees.Count);
        const int RowsPerBlock = 64;
        int blocks = (input.Rows + RowsPerBlock - 1) / RowsPerBlock;

        // Fast path for hard-split double/float prediction using flat cache-friendly tree arrays.
        if (!UseSoftTree && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _trees.Count > 0)
        {
            var flatTrees = new DecisionTreeRegression<T>.FlatRegressionTree[_trees.Count];
            bool allFlat = true;
            for (int t = 0; t < _trees.Count; t++)
            {
                var flat = _trees[t].Flatten();
                if (flat is null) { allFlat = false; break; }
                flatTrees[t] = flat;
            }

            if (allFlat)
            {
                double invTrees = 1.0 / flatTrees.Length;
                if (blocks > 1 && !ParallelProcessingHelper.RunsOnCallingThread && (long)input.Rows * flatTrees.Length >= ParallelPredictionWork)
                {
                    await Task.Run(() => System.Threading.Tasks.Parallel.For(0, blocks, b =>
                        PredictRowsFlat(input, flatTrees, result, b * RowsPerBlock, Math.Min(input.Rows, (b + 1) * RowsPerBlock), invTrees)))
                        .ConfigureAwait(false);
                }
                else
                {
                    PredictRowsFlat(input, flatTrees, result, 0, input.Rows, invTrees);
                }

                return new Vector<T>(result);
            }
        }

        if (blocks > 1 && !ParallelProcessingHelper.RunsOnCallingThread && (long)input.Rows * _trees.Count >= ParallelPredictionWork)
        {
            await Task.Run(() => System.Threading.Tasks.Parallel.For(0, blocks, b =>
                PredictRows(input, result, b * RowsPerBlock, Math.Min(input.Rows, (b + 1) * RowsPerBlock), divisor)))
                .ConfigureAwait(false);
        }
        else
        {
            PredictRows(input, result, 0, input.Rows, divisor);
        }

        return new Vector<T>(result);
    }

    [AiDotNet.Attributes.ScalarKernel("Each row walks flat tree arrays; double uses zero-copy span, other T falls back to scalar conversion.")]
    private void PredictRowsFlat(
        Matrix<T> input, DecisionTreeRegression<T>.FlatRegressionTree[] trees, T[] result, int start, int end, double invTrees)
    {
        int cols = input.Columns;
#if NET7_0_OR_GREATER
        bool isDouble = typeof(T) == typeof(double);
#else
        bool isDouble = false;
#endif
        double[]? rowBuf = isDouble ? null : new double[cols];
        for (int i = start; i < end; i++)
        {
            ReadOnlySpan<double> rowSpan;
#if NET7_0_OR_GREATER
            if (isDouble)
            {
                var src = input.GetRowReadOnlySpan(i);
                rowSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src)), src.Length);
            }
            else
#endif
            {
                var src = input.GetRowReadOnlySpan(i);
                for (int c = 0; c < cols; c++) rowBuf![c] = NumOps.ToDouble(src[c]);
                rowSpan = rowBuf;
            }

            double sum = 0.0;
            for (int t = 0; t < trees.Length; t++) sum += trees[t].PredictRow(rowSpan);
            result[i] = NumOps.FromDouble(sum * invTrees);
        }
    }

    /// <summary>Rows times trees below which a prediction runs on the calling thread.</summary>
    private const long ParallelPredictionWork = 1 << 16;

    [AiDotNet.Attributes.ScalarKernel("Each row walks every tree, one feature comparison per level; the per-tree outputs are summed in tree order.")]
    private void PredictRows(Matrix<T> input, T[] result, int start, int end, T divisor)
    {
        for (int i = start; i < end; i++)
        {
            var sum = NumOps.Zero;
            foreach (var tree in _trees) sum = NumOps.Add(sum, tree.PredictRowOf(input, i));
            result[i] = NumOps.Divide(sum, divisor);
        }
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, number of trees, maximum depth,
    /// minimum samples to split, maximum features, and feature importances.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Model metadata provides information about the model itself, rather than the predictions it makes.
    /// This includes details about how the model is configured (like how many trees it uses and how deep they are)
    /// and information about the importance of different features. This can help you understand which input
    /// variables are most influential in making predictions.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfTrees", _options.NumberOfTrees },
                { "MaxDepth", _options.MaxDepth },
                { "MinSamplesSplit", _options.MinSamplesSplit },
                { "MaxFeatures", _options.MaxFeatures },
                { "FeatureImportances", FeatureImportances }
            }
        };
    }

    /// <summary>
    /// Generates indices for a bootstrap sample of the training data.
    /// </summary>
    /// <param name="numSamples">The number of samples in the original dataset.</param>
    /// <returns>An array of indices representing the bootstrap sample.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a bootstrap sample by randomly selecting indices with replacement,
    /// meaning the same index can be selected multiple times.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Bootstrap sampling is a technique where we create a new dataset by randomly selecting examples from the
    /// original dataset, with the possibility of selecting the same example multiple times. This creates slightly
    /// different versions of the data for each tree, which helps the forest capture different aspects of the
    /// relationships in the data and reduces overfitting.
    /// </para>
    /// </remarks>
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
    /// This method calculates feature importances by averaging the importances across all trees in the forest
    /// and then normalizing them so they sum to 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Feature importance tells you which input variables have the most influence on the predictions.
    /// In Random Forests, this is calculated by measuring how much each feature reduces the prediction error
    /// when used in the trees. Higher values indicate more important features. The importances are normalized
    /// to sum to 1, so you can interpret them as percentages of total importance.
    /// </para>
    /// </remarks>
    protected override async Task CalculateFeatureImportancesAsync(int numFeatures)
    {
        // Calculate importances in parallel for each tree
        var importanceTasks = _trees.Select(tree => ParallelProcessingHelper.Run(() =>
            new Vector<T>(Enumerable.Range(0, numFeatures).Select(tree.GetFeatureImportance))));

        var allImportances = await ParallelProcessingHelper.ProcessTasksInParallel(importanceTasks).ConfigureAwait(false);

        // Aggregate importances, accumulating the trees in order
        var importances = Engine.FillZero<T>(numFeatures);
        foreach (var treeImportance in allImportances)
        {
            importances = Engine.Add(importances, treeImportance);
        }

        // Normalize importances; with no split anywhere (a constant target) every importance stays 0
        T sum = numFeatures == 0 ? NumOps.Zero : Engine.Sum(importances);
        FeatureImportances = NumOps.GreaterThan(sum, NumOps.Zero) ? Engine.Divide(importances, sum) : importances;
    }

}
