using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements a Gradient Boosting Regression model, which combines multiple decision trees
/// sequentially to create a powerful ensemble that learns from the errors of previous trees.
/// </summary>
/// <remarks>
/// <para>
/// Gradient Boosting is an ensemble technique that builds decision trees sequentially, with each tree
/// correcting the errors made by the previous trees. The model starts with a simple prediction (typically
/// the mean of the target values) and iteratively adds trees that predict the residuals (errors) of the
/// current ensemble. These predictions are added to the ensemble with a learning rate that controls the
/// contribution of each tree, helping to prevent overfitting.
/// </para>
/// <para><b>For Beginners:</b> Gradient Boosting is like having a team of experts who learn from each other's mistakes.
/// 
/// Imagine you're trying to predict house prices:
/// - You start with a simple guess (the average price of all houses)
/// - You build a decision tree to predict where your guess was wrong
/// - You adjust your prediction a little bit based on this tree
/// - You build another tree to predict where you're still making mistakes
/// - You keep adding trees, each one focusing on fixing the remaining errors
/// 
/// The "gradient" part refers to how it identifies mistakes, and "boosting" means it builds trees 
/// sequentially, with each tree boosting the performance of the ensemble.
/// 
/// This approach is very powerful because:
/// - It learns complex patterns gradually
/// - It focuses its effort on the hard-to-predict cases
/// - It combines many simple models (trees) into a strong predictive model
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a gradient boosting regression model
/// var options = new GradientBoostingRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train the ensemble model sequentially
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GradientBoostingRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Greedy Function Approximation: A Gradient Boosting Machine", "https://doi.org/10.1214/aos/1013203451", Year = 2001, Authors = "Jerome H. Friedman")]
public partial class GradientBoostingRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Collection of decision trees that make up the ensemble.
    /// </summary>
    private List<DecisionTreeRegression<T>> _trees;

    /// <summary>
    /// The initial prediction value, typically the mean of the target values.
    /// </summary>
    private T _initialPrediction;

    /// <summary>
    /// Configuration options for the Gradient Boosting algorithm.
    /// </summary>
    private readonly GradientBoostingRegressionOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Gets the number of trees in the ensemble model.
    /// </summary>
    /// <value>
    /// The number of trees in the ensemble.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property returns the number of decision trees in the Gradient Boosting ensemble. This is an important
    /// characteristic of the model as it represents the number of boosting stages that have been performed.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you how many individual decision trees are in your model.
    /// 
    /// In Gradient Boosting:
    /// - Each tree corrects errors made by all previous trees
    /// - More trees generally means better predictions (up to a point)
    /// - However, too many trees can lead to overfitting
    /// 
    /// Typical gradient boosting models might use anywhere from 50 to 1000 trees, 
    /// depending on the complexity of the problem and the depth of each tree.
    /// </para>
    /// </remarks>
    public override int NumberOfTrees => _trees.Count;

    /// <summary>Member trees are DecisionTreeRegression built from these options, so they predict as soft trees when
    /// UseSoftTree is set.</summary>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _trees;

    /// <summary>
    /// Initializes a new instance of the <see cref="GradientBoostingRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Optional configuration options for the Gradient Boosting algorithm.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Gradient Boosting Regression model with the specified options.
    /// If no options are provided, default values are used.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Gradient Boosting model.
    /// 
    /// When creating a model, you can specify:
    /// - Options: Controls how many trees to build, how complex each tree can be, and how quickly the model learns
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create a Gradient Boosting model with default settings
    /// var gbr = new GradientBoostingRegression&lt;double&gt;();
    /// 
    /// // Create a model with custom options
    /// var options = new GradientBoostingRegressionOptions { 
    ///     NumberOfTrees = 100,
    ///     LearningRate = 0.1,
    ///     MaxDepth = 3
    /// };
    /// var customGbr = new GradientBoostingRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public GradientBoostingRegression(GradientBoostingRegressionOptions? options = null)
        // One options object for this class and its base: two would drift apart when a saved model is loaded.
        : base(options ??= new())
    {
        _options = options;
        _trees = new List<DecisionTreeRegression<T>>();
        _initialPrediction = NumOps.Zero;
    }

    private protected override bool AcceptsMissingFeatures => true;

    private protected override IReadOnlyList<DecisionTreeNode<T>> FittedTrees => RootsOf(_trees);

    private protected override void ReplaceFittedTrees(IReadOnlyList<DecisionTreeNode<T>> roots) => ReplaceRoots(_trees, roots);

    /// <summary>
    /// Asynchronously trains the Gradient Boosting Regression model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <returns>A task representing the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method trains the Gradient Boosting Regression model by first calculating an initial prediction (typically
    /// the mean of the target values), and then sequentially building decision trees that predict the residuals
    /// (errors) of the current ensemble. The trees are built in parallel to improve training efficiency, but the
    /// sequential nature of the algorithm is maintained by updating the residuals after each tree is built.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// The training process works like this:
    /// 1. Start with a simple prediction (the average of all target values)
    /// 2. Calculate how wrong this prediction is for each training example (the "residuals")
    /// 3. Build a decision tree that tries to predict these residuals
    /// 4. Add this tree's predictions (scaled by the learning rate) to the current model
    /// 5. Update the residuals based on the new predictions
    /// 6. Repeat steps 3-5 until you've built the desired number of trees
    /// 
    /// The "Async" in the name means this method can run without blocking other operations in your program,
    /// and it uses parallel processing to build trees more quickly when possible.
    /// 
    /// Example:
    /// ```csharp
    /// // Train the model
    /// await gbr.TrainAsync(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {

        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        if (x.Rows == 0)
        {
            throw new ArgumentException("Training needs at least one row.", nameof(x));
        }

        RestartRandom();
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var residuals = DecisionTreeRegression<T>.ToDoubles(y);
        double mean = residuals.Average();
        T initialPrediction = NumOps.FromDouble(mean);
        double baseline = NumOps.ToDouble(initialPrediction);
        for (int i = 0; i < residuals.Length; i++) residuals[i] -= baseline;

        var trees = new List<DecisionTreeRegression<T>>(_options.NumberOfTrees);
        var allRows = Enumerable.Range(0, x.Rows).ToArray();
        int sampleSize = _options.SubsampleRatio < 1 ? Math.Max(1, (int)(x.Rows * _options.SubsampleRatio)) : x.Rows;

        // Boosting is sequential: each tree fits the residuals the trees before it left.
        for (int treeIndex = 0; treeIndex < _options.NumberOfTrees; treeIndex++)
        {
            BuildCancellation.ThrowIfRequested();
            var tree = new DecisionTreeRegression<T>(_options.CreateMemberTreeOptions(Random.Next()));
            tree.TrainOnColumns(columns, residuals, sampleSize < x.Rows ? DrawRows(allRows, sampleSize) : allRows);
            trees.Add(tree);

            // Every row moves, sampled or not.
            if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            {
                tree.AddPredictionsFromColumns(columns, -_options.LearningRate, residuals);
            }
            else
            {
                var preds = DecisionTreeRegression<T>.ToDoubles(tree.Predict(x));
                for (int i = 0; i < residuals.Length; i++)
                {
                    residuals[i] -= _options.LearningRate * preds[i];
                }
            }
        }

        _initialPrediction = initialPrediction;
        _trees = trees;
        FeatureImportances = new Vector<T>(x.Columns);
        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously predicts target values for the provided input features using the trained Gradient Boosting model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A task that returns a vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts target values for new input data by combining the initial prediction with the
    /// weighted contributions of all trees in the ensemble. The predictions from each tree are scaled by the
    /// learning rate before being added to the ensemble prediction. The method uses parallel processing to
    /// generate tree predictions efficiently.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// The prediction process works like this:
    /// 1. Start with the initial prediction (the average of all target values in the training data)
    /// 2. For each tree in the model:
    ///    - Get the tree's prediction
    ///    - Scale it by the learning rate (to control how much influence each tree has)
    ///    - Add it to the running total
    /// 3. The final prediction is the sum of the initial prediction plus all the scaled tree predictions
    /// 
    /// The "Async" in the name means this method returns a Task, allowing your program to do other things
    /// while waiting for predictions to complete. It also uses parallel processing to get predictions from 
    /// multiple trees simultaneously, making it faster.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = await gbr.PredictAsync(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Each row walks flat tree arrays; double uses zero-copy span, other T falls back to scalar conversion.")]
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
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
                int rows = input.Rows;
                int cols = input.Columns;
                var result = new T[rows];
                double init = NumOps.ToDouble(_initialPrediction);
                double lr = _options.LearningRate;
#if NET7_0_OR_GREATER
                bool isDouble = typeof(T) == typeof(double);
#else
                bool isDouble = false;
#endif
                double[]? rowBuf = isDouble ? null : new double[cols];
                for (int i = 0; i < rows; i++)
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

                    double acc = init;
                    for (int t = 0; t < flatTrees.Length; t++) acc += lr * flatTrees[t].PredictRow(rowSpan);
                    result[i] = NumOps.FromDouble(acc);
                }

                return new Vector<T>(result);
            }
        }

        var predictions = Vector<T>.CreateDefault(input.Rows, _initialPrediction);

        var treePredictions = await ParallelProcessingHelper.ProcessTasksInParallel(
            _trees.Select(tree => ParallelProcessingHelper.Run(() => tree.Predict(input)))).ConfigureAwait(false);

        var engine = AiDotNetEngine.Current;
        var learningRate = NumOps.FromDouble(_options.LearningRate);
        foreach (var treePrediction in treePredictions)
        {
            predictions = engine.Add(predictions, engine.Multiply(treePrediction, learningRate));
        }

        return predictions;
    }

    /// <summary>
    /// Calculates the importance scores for all features used in the model.
    /// </summary>
    /// <param name="featureCount">The number of features in the model.</param>
    /// <returns>A task representing the asynchronous calculation operation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the importance of each feature in the Gradient Boosting model by aggregating
    /// the importance scores across all trees in the ensemble. The importance scores are normalized to sum to 1,
    /// making it easier to compare the relative importance of different features.
    /// </para>
    /// <para><b>For Beginners:</b> This method figures out which input features matter most for predictions.
    /// 
    /// Feature importance helps you understand:
    /// - Which variables have the biggest impact on your predictions
    /// - Which features might be redundant or irrelevant
    /// - What the model is focusing on when making decisions
    /// 
    /// The calculation works by:
    /// 1. Getting the importance scores from each individual tree
    /// 2. Adding up these scores across all trees for each feature
    /// 3. Normalizing the scores so they sum to 1 (making them easier to compare)
    /// 
    /// This information can help you interpret the model and potentially simplify future models
    /// by focusing on the most important features.
    /// </para>
    /// </remarks>
    protected override Task CalculateFeatureImportancesAsync(int featureCount)
    {
        // Friedman's importance: each tree's impurity decreases added up as they are, normalized once at the end.
        // Normalizing every tree first gave the last trees, which fit little but noise, as much say as the first.
        var totals = new double[featureCount];
        foreach (var tree in _trees)
        {
            var decreases = tree.ImpurityDecreases(featureCount);
            for (int f = 0; f < featureCount; f++) totals[f] += decreases[f];
        }

        double sum = totals.Sum();
        if (sum > 0.0) totals = totals.Select(total => total / sum).ToArray();
        FeatureImportances = new Vector<T>(ConversionsHelper.FromDoubles<T>(totals));
        return Task.CompletedTask;
    }

    // A sample without replacement from the model's own generator, so Seed decides it: the first draws of a
    // Fisher-Yates shuffle, put back in row order.
    private int[] DrawRows(int[] allRows, int size)
    {
        var pool = (int[])allRows.Clone();
        for (int i = 0; i < size; i++)
        {
            int j = i + Random.Next(pool.Length - i);
            (pool[i], pool[j]) = (pool[j], pool[i]);
        }

        var rows = new int[size];
        Array.Copy(pool, rows, size);
        Array.Sort(rows);
        return rows;
    }

    /// <summary>
    /// Gets metadata about the Gradient Boosting Regression model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type and configuration options such as
    /// the number of trees, maximum tree depth, learning rate, and subsampling ratio. This information can be
    /// useful for model management, comparison, and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your Gradient Boosting model.
    /// 
    /// The metadata includes:
    /// - The type of model (Gradient Boosting)
    /// - How many trees are in the ensemble
    /// - How deep each tree is allowed to grow
    /// - The learning rate (how quickly the model incorporates new trees)
    /// - Subsampling ratio (what fraction of the data is used for each tree)
    /// - Other configuration settings
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// - Replicating your results
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = gbr.GetModelMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// ```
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
                { "LearningRate", _options.LearningRate },
                { "SubsampleRatio", _options.SubsampleRatio },
                { "MaxFeatures", _options.MaxFeatures }
            }
        };
    }

    /// <inheritdoc/>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        // Aggregate active features from all trees in the ensemble
        var activeFeatures = new HashSet<int>();
        foreach (var tree in _trees)
        {
            foreach (var idx in tree.GetActiveFeatureIndices())
            {
                activeFeatures.Add(idx);
            }
        }
        return activeFeatures;
    }

}
