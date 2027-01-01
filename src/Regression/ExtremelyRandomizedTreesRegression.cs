using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements an Extremely Randomized Trees regression model, which is an ensemble method that uses multiple decision trees
/// with additional randomization for improved prediction accuracy and reduced overfitting.
/// </summary>
/// <remarks>
/// <para>
/// Extremely Randomized Trees (also known as Extra Trees) is an ensemble method that builds multiple decision trees
/// and averages their predictions to improve accuracy and reduce overfitting. Unlike Random Forests, which use the best
/// split for each feature, Extra Trees selects random thresholds for each feature and chooses the best among these
/// random thresholds, adding an additional layer of randomization that can further reduce variance.
/// </para>
/// <para><b>For Beginners:</b> This model works like a committee of decision trees that vote on predictions.
/// 
/// While a single decision tree might make mistakes due to its specific structure, 
/// a group of different trees can work together to make more reliable predictions:
/// 
/// - Each tree sees a random subset of the training data
/// - Each tree uses random thresholds for making decisions
/// - The final prediction is the average of all individual tree predictions
/// 
/// The key advantage is that by adding extra randomness in how the trees are built,
/// the model avoids "memorizing" the training data and becomes better at generalizing
/// to new data. This is similar to how asking many different people for their opinion
/// often leads to better decisions than relying on just one person.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Extra Trees regression with additional randomization
/// var options = new ExtremelyRandomizedTreesRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with random split thresholds for extra variance reduction
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ExtremelyRandomizedTreesRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (averages all trees)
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
[ResearchPaper("Extremely randomized trees", "https://doi.org/10.1007/s10994-006-6226-1", Year = 2006, Authors = "Pierre Geurts, Damien Ernst, Louis Wehenkel")]
public partial class ExtremelyRandomizedTreesRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ExtremelyRandomizedTreesRegression()
        : this(new ExtremelyRandomizedTreesRegressionOptions())
    {
    }

    /// <summary>
    /// The configuration options for the Extremely Randomized Trees algorithm.
    /// </summary>
    private readonly ExtremelyRandomizedTreesRegressionOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Collection of individual decision trees that make up the ensemble.
    /// </summary>
    private List<DecisionTreeRegression<T>> _trees;

    /// <summary>
    /// Random number generator that seeds each tree (feature selection and split thresholds).
    /// </summary>
    private Random _random;

    /// <summary>
    /// Gets the number of trees in the ensemble model.
    /// </summary>
    /// <value>
    /// The number of decision trees used in the ensemble.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property returns the number of individual decision trees that make up the Extremely Randomized Trees
    /// ensemble. A larger number of trees typically improves prediction accuracy but increases training and
    /// prediction time.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you how many individual decision trees work together in this model.
    /// 
    /// Think of it as the size of your "committee of experts":
    /// - A small number (10-50): Faster to train but might be less accurate
    /// - A medium number (50-200): Good balance of accuracy and speed
    /// - A large number (200+): More accurate but slower to train and use
    /// 
    /// Unlike a single decision tree model, which has just one tree, ensemble methods like
    /// Extremely Randomized Trees use multiple trees working together to make better predictions.
    /// The final prediction is the average of what all these trees predict.
    /// </para>
    /// </remarks>
    public override int NumberOfTrees => _options.NumberOfTrees;

    /// <summary>Member trees are DecisionTreeRegression built from these options, so they predict as soft trees when
    /// UseSoftTree is set.</summary>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _trees;

    /// <summary>
    /// Gets the maximum depth of the decision trees in the ensemble.
    /// </summary>
    /// <value>
    /// The maximum number of levels in each tree, from the root to the deepest leaf.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property returns the maximum depth of the individual decision trees in the ensemble. This is one of the
    /// most important parameters for controlling the complexity of the model. Deeper trees can capture more complex
    /// patterns but are more prone to overfitting.
    /// </para>
    /// <para><b>For Beginners:</b> This property tells you how many levels of questions each tree in the ensemble can ask.
    /// 
    /// Just like with a single decision tree:
    /// - A smaller MaxDepth (e.g., 3-5): Creates simpler trees that might miss some patterns but are less likely to memorize the training data
    /// - A larger MaxDepth (e.g., 10-20): Creates more complex trees that can capture detailed patterns but might learn noise in the training data
    /// 
    /// One advantage of ensemble methods is that you can often use slightly deeper trees than you would with a single decision tree,
    /// because the averaging of multiple trees helps prevent overfitting.
    /// </para>
    /// </remarks>
    public override int MaxDepth => _options.MaxDepth;

    /// <summary>
    /// Initializes a new instance of the <see cref="ExtremelyRandomizedTreesRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Configuration options for the Extremely Randomized Trees algorithm.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new Extremely Randomized Trees regression model with the specified options.
    /// The options control parameters such as the number of trees, maximum tree depth,
    /// and feature selection.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new Extremely Randomized Trees model.
    /// 
    /// You need to provide:
    /// - options: Controls how the ensemble works (like how many trees to use, how deep each tree can be)
    /// 
    /// Example:
    /// ```csharp
    /// // Create options for an Extra Trees model with 100 trees
    /// var options = new ExtremelyRandomizedTreesRegressionOptions {
    ///     NumberOfTrees = 100,
    ///     MaxDepth = 10
    /// };
    /// 
    /// // Create the model
    /// var extraTrees = new ExtremelyRandomizedTreesRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public ExtremelyRandomizedTreesRegression(ExtremelyRandomizedTreesRegressionOptions options)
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
    /// Asynchronously trains the Extremely Randomized Trees model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <returns>A task representing the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method builds the Extremely Randomized Trees ensemble by training multiple decision trees in parallel.
    /// Each tree is grown on the whole training set (Geurts, Ernst and Wehenkel 2006; no bootstrap), and every
    /// node draws one random threshold per candidate feature and keeps the best of those splits. The level of
    /// parallelism can be controlled through the options.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model how to make predictions using your data.
    /// 
    /// During training:
    /// 1. The model creates multiple decision trees (as specified in NumberOfTrees)
    /// 2. Each tree sees all of your training data; the randomness is in how each split is chosen
    /// 3. Each tree learns independently but with extra randomness in how it makes decisions
    /// 4. The trees are trained in parallel to save time (using multiple CPU cores)
    /// 
    /// The "Async" in the name means this method can run without blocking other operations in your program,
    /// which is especially helpful when training large models that take significant time.
    /// 
    /// Example:
    /// ```csharp
    /// // Train the model
    /// await extraTrees.TrainAsync(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        BuildCancellation.ThrowIfRequested();
        // Every fit starts its own stream from the seed in the options, so one seed always gives the same model.
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        // System.Random is not thread-safe and the trees are grown in parallel: each tree's seed is drawn here, in
        // order, and the tree samples from its own generator. A seeded fit is then the same on every run.
        var treeSeeds = new List<int>(_options.NumberOfTrees);
        for (int i = 0; i < _options.NumberOfTrees; i++) treeSeeds.Add(_random.Next());

        // Convert feature columns and targets once instead of once per tree.
        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);
        for (int r = 0; r < target.Length; r++)
        {
            if (double.IsNaN(target[r]) || double.IsInfinity(target[r]))
            {
                throw new ArgumentException("Training targets must be finite.", nameof(y));
            }
        }
        var allRows = new int[x.Rows];
        for (int r = 0; r < allRows.Length; r++) allRows[r] = r;

        var treeTasks = treeSeeds.Select(treeSeed => new Func<DecisionTreeRegression<T>>(() =>
        {
            BuildCancellation.ThrowIfRequested();
            var treeRandom = RandomHelper.CreateSeededRandom(treeSeed);
            // Extremely randomized trees: random thresholds, grown on the whole training set. This used to grow
            // ordinary best-split trees on bootstrap samples -- a random forest under another name.
            // Every inherited tree option reaches the trees (the split criterion was dropped); a non-default criterion
            // draws its random thresholds in the tree's generic builder.
            var tree = new DecisionTreeRegression<T>(_options.CreateMemberTreeOptions(treeRandom.Next()))
            {
                UseRandomThresholds = true
            };

            tree.TrainOnColumns(columns, target, allRows);
            return tree;
        }));

        _trees = await ParallelProcessingHelper.ProcessTasksInParallel(treeTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);

        // The averaged importances were defined but never computed, so FeatureImportances stayed empty after a fit
        // and nothing recorded how many features the ensemble reads.
        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Asynchronously predicts target values for the provided input features using the trained ensemble model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A task that returns a vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method predicts target values for new input data by averaging the predictions from all decision trees
    /// in the ensemble. Each tree's prediction is computed in parallel, and the results are then averaged to form
    /// the final prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// The prediction process:
    /// 1. Each individual tree in the ensemble makes its own prediction
    /// 2. These predictions happen in parallel to save time
    /// 3. The final prediction is the average of all the individual tree predictions
    /// 
    /// For example, if you're predicting house prices and have 100 trees:
    /// - Tree 1 predicts: $250,000
    /// - Tree 2 predicts: $275,000
    /// - ...
    /// - Tree 100 predicts: $260,000
    /// - Final prediction: Average of all 100 predictions
    /// 
    /// The "Async" in the name means this method returns a Task, allowing your program to do other things
    /// while waiting for predictions to complete.
    /// 
    /// Example:
    /// ```csharp
    /// // Make predictions
    /// var predictions = await extraTrees.PredictAsync(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        // Fast path for hard-split double/float prediction using flat cache-friendly tree arrays.
        if (!UseSoftTree && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && _trees.Count > 0)
        {
            var flatTrees = new DecisionTreeRegression<T>.FlatRegressionTree[_trees.Count];
            bool allFlat = true;
            for (int t = 0; t < _trees.Count; t++)
            {
                if (_trees[t].FeatureImportances.Length > 0 && input.Columns != _trees[t].FeatureImportances.Length) { allFlat = false; break; }
                var flat = _trees[t].Flatten();
                if (flat is null) { allFlat = false; break; }
                flatTrees[t] = flat;
            }

            if (allFlat)
            {
                return await DecisionTreeRegression<T>.FlatRegressionTree.PredictEnsembleAsync(
                    input, flatTrees, 0.0, 1.0 / flatTrees.Length, NumOps)
                    .ConfigureAwait(false);
            }
        }

        // Predict sequentially for deterministic results.
        // Parallel execution can cause floating-point accumulation order differences.
        var predictions = new List<Vector<T>>(_trees.Count);
        foreach (var tree in _trees)
        {
            predictions.Add(await ParallelProcessingHelper.Run(() => tree.Predict(input)).ConfigureAwait(false));
        }

        var engine = AiDotNetEngine.Current;
        var sum = engine.FillZero<T>(input.Rows);
        foreach (var p in predictions)
        {
            sum = engine.Add(sum, p.Length == input.Rows ? p : p.GetSubVector(0, input.Rows));
        }

        return engine.Divide(sum, NumOps.FromDouble(_trees.Count));
    }

    /// <summary>
    /// Calculates the average feature importances across all trees in the ensemble.
    /// </summary>
    /// <param name="numFeatures">The number of features in the model.</param>
    /// <returns>A task representing the asynchronous calculation operation.</returns>
    [AiDotNet.Attributes.ScalarKernel("Averages per-tree feature importances across a small feature vector without per-tree vector allocations.")]
    protected override Task CalculateFeatureImportancesAsync(int numFeatures)
    {
        if (_trees.Count == 0 || numFeatures == 0)
        {
            FeatureImportances = new Vector<T>(numFeatures);
            return Task.CompletedTask;
        }

        var sum = new double[numFeatures];
        for (int t = 0; t < _trees.Count; t++)
        {
            var imp = _trees[t].FeatureImportances;
            int len = Math.Min(numFeatures, imp.Length);
            for (int f = 0; f < len; f++)
            {
                sum[f] += NumOps.ToDouble(imp[f]);
            }
        }

        double invTrees = 1.0 / _trees.Count;
        var result = new T[numFeatures];
        for (int f = 0; f < numFeatures; f++)
        {
            result[f] = NumOps.FromDouble(sum[f] * invTrees);
        }

        FeatureImportances = new Vector<T>(result);
        return Task.CompletedTask;
    }

    /// <summary>
    /// Gets metadata about the Extremely Randomized Trees model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, number of trees, maximum tree depth,
    /// and feature importances if available. This information can be useful for model management, comparison,
    /// and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your Extremely Randomized Trees model.
    /// 
    /// The metadata includes:
    /// - The type of model (Extremely Randomized Trees)
    /// - How many trees are in the ensemble
    /// - Maximum depth of each tree
    /// - How important each feature is for making predictions (if available)
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// - Understanding which features have the biggest impact on predictions
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = extraTrees.GetModelMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// ```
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

    /// <summary>
    /// Returns all features up to the number of features used during training.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices()
    {
        if (_trees.Count > 0)
        {
            // Collect features used across all individual trees
            var active = new HashSet<int>();
            foreach (var tree in _trees)
            {
                foreach (var idx in tree.GetActiveFeatureIndices())
                    active.Add(idx);
            }
            return active;
        }
        return base.GetActiveFeatureIndices();
    }

}
