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
/// Random Forests. However, instead of averaging the predictions, it uses the empirical distribution of the predictions
/// from all trees to estimate quantiles.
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

    /// <summary>
    /// Initializes a new instance of the QuantileRegressionForests class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Quantile Regression Forests model.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with the provided options and sets up the random number generator.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the Quantile Regression Forests model with your specified settings.
    /// The options control things like how many trees to build, how deep each tree can be, and how many
    /// features to consider at each split. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public QuantileRegressionForests(QuantileRegressionForestsOptions options, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options;
        _trees = new List<DecisionTreeRegression<T>>();
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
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
        _trees.Clear();
        var treeTasks = Enumerable.Range(0, _options.NumberOfTrees).Select(_ => new Func<DecisionTreeRegression<T>>(() =>
        {
            var tree = new DecisionTreeRegression<T>(new DecisionTreeOptions
            {
                MaxDepth = _options.MaxDepth,
                MinSamplesSplit = _options.MinSamplesSplit,
                MaxFeatures = _options.MaxFeatures,
                Seed = _random.Next()
            }, Regularization);

            var (sampledX, sampledY) = SampleWithReplacement(x, y);
            tree.Train(sampledX, sampledY);
            return tree;
        }));

        _trees = await ParallelProcessingHelper.ProcessTasksInParallel(treeTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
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
    /// 2. Apply regularization to the input matrix
    /// 3. Get predictions from all trees in parallel
    /// 4. For each input example:
    ///    a. Sort the predictions from all trees
    ///    b. Select the value at the position corresponding to the specified quantile
    /// 5. Apply regularization to the quantile predictions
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

        // Note: Tree-based methods handle regularization through tree structure parameters
        // (MaxDepth, MinSamplesSplit, etc.), not through data transformation
        var predictionTasks = _trees.Select(tree => new Func<Vector<T>>(() => tree.Predict(input)));
        var predictions = await ParallelProcessingHelper.ProcessTasksInParallel(predictionTasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        int treeCount = predictions.Count;
        int index = (int)Math.Floor(quantile * (treeCount - 1));
        if (index < 0 || index >= treeCount)
        {
            throw new ArgumentOutOfRangeException(nameof(index), "The forest has no trees to take a quantile over.");
        }

        // [trees, rows]: sort each row's tree predictions ascending and take the order statistic.
        var stacked = Engine.TensorStack(predictions.Select(p => p.AsTensor()).ToArray(), 0);
        var sorted = Engine.TensorSort(stacked, 0, false).Values;
        return Engine.TensorSelect(sorted, 0, index).ToVector();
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
    /// Creates a bootstrap sample of the training data by sampling with replacement.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <returns>A tuple containing the sampled features matrix and target values vector.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a bootstrap sample by randomly selecting examples from the original data with replacement,
    /// meaning the same example can be selected multiple times.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Bootstrap sampling is a technique where we create a new dataset by randomly selecting examples from the
    /// original dataset, with the possibility of selecting the same example multiple times. This creates slightly
    /// different versions of the data for each tree, which helps the forest capture different aspects of the
    /// relationships in the data and reduces overfitting.
    /// </para>
    /// </remarks>
    private (Matrix<T> sampledX, Vector<T> sampledY) SampleWithReplacement(Matrix<T> x, Vector<T> y)
    {
        var sampledIndices = new List<int>();
        for (int i = 0; i < x.Rows; i++)
        {
            sampledIndices.Add(_random.Next(0, x.Rows));
        }

        var sampledX = RegressionEngineOps2.GatherRows(x, sampledIndices);
        var sampledY = RegressionEngineOps2.Gather(y, sampledIndices);

        return (sampledX, sampledY);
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
