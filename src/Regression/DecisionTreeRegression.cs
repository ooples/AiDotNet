using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a decision tree regression model that predicts continuous values based on input features.
/// </summary>
/// <remarks>
/// <para>
/// Decision tree regression builds a model in the form of a tree structure where each internal node represents a 
/// decision based on a feature, each branch represents an outcome of that decision, and each leaf node 
/// represents a predicted value. The model is trained by recursively splitting the data based on the optimal 
/// feature and threshold that minimizes the prediction error.
/// </para>
/// <para><b>For Beginners:</b> A decision tree regression is like a flowchart that helps predict numerical values.
/// 
/// Think of it like answering a series of yes/no questions to reach a prediction:
/// - "Is the temperature above 75—F?"
/// - "Is the humidity below 50%?"
/// - "Is it a weekend?"
/// 
/// Each question splits the data into two groups, and the tree learns which questions to ask 
/// to make the most accurate predictions. For example, a decision tree might predict house prices 
/// based on features like square footage, number of bedrooms, and neighborhood.
/// 
/// The model is called a "tree" because it resembles an upside-down tree, with a single starting point (root) 
/// that branches out into multiple endpoints (leaves) where the final predictions are made.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a decision tree regression model for predicting continuous values
/// var options = new DecisionTreeOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train the model on the data
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DecisionTreeRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Classification and Regression Trees", "https://doi.org/10.1201/9781315139470")]
public partial class DecisionTreeRegression<T> : DecisionTreeRegressionBase<T>
{
    /// <summary>
    /// The configuration options for the decision tree algorithm.
    /// </summary>
    private readonly DecisionTreeOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Random number generator used for feature selection and other randomized operations.
    /// </summary>
    private readonly Random _random;

    /// <summary>
    /// When true, each node draws ONE threshold per candidate feature uniformly between that feature's minimum and
    /// maximum in the node, and keeps the best of those random splits (the Extra-Trees splitter of Geurts, Ernst and
    /// Wehenkel 2006) instead of searching every boundary. Set by <see cref="ExtremelyRandomizedTreesRegression{T}"/>.
    /// </summary>
    internal bool UseRandomThresholds { get; set; }

    /// <summary>
    /// Vector storing the importance scores for each feature in the model.
    /// </summary>
    private Vector<T> _featureImportances;

    /// <summary>
    /// The regularization strategy applied to the model to prevent overfitting.
    /// </summary>
    private readonly IRegularization<T, Matrix<T>, Vector<T>> _regularization;

    /// <summary>
    /// Gets the number of trees in this model, which is always 1 for a single decision tree.
    /// </summary>
    /// <value>
    /// The number of trees in the model, which is 1 for this implementation.
    /// </value>
    /// <remarks>
    /// <para>
    /// This property returns the number of decision trees used in the model. For the DecisionTreeRegression class, 
    /// this is always 1, as it implements a single decision tree. This property is provided for compatibility with 
    /// ensemble methods that may use multiple trees.
    /// </para>
    /// <para><b>For Beginners:</b> This property simply tells you how many trees are in the model.
    /// 
    /// A single decision tree model (like this one) always returns 1.
    /// 
    /// Other algorithms like Random Forests or Gradient Boosting use multiple trees 
    /// (sometimes hundreds or thousands) to make better predictions, but a basic 
    /// decision tree uses just one tree structure.
    /// </para>
    /// </remarks>
    public override int NumberOfTrees => 1;

    /// <summary>
    /// Initializes a new instance of the <see cref="DecisionTreeRegression{T}"/> class with optional configuration.
    /// </summary>
    /// <param name="options">Optional configuration options for the decision tree algorithm.</param>
    /// <param name="regularization">Optional regularization strategy to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new decision tree regression model with the specified options and regularization strategy.
    /// If no options are provided, default values are used. If no regularization is specified, no regularization is applied.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new decision tree prediction model.
    /// 
    /// When creating a decision tree, you can specify two main things:
    /// - Options: Controls how the tree grows (like its maximum depth or how many samples are needed to split)
    /// - Regularization: Helps prevent the model from becoming too complex and "memorizing" the training data
    /// 
    /// If you don't specify these parameters, the model will use reasonable default settings.
    /// 
    /// Example:
    /// ```csharp
    /// // Create a decision tree with default settings
    /// var tree = new DecisionTreeRegression&lt;double&gt;();
    /// 
    /// // Create a decision tree with custom options
    /// var options = new DecisionTreeOptions { MaxDepth = 5 };
    /// var customTree = new DecisionTreeRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public DecisionTreeRegression(DecisionTreeOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        // The base's options object, so the base's UseSoftTree and SoftTreeTemperature read the same settings.
        _options = Options;
        _regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
        _featureImportances = Vector<T>.Empty();
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Trains the decision tree model using the provided input features and target values.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <remarks>
    /// <para>
    /// This method builds the decision tree model by recursively splitting the data based on features and thresholds
    /// that best reduce the prediction error. Unlike traditional regression models, decision trees do not apply data
    /// regularization transformations. Instead, they control model complexity through structural parameters such as
    /// MaxDepth, MinSamplesSplit, and MinSamplesLeaf. After building the tree, feature importances are calculated.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the decision tree how to make predictions using your data.
    /// 
    /// You provide:
    /// - x: Your input data (features) - like house size, number of bedrooms, location, etc.
    /// - y: The values you want to predict - like house prices
    /// 
    /// The training process:
    /// 1. Looks at your data to find patterns
    /// 2. Decides which features are most useful for predictions
    /// 3. Creates a tree structure with decision rules
    /// 4. Figures out how important each feature is
    /// 
    /// After training, the model is ready to make predictions on new data.
    /// 
    /// Example:
    /// ```csharp
    /// // Create training data
    /// var features = new Matrix&lt;double&gt;(...); // Input features
    /// var targets = new Vector&lt;double&gt;(...);  // Target values
    /// 
    /// // Train the model
    /// decisionTree.Train(features, targets);
    /// ```
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        // Both builders index targets by feature row. A short y would leave the fast builder's copied
        // target array zero-padded, training silently on invented targets; TrainWithWeights already rejects it.
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        // Build the decision tree using the original data
        // Note: Decision tree regularization is handled through tree structure parameters
        // (MaxDepth, MinSamplesSplit, etc.), not through data transformation
        // The default variance-reduction criterion uses an allocation-light index-based builder
        // (no per-node matrix rebuilds or retained sample sets); other criteria use the generic path.
        Root = _options.SplitCriterion == SplitCriterion.VarianceReduction
            ? BuildTreeFast(x, y)
            : BuildTree(x, y, 0);
        CalculateFeatureImportances(x);
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained decision tree model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method traverses the decision tree for each input sample to find the leaf node that corresponds to the sample's features.
    /// The prediction stored in the leaf node is then returned as the predicted value for that sample. Any specified regularization
    /// is applied to both the input data and the predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses your trained model to make predictions on new data.
    /// 
    /// How it works:
    /// 1. For each row of input data, the model starts at the top of the decision tree
    /// 2. At each decision point (node), it checks the value of a specific feature
    /// 3. Based on that value, it follows the appropriate branch
    /// 4. It continues until it reaches a leaf node (endpoint)
    /// 5. The value stored in that leaf node becomes the prediction
    /// 
    /// For example, if predicting house prices:
    /// - "Is square footage > 2000?" If yes, go left; if no, go right
    /// - "Is number of bedrooms > 3?" If yes, go left; if no, go right
    /// - Reach leaf node: Predict price = $350,000
    /// 
    /// Example:
    /// ```csharp
    /// // Create test data
    /// var newFeatures = new Matrix&lt;double&gt;(...);
    /// 
    /// // Make predictions
    /// var predictions = decisionTree.Predict(newFeatures);
    /// ```
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // Walk the tree against the matrix in place. A row copy (input.GetRow) per sample allocated and filled
        // a full feature vector to read the handful of features on one root-to-leaf path; inside a forest's
        // permutation-importance loop that copy was most of the prediction time.
        var predictions = new T[input.Rows];
        for (int i = 0; i < input.Rows; i++)
        {
            predictions[i] = PredictRow(input, i);
        }

        return new Vector<T>(predictions);
    }

    /// <summary>
    /// Gets metadata about the decision tree model and its configuration.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type and configuration options. This information
    /// can be useful for model management, comparison, and documentation purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about your decision tree model.
    /// 
    /// The metadata includes:
    /// - The type of model (Decision Tree)
    /// - Maximum depth of the tree (how many questions it can ask)
    /// - Minimum samples required to split a node (how much data is needed to create a new decision point)
    /// - Maximum features considered at each split (how many features the model looks at when deciding how to split)
    /// 
    /// This information is helpful when:
    /// - Comparing different models
    /// - Documenting your model's configuration
    /// - Troubleshooting model performance
    /// 
    /// Example:
    /// ```csharp
    /// var metadata = decisionTree.GetModelMetadata();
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
                { "MaxDepth", _options.MaxDepth },
                { "MinSamplesSplit", _options.MinSamplesSplit },
                { "MaxFeatures", _options.MaxFeatures }
            }
        };
    }

    /// <summary>
    /// Gets the importance score of a specific feature in the decision tree model.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to get the importance score for.</param>
    /// <returns>The importance score of the specified feature.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained yet.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the feature index is invalid.</exception>
    /// <remarks>
    /// <para>
    /// This method returns the importance score of the specified feature in the trained decision tree model. Feature
    /// importance scores indicate how useful each feature was in building the tree, with higher values indicating 
    /// more important features. The scores are normalized to sum to 1.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you how important each feature is for making predictions.
    /// 
    /// Feature importance:
    /// - Measures how much each feature contributes to the model's predictions
    /// - Higher values mean the feature has more influence on the predictions
    /// - Values range from 0 to 1, and all feature importances sum to 1
    /// 
    /// For example, when predicting house prices:
    /// - Square footage might have importance 0.6 (very important)
    /// - Number of bedrooms might have importance 0.3 (somewhat important)
    /// - Year built might have importance 0.1 (less important)
    /// 
    /// This helps you understand which features matter most for your predictions.
    /// 
    /// Example:
    /// ```csharp
    /// // Get importance of the first feature (index 0)
    /// var importance = decisionTree.GetFeatureImportance(0);
    /// // Result is available in the returned value
    /// ```
    /// </para>
    /// </remarks>
    public T GetFeatureImportance(int featureIndex)
    {
        if (_featureImportances.Length == 0)
        {
            throw new InvalidOperationException("Feature importances are not available. Train the model first.");
        }

        if (featureIndex < 0 || featureIndex >= _featureImportances.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex), "Feature index is out of range.");
        }

        return _featureImportances[featureIndex];
    }

    /// <summary>
    /// Trains the decision tree model using the provided input features, target values, and sample weights.
    /// </summary>
    /// <param name="x">A matrix where each row represents a sample and each column represents a feature.</param>
    /// <param name="y">A vector of target values corresponding to each sample in x.</param>
    /// <param name="sampleWeights">A vector of weights for each sample, indicating their importance during training.</param>
    /// <exception cref="ArgumentException">Thrown when input dimensions don't match.</exception>
    /// <remarks>
    /// <para>
    /// This method builds the decision tree model similar to the Train method, but allows specifying different weights
    /// for each training sample. Samples with higher weights have more influence on the training process, which can be 
    /// useful for handling imbalanced datasets or for boosting algorithms.
    /// </para>
    /// <para><b>For Beginners:</b> This method is similar to the regular Train method, but lets you specify how important each training example is.
    /// 
    /// Sample weights allow you to:
    /// - Give more importance to certain examples during training
    /// - Make the model pay more attention to rare cases
    /// - Balance uneven datasets (where some outcomes are much more common than others)
    /// 
    /// For example, when predicting house prices:
    /// - You might give higher weights to recent sales (more relevant)
    /// - You might give lower weights to unusual properties (potential outliers)
    /// - You might give higher weights to properties similar to the ones you'll make predictions for
    /// 
    /// Example:
    /// ```csharp
    /// // Create training data
    /// var features = new Matrix&lt;double&gt;(...);  // Input features
    /// var targets = new Vector&lt;double&gt;(...);   // Target values
    /// var weights = new Vector&lt;double&gt;(...);   // Sample weights
    /// 
    /// // Train the model with weights
    /// decisionTree.TrainWithWeights(features, targets, weights);
    /// ```
    /// </para>
    /// </remarks>
    public void TrainWithWeights(Matrix<T> x, Vector<T> y, Vector<T> sampleWeights)
    {
        // Validate inputs
        if (x.Rows != y.Length || x.Rows != sampleWeights.Length)
        {
            throw new ArgumentException("Input dimensions mismatch");
        }

        // Initialize the root node
        Root = new DecisionTreeNode<T>();

        // Build the tree recursively
        BuildTreeWithWeights(Root, x, y, sampleWeights, 0);

        // Calculate feature importances
        CalculateFeatureImportances(x);
    }

    /// <summary>
    /// Finds the best feature and threshold to split the data based on weighted samples.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <param name="weights">The sample weights vector.</param>
    /// <param name="featureIndices">The indices of features to consider for splitting.</param>
    /// <returns>A tuple containing the index of the best feature and the best threshold value.</returns>
    private (int featureIndex, T threshold, T score, T nodeWeight) FindBestSplitWithWeights(Matrix<T> x, Vector<T> y, Vector<T> weights, IEnumerable<int> featureIndices)
    {
        int n = y.Length;
        var engine = AiDotNetEngine.Current;

        // Parent totals, computed once. The old path recomputed the parent weighted variance and the
        // total weight (plus re-partitioned the data) for every candidate threshold of every feature
        // at every node — O(n^2)/node, which made AdaBoost (many weighted trees) take minutes.
        var weightedY = engine.Multiply(weights, y);
        T totW = engine.Sum(weights);
        T totWy = engine.Sum(weightedY);
        T totWy2 = engine.DotProduct(weightedY, y);

        // parentTerm = totalWeight * weightedVariance(parent); the split score is
        // parentTerm - (W_L*var_L + W_R*var_R), identical to the previous formulation.
        T parentTerm = WeightedSseFromMoments(totW, totWy, totWy2);

        var candidateFeatures = new List<int>();
        var candidateScores = new List<T>();
        var candidateThresholds = new List<T>();
        foreach (int featureIndex in featureIndices)
        {
            if (n < 2)
            {
                continue;
            }

            // Feature-sorted sweep with running left/right weighted moments for every threshold at once.
            var featureValues = x.GetColumn(featureIndex);
            var sortedIndices = RegressionEngineOps.StableAscendingOrder(featureValues);
            var sortedFeature = RegressionEngineOps.Gather(featureValues, sortedIndices);
            var sortedY = RegressionEngineOps.Gather(y, sortedIndices);
            var sortedW = RegressionEngineOps.Gather(weights, sortedIndices);
            var sortedWy = engine.Multiply(sortedW, sortedY);

            var lW = RegressionEngineOps.SplitPrefixSums(sortedW);
            var lWy = RegressionEngineOps.SplitPrefixSums(sortedWy);
            var lWy2 = RegressionEngineOps.SplitPrefixSums(engine.Multiply(sortedWy, sortedY));
            var rW = engine.Subtract(engine.Fill(n - 1, totW), lW);
            var rWy = engine.Subtract(engine.Fill(n - 1, totWy), lWy);
            var rWy2 = engine.Subtract(engine.Fill(n - 1, totWy2), lWy2);

            var childrenTerm = engine.Add(
                RegressionEngineOps.WeightedSseFromMoments(lW, lWy, lWy2),
                RegressionEngineOps.WeightedSseFromMoments(rW, rWy, rWy2));
            var scores = engine.Subtract(engine.Fill(n - 1, parentTerm), childrenTerm);

            // No valid threshold between two equal feature values (sorted ascending).
            var (index, score, threshold) = RegressionEngineOps.BestSortedSplit(
                scores, RegressionEngineOps.AdjacentIncreaseMask(sortedFeature), null, sortedFeature);
            if (index >= 0)
            {
                candidateFeatures.Add(featureIndex);
                candidateScores.Add(score);
                candidateThresholds.Add(threshold);
            }
        }

        if (candidateFeatures.Count == 0)
        {
            return (-1, NumOps.Zero, NumOps.Zero, totW);
        }

        // The first feature with the largest score wins (strictly-greater sweep order).
        int best = RegressionEngineOps.ArgMaxFirst(candidateScores);
        return (candidateFeatures[best], candidateThresholds[best], candidateScores[best], totW);
    }

    /// <summary>
    /// Weighted sum of squared deviations of a group from its running moments:
    /// Σw·y² − (Σw·y)²/Σw, which equals (group weight) × (group weighted variance). Used by the
    /// weighted split search so each candidate threshold is O(1) with no data re-partitioning.
    /// </summary>
    private T WeightedSseFromMoments(T sumW, T sumWy, T sumWy2)
    {
        if (!NumOps.GreaterThan(sumW, NumOps.Zero))
        {
            return NumOps.Zero;
        }

        return NumOps.Subtract(sumWy2, NumOps.Divide(NumOps.Multiply(sumWy, sumWy), sumW));
    }

    /// <summary>
    /// Calculates the weighted variance reduction for a set of target values and weights.
    /// </summary>
    /// <param name="y">The target vector.</param>
    /// <param name="weights">The sample weights vector.</param>
    /// <returns>The weighted variance reduction value.</returns>
    private T CalculateWeightedVarianceReduction(Vector<T> y, Vector<T> weights)
    {
        T totalWeight = weights.Sum();
        // Protect against division by zero
        if (NumOps.Equals(totalWeight, NumOps.Zero))
        {
            return NumOps.Zero;
        }
        T weightedMean = NumOps.Divide(y.DotProduct(weights), totalWeight);
        var engine = AiDotNetEngine.Current;
        var diff = engine.Subtract(y, engine.Fill(y.Length, weightedMean));
        T weightedVariance = engine.DotProduct(weights, engine.Multiply(diff, diff));

        weightedVariance = NumOps.Divide(weightedVariance, totalWeight);
        return weightedVariance;
    }

    /// <summary>
    /// Builds a decision tree using weighted samples.
    /// </summary>
    /// <param name="node">The current node to build from.</param>
    /// <param name="x">The feature matrix for samples in this node.</param>
    /// <param name="y">The target vector for samples in this node.</param>
    /// <param name="weights">The sample weights vector for samples in this node.</param>
    /// <param name="depth">The current depth in the tree.</param>
    // The size of the training set the current fit started from, by the builder that is not index-based: the total
    // sample weight (weighted fit) and the row count (non-variance criteria). Set at the root of each fit.
    private double _trainingWeight;
    private int _trainingRows;

    // Var(parent) - (n_L Var(left) + n_R Var(right)) / n, for a split given as two index lists.
    private static double VarianceDecrease(double[] y, List<int> left, List<int> right)
    {
        static (double Sum, double SumSquares) Moments(double[] values, List<int> indices)
        {
            double sum = 0.0, squares = 0.0;
            foreach (int index in indices)
            {
                sum += values[index];
                squares += values[index] * values[index];
            }

            return (sum, squares);
        }

        int n = left.Count + right.Count;
        if (left.Count == 0 || right.Count == 0)
        {
            return 0.0;
        }

        var (leftSum, leftSquares) = Moments(y, left);
        var (rightSum, rightSquares) = Moments(y, right);
        double total = leftSum + rightSum;
        double parent = (leftSquares + rightSquares) / n - total / n * (total / n);
        double leftVariance = leftSquares / left.Count - leftSum / left.Count * (leftSum / left.Count);
        double rightVariance = rightSquares / right.Count - rightSum / right.Count * (rightSum / right.Count);
        return parent - ((double)left.Count / n * leftVariance + (double)right.Count / n * rightVariance);
    }

    /// <summary>
    /// The drop in node impurity from a split, in the units of the configured split criterion (scikit-learn's
    /// min_impurity_decrease): variance for the squared-error criteria, mean absolute deviation from the median for
    /// <see cref="SplitCriterion.MeanAbsoluteError"/>.
    /// </summary>
    private double ImpurityDecrease(double[] y, List<int> left, List<int> right)
    {
        if (_options.SplitCriterion != SplitCriterion.MeanAbsoluteError)
        {
            return VarianceDecrease(y, left, right);
        }

        int n = left.Count + right.Count;
        if (left.Count == 0 || right.Count == 0)
        {
            return 0.0;
        }

        var all = new List<int>(n);
        all.AddRange(left);
        all.AddRange(right);
        return AbsoluteDeviation(y, all) / n
            - ((double)left.Count / n * (AbsoluteDeviation(y, left) / left.Count)
               + (double)right.Count / n * (AbsoluteDeviation(y, right) / right.Count));
    }

    /// <summary>The sum of |y - median| over the rows (scikit-learn's absolute_error impurity times the count).</summary>
    private static double AbsoluteDeviation(double[] y, List<int> rows)
    {
        var values = new double[rows.Count];
        for (int i = 0; i < rows.Count; i++) values[i] = y[rows[i]];
        Array.Sort(values);
        int m = values.Length / 2;
        double median = values.Length % 2 == 1 ? values[m] : 0.5 * (values[m - 1] + values[m]);
        double total = 0.0;
        foreach (double v in values) total += Math.Abs(v - median);
        return total;
    }

    private void BuildTreeWithWeights(DecisionTreeNode<T> node, Matrix<T> x, Vector<T> y, Vector<T> weights, int depth)
    {
        if (depth >= Options.MaxDepth || x.Rows < Options.MinSamplesSplit)
        {
            // Create a leaf node
            node.IsLeaf = true;
            node.Prediction = CalculateWeightedLeafValue(y, weights);
            return;
        }

        int featuresToConsider = (int)Math.Min(x.Columns, Math.Max(1, Options.MaxFeatures * x.Columns));
        var featureIndices = Enumerable.Range(0, x.Columns).OrderBy(_ => _random.Next()).Take(featuresToConsider);

        // Find the best split
        var (featureIndex, threshold, score, nodeWeight) = FindBestSplitWithWeights(x, y, weights, featureIndices);

        if (featureIndex == -1)
        {
            // No valid split found, create a leaf node
            node.IsLeaf = true;
            node.Prediction = CalculateWeightedLeafValue(y, weights);
            return;
        }

        // The same gate the unweighted builder applies. The score is the node's weight times its drop in weighted
        // variance, so over the training weight it is the decrease weighted by the node's share of the data.
        if (_options.MinImpurityDecrease > 0.0)
        {
            if (depth == 0) _trainingWeight = NumOps.ToDouble(nodeWeight);
            double weightedDecrease = _trainingWeight > 0.0 ? NumOps.ToDouble(score) / _trainingWeight : 0.0;
            if (weightedDecrease < _options.MinImpurityDecrease)
            {
                node.IsLeaf = true;
                node.Prediction = CalculateWeightedLeafValue(y, weights);
                return;
            }
        }

        // Split the data
        var (leftIndices, rightIndices) = SplitDataWithWeights(x, y, weights, featureIndex, threshold);

        if (leftIndices.Count == 0 || rightIndices.Count == 0)
        {
            // If split results in empty node, create a leaf
            node.IsLeaf = true;
            node.Prediction = CalculateWeightedLeafValue(y, weights);
            return;
        }

        // Create child nodes and continue building the tree
        node.IsLeaf = false;
        node.FeatureIndex = featureIndex;
        node.SplitValue = threshold;  // Use SplitValue since PredictRow uses SplitValue
        node.Threshold = threshold;
        node.Left = new DecisionTreeNode<T>();
        node.Right = new DecisionTreeNode<T>();

        BuildTreeWithWeights(node.Left, x.GetRows(leftIndices), y.GetElements(leftIndices), weights.GetElements(leftIndices), depth + 1);
        BuildTreeWithWeights(node.Right, x.GetRows(rightIndices), y.GetElements(rightIndices), weights.GetElements(rightIndices), depth + 1);
    }

    /// <summary>
    /// Splits the data into left and right subsets based on a feature and threshold.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <param name="weights">The sample weights vector.</param>
    /// <param name="featureIndex">The index of the feature to split on.</param>
    /// <param name="threshold">The threshold value to split on.</param>
    /// <returns>Two lists containing the indices of samples that go to the left and right child nodes.</returns>
    private (List<int> leftIndices, List<int> rightIndices) SplitDataWithWeights(Matrix<T> x, Vector<T> y, Vector<T> weights, int featureIndex, T threshold)
    {
        var (leftIndices, rightIndices) = RegressionEngineOps.PartitionByThreshold(x.GetColumn(featureIndex), threshold);

        return (leftIndices.ToList(), rightIndices.ToList());
    }

    /// <summary>
    /// Calculates the weighted prediction value for a leaf node.
    /// </summary>
    /// <param name="y">The target vector for samples in this leaf.</param>
    /// <param name="weights">The sample weights vector for samples in this leaf.</param>
    /// <returns>The weighted average of target values, to be used as the leaf's prediction.</returns>
    private T CalculateWeightedLeafValue(Vector<T> y, Vector<T> weights)
    {
        T totalWeight = weights.Sum();
        // Protect against division by zero - if total weight is 0, return mean of y values
        if (NumOps.Equals(totalWeight, NumOps.Zero))
        {
            return StatisticsHelper<T>.CalculateMean(y);
        }
        return NumOps.Divide(y.DotProduct(weights), totalWeight);
    }

    /// <summary>
    /// Builds the decision tree recursively.
    /// </summary>
    /// <param name="x">The feature matrix for samples in this node.</param>
    /// <param name="y">The target vector for samples in this node.</param>
    /// <param name="depth">The current depth in the tree.</param>
    /// <returns>The root node of the built decision tree.</returns>
    private DecisionTreeNode<T>? BuildTree(Matrix<T> x, Vector<T> y, int depth)
    {
        if (depth >= _options.MaxDepth || x.Rows < _options.MinSamplesSplit)
        {
            return new DecisionTreeNode<T>
            {
                IsLeaf = true,
                Prediction = StatisticsHelper<T>.CalculateMean(y)
            };
        }

        int bestFeatureIndex = -1;
        T bestSplitValue = NumOps.Zero;
        T bestThreshold = NumOps.Zero;

        int featuresToConsider = (int)Math.Min(x.Columns, Math.Max(1, _options.MaxFeatures * x.Columns));
        var featureIndices = Enumerable.Range(0, x.Columns).OrderBy(_ => _random.Next()).Take(featuresToConsider).ToList();

        // Generic per-criterion path (variance reduction uses the faster index-based BuildTreeFast,
        // dispatched in Train; this path serves the other split criteria).
        var candidateFeatures = new List<int>();
        var candidateValues = new List<T>();
        var candidateLowerValues = new List<T>();
        var candidateIsRandom = new List<bool>();
        var candidateScores = new List<T>();
        int minLeaf = Math.Max(1, _options.MinSamplesLeaf);
        foreach (int featureIndex in featureIndices)
        {
            var featureValues = x.GetColumn(featureIndex);
            var uniqueValues = featureValues.Distinct().OrderBy(v => v).ToList();

            if (UseRandomThresholds)
            {
                // Extremely randomized trees: one threshold drawn uniformly between the node's minimum and maximum of
                // the feature, as the variance-reduction builder's FindBestRandomSplit does, scored by this criterion.
                // The bounds come from the observed (non-NaN) values; rows with a missing value still go right.
                var randomSplit = DrawRandomThreshold(featureValues, out bool hasRange);
                if (!hasRange) continue;
                var (randomLeft, randomRight) = PartitionStrictlyBelow(featureValues, randomSplit);
                if (randomLeft.Count < minLeaf || randomRight.Count < minLeaf) continue;

                candidateFeatures.Add(featureIndex);
                candidateValues.Add(randomSplit);
                candidateLowerValues.Add(randomSplit);
                candidateIsRandom.Add(true);
                candidateScores.Add(StatisticsHelper<T>.CalculateSplitScore(y, randomLeft, randomRight, _options.SplitCriterion));
                continue;
            }

            for (int u = 1; u < uniqueValues.Count; u++)
            {
                var splitValue = uniqueValues[u];
                var (leftIndices, rightIndices) = PartitionStrictlyBelow(featureValues, splitValue);

                // MinSamplesLeaf applies to every split criterion, as in the variance-reduction builder.
                if (leftIndices.Count < minLeaf || rightIndices.Count < minLeaf) continue;

                candidateFeatures.Add(featureIndex);
                candidateValues.Add(splitValue);
                candidateLowerValues.Add(uniqueValues[u - 1]);
                candidateIsRandom.Add(false);
                candidateScores.Add(StatisticsHelper<T>.CalculateSplitScore(y, leftIndices, rightIndices, _options.SplitCriterion));
            }
        }

        // The first candidate with the largest (non-NaN) score wins, as in the sequential sweep.
        var (bestCandidate, _) = RegressionEngineOps.MaskedArgMaxFirst(new Vector<T>(candidateScores), null, null);
        if (bestCandidate >= 0 && NumOps.GreaterThan(candidateScores[bestCandidate], NumOps.MinValue))
        {
            bestFeatureIndex = candidateFeatures[bestCandidate];
            bestSplitValue = candidateValues[bestCandidate];
            bestThreshold = candidateIsRandom[bestCandidate]
                ? bestSplitValue
                : NumOps.FromDouble(SplitBetween(
                    NumOps.ToDouble(candidateLowerValues[bestCandidate]), NumOps.ToDouble(bestSplitValue)));
        }

        if (bestFeatureIndex == -1)
        {
            return new DecisionTreeNode<T>
            {
                IsLeaf = true,
                Prediction = StatisticsHelper<T>.CalculateMean(y)
            };
        }

        var (bestLeft, bestRight) = PartitionStrictlyBelow(x.GetColumn(bestFeatureIndex), bestSplitValue);

        // The same gate the variance-reduction builder applies, for every other split criterion: the drop in the
        // criterion's impurity for the chosen split, weighted by the share of the training rows that reach this node.
        if (_options.MinImpurityDecrease > 0.0)
        {
            if (depth == 0) _trainingRows = x.Rows;
            double decrease = ImpurityDecrease(Tensor<T>.FromVector(y).Contiguous().Cast<double>().ToArray(), bestLeft, bestRight);
            if (_trainingRows > 0 && (double)x.Rows / _trainingRows * decrease < _options.MinImpurityDecrease)
            {
                return new DecisionTreeNode<T>
                {
                    IsLeaf = true,
                    Prediction = StatisticsHelper<T>.CalculateMean(y)
                };
            }
        }

        var node = new DecisionTreeNode<T>
        {
            FeatureIndex = bestFeatureIndex,
            SplitValue = bestThreshold,
            IsLeaf = false, // Mark as internal node - required since default is true
            Left = BuildTree(x.GetRows(bestLeft), RegressionEngineOps.Gather(y, bestLeft.ToArray()), depth + 1),
            Right = BuildTree(x.GetRows(bestRight), RegressionEngineOps.Gather(y, bestRight.ToArray()), depth + 1),
            LeftSampleCount = bestLeft.Count,
            RightSampleCount = bestRight.Count,
            Samples = [.. x.GetRows().Zip(y, (row, target) => new Sample<T>(row, target))]
        };

        return node;
    }

    /// <summary>
    /// A threshold drawn uniformly between the smallest and largest observed (non-NaN) value of the feature at this
    /// node; <paramref name="hasRange"/> is false when fewer than two distinct observed values exist.
    /// </summary>
    private T DrawRandomThreshold(Vector<T> featureValues, out bool hasRange)
    {
        double low = double.PositiveInfinity, high = double.NegativeInfinity;
        foreach (double v in featureValues.AsTensor().Contiguous().Cast<double>().ToArray())
        {
            if (double.IsNaN(v)) continue;
            if (v < low) low = v;
            if (v > high) high = v;
        }

        hasRange = low < high;
        return hasRange ? NumOps.FromDouble(low + (_random.NextDouble() * (high - low))) : NumOps.Zero;
    }

    /// <summary>
    /// Splits sample positions into those with <c>values[i] &lt; splitValue</c> (left) and the rest,
    /// NaN included (right), both in ascending order.
    /// </summary>
    private static (List<int> Left, List<int> Right) PartitionStrictlyBelow(Vector<T> values, T splitValue)
    {
        if (values.Length == 0)
        {
            return (new List<int>(), new List<int>());
        }

        var engine = AiDotNetEngine.Current;
        var leftMask = engine.TensorLessThan(Tensor<T>.FromVector(values), splitValue);
        var rightMask = engine.ScalarMinusTensor(MathHelper.GetNumericOperations<T>().One, leftMask);
        return (RegressionEngineOps.NonzeroIndices(leftMask).ToList(), RegressionEngineOps.NonzeroIndices(rightMask).ToList());
    }

    /// <summary>
    /// Allocation-light variance-reduction tree builder. Extracts each feature column and the target
    /// once into native double arrays, then recurses over row-index subsets — no per-node matrix
    /// rebuilds and no retained per-node sample sets (the previous path stored all samples at every
    /// node). Feature importance / impurity is recorded on each node as it is built.
    /// </summary>
    private DecisionTreeNode<T> BuildTreeFast(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        if (n == 0)
        {
            return new DecisionTreeNode<T> { IsLeaf = true, Prediction = NumOps.Zero };
        }

        var indices = new int[n];
        for (int i = 0; i < n; i++) indices[i] = i;

        return BuildFromColumns(ToColumns(x), ToDoubles(y), indices);
    }

    /// <summary>
    /// The matrix as feature-major doubles, <c>columns[f][row]</c>, in one pass over its rows. The previous copy
    /// called Convert.ToDouble on a generic T, which binds to the object overload and boxes every element, and
    /// GetColumn allocated a vector per feature: in a 100-tree forest over 300 features that copy cost twice
    /// the split search.
    /// </summary>
    internal static double[][] ToColumns(Matrix<T> x)
    {
        int n = x.Rows;
        int numFeatures = x.Columns;
        var columns = new double[numFeatures][];
        for (int f = 0; f < numFeatures; f++) columns[f] = NewDoubles(n);
        var row = new double[numFeatures];
        for (int i = 0; i < n; i++)
        {
            CopyToDouble(x.GetRowReadOnlySpan(i), row);
            for (int f = 0; f < numFeatures; f++) columns[f][i] = row[f];
        }

        return columns;
    }

    /// <summary>A double array the caller fills completely, so it need not be zeroed where the runtime allows that.</summary>
    private static double[] NewDoubles(int length)
    {
#if NET5_0_OR_GREATER
        return GC.AllocateUninitializedArray<double>(length);
#else
        return new double[length];
#endif
    }

    /// <summary>The vector as doubles.</summary>
    internal static double[] ToDoubles(Vector<T> y)
    {
        var values = NewDoubles(y.Length);
        CopyToDouble(y.AsTensor().Data.Span, values);
        return values;
    }

    /// <summary>
    /// Trains on feature columns that are already doubles, over the rows <paramref name="rows"/>, which may
    /// repeat (a bootstrap sample). A forest converts its matrix once and hands every tree its own row
    /// indices, rather than copying a bootstrap matrix per tree and converting that again. The tree is the
    /// one <see cref="Train"/> grows on the matrix of those rows: the split search sees the same keys in the
    /// same order, so it makes the same comparisons and sums in the same order.
    /// </summary>
    /// <param name="columns">Feature-major values, <c>columns[f][row]</c>.</param>
    /// <param name="target">The target of every row.</param>
    /// <param name="rows">The training rows; not modified.</param>
    internal void TrainOnColumns(double[][] columns, double[] target, int[] rows)
    {
        if (_options.SplitCriterion != SplitCriterion.VarianceReduction)
            throw new InvalidOperationException("Column training implements the variance-reduction criterion only.");
        foreach (var column in columns)
        {
            if (column.Length != target.Length)
                throw new ArgumentException(
                    $"Target count ({target.Length}) must match every column's row count ({column.Length}).", nameof(target));
        }

        foreach (int row in rows)
        {
            if ((uint)row >= (uint)target.Length)
                throw new ArgumentOutOfRangeException(nameof(rows), $"Row {row} is outside the {target.Length} training rows.");
        }

        Root = rows.Length == 0
            ? new DecisionTreeNode<T> { IsLeaf = true, Prediction = NumOps.Zero }
            : BuildFromColumns(columns, target, (int[])rows.Clone());
        ImportancesFromTree(columns.Length);
    }

    /// <summary>
    /// Grows the tree over <paramref name="indices"/>, which it reorders in place: each node's rows are one
    /// contiguous segment, split by a stable partition into its children's segments. Every buffer the split
    /// search needs is allocated once per tree.
    /// </summary>
    private DecisionTreeNode<T> BuildFromColumns(double[][] columns, double[] yArr, int[] indices)
    {
        var scratch = new SplitScratch(indices.Length, columns.Length);
        return BuildNode(columns, yArr, indices, 0, indices.Length, 0, scratch);
    }

    /// <summary>The per-tree buffers of <see cref="BuildNode"/>.</summary>
    private sealed class SplitScratch(int rows, int features)
    {
        public readonly double[] Keys = new double[rows];
        public readonly int[] Order = new int[rows];
        public readonly int[] Right = new int[rows];
        public readonly long[] FeatureKeys = new long[features];
        public readonly int[] Features = new int[features];
    }

    /// <summary>Copies <paramref name="source"/> into <paramref name="destination"/> as doubles; a block copy for double.</summary>
    [AiDotNet.Attributes.ScalarKernel("Element types other than double have no block conversion to double; double takes the block copy above.")]
    private static void CopyToDouble(ReadOnlySpan<T> source, Span<double> destination)
    {
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(source)), source.Length).CopyTo(destination);
            return;
        }
#endif
        var numOps = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < source.Length; i++) destination[i] = numOps.ToDouble(source[i]);
    }

    /// <summary>The impurity at or below which a node is pure: double machine epsilon, scikit-learn's EPSILON.</summary>
    private const double PureNodeImpurity = 2.220446049250313e-16;

    private DecisionTreeNode<T> BuildNode(
        double[][] columns, double[] yArr, int[] indices, int start, int count, int depth, SplitScratch scratch)
    {
        var rows = new ReadOnlySpan<int>(indices, start, count);
        if (depth >= _options.MaxDepth || count < _options.MinSamplesSplit)
        {
            return MakeLeaf(yArr, rows);
        }

        int numFeatures = columns.Length;
        int featuresToConsider = (int)Math.Min(numFeatures, Math.Max(1, _options.MaxFeatures * numFeatures));
        var features = DrawFeatures(numFeatures, featuresToConsider, scratch);

        var (bestFeature, bestThreshold, reduction, nodeVar) = UseRandomThresholds
            ? FindBestRandomSplit(columns, yArr, rows, features, Math.Max(1, _options.MinSamplesLeaf))
            : FindBestSplitFast(columns, yArr, rows, features, scratch, Math.Max(1, _options.MinSamplesLeaf));
        // A pure node is a leaf, as in scikit-learn's tree builder (impurity <= EPSILON). Without this, a node whose
        // targets are all equal still split on whichever zero-gain boundary came first: a gradient-boosting stage on
        // Iris grew a depth-3 tree where scikit-learn grows one split, and new points were routed by those
        // arbitrary splits.
        if (bestFeature == -1 || nodeVar <= PureNodeImpurity)
        {
            return MakeLeaf(yArr, rows);
        }

        // The decrease is weighted by the share of the training rows that reach this node (scratch is sized to them).
        if (_options.MinImpurityDecrease > 0.0
            && (double)count / scratch.Keys.Length * reduction < _options.MinImpurityDecrease)
        {
            return MakeLeaf(yArr, rows);
        }

        // Stable partition of the segment: rows below the threshold first, each side in its original order.
        var col = columns[bestFeature];
        var segment = new Span<int>(indices, start, count);
        int leftCount = 0, rightCount = 0;
        for (int i = 0; i < count; i++)
        {
            int idx = segment[i];
            if (col[idx] < bestThreshold) segment[leftCount++] = idx; else scratch.Right[rightCount++] = idx;
        }

        // A side is empty only when nothing moved, so the leaf reads the rows in their original order.
        if (leftCount == 0 || rightCount == 0)
        {
            return MakeLeaf(yArr, rows);
        }

        new ReadOnlySpan<int>(scratch.Right, 0, rightCount).CopyTo(segment.Slice(leftCount));
        return new DecisionTreeNode<T>
        {
            FeatureIndex = bestFeature,
            SplitValue = NumOps.FromDouble(bestThreshold),
            IsLeaf = false,
            NodeImportance = NumOps.FromDouble(reduction * count),
            NodeImpurity = NumOps.FromDouble(nodeVar),
            LeftSampleCount = leftCount,
            RightSampleCount = rightCount,
            Left = BuildNode(columns, yArr, indices, start, leftCount, depth + 1, scratch),
            Right = BuildNode(columns, yArr, indices, start + leftCount, rightCount, depth + 1, scratch),
        };
    }

    /// <summary>
    /// The first <paramref name="take"/> features of a random order, drawn exactly as
    /// <c>Enumerable.Range(0, n).OrderBy(_ =&gt; random.Next()).Take(take)</c> draws them: one key per feature,
    /// in feature order, then a stable sort by key, which sorting (key, feature) packed into one long reproduces.
    /// </summary>
    private ReadOnlySpan<int> DrawFeatures(int numFeatures, int take, SplitScratch scratch)
    {
        var keys = scratch.FeatureKeys;
        for (int f = 0; f < numFeatures; f++) keys[f] = ((long)_random.Next() << 32) | (uint)f;
        Array.Sort(keys, 0, numFeatures);
        for (int k = 0; k < take; k++) scratch.Features[k] = (int)(keys[k] & 0xFFFFFFFFL);
        return new ReadOnlySpan<int>(scratch.Features, 0, take);
    }

    private DecisionTreeNode<T> MakeLeaf(double[] yArr, ReadOnlySpan<int> indices)
    {
        int count = indices.Length;
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += yArr[indices[i]];
        double mean = count > 0 ? sum / count : 0.0;
        double sse = 0.0;
        for (int i = 0; i < count; i++) { double d = yArr[indices[i]] - mean; sse += d * d; }
        double variance = count > 0 ? sse / count : 0.0;
        return new DecisionTreeNode<T>
        {
            IsLeaf = true,
            Prediction = NumOps.FromDouble(mean),
            NodeImpurity = NumOps.FromDouble(variance),
        };
    }

    /// <summary>
    /// Index-subset variance-reduction split search in native double: each candidate feature is
    /// sorted once, then a single sweep with running left-partition sums (count, sum y, sum y^2) scores
    /// every threshold in O(1). Returns the best (feature, threshold), its variance reduction, and
    /// the node's population variance. The sort buffers are the tree's, reused at every node.
    /// </summary>
    /// <summary>
    /// The Extra-Trees split: for each candidate feature one threshold drawn uniformly from (min, max) of its values
    /// in the node; the best of those splits by variance reduction. A feature that is constant in the node, or whose
    /// random split leaves a side below <paramref name="minSamplesLeaf"/> rows, offers no candidate.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("One pass per candidate feature over the node's rows, accumulating the two sides of a single random threshold.")]
    private (int featureIndex, double threshold, double reduction, double nodeVariance) FindBestRandomSplit(
        double[][] columns, double[] yArr, ReadOnlySpan<int> indices, ReadOnlySpan<int> featureIndices, int minSamplesLeaf)
    {
        int count = indices.Length;
        double totalSumY = 0.0, totalSumY2 = 0.0;
        for (int i = 0; i < count; i++)
        {
            double yi = yArr[indices[i]];
            totalSumY += yi;
            totalSumY2 += yi * yi;
        }

        double totalMean = totalSumY / count;
        double totalVar = (totalSumY2 / count) - (totalMean * totalMean);
        int bestFeature = -1;
        double bestThreshold = 0.0;
        double bestReduction = double.NegativeInfinity;
        foreach (int f in featureIndices)
        {
            var col = columns[f];
            double min = double.PositiveInfinity, max = double.NegativeInfinity;
            for (int i = 0; i < count; i++)
            {
                double v = col[indices[i]];
                if (v < min) min = v;
                if (v > max) max = v;
            }

            if (!(max > min))
            {
                continue;
            }

            double threshold = min + (_random.NextDouble() * (max - min));
            double leftSumY = 0.0, leftSumY2 = 0.0;
            int leftCount = 0;
            for (int i = 0; i < count; i++)
            {
                int row = indices[i];
                if (col[row] < threshold)
                {
                    double yi = yArr[row];
                    leftSumY += yi;
                    leftSumY2 += yi * yi;
                    leftCount++;
                }
            }

            int rightCount = count - leftCount;
            if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf)
            {
                continue;
            }

            double leftMean = leftSumY / leftCount;
            double rightMean = (totalSumY - leftSumY) / rightCount;
            double leftVar = (leftSumY2 / leftCount) - (leftMean * leftMean);
            double rightVar = ((totalSumY2 - leftSumY2) / rightCount) - (rightMean * rightMean);
            double red = totalVar - (((double)leftCount / count * leftVar) + ((double)rightCount / count * rightVar));
            if (red > bestReduction)
            {
                bestReduction = red;
                bestFeature = f;
                bestThreshold = threshold;
            }
        }

        return (bestFeature, bestThreshold, bestReduction, totalVar);
    }

    private static (int featureIndex, double threshold, double reduction, double nodeVariance) FindBestSplitFast(
        double[][] columns, double[] yArr, ReadOnlySpan<int> indices, ReadOnlySpan<int> featureIndices, SplitScratch scratch,
        int minSamplesLeaf)
    {
        int count = indices.Length;
        double totalSumY = 0.0, totalSumY2 = 0.0;
        for (int i = 0; i < count; i++)
        {
            double yi = yArr[indices[i]];
            totalSumY += yi;
            totalSumY2 += yi * yi;
        }
        double totalMean = totalSumY / count;
        double totalVar = (totalSumY2 / count) - (totalMean * totalMean);

        int bestFeature = -1;
        double bestThreshold = 0.0;
        double bestReduction = double.NegativeInfinity;

        var keys = scratch.Keys;
        var ord = scratch.Order;

        foreach (int f in featureIndices)
        {
            var col = columns[f];
            for (int i = 0; i < count; i++) { keys[i] = col[indices[i]]; ord[i] = indices[i]; }
            Array.Sort(keys, ord, 0, count);

            double leftSumY = 0.0, leftSumY2 = 0.0;
            int leftCount = 0;
            for (int k = 0; k < count; k++)
            {
                // Distinct-value boundary: accumulated rows are exactly those strictly smaller. A boundary that would
                // leave either side with fewer than minSamplesLeaf rows is not a candidate.
                if (k > 0 && leftCount >= minSamplesLeaf && count - leftCount >= minSamplesLeaf && keys[k] != keys[k - 1])
                {
                    int rightCount = count - leftCount;
                    double leftMean = leftSumY / leftCount;
                    double rightSumY = totalSumY - leftSumY;
                    double rightSumY2 = totalSumY2 - leftSumY2;
                    double rightMean = rightSumY / rightCount;
                    double leftVar = (leftSumY2 / leftCount) - (leftMean * leftMean);
                    double rightVar = (rightSumY2 / rightCount) - (rightMean * rightMean);
                    double red = totalVar - (((double)leftCount / count * leftVar) + ((double)rightCount / count * rightVar));
                    if (red > bestReduction)
                    {
                        bestReduction = red;
                        bestFeature = f;
                        bestThreshold = SplitBetween(keys[k - 1], keys[k]);
                    }
                }
                // A missing value is routed right when the tree is built and when it predicts, so it never joins the
                // left side here (NaN sorts first; its target stays in the node totals, on the right).
                if (double.IsNaN(keys[k])) continue;

                double yi = yArr[ord[k]];
                leftSumY += yi;
                leftSumY2 += yi * yi;
                leftCount++;
            }
        }

        return (bestFeature, bestThreshold, bestReduction, totalVar);
    }

    /// <summary>
    /// The threshold between two adjacent distinct values: their midpoint, as CART (Breiman et al. 1984) and
    /// scikit-learn place it. Rows strictly below it go left, which puts every row at the lower value left and every
    /// row at the upper value right. The upper value itself was used before, which sent a new point between the
    /// midpoint and the upper value left where the reference sends it right. When rounding lands the midpoint on the
    /// lower value (adjacent doubles), the upper value is the only threshold that still separates the two.
    /// </summary>
    /// <remarks>
    /// scikit-learn sends <c>x &lt;= midpoint</c> left; this tree sends <c>x &lt; threshold</c> left. The two agree
    /// for every x only when the threshold is the next double above the midpoint, so that is what is stored. With
    /// the midpoint itself, a new point exactly on it went right where the reference sends it left: on Iris the
    /// midpoint of 2.9 and 3.1 is exactly 3.0, a held-out sepal width of 3.0 was routed to the opposite leaf in
    /// two dozen boosting stages, and GradientBoostingClassifier scored 0.900 where scikit-learn scores 0.967.
    /// Training rows never sit between the two values, so the fitted partition is unchanged. For float and Half the
    /// stored threshold rounds back to the midpoint, so those types still send a value exactly on it right.
    /// </remarks>
    private static double SplitBetween(double lower, double upper)
    {
        double midpoint = lower / 2 + upper / 2;
        // scikit-learn's own fallback: a midpoint that rounds onto the upper value becomes the lower value.
        if (midpoint >= upper) midpoint = lower;
        return NextUp(midpoint);
    }

    /// <summary>The smallest double greater than <paramref name="value"/> (Math.BitIncrement, which net471 lacks).</summary>
    private static double NextUp(double value)
    {
        if (double.IsNaN(value) || double.IsPositiveInfinity(value)) return value;
        if (value == 0.0) return double.Epsilon;
        long bits = BitConverter.DoubleToInt64Bits(value);
        return BitConverter.Int64BitsToDouble(value > 0.0 ? bits + 1 : bits - 1);
    }

    /// <summary>The prediction for row <paramref name="row"/> of <paramref name="input"/>, as <see cref="Predict"/> makes it.</summary>
    /// <summary>The number of nodes in the fitted tree, leaves included.</summary>
    internal int CountNodes() => CountNodes(Root, leavesOnly: false);

    /// <summary>The number of leaves in the fitted tree.</summary>
    internal int CountLeaves() => CountNodes(Root, leavesOnly: true);

    private static int CountNodes(DecisionTreeNode<T>? node, bool leavesOnly)
    {
        if (node is null) return 0;
        if (node.IsLeaf || node.Left is null || node.Right is null) return 1;
        return (leavesOnly ? 0 : 1) + CountNodes(node.Left, leavesOnly) + CountNodes(node.Right, leavesOnly);
    }

    /// <summary>
    /// Re-estimates every leaf from the training rows that reach it: the leaf's value becomes
    /// <c>scale * sum(numerator) / sum(denominator)</c> over those rows.
    /// </summary>
    /// <param name="columns">The feature columns the tree was trained on (see <see cref="ToColumns"/>).</param>
    /// <param name="rows">The rows the tree was trained on.</param>
    /// <param name="numerator">Per training row, the numerator term of the leaf estimate.</param>
    /// <param name="denominator">Per training row, the denominator term of the leaf estimate.</param>
    /// <param name="scale">A factor applied to every leaf estimate.</param>
    /// <remarks>
    /// This is the terminal-region update of Friedman's TreeBoost (2001, Algorithm 5 and 6): the tree fitted to the
    /// negative gradient fixes the regions, and each region then takes the one-step Newton estimate of its own
    /// loss-minimizing value rather than the mean gradient. A leaf whose denominator sums to zero predicts zero.
    /// </remarks>
    internal void RefitLeaves(double[][] columns, int[] rows, double[] numerator, double[] denominator, double scale)
    {
        if (Root is null || rows.Length == 0) return;
        var order = (int[])rows.Clone();
        RefitNode(Root, columns, order, 0, order.Length, numerator, denominator, scale, new int[order.Length]);
    }

    private void RefitNode(
        DecisionTreeNode<T> node, double[][] columns, int[] rows, int start, int count,
        double[] numerator, double[] denominator, double scale, int[] right)
    {
        var segment = new Span<int>(rows, start, count);
        if (node.IsLeaf || node.Left is null || node.Right is null)
        {
            double sumNumerator = 0.0, sumDenominator = 0.0;
            foreach (int row in segment)
            {
                sumNumerator += numerator[row];
                sumDenominator += denominator[row];
            }

            node.Prediction = NumOps.FromDouble(Math.Abs(sumDenominator) < 1e-150 ? 0.0 : scale * sumNumerator / sumDenominator);
            return;
        }

        // The same routing as BuildNode and PredictRow: strictly below the split value goes left.
        var column = columns[node.FeatureIndex];
        double threshold = NumOps.ToDouble(node.SplitValue);
        int leftCount = 0, rightCount = 0;
        foreach (int row in segment)
        {
            if (column[row] < threshold) segment[leftCount++] = row; else right[rightCount++] = row;
        }

        new ReadOnlySpan<int>(right, 0, rightCount).CopyTo(segment.Slice(leftCount));
        RefitNode(node.Left, columns, rows, start, leftCount, numerator, denominator, scale, right);
        RefitNode(node.Right, columns, rows, start + leftCount, rightCount, numerator, denominator, scale, right);
    }

    internal T PredictRowOf(Matrix<T> input, int row) => PredictRow(input, row);

    /// <summary>
    /// The leaf every row of <paramref name="input"/> reaches, as a leaf number (leaves numbered in the
    /// order they are first reached), routed exactly as <see cref="Predict"/> routes them.
    /// </summary>
    /// <param name="input">The rows to route.</param>
    /// <param name="leafNumbers">The numbering to extend; pass the same dictionary to number a second
    /// matrix consistently with the first.</param>
    /// <returns>One leaf number per row.</returns>
    [AiDotNet.Attributes.ScalarKernel("A tree walk compares one feature per level, depth-many per row, against a node threshold; there is no array operation to vectorize.")]
    internal int[] ApplyLeaves(Matrix<T> input, Dictionary<DecisionTreeNode<T>, int> leafNumbers)
    {
        var leaves = new int[input.Rows];
        for (int row = 0; row < input.Rows; row++)
        {
            var features = input.GetRowReadOnlySpan(row);
            var node = Root;
            while (node != null && !node.IsLeaf)
            {
                node = NumOps.LessThan(features[node.FeatureIndex], node.SplitValue) ? node.Left : node.Right;
            }

            if (node is null)
            {
                leaves[row] = -1;
                continue;
            }

            if (!leafNumbers.TryGetValue(node, out int number))
            {
                number = leafNumbers.Count;
                leafNumbers[node] = number;
            }

            leaves[row] = number;
        }

        return leaves;
    }

    /// <summary>
    /// The soft-tree leaf weights of every row of <paramref name="input"/>: each leaf reached with the product of the
    /// sigmoid gates (<see cref="SoftSplit"/>) on its path, numbered as <see cref="ApplyLeaves"/> numbers them. The
    /// weights of a row sum to 1; as the temperature goes to 0 they become the single leaf the hard walk reaches.
    /// </summary>
    /// <param name="input">The rows to place.</param>
    /// <param name="leafNumbers">The leaf numbering, extended with any leaf not yet numbered.</param>
    /// <returns>Per row, the (leaf number, weight) pairs with positive weight.</returns>
    [AiDotNet.Attributes.ScalarKernel("A soft tree walk visits every node once per row and multiplies scalar gates along each path.")]
    internal List<(int Leaf, double Weight)>[] SoftLeafWeights(Matrix<T> input, Dictionary<DecisionTreeNode<T>, int> leafNumbers)
    {
        double temperature = NumOps.ToDouble(SoftTreeTemperature);
        SoftSplit.ValidateTemperature(temperature);
        var result = new List<(int Leaf, double Weight)>[input.Rows];
        var stack = new Stack<(DecisionTreeNode<T> Node, double Weight)>();
        for (int row = 0; row < input.Rows; row++)
        {
            var features = input.GetRowReadOnlySpan(row);
            var weights = new List<(int Leaf, double Weight)>();
            if (Root != null)
            {
                stack.Push((Root, 1.0));
            }

            while (stack.Count > 0)
            {
                var (node, weight) = stack.Pop();
                if (node.IsLeaf)
                {
                    if (!leafNumbers.TryGetValue(node, out int number))
                    {
                        number = leafNumbers.Count;
                        leafNumbers[node] = number;
                    }

                    weights.Add((number, weight));
                    continue;
                }

                double left = SoftSplit.LeftWeight(
                    NumOps.ToDouble(node.SplitValue), NumOps.ToDouble(features[node.FeatureIndex]), temperature);
                if (left > 0 && node.Left != null) stack.Push((node.Left, weight * left));
                if (left < 1 && node.Right != null) stack.Push((node.Right, weight * (1.0 - left)));
            }

            result[row] = weights;
        }

        return result;
    }

    /// <summary>
    /// Predicts the target value for one row of <paramref name="input"/> by traversing the decision tree,
    /// reading only the features on the row's root-to-leaf path.
    /// </summary>
    /// <param name="input">The feature matrix holding the sample.</param>
    /// <param name="row">The index of the sample's row.</param>
    /// <returns>The predicted value for the sample.</returns>
    [AiDotNet.Attributes.ScalarKernel("A tree walk compares one feature per level, depth-many per row, against a node threshold; there is no array operation to vectorize.")]
    private T PredictRow(Matrix<T> input, int row)
    {
        var features = input.GetRowReadOnlySpan(row);
        if (UseSoftTree)
        {
            return SoftPredict(Root, features);
        }

        var node = Root;
        while (node != null && !node.IsLeaf)
        {
            node = NumOps.LessThan(features[node.FeatureIndex], node.SplitValue) ? node.Left : node.Right;
        }

        return node == null ? NumOps.Zero : node.Prediction;
    }

    /// <summary>
    /// Calculates the importance scores for all features based on their contribution to the tree.
    /// </summary>
    /// <param name="x">The feature matrix used for training.</param>
    private void CalculateFeatureImportances(Matrix<T> x) => ImportancesFromTree(x.Columns);

    private void ImportancesFromTree(int numFeatures)
    {
        _featureImportances = new Vector<T>([.. Enumerable.Repeat(NumOps.Zero, numFeatures)]);
        CalculateFeatureImportancesRecursive(Root, numFeatures);
        NormalizeFeatureImportances();
        // Copy to the public property from base class so ensemble methods can access it
        FeatureImportances = _featureImportances;
    }

    /// <summary>
    /// Recursively calculates feature importances by traversing the tree.
    /// </summary>
    /// <param name="node">The current node in the traversal.</param>
    /// <param name="numFeatures">The total number of features in the model.</param>
    private void CalculateFeatureImportancesRecursive(DecisionTreeNode<T>? node, int numFeatures)
    {
        if (node == null || node.IsLeaf)
        {
            return;
        }

        T nodeImportance = CalculateNodeImportance(node);
        _featureImportances[node.FeatureIndex] = NumOps.Add(_featureImportances[node.FeatureIndex], nodeImportance);

        CalculateFeatureImportancesRecursive(node.Left, numFeatures);
        CalculateFeatureImportancesRecursive(node.Right, numFeatures);
    }

    /// <summary>
    /// Calculates the importance of a single node based on the variance reduction it achieves.
    /// </summary>
    /// <param name="node">The node to calculate importance for.</param>
    /// <returns>The importance score of the node.</returns>
    private T CalculateNodeImportance(DecisionTreeNode<T> node)
    {
        if (node.IsLeaf || node.Left == null || node.Right == null)
        {
            return NumOps.Zero;
        }

        // Index-based builder records importance directly and does not retain per-node samples.
        if (node.Samples == null || node.Samples.Count == 0)
        {
            return node.NodeImportance;
        }

        T parentVariance = StatisticsHelper<T>.CalculateVariance(node.Samples.Select(s => s.Target));
        T leftVariance = StatisticsHelper<T>.CalculateVariance(node.Left.Samples.Select(s => s.Target));
        T rightVariance = StatisticsHelper<T>.CalculateVariance(node.Right.Samples.Select(s => s.Target));

        T leftWeight = NumOps.Divide(NumOps.FromDouble(node.Left.Samples.Count), NumOps.FromDouble(node.Samples.Count));
        T rightWeight = NumOps.Divide(NumOps.FromDouble(node.Right.Samples.Count), NumOps.FromDouble(node.Samples.Count));

        T varianceReduction = NumOps.Subtract(parentVariance, NumOps.Add(NumOps.Multiply(leftWeight, leftVariance), NumOps.Multiply(rightWeight, rightVariance)));

        // Normalize by the number of samples to give less weight to deeper nodes
        return NumOps.Multiply(varianceReduction, NumOps.FromDouble(node.Samples.Count));
    }

    /// <summary>
    /// Normalizes feature importance scores to sum to 1.
    /// </summary>
    private void NormalizeFeatureImportances()
    {
        var engine = AiDotNetEngine.Current;
        T sum = engine.Sum(_featureImportances);

        if (NumOps.Equals(sum, NumOps.Zero))
        {
            return;
        }

        _featureImportances = engine.Divide(_featureImportances, sum);
    }

    /// <summary>
    /// Serializes a tree node to a binary writer.
    /// </summary>
    /// <param name="node">The node to serialize.</param>
    /// <param name="writer">The binary writer to write to.</param>
    private void SerializeNode(DecisionTreeNode<T>? node, BinaryWriter writer)
    {
        if (node == null)
        {
            writer.Write(false);
            return;
        }

        writer.Write(true);
        writer.Write(node.FeatureIndex);
        writer.Write(Convert.ToDouble(node.SplitValue));
        writer.Write(Convert.ToDouble(node.Prediction));
        writer.Write(node.IsLeaf);

        SerializeNode(node.Left, writer);
        SerializeNode(node.Right, writer);
    }

    /// <summary>
    /// Deserializes a tree node from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <returns>The deserialized node.</returns>
    private DecisionTreeNode<T>? DeserializeNode(BinaryReader reader)
    {
        bool nodeExists = reader.ReadBoolean();
        if (!nodeExists)
        {
            return null;
        }

        var node = new DecisionTreeNode<T>
        {
            FeatureIndex = reader.ReadInt32(),
            SplitValue = (T)Convert.ChangeType(reader.ReadDouble(), typeof(T)),
            Prediction = (T)Convert.ChangeType(reader.ReadDouble(), typeof(T)),
            IsLeaf = reader.ReadBoolean(),
            Left = DeserializeNode(reader),
            Right = DeserializeNode(reader)
        };

        return node;
    }

    /// <summary>
    /// Calculates feature importances based on the number of features.
    /// </summary>
    /// <param name="featureCount">The total number of features.</param>
    protected override void CalculateFeatureImportances(int featureCount)
    {
        var engine = AiDotNetEngine.Current;
        var importanceFeatures = new List<int>();
        var importanceValues = new List<T>();

        // Traverse the tree and record each split's weighted improvement
        CalculateNodeImportance(Root, NumOps.One);

        _featureImportances = engine.FillZero<T>(featureCount);
        if (importanceFeatures.Count > 0)
        {
            var improvements = new Vector<T>(importanceValues);
            _featureImportances = engine.TensorScatterAdd(
                Tensor<T>.FromVector(_featureImportances),
                new Tensor<int>(importanceFeatures.ToArray(), new[] { importanceFeatures.Count }),
                Tensor<T>.FromVector(improvements),
                0).ToVector();
            T totalImportance = engine.Sum(improvements);

            // Normalize feature importances
            if (!NumOps.Equals(totalImportance, NumOps.Zero))
            {
                _featureImportances = engine.Divide(_featureImportances, totalImportance);
            }
        }

        void CalculateNodeImportance(DecisionTreeNode<T>? node, T nodeWeight)
        {
            if (node == null || node.IsLeaf)
            {
                return;
            }

            T improvement = CalculateImpurityImprovement(node);
            T weightedImprovement = NumOps.Multiply(improvement, nodeWeight);

            importanceFeatures.Add(node.FeatureIndex);
            importanceValues.Add(weightedImprovement);

            T leftWeight = NumOps.Multiply(nodeWeight, NumOps.FromDouble(node.LeftSampleCount / (double)(node.LeftSampleCount + node.RightSampleCount)));
            T rightWeight = NumOps.Multiply(nodeWeight, NumOps.FromDouble(node.RightSampleCount / (double)(node.LeftSampleCount + node.RightSampleCount)));

            CalculateNodeImportance(node.Left, leftWeight);
            CalculateNodeImportance(node.Right, rightWeight);
        }

        T CalculateImpurityImprovement(DecisionTreeNode<T> node)
        {
            T parentImpurity = CalculateNodeImpurity(node);
            T leftImpurity = CalculateNodeImpurity(node.Left);
            T rightImpurity = CalculateNodeImpurity(node.Right);

            T leftWeight = NumOps.FromDouble(node.LeftSampleCount / (double)(node.LeftSampleCount + node.RightSampleCount));
            T rightWeight = NumOps.FromDouble(node.RightSampleCount / (double)(node.LeftSampleCount + node.RightSampleCount));

            T weightedChildImpurity = NumOps.Add(
                NumOps.Multiply(leftWeight, leftImpurity),
                NumOps.Multiply(rightWeight, rightImpurity)
            );

            return NumOps.Subtract(parentImpurity, weightedChildImpurity);
        }

        T CalculateNodeImpurity(DecisionTreeNode<T>? node)
        {
            if (node == null || node.IsLeaf)
            {
                return NumOps.Zero;
            }

            // Index-based builder records impurity directly and does not retain per-node samples.
            if (node.Samples == null || node.Samples.Count == 0)
            {
                return node.NodeImpurity;
            }

            // For regression trees, we use variance as the impurity measure
            T mean = node.Prediction;
            int sampleCount = node.Samples.Count;
            var targets = new Vector<T>(node.Samples.Select(sample => sample.Target));
            var diff = engine.Subtract(targets, engine.Fill(sampleCount, mean));
            T variance = engine.DotProduct(diff, diff);

            return NumOps.Divide(variance, NumOps.FromDouble(sampleCount));
        }

        // Copy to the public property from base class so ensemble methods can access it
        FeatureImportances = _featureImportances;
    }
}
