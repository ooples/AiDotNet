using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TreeBoosting;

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
    /// <remarks>
    /// <para>
    /// This constructor creates a new decision tree regression model with the specified options.
    /// If no options are provided, default values are used.
    /// </para>
    /// <para><b>For Beginners:</b> This is how you create a new decision tree prediction model.
    /// 
    /// When creating a decision tree, you can specify:
    /// - Options: Controls how the tree grows (like its maximum depth or how many samples are needed to split)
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
    public DecisionTreeRegression(DecisionTreeOptions? options = null)
        // One options object for this class and its base: two would drift apart when a saved model is loaded.
        : base(options ??= new())
    {
        _options = options;
        _featureImportances = Vector<T>.Empty();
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
        RegressionTrainingRows.Validate(x, y, missingFeaturesAllowed: true);
        TrainOnMatrix(x, y, null);
    }

    /// <summary>
    /// Predicts target values for the provided input features using the trained decision tree model.
    /// </summary>
    /// <param name="input">A matrix where each row represents a sample to predict and each column represents a feature.</param>
    /// <returns>A vector of predicted values corresponding to each input sample.</returns>
    /// <remarks>
    /// <para>
    /// This method traverses the decision tree for each input sample to find the leaf node that corresponds to the sample's features.
    /// The prediction stored in the leaf node is then returned as the predicted value for that sample.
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
        RegressionTrainingRows.ValidateQuery(input, Root is not null, FeatureImportances.Length, missingFeaturesAllowed: true);
        return PredictRows(input, UseSoftTree);
    }

    /// <summary>
    /// The hard-split predictions, whatever <see cref="DecisionTreeRegressionBase{T}.UseSoftTree"/> says. Boosting
    /// trains on these, so soft prediction never changes the fitted model.
    /// </summary>
    internal Vector<T> PredictHard(Matrix<T> input) => PredictRows(input, soft: false);

    private Vector<T> PredictRows(Matrix<T> input, bool soft)
    {
        // Walk the tree against the matrix in place. A row copy (input.GetRow) per sample allocated and filled
        // a full feature vector to read the handful of features on one root-to-leaf path; inside a forest's
        // permutation-importance loop that copy was most of the prediction time.
        var predictions = new T[input.Rows];
        GateTemperatures? gates = soft ? SoftSettings.Gates() : null;
        for (int i = 0; i < input.Rows; i++)
        {
            predictions[i] = PredictRow(input, i, gates);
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

        var weights = ToDoubles(sampleWeights);
        foreach (double weight in weights)
        {
            if (double.IsNaN(weight) || double.IsInfinity(weight) || weight < 0.0)
            {
                throw new ArgumentException($"Sample weights must be finite and not negative; found {weight}.", nameof(sampleWeights));
            }
        }

        TrainOnMatrix(x, y, weights);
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

    /// <summary>The number of nodes in the fitted tree, leaves included.</summary>
    internal int CountNodes() => TreeNodes.Count(Root);

    /// <summary>The number of leaves in the fitted tree.</summary>
    internal int CountLeaves() => TreeNodes.ParentsFirst(Root).Count(node => node.IsLeaf || node.Left is null || node.Right is null);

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
        var right = new int[order.Length];
        var pending = new Stack<(DecisionTreeNode<T> Node, int Start, int Count)>();
        pending.Push((Root, 0, order.Length));
        while (pending.Count > 0)
        {
            var (node, start, count) = pending.Pop();
            int leftCount = RefitNode(node, columns, order, start, count, numerator, denominator, scale, right);
            if (node.IsLeaf || node.Left is null || node.Right is null) continue;
            pending.Push((node.Right, start + leftCount, count - leftCount));
            pending.Push((node.Left, start, leftCount));
        }

        _flatCache = null;
    }

    private int RefitNode(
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
            return 0;
        }

        // The same routing as BuildNode and PredictRow: strictly below the split value goes left.
        var column = columns[node.FeatureIndex];
        double threshold = NumOps.ToDouble(node.SplitValue);
        int leftCount = 0, rightCount = 0;
        foreach (int row in segment)
        {
            if (GoesLeft(column[row], threshold, node.MissingGoesLeft)) segment[leftCount++] = row; else right[rightCount++] = row;
        }

        new ReadOnlySpan<int>(right, 0, rightCount).CopyTo(segment.Slice(leftCount));
        return leftCount;
    }

    // Strictly below the split value goes left, as in training; a missing value goes where the split sends it.
    private DecisionTreeNode<T>? Child(DecisionTreeNode<T> node, T value)
    {
        if (NumOps.LessThan(value, node.SplitValue)) return node.Left;
        return node.MissingGoesLeft && NumOps.IsNaN(value) ? node.Left : node.Right;
    }

    /// <summary>The prediction for row <paramref name="row"/> of <paramref name="input"/>, as <see cref="Predict"/> makes it.</summary>
    internal T PredictRowOf(Matrix<T> input, int row) => PredictRow(input, row, UseSoftTree ? SoftSettings.Gates() : null);

    /// <summary>
    /// The number of each leaf, counted from the left, so the same tree always gets the same numbers, also after loading.
    /// </summary>
    internal Dictionary<DecisionTreeNode<T>, int> NumberLeaves()
    {
        var numbers = new Dictionary<DecisionTreeNode<T>, int>();
        var stack = new Stack<DecisionTreeNode<T>>();
        if (Root != null) stack.Push(Root);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (node.IsLeaf) numbers[node] = numbers.Count;
            if (node.Right != null) stack.Push(node.Right);
            if (node.Left != null) stack.Push(node.Left);
        }

        return numbers;
    }

    /// <summary>
    /// The leaf every row of <paramref name="input"/> reaches, routed exactly as <see cref="Predict"/> routes them.
    /// </summary>
    /// <param name="input">The rows to route.</param>
    /// <param name="leafNumbers">The numbers of the leaves, from <see cref="NumberLeaves"/>.</param>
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
                node = Child(node, features[node.FeatureIndex]);
            }

            if (node is null)
            {
                leaves[row] = -1;
                continue;
            }

            leaves[row] = leafNumbers[node];
        }

        return leaves;
    }

    /// <summary>
    /// The soft-tree leaf weights of every row of <paramref name="input"/>: each leaf reached with the product of the
    /// sigmoid gates (<see cref="SoftSplit"/>) on its path, numbered as <see cref="ApplyLeaves"/> numbers them. The
    /// weights of a row sum to 1; as the temperature goes to 0 they become the single leaf the hard walk reaches.
    /// </summary>
    /// <param name="input">The rows to place.</param>
    /// <param name="leafNumbers">The numbers of the leaves, from <see cref="NumberLeaves"/>.</param>
    /// <returns>Per row, the (leaf number, weight) pairs with positive weight.</returns>
    [AiDotNet.Attributes.ScalarKernel("A soft tree walk visits every node once per row and multiplies scalar gates along each path.")]
    internal List<(int Leaf, double Weight)>[] SoftLeafWeights(Matrix<T> input, Dictionary<DecisionTreeNode<T>, int> leafNumbers)
    {
        GateTemperatures gates = SoftSettings.Gates();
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
                    weights.Add((leafNumbers[node], weight));
                    continue;
                }

                double left = SoftSplit.LeftWeight(NumOps.ToDouble(node.SplitValue),
                    NumOps.ToDouble(features[node.FeatureIndex]), gates.Of(node.FeatureIndex), node.MissingGoesLeft);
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
    /// <param name="gates">Blends the leaves by sigmoid gates when given, instead of walking to one leaf.</param>
    /// <returns>The predicted value for the sample.</returns>
    [AiDotNet.Attributes.ScalarKernel("A tree walk compares one feature per level, depth-many per row, against a node threshold; there is no array operation to vectorize.")]
    private T PredictRow(Matrix<T> input, int row, GateTemperatures? gates)
    {
        var features = input.GetRowReadOnlySpan(row);
        if (gates is { } temperatures)
        {
            return SoftPredict(Root, features, temperatures);
        }

        var node = Root;
        while (node != null && !node.IsLeaf)
        {
            node = Child(node, features[node.FeatureIndex]);
        }

        return node == null ? NumOps.Zero : node.Prediction;
    }

    /// <summary>
    /// Every feature's total impurity decrease per training row of an unweighted fit, not normalized. Gradient boosting
    /// averages these over its trees, so a late tree that explains little counts for little.
    /// </summary>
    internal double[] ImpurityDecreases(int featureCount)
    {
        var decreases = new double[featureCount];
        var splitFeatures = new List<int>();
        var splitDecreases = new List<T>();
        double rows = 0.0;
        var pending = new Stack<DecisionTreeNode<T>>();
        if (Root is not null) pending.Push(Root);
        while (pending.Count > 0)
        {
            var node = pending.Pop();
            if (node.IsLeaf || node.Left is null || node.Right is null) continue;
            if (ReferenceEquals(node, Root)) rows = node.LeftSampleCount + node.RightSampleCount;
            splitFeatures.Add(node.FeatureIndex);
            splitDecreases.Add(node.NodeImportance);
            pending.Push(node.Right);
            pending.Push(node.Left);
        }

        double[] values = ConversionsHelper.ToDoubles<T>(splitDecreases.ToArray());
        for (int i = 0; i < values.Length; i++) decreases[splitFeatures[i]] += values[i];
        for (int f = 0; rows > 0.0 && f < featureCount; f++) decreases[f] /= rows;
        return decreases;
    }

    /// <inheritdoc/>
    protected override void CalculateFeatureImportances(int featureCount) => ImportancesFromTree(featureCount);

    private void ImportancesFromTree(int numFeatures)
    {
        var splits = TreeNodes.ParentsFirst(Root).Where(node => !node.IsLeaf).ToArray();
        double[] gains = ConversionsHelper.ToDoubles<T>(splits.Select(node => node.NodeImportance).ToArray());
        var totals = new double[numFeatures];
        for (int i = 0; i < splits.Length; i++) totals[splits[i].FeatureIndex] += gains[i];
        _featureImportances = new Vector<T>(ConversionsHelper.FromDoubles<T>(totals));
        NormalizeFeatureImportances();
        // Copy to the public property from base class so ensemble methods can access it
        FeatureImportances = _featureImportances;
    }

    /// <summary>
    /// Flat array layout of a hard regression tree for cache-friendly, allocation-free prediction.
    /// </summary>
    internal sealed class FlatRegressionTree
    {
        public readonly int[] FeatureIndex;
        public readonly double[] Threshold;
        public readonly int[] Left;
        public readonly int[] Right;
        public readonly bool[] MissingLeft;
        public readonly double[] LeafValue;

        public FlatRegressionTree(int[] featureIndex, double[] threshold, int[] left, int[] right, bool[] missingLeft, double[] leafValue)
        {
            FeatureIndex = featureIndex;
            Threshold = threshold;
            Left = left;
            Right = right;
            MissingLeft = missingLeft;
            LeafValue = leafValue;
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public double PredictRow(ReadOnlySpan<double> row)
        {
            int idx = 0;
            var features = FeatureIndex;
            int f = features[0];
            while (f >= 0)
            {
                double v = row[f];
                idx = (v < Threshold[idx] || (MissingLeft[idx] && double.IsNaN(v))) ? Left[idx] : Right[idx];
                f = features[idx];
            }
            return LeafValue[idx];
        }

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        public double PredictColumnRow(double[][] columns, int row)
        {
            int idx = 0;
            var features = FeatureIndex;
            int f = features[0];
            while (f >= 0)
            {
                double v = columns[f][row];
                idx = (v < Threshold[idx] || (MissingLeft[idx] && double.IsNaN(v))) ? Left[idx] : Right[idx];
                f = features[idx];
            }
            return LeafValue[idx];
        }

        private const int EnsembleRowsPerBlock = 64;
        private const long ParallelEnsembleWorkThreshold = 1 << 16;

        [AiDotNet.Attributes.ScalarKernel("Each row walks flat tree arrays; double uses zero-copy span, other T falls back to scalar conversion.")]
        internal static async Task<Vector<T>> PredictEnsembleAsync(
            Matrix<T> input,
            FlatRegressionTree[] trees,
            double initialValue,
            double treeScale,
            INumericOperations<T> numOps)
        {
            var result = new T[input.Rows];
            int blocks = (input.Rows + EnsembleRowsPerBlock - 1) / EnsembleRowsPerBlock;
            if (blocks > 1 && !ParallelProcessingHelper.RunsOnCallingThread && (long)input.Rows * trees.Length >= ParallelEnsembleWorkThreshold)
            {
                await Task.Run(() => System.Threading.Tasks.Parallel.For(0, blocks, b =>
                    PredictEnsembleRange(
                        input, trees, result,
                        b * EnsembleRowsPerBlock,
                        Math.Min(input.Rows, (b + 1) * EnsembleRowsPerBlock),
                        initialValue, treeScale, numOps)))
                    .ConfigureAwait(false);
            }
            else
            {
                PredictEnsembleRange(input, trees, result, 0, input.Rows, initialValue, treeScale, numOps);
            }

            return new Vector<T>(result);
        }

        [AiDotNet.Attributes.ScalarKernel("Each row walks flat tree arrays; double uses zero-copy span, other T falls back to scalar conversion.")]
        private static void PredictEnsembleRange(
            Matrix<T> input,
            FlatRegressionTree[] trees,
            T[] result,
            int start,
            int end,
            double initialValue,
            double treeScale,
            INumericOperations<T> numOps)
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
                    for (int c = 0; c < cols; c++) rowBuf![c] = numOps.ToDouble(src[c]);
                    rowSpan = rowBuf;
                }

                double sum = 0.0;
                for (int t = 0; t < trees.Length; t++) sum += trees[t].PredictRow(rowSpan);
                result[i] = numOps.FromDouble(initialValue + sum * treeScale);
            }
        }
    }

    private sealed record FlatCacheEntry(DecisionTreeNode<T> Root, FlatRegressionTree Flat);

    [AiDotNet.Attributes.Scratch]
    private FlatCacheEntry? _flatCache;

    /// <summary>
    /// Returns a cached flat array representation of this tree for fast hard-split double prediction,
    /// or null if the tree is not fitted.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Flattens tree nodes once per tree into cache-friendly double arrays for fast prediction.")]
    internal FlatRegressionTree? Flatten()
    {
        var root = Root;
        if (root is null) return null;
        var cached = _flatCache;
        if (cached is not null && ReferenceEquals(cached.Root, root)) return cached.Flat;

        int nodeCount = CountNodes();
        var features = new int[nodeCount];
        var thresholds = new double[nodeCount];
        var left = new int[nodeCount];
        var right = new int[nodeCount];
        var missingLeft = new bool[nodeCount];
        var leafValues = new double[nodeCount];

        int next = 0;
        var stack = new Stack<(DecisionTreeNode<T> Node, int Index)>(nodeCount);
        stack.Push((root, next++));
        while (stack.Count > 0)
        {
            var (node, idx) = stack.Pop();
            if (node.IsLeaf || node.Left is null || node.Right is null)
            {
                features[idx] = -1;
                leafValues[idx] = NumOps.ToDouble(node.Prediction);
                continue;
            }

            features[idx] = node.FeatureIndex;
            thresholds[idx] = NumOps.ToDouble(node.SplitValue);
            missingLeft[idx] = node.MissingGoesLeft;
            int leftIdx = next++;
            int rightIdx = next++;
            left[idx] = leftIdx;
            right[idx] = rightIdx;
            stack.Push((node.Right, rightIdx));
            stack.Push((node.Left, leftIdx));
        }

        var flat = new FlatRegressionTree(features, thresholds, left, right, missingLeft, leafValues);
        _flatCache = new FlatCacheEntry(root, flat);
        return flat;
    }

    /// <summary>
    /// Adds <c>scale * prediction[row]</c> into <paramref name="destination"/> directly from feature-major columns,
    /// avoiding any Matrix or Vector allocations during boosting.
    /// </summary>
    internal void AddPredictionsFromColumns(double[][] columns, double scale, double[] destination)
    {
        var flat = Flatten();
        if (flat is null) return;
        for (int i = 0; i < destination.Length; i++)
        {
            destination[i] += scale * flat.PredictColumnRow(columns, i);
        }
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

}
