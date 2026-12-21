using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a conditional inference tree regression model that builds decision trees based on statistical tests.
/// </summary>
/// <remarks>
/// <para>
/// A conditional inference tree is a type of decision tree that uses statistical tests to determine optimal
/// splits in the data. Unlike traditional decision trees that use measures like Gini impurity or information gain,
/// conditional inference trees use statistical significance testing to create unbiased trees that don't favor
/// features with many possible split points.
/// </para>
/// <para><b>For Beginners:</b> This class creates a special type of decision tree for predicting numerical values.
/// 
/// Think of a decision tree like a flowchart of yes/no questions that helps you make predictions:
/// - The tree starts with a question (like "Is temperature > 70°F?")
/// - Based on the answer, it follows different branches
/// - It continues asking questions until it reaches a final prediction
/// 
/// What makes this tree special is how it chooses the questions:
/// - It uses statistical tests to find the most meaningful questions to ask
/// - It avoids favoring certain types of data unfairly
/// - It provides a measurement of confidence (p-value) for each split
/// 
/// This approach tends to create more reliable and fair prediction models.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a conditional inference tree using statistical tests for splits
/// var options = new ConditionalInferenceTreeOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with statistically significant splits
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ConditionalInferenceTreeRegression&lt;double&gt;(options))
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
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Unbiased Recursive Partitioning: A Conditional Inference Framework", "https://doi.org/10.1198/106186006X133933")]
public partial class ConditionalInferenceTreeRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public ConditionalInferenceTreeRegression()
        : this(new ConditionalInferenceTreeOptions())
    {
    }

    /// <summary>
    /// The options that control the behavior of the conditional inference tree.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field stores the configuration settings for the conditional inference tree, including maximum tree depth,
    /// minimum samples required for splitting, statistical significance threshold, and parallelism settings.
    /// These options determine how the tree is constructed during training.
    /// </para>
    /// <para><b>For Beginners:</b> This stores the settings that control how the decision tree works:
    /// 
    /// - How deep (complex) the tree can grow
    /// - How many data points are needed before asking a question
    /// - How confident the model must be that a pattern is real before creating a split
    /// - How many calculations can run at the same time for better performance
    /// 
    /// These settings shape how the model learns from your data and makes predictions.
    /// </para>
    /// </remarks>
    private readonly ConditionalInferenceTreeOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>The tree predicts with sigmoid-gated splits when UseSoftTree is set.</summary>
    protected override bool SupportsSoftTree => true;

    /// <summary>
    /// The root node of the decision tree.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field holds the root node of the conditional inference tree, which is the starting point for both
    /// traversing the tree during prediction and for accessing the entire tree structure. The tree is built
    /// during training and consists of decision nodes (with feature index and threshold) and leaf nodes (with predictions).
    /// A null root indicates that the model has not been trained yet.
    /// </para>
    /// <para><b>For Beginners:</b> This is the starting point of the decision tree.
    /// 
    /// Think of a decision tree like a flowchart that starts with a single question:
    /// - The root node is the first question at the top of the flowchart
    /// - From there, you follow branches based on your answers
    /// - Eventually you reach a final prediction at the bottom
    /// 
    /// All predictions begin by evaluating this root node, then following the appropriate path
    /// through the tree based on the feature values of the data point being predicted.
    /// </para>
    /// </remarks>
    private ConditionalInferenceTreeNode<T>? _root;

    /// <summary>
    /// Initializes a new instance of the <see cref="ConditionalInferenceTreeRegression{T}"/> class.
    /// </summary>
    /// <param name="options">The options that control the tree building process.</param>
    /// <param name="regularization">Optional regularization to apply to input data to prevent overfitting.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes a new conditional inference tree regression model with the specified options
    /// and optional regularization. The options control various aspects of tree building, such as the maximum
    /// depth, minimum number of samples required to split a node, and the significance level for statistical tests.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new prediction model with your chosen settings.
    /// 
    /// The options parameter controls things like:
    /// - How deep (complex) the tree can grow
    /// - How many data points are needed before making a split
    /// - How confident the model must be before creating a split
    /// 
    /// The regularization parameter is optional and helps prevent "overfitting" - a problem where
    /// the model learns the training data too perfectly and performs poorly on new data.
    /// Think of it like teaching a student the principles rather than just memorizing specific examples.
    /// </para>
    /// </remarks>
    public ConditionalInferenceTreeRegression(ConditionalInferenceTreeOptions options, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
        _options = options;
    }

    /// <summary>
    /// Asynchronously trains the regression model on the provided training data.
    /// </summary>
    /// <param name="x">The input features matrix where rows represent samples and columns represent features.</param>
    /// <param name="y">The target values vector corresponding to each sample in the input matrix.</param>
    /// <returns>A task representing the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method trains the conditional inference tree regression model using the provided input features and
    /// target values. Unlike traditional regression models, tree-based methods do not apply data regularization
    /// transformations. Instead, they control model complexity through structural parameters such as MaxDepth,
    /// MinSamplesSplit, and MinSamplesLeaf. This method builds the tree recursively starting from the root node
    /// and calculates feature importances to identify which features have the most impact on predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions based on your data.
    ///
    /// During training:
    /// - A decision tree is built by finding the best questions to ask at each step
    /// - The model looks for patterns that connect your input features to the values you want to predict
    /// - The importance of each feature is calculated, showing which inputs matter most for predictions
    ///
    /// Note: Unlike linear regression models, tree-based methods control overfitting through tree structure
    /// parameters (like max depth) rather than through data regularization.
    ///
    /// The "Async" in the method name means it can run in the background while your program does other things,
    /// which is helpful for large datasets.
    /// </para>
    /// </remarks>
    protected override async Task TrainCoreAsync(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);
        _root = BuildTree(columns, target, Enumerable.Range(0, x.Rows).ToArray(), 0);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Grows the tree by Hothorn, Hornik and Zeileis' (2006) Algorithm 1 on the given rows.
    /// </summary>
    /// <param name="columns">The training features, one array per column.</param>
    /// <param name="y">The training targets.</param>
    /// <param name="rows">The training rows that reach this node.</param>
    /// <param name="depth">The node's depth.</param>
    /// <returns>The grown subtree.</returns>
    /// <remarks>
    /// <para>
    /// Step 1 tests the global null hypothesis of independence between the response and every covariate with the
    /// permutation test of the linear statistic <c>T_j = sum_i g(X_ji) h(Y_i)</c>, standardized by its conditional
    /// expectation and variance under permutation (Strasser and Weber 1999) and referred to its asymptotic chi-square(1)
    /// distribution. The p-values are Bonferroni-adjusted for the number of covariates; when the smallest adjusted
    /// p-value is not below <see cref="ConditionalInferenceTreeOptions.SignificanceLevel"/> the node is a leaf.
    /// Otherwise the covariate with the strongest association is split (step 2) at the set <c>{x &lt;= s}</c> that
    /// maximizes the standardized two-sample linear statistic among the splits leaving at least
    /// <see cref="DecisionTreeOptions.MinSamplesLeaf"/> rows on each side; if it has none, the next most significant
    /// covariate is tried.
    /// </para>
    /// <para>
    /// The influence function <c>h</c> is the identity (the response itself), or the ranks of the response when
    /// <see cref="ConditionalInferenceTreeOptions.StatisticalTest"/> is <see cref="TestStatisticType.MannWhitneyU"/>
    /// (the Wilcoxon-Mann-Whitney / Spearman variant of the framework); <c>g</c> is the identity for numeric covariates.
    /// </para>
    /// </remarks>
    private ConditionalInferenceTreeNode<T> BuildTree(double[][] columns, double[] y, int[] rows, int depth)
    {
        var leaf = new ConditionalInferenceTreeNode<T> { IsLeaf = true, Prediction = NumOps.FromDouble(Mean(y, rows)) };
        if (rows.Length < Math.Max(2, _options.MinSamplesSplit) || depth >= _options.MaxDepth)
        {
            return leaf;
        }

        var influence = Influence(y, rows);
        int featureCount = columns.Length;
        var statistics = new double[featureCount];
        for (int j = 0; j < featureCount; j++)
        {
            statistics[j] = IndependenceStatistic(columns[j], rows, influence);
        }

        // Most significant first: for one degree of freedom the p-value falls as the statistic grows, and ranking
        // by the statistic keeps the order where the p-values underflow to zero. Ties keep the lower column first.
        var order = Enumerable.Range(0, featureCount).OrderByDescending(j => statistics[j]).ToArray();
        int feature = -1;
        double threshold = 0.0, adjusted = 1.0;
        foreach (int j in order)
        {
            if (double.IsNaN(statistics[j]))
            {
                break;
            }

            adjusted = Math.Min(1.0, ChiSquareOneSurvival(statistics[j]) * featureCount);
            if (!(adjusted < _options.SignificanceLevel))
            {
                break;
            }

            var split = BestSplit(columns[j], rows, influence);
            if (split is not null)
            {
                feature = j;
                threshold = split.Value;
                break;
            }
        }

        if (feature < 0)
        {
            return leaf;
        }

        var column = columns[feature];
        var left = rows.Where(r => column[r] <= threshold).ToArray();
        var right = rows.Where(r => column[r] > threshold).ToArray();
        return new ConditionalInferenceTreeNode<T>
        {
            FeatureIndex = feature,
            Threshold = NumOps.FromDouble(threshold),
            PValue = NumOps.FromDouble(adjusted),
            IsLeaf = false,
            Left = BuildTree(columns, y, left, depth + 1),
            Right = BuildTree(columns, y, right, depth + 1)
        };
    }

    private static double Mean(double[] y, int[] rows)
    {
        double sum = 0.0;
        foreach (int r in rows) sum += y[r];
        return rows.Length == 0 ? 0.0 : sum / rows.Length;
    }

    /// <summary>The influence function h(Y) of the node's rows: the response, or its mid-ranks.</summary>
    private double[] Influence(double[] y, int[] rows)
    {
        var values = rows.Select(r => y[r]).ToArray();
        if (_options.StatisticalTest != TestStatisticType.MannWhitneyU)
        {
            return values;
        }

        // Mid-ranks (average rank of tied values), 1-based.
        var order = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
        var ranks = new double[values.Length];
        for (int start = 0; start < order.Length;)
        {
            int end = start;
            while (end + 1 < order.Length && values[order[end + 1]] == values[order[start]]) end++;
            double rank = (start + end) / 2.0 + 1.0;
            for (int k = start; k <= end; k++) ranks[order[k]] = rank;
            start = end + 1;
        }

        return ranks;
    }

    /// <summary>
    /// The quadratic test statistic <c>(T - mu)^2 / sigma^2</c> of the linear statistic <c>T = sum g(x_i) h_i</c> under
    /// the permutation distribution (Hothorn et al. 2006, eq. 3 and 4), or NaN when it is undefined (a constant
    /// covariate or response).
    /// </summary>
    private static double IndependenceStatistic(double[] column, int[] rows, double[] h)
    {
        int n = rows.Length;
        double sumG = 0.0, sumGG = 0.0, t = 0.0;
        for (int k = 0; k < n; k++)
        {
            double g = column[rows[k]];
            sumG += g;
            sumGG += g * g;
            t += g * h[k];
        }

        return Standardize(t, sumG, sumGG, h);
    }

    private static double Standardize(double t, double sumG, double sumGG, double[] h)
    {
        int n = h.Length;
        double meanH = h.Average();
        double varH = h.Sum(v => (v - meanH) * (v - meanH)) / n;
        double mu = sumG * meanH;
        double variance = n / (n - 1.0) * varH * sumGG - 1.0 / (n - 1.0) * varH * sumG * sumG;
        if (!(variance > 0.0))
        {
            return double.NaN;
        }

        return (t - mu) * (t - mu) / variance;
    }

    /// <summary>
    /// The split point s of the binary split <c>{x &lt;= s}</c> with the largest standardized two-sample statistic
    /// (Hothorn et al. 2006, section 3.2), over observed values s that leave at least MinSamplesLeaf rows on each side;
    /// the first such s on ties, or null when there is none.
    /// </summary>
    private double? BestSplit(double[] column, int[] rows, double[] h)
    {
        int n = rows.Length;
        int minLeaf = Math.Max(1, _options.MinSamplesLeaf);
        var order = Enumerable.Range(0, n).OrderBy(k => column[rows[k]]).ToArray();
        double best = double.NegativeInfinity;
        double? threshold = null;
        double leftSum = 0.0;
        for (int k = 0; k < n - 1; k++)
        {
            leftSum += h[order[k]];
            double value = column[rows[order[k]]];
            if (column[rows[order[k + 1]]] == value)
            {
                continue;
            }

            int leftCount = k + 1;
            if (leftCount < minLeaf || n - leftCount < minLeaf)
            {
                continue;
            }

            // g(x) = 1{x <= s}: sum g = sum g^2 = leftCount.
            double statistic = Standardize(leftSum, leftCount, leftCount, h);
            if (statistic > best)
            {
                best = statistic;
                threshold = value;
            }
        }

        return threshold;
    }

    /// <summary>P(chi-square with one degree of freedom &gt; c) = erfc(sqrt(c / 2)).</summary>
    private static double ChiSquareOneSurvival(double c) => Erfc(Math.Sqrt(c / 2.0));

    /// <summary>The complementary error function to double precision: Taylor series below 2, continued fraction above.</summary>
    private static double Erfc(double x)
    {
        if (x < 2.0)
        {
            double sum = 0.0, term = x, x2 = x * x;
            for (int k = 0; k < 200; k++)
            {
                double add = term / (2 * k + 1);
                sum += add;
                if (Math.Abs(add) < 1e-17 * Math.Abs(sum)) break;
                term *= -x2 / (k + 1);
            }

            return 1.0 - 2.0 / Math.Sqrt(Math.PI) * sum;
        }

        // erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...))))), modified Lentz.
        double tiny = 1e-300;
        double f = x, c = x, d = 0.0;
        for (int k = 1; k < 500; k++)
        {
            double a = k / 2.0;
            d = x + a * d;
            d = Math.Abs(d) < tiny ? tiny : d;
            c = x + a / c;
            c = Math.Abs(c) < tiny ? tiny : c;
            d = 1.0 / d;
            double delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) < 1e-16) break;
        }

        return Math.Exp(-x * x) / Math.Sqrt(Math.PI) / f;
    }

    /// <summary>
    /// Asynchronously predicts target values for new input data.
    /// </summary>
    /// <param name="input">The input features matrix for prediction.</param>
    /// <returns>A task representing the asynchronous operation, returning a vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method asynchronously predicts target values for new input data by traversing the decision tree
    /// for each input sample. It first applies regularization to the input data if specified, then uses
    /// parallel processing to make predictions for multiple samples simultaneously.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses the trained model to make predictions on new data.
    /// 
    /// When making predictions:
    /// - The new data is first prepared using the same process as during training
    /// - For each data point, the model follows the decision tree from top to bottom
    /// - At each node, it answers a yes/no question and follows the appropriate branch
    /// - When it reaches a leaf node, it returns the prediction stored there
    /// 
    /// The method can process multiple data points at the same time to make predictions faster.
    /// The result is a set of predicted values, one for each input row.
    /// </para>
    /// </remarks>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        // Note: Tree-based methods handle regularization through tree structure parameters
        // (MaxDepth, MinSamplesSplit, etc.), not through data transformation
        var tasks = Enumerable.Range(0, input.Rows)
            .Select(i => new Func<T>(() => PredictSingle(input.GetRow(i))));

        return new Vector<T>(await ParallelProcessingHelper.ProcessTasksInParallel(tasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false));
    }

    /// <summary>
    /// Predicts a target value for a single input sample.
    /// </summary>
    /// <param name="input">The input feature vector.</param>
    /// <returns>The predicted target value.</returns>
    /// <remarks>
    /// <para>
    /// This private method predicts a target value for a single input sample by traversing the decision tree
    /// from the root to a leaf node. At each internal node, it compares the value of the specified feature
    /// to the node's threshold and follows the appropriate branch until it reaches a leaf node with a prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes a prediction for a single data point.
    /// 
    /// To make a prediction:
    /// - It starts at the top of the decision tree (the root)
    /// - At each node, it checks a feature value against a threshold (e.g., "Is Temperature = 70?")
    /// - Based on the answer, it follows either the left branch (Yes) or right branch (No)
    /// - It continues until it reaches a leaf node, which contains the final prediction
    /// - It returns this prediction as the answer
    /// 
    /// Think of it like following a flowchart until you reach a final result.
    /// </para>
    /// </remarks>
    private T PredictSingle(Vector<T> input)
    {
        if (UseSoftTree)
        {
            return SoftPredict(_root, input);
        }

        var node = _root;
        while (node != null && !node.IsLeaf)
        {
            if (NumOps.LessThanOrEquals(input[node.FeatureIndex], node.Threshold))
            {
                node = (ConditionalInferenceTreeNode<T>?)node.Left;
            }
            else
            {
                node = (ConditionalInferenceTreeNode<T>?)node.Right;
            }
        }

        return node != null ? node.Prediction : NumOps.Zero;
    }

    /// <summary>
    /// The soft-tree prediction of one row, as documented on <see cref="DecisionTreeOptions.UseSoftTree"/>: at every
    /// split the row goes left (x &lt;= threshold) with weight <c>sigma((threshold - x[feature]) / temperature)</c>, and
    /// the leaf values are blended by the products of the gates on their paths.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A soft tree walk visits every node once per row and blends the two children by a scalar gate.")]
    private T SoftPredict(DecisionTreeNode<T>? node, Vector<T> input)
    {
        if (node == null)
        {
            return NumOps.Zero;
        }

        if (node.IsLeaf)
        {
            return node.Prediction;
        }

        double temperature = _options.SoftTreeTemperature;
        if (!(temperature > 0))
        {
            throw new InvalidOperationException($"SoftTreeTemperature must be positive (got {temperature}).");
        }

        double x = NumOps.ToDouble(input[node.FeatureIndex]);
        if (double.IsNaN(x))
        {
            // A missing value goes right, as the hard split sends it (a NaN comparison is false).
            return SoftPredict(node.Right, input);
        }

        double z = (NumOps.ToDouble(node.Threshold) - x) / temperature;
        double left = z >= 0 ? 1.0 / (1.0 + Math.Exp(-z)) : Math.Exp(z) / (1.0 + Math.Exp(z));
        return NumOps.FromDouble(left * NumOps.ToDouble(SoftPredict(node.Left, input))
            + (1.0 - left) * NumOps.ToDouble(SoftPredict(node.Right, input)));
    }

    /// <summary>
    /// Asynchronously calculates the importance of each feature in the model.
    /// </summary>
    /// <param name="featureCount">The total number of features.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para>
    /// This protected method asynchronously calculates the importance of each feature in the model by traversing
    /// the decision tree. Feature importance is based on the statistical significance of splits using that feature,
    /// where features used in splits with lower p-values (higher significance) receive higher importance scores.
    /// </para>
    /// <para><b>For Beginners:</b> This method figures out which features are most important for predictions.
    /// 
    /// Feature importance:
    /// - Tells you which inputs have the biggest impact on the predictions
    /// - Is calculated by looking at all the splits in the tree that use each feature
    /// - Gives higher scores to features used in more statistically significant splits
    /// - Helps you understand what factors most influence the outcome you're predicting
    /// 
    /// For example, if "temperature" has a high importance score, it means that knowing the
    /// temperature gives you a lot of information about what the prediction will be.
    /// </para>
    /// </remarks>
    protected override async Task CalculateFeatureImportancesAsync(int featureCount)
    {
        var importances = new T[featureCount];
        await CalculateFeatureImportancesRecursiveAsync(_root, importances).ConfigureAwait(false);
        FeatureImportances = new Vector<T>(importances);
    }

    /// <summary>
    /// Recursively calculates feature importances by traversing the tree.
    /// </summary>
    /// <param name="node">The current tree node.</param>
    /// <param name="importances">The array to store feature importance values.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para>
    /// This private method recursively traverses the decision tree to calculate feature importances.
    /// For each internal node, it adds the complement of the p-value (1 - p-value) to the importance
    /// score of the feature used at that node. Lower p-values (higher statistical significance) result
    /// in higher importance scores.
    /// </para>
    /// <para><b>For Beginners:</b> This method walks through the entire tree to calculate importance scores.
    /// 
    /// For each decision node in the tree:
    /// - It identifies which feature is being used for the split
    /// - It calculates a score based on how statistically significant the split is
    /// - It adds this score to the running total for that feature
    /// - It continues through all branches of the tree
    /// 
    /// Features that appear in more nodes and have more significant splits will receive
    /// higher importance scores.
    /// </para>
    /// </remarks>
    private async Task CalculateFeatureImportancesRecursiveAsync(ConditionalInferenceTreeNode<T>? node, T[] importances)
    {
        if (node == null || node.IsLeaf)
        {
            return;
        }

        importances[node.FeatureIndex] = NumOps.Add(importances[node.FeatureIndex], NumOps.Subtract(NumOps.One, node.PValue));

        var tasks = new[]
        {
            new Func<Task>(() => CalculateFeatureImportancesRecursiveAsync((ConditionalInferenceTreeNode<T>?)node.Left, importances)),
            new Func<Task>(() => CalculateFeatureImportancesRecursiveAsync((ConditionalInferenceTreeNode<T>?)node.Right, importances))
        };

        await ParallelProcessingHelper.ProcessTasksInParallel(tasks, _options.MaxDegreeOfParallelism).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets metadata about the regression model.
    /// </summary>
    /// <returns>A <see cref="ModelMetaData{T}"/> object containing model information.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the regression model, including its type, hyperparameters,
    /// and feature importances. This information can be useful for model comparison, logging, and
    /// generating reports about model performance.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides a summary of the model's settings and characteristics.
    /// 
    /// The metadata includes:
    /// - The type of model (Conditional Inference Tree)
    /// - The maximum depth of the tree
    /// - The minimum number of samples required to create a split
    /// - The significance level used for statistical tests
    /// - The importance scores for each feature
    /// 
    /// This information is useful for:
    /// - Comparing different models
    /// - Documenting what settings were used
    /// - Understanding the model's behavior
    /// - Generating reports about the model's performance
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "MaxDepth", _options.MaxDepth },
                { "MinSamplesSplit", _options.MinSamplesSplit },
                { "SignificanceLevel", _options.SignificanceLevel }
            }
        };

        // Add feature importances to AdditionalInfo if available
        if (FeatureImportances != null && FeatureImportances.Any())
        {
            metadata.AdditionalInfo["FeatureImportances"] = FeatureImportances.ToList();
        }

        return metadata;
    }

    /// <summary>
    /// Serializes a tree node to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <param name="node">The node to serialize.</param>
    /// <remarks>
    /// <para>
    /// This private method serializes a single tree node to a binary writer. It writes a flag indicating
    /// whether the node exists, then if it does, it writes whether it's a leaf node, its prediction value,
    /// and for internal nodes, the feature index, threshold, p-value, and recursively serializes child nodes.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves a single node of the decision tree to binary data.
    /// 
    /// For each node in the tree:
    /// - It first writes whether the node exists
    /// - If it's a leaf node, it saves the prediction value
    /// - If it's a decision node, it saves the feature index, threshold value, and confidence level (p-value)
    /// - It then continues to save any child nodes
    /// 
    /// This process maps the tree structure into a linear sequence of data
    /// that can be stored and later reconstructed.
    /// </para>
    /// </remarks>
    private void SerializeNode(BinaryWriter writer, ConditionalInferenceTreeNode<T>? node)
    {
        if (node == null)
        {
            writer.Write(false);
            return;
        }

        writer.Write(true);
        writer.Write(node.IsLeaf);
        writer.Write(Convert.ToDouble(node.Prediction));

        if (!node.IsLeaf)
        {
            writer.Write(node.FeatureIndex);
            writer.Write(Convert.ToDouble(node.Threshold));
            writer.Write(Convert.ToDouble(node.PValue));
            SerializeNode(writer, (ConditionalInferenceTreeNode<T>?)node.Left);
            SerializeNode(writer, (ConditionalInferenceTreeNode<T>?)node.Right);
        }
    }

    /// <summary>
    /// Deserializes a tree node from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <returns>The deserialized node, or null if no node exists at the current position.</returns>
    /// <remarks>
    /// <para>
    /// This private method deserializes a single tree node from a binary reader. It reads a flag indicating
    /// whether a node exists, then if it does, it reads whether it's a leaf node, its prediction value,
    /// and for internal nodes, the feature index, threshold, p-value, and recursively deserializes child nodes.
    /// </para>
    /// <para><b>For Beginners:</b> This method reconstructs a single node of the decision tree from binary data.
    /// 
    /// When reading each node:
    /// - It first checks if a node exists at this position
    /// - If not, it returns null
    /// - If a node exists, it reads whether it's a leaf node or a decision node
    /// - For leaf nodes, it reads the prediction value
    /// - For decision nodes, it reads the feature index, threshold value, and confidence level
    /// - It then recursively reconstructs any child nodes
    /// 
    /// This process transforms the linear sequence of data back into the
    /// original tree structure with all its branches and leaves.
    /// </para>
    /// </remarks>
    private ConditionalInferenceTreeNode<T>? DeserializeNode(BinaryReader reader)
    {
        if (!reader.ReadBoolean())
        {
            return null;
        }

        var node = new ConditionalInferenceTreeNode<T>
        {
            IsLeaf = reader.ReadBoolean(),
            Prediction = NumOps.FromDouble(reader.ReadDouble())
        };

        if (!node.IsLeaf)
        {
            node.FeatureIndex = reader.ReadInt32();
            node.Threshold = NumOps.FromDouble(reader.ReadDouble());
            node.PValue = NumOps.FromDouble(reader.ReadDouble());
            node.Left = DeserializeNode(reader);
            node.Right = DeserializeNode(reader);
        }

        return node;
    }

}
