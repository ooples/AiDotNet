using AiDotNet.Attributes;
using AiDotNet.Enums;
using Newtonsoft.Json;

namespace AiDotNet.Regression;

/// <summary>
/// Implements the AdaBoost.R2 algorithm for regression problems, an ensemble learning method that combines
/// multiple decision tree regressors to improve prediction accuracy.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <remarks>
/// <para>
/// AdaBoost.R2 (Adaptive Boosting for Regression) is an extension of the AdaBoost algorithm for regression tasks.
/// It works by training a sequence of weak regressors (decision trees) on repeatedly modified versions of the data.
/// The predictions from all regressors are then combined through a weighted median (the regression analogue of a weighted vote) to produce the final prediction.
/// </para>
/// <para>
/// In AdaBoost.R2, each training sample is assigned a weight that determines its importance during training.
/// Initially, all weights are equal. For each iteration, the weights of incorrectly predicted samples are increased
/// so that subsequent weak regressors focus more on difficult cases. The algorithm stops when the specified number
/// of estimators is reached or when the error rate exceeds 0.5.
/// </para>
/// <para><b>For Beginners:</b> AdaBoost.R2 is a powerful machine learning technique for predicting numeric values
/// (like prices, temperatures, or ages) rather than categories.
/// 
/// Think of AdaBoost.R2 as a team of experts (decision trees) working together to make predictions:
/// 1. The first "expert" makes predictions on all the training data
/// 2. The algorithm identifies which samples were predicted poorly
/// 3. The next expert pays special attention to those difficult samples
/// 4. This process repeats, creating a team of experts that each specialize in different aspects of the problem
/// 5. When making predictions, all experts "vote" on the final answer, but experts who performed better get more voting power
/// 
/// This approach is particularly effective because:
/// - It can turn a collection of "weak" learners (simple decision trees) into a "strong" learner
/// - It automatically focuses on the hardest parts of the problem
/// - It's less prone to overfitting than a single, complex model
/// 
/// AdaBoost.R2 is ideal for problems where you need high prediction accuracy and have enough training data
/// to build multiple models.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an AdaBoost.R2 regression model
/// var options = new AdaBoostR2RegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with adaptive boosting (focuses on hard-to-predict samples)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AdaBoostR2Regression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (weighted vote of all weak learners)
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
[ResearchPaper("Improving Regressors using Boosting Techniques", "https://doi.org/10.1145/3321386.3322519", Year = 1997, Authors = "Harris Drucker")]
public partial class AdaBoostR2Regression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// Initializes a new instance with default settings.
    /// </summary>
    public AdaBoostR2Regression()
        : this(new AdaBoostR2RegressionOptions())
    {
    }

    /// <summary>
    /// Options for configuring the AdaBoost.R2 regression algorithm.
    /// </summary>
    private AdaBoostR2RegressionOptions _options;

    /// <summary>
    /// The ensemble of decision trees and their corresponding weights.
    /// </summary>
    private List<(DecisionTreeRegression<T> Tree, T Weight)> _ensemble;

    /// <summary>
    /// Random number generator for creating diverse decision trees.
    /// </summary>
    private Random _random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom();

    /// <summary>
    /// Gets the number of decision trees in the ensemble.
    /// </summary>
    public override int NumberOfTrees => _options.NumberOfEstimators;

    private protected override bool AcceptsMissingFeatures => true;

    /// <summary>Member trees are DecisionTreeRegression built from these options, so they predict as soft trees when
    /// UseSoftTree is set.</summary>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override IEnumerable<DecisionTreeRegression<T>> FittedMemberTrees => _ensemble.Select(member => member.Tree);

    /// <summary>
    /// Gets the maximum depth of each decision tree in the ensemble.
    /// </summary>
    public override int MaxDepth => _options.MaxDepth;

    /// <summary>
    /// Initializes a new instance of the <see cref="AdaBoostR2Regression{T}"/> class with specified options.
    /// </summary>
    /// <param name="options">The options for configuring the AdaBoost.R2 algorithm.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the AdaBoost.R2 regression model with the specified configuration options.
    /// The options control parameters such as the number of estimators (trees) to use,
    /// the maximum depth of each tree, and the minimum number of samples required to split a node.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new AdaBoost.R2 regression model with specific settings.
    /// 
    /// The options parameter controls important settings like:
    /// - How many decision trees to create (NumberOfEstimators)
    /// - How complex each tree can be (MaxDepth)
    /// - How much data is needed to make decisions in the trees (MinSamplesSplit)
    /// 
    /// If you're not sure what values to use, the default options typically provide a good starting point
    /// for many regression problems.
    /// </para>
    /// </remarks>
    public AdaBoostR2Regression(AdaBoostR2RegressionOptions options)
        : base(options)
    {
        _options = options;
        _ensemble = new List<(DecisionTreeRegression<T> Tree, T Weight)>();
    }

    /// <summary>
    /// Trains the AdaBoost.R2 regression model on the provided input data and target values asynchronously.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to the input samples.</param>
    /// <returns>A task representing the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// This method implements the AdaBoost.R2 algorithm for regression. It trains multiple decision trees
    /// sequentially, where each tree focuses more on samples that previous trees predicted poorly.
    /// The training process consists of the following steps:
    /// 1. Initialize sample weights equally for all training samples.
    /// 2. For the specified number of estimators:
    ///    a. Train a decision tree on rows drawn with replacement in proportion to their weights.
    ///    b. Calculate prediction errors for each sample.
    ///    c. Compute the weighted average error.
    ///    d. If the average error is â‰¥ 0.5, stop the training (the learner is too weak).
    ///    e. Calculate the weight for the current tree based on its error.
    ///    f. Update sample weights to focus more on poorly predicted samples.
    /// 3. Calculate feature importances across all trees in the ensemble.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions based on your training data.
    /// 
    /// Here's what happens during training:
    /// 1. The method starts by giving equal importance to all training examples
    /// 2. For each new tree to be added to the ensemble:
    ///    - It trains a decision tree that pays attention to the importance weights
    ///    - It checks how well the tree performed on each example
    ///    - It calculates an overall error rate for the tree
    ///    - If the tree is too inaccurate (error â‰¥ 0.5), it stops adding more trees
    ///    - Otherwise, it calculates how much voting power this tree should get
    ///    - It updates the importance weights to focus more on examples that were predicted poorly
    /// 3. Finally, it calculates how important each feature (input variable) is for making predictions
    /// 
    /// This iterative process creates a diverse ensemble of trees that work together to make accurate predictions,
    /// with each tree specializing in different aspects of the problem.
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        var ensemble = new List<(DecisionTreeRegression<T> Tree, T Weight)>();
        int n = x.Rows;
        var sampleWeights = new double[n];
        sampleWeights.AsSpan().Fill(1.0);
        var cdf = new double[n];
        var drawn = new int[n];
        var predictions = new double[n];
        var errors = new double[n];

        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var yDoubles = DecisionTreeRegression<T>.ToDoubles(y);
        bool canUseFastPredict = typeof(T) == typeof(double) || typeof(T) == typeof(float);

        // Every inherited tree option reaches the trees (MinSamplesLeaf, MinImpurityDecrease and UseSoftTree were dropped)
        for (int r = 0; r < n; r++)
        {
            if (double.IsNaN(yDoubles[r]) || double.IsInfinity(yDoubles[r]))
            {
                throw new ArgumentException("Training targets must be finite.", nameof(y));
            }
        }

        var treeOptions = _options.CreateMemberTreeOptions(null);

        for (int i = 0; i < _options.NumberOfEstimators; i++)
        {
            BuildCancellation.ThrowIfRequested();
            treeOptions.Seed = _random.Next();

            // Drucker (1997) AdaBoost.R2: each regressor is grown on a sample of n rows drawn WITH REPLACEMENT with
            // probability proportional to the current weights (scikit-learn's AdaBoostRegressor does the same).
            var tree = new DecisionTreeRegression<T>(treeOptions);
            DrawWeightedBootstrap(sampleWeights, cdf, drawn);
            tree.TrainOnColumns(columns, yDoubles, drawn);

            if (canUseFastPredict)
            {
                Array.Clear(predictions, 0, n);
                tree.AddPredictionsFromColumns(columns, 1.0, predictions);
            }
            else
            {
                var preds = DecisionTreeRegression<T>.ToDoubles(tree.PredictHard(x));
                Array.Copy(preds, predictions, n);
            }

            double maxError = 0.0;
            for (int r = 0; r < n; r++)
            {
                double e = Math.Abs(yDoubles[r] - predictions[r]);
                errors[r] = e;
                if (e > maxError) maxError = e;
            }

            double averageError = 0.0;
            if (maxError > 0.0)
            {
                double weightedSum = 0.0;
                double totalWeight = 0.0;
                for (int r = 0; r < n; r++)
                {
                    weightedSum += (errors[r] / maxError) * sampleWeights[r];
                    totalWeight += sampleWeights[r];
                }
                averageError = totalWeight > 0.0 ? weightedSum / totalWeight : 0.0;
            }

            if (averageError >= 0.5)
            {
                // As scikit-learn's AdaBoostRegressor: a learner this weak ends the boosting, but the first one is
                // kept (here with unit weight), so the model always predicts with a fitted learner rather than zeros.
                // A tree option that forbids every split (e.g. MinSamplesLeaf above half the rows) gives a constant
                // first learner, the training mean of its bootstrap sample.
                if (ensemble.Count == 0)
                {
                    ensemble.Add((tree, NumOps.One));
                }

                break;
            }

            double effectiveError = averageError < 1e-10 ? 1e-10 : averageError;
            double beta = effectiveError / (1.0 - effectiveError);
            if (beta < 1e-10) beta = 1e-10;
            double weight = Math.Log(1.0 / beta);

            ensemble.Add((tree, NumOps.FromDouble(weight)));

            if (maxError > 0.0)
            {
                double sumWeights = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double w = sampleWeights[r] * Math.Pow(beta, 1.0 - errors[r] / maxError);
                    sampleWeights[r] = w;
                    sumWeights += w;
                }
                if (sumWeights > 0.0)
                {
                    double invSum = 1.0 / sumWeights;
                    for (int r = 0; r < n; r++) sampleWeights[r] *= invSum;
                }
            }
        }

        _ensemble.Clear();
        _ensemble.AddRange(ensemble);
        RecordColumnSpreads(columns);
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// Makes predictions on new data using the trained ensemble of decision trees asynchronously.
    /// </summary>
    /// <param name="input">The input features matrix where each row is a sample to predict.</param>
    /// <returns>A task representing the asynchronous operation, containing the predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method makes predictions for new data points using the trained AdaBoost.R2 ensemble.
    /// The prediction process consists of the following steps:
    /// 1. For each decision tree in the ensemble:
    ///    a. Generate predictions for all input samples.
    ///    b. Multiply the predictions by the tree's weight.
    /// 2. Take the weighted median of all tree predictions for each sample.
    /// 
    /// The predictions are processed in parallel to improve performance on multi-core systems.
    /// </para>
    /// <para><b>For Beginners:</b> This method uses the trained model to make predictions on new data.
    /// 
    /// Here's how the prediction works:
    /// 1. Each decision tree in the ensemble makes its own prediction for each input sample
    /// 2. These predictions are weighted by how well each tree performed during training
    ///    (better trees have more influence on the final result)
    /// 3. The weighted median of the predictions is the final prediction for each sample
    /// 
    /// The method uses parallel processing to make predictions faster on computers with multiple
    /// processing cores. This means that multiple trees can make their predictions simultaneously,
    /// speeding up the overall prediction process.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Extracts double estimator weights for flat weighted median prediction.")]
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        // Handle empty ensemble case
        int count = _ensemble.Count;
        int rows = input.Rows;
        if (count == 0)
        {
            return new Vector<T>(new T[rows]); // Return zeros
        }

        var weights = new double[count];
        double totalWeight = 0.0;
        for (int k = 0; k < count; k++)
        {
            double w = NumOps.ToDouble(_ensemble[k].Weight);
            weights[k] = w;
            totalWeight += w;
        }

        if (!UseSoftTree && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var flatTrees = new DecisionTreeRegression<T>.FlatRegressionTree[count];
            bool allFlat = true;
            for (int k = 0; k < count; k++)
            {
                if (_ensemble[k].Tree.FeatureImportances.Length > 0 && input.Columns != _ensemble[k].Tree.FeatureImportances.Length) { allFlat = false; break; }
                var flat = _ensemble[k].Tree.Flatten();
                if (flat is null) { allFlat = false; break; }
                flatTrees[k] = flat;
            }

            if (allFlat)
            {
                if (totalWeight == 0.0)
                {
                    return await DecisionTreeRegression<T>.FlatRegressionTree.PredictEnsembleAsync(
                        input, flatTrees, 0.0, 1.0 / count, NumOps).ConfigureAwait(false);
                }

                return PredictWeightedMedianFlat(input, flatTrees, weights, totalWeight);
            }
        }

        // Handle case where all weights sum to 0
        if (totalWeight == 0.0)
        {
            // Use unweighted average instead
            T sumWeightsT = NumOps.FromDouble(count);

            var result0 = Engine.FillZero<T>(rows);
            foreach (var (tree, _) in _ensemble)
            {
                result0 = Engine.Add(result0, tree.Predict(input));
            }
            return Engine.Divide(result0, sumWeightsT);
        }

        var tasks = _ensemble.Select(treeWeight => ParallelProcessingHelper.Run(() => treeWeight.Tree.Predict(input)));
        var predictions = await ParallelProcessingHelper.ProcessTasksInParallel(tasks).ConfigureAwait(false);

        // Drucker's AdaBoost.R2 predicts the WEIGHTED MEDIAN of the regressors, weights log(1/beta): the smallest
        // prediction whose cumulative weight reaches half the total.
        var stacked = Engine.TensorStack(predictions.Select(p => p.AsTensor()).ToArray(), 0);
        return WeightedMedian(stacked, rows);
    }

    [AiDotNet.Attributes.ScalarKernel("Per-row flat tree evaluation and weighted median with reusable buffers.")]
    private Vector<T> PredictWeightedMedianFlat(
        Matrix<T> input,
        DecisionTreeRegression<T>.FlatRegressionTree[] flatTrees,
        double[] weights,
        double totalWeight)
    {
        int rows = input.Rows;
        int cols = input.Columns;
        int estimators = flatTrees.Length;
        double half = 0.5 * totalWeight;
        var result = new T[rows];
        var rowPreds = new double[estimators];
        var rowWeights = new double[estimators];

#if NET7_0_OR_GREATER
        bool isDouble = typeof(T) == typeof(double);
#else
        bool isDouble = false;
#endif
        double[] rowBuf = isDouble ? Array.Empty<double>() : new double[cols];

        for (int row = 0; row < rows; row++)
        {
            ReadOnlySpan<double> rowSpan;
#if NET7_0_OR_GREATER
            if (isDouble)
            {
                var src = input.GetRowReadOnlySpan(row);
                rowSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                    ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                        ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src)), src.Length);
            }
            else
#endif
            {
                var src = input.GetRowReadOnlySpan(row);
                for (int c = 0; c < cols; c++) rowBuf[c] = NumOps.ToDouble(src[c]);
                rowSpan = rowBuf;
            }

            for (int k = 0; k < estimators; k++)
            {
                rowPreds[k] = flatTrees[k].PredictRow(rowSpan);
                rowWeights[k] = weights[k];
            }

            Array.Sort(rowPreds, rowWeights);

            double cumulative = 0.0;
            int pick = estimators - 1;
            for (int k = 0; k < estimators; k++)
            {
                cumulative += rowWeights[k];
                if (cumulative >= half)
                {
                    pick = k;
                    break;
                }
            }

            result[row] = NumOps.FromDouble(rowPreds[pick]);
        }

        return new Vector<T>(result);
    }

    [AiDotNet.Attributes.ScalarKernel("A weighted median walks each row's sorted predictions accumulating weights until half the total.")]
    private Vector<T> WeightedMedian(Tensor<T> stacked, int rows)
    {
        var weights = _ensemble.Select(e => NumOps.ToDouble(e.Weight)).ToArray();
        var (sorted, order) = Engine.TensorSort(stacked, 0, false);
        var sortedValues = sorted.ToArray();
        var sortedOrder = order.ToArray();
        int estimators = weights.Length;
        double half = 0.5 * weights.Sum();
        var result = new T[rows];
        for (int row = 0; row < rows; row++)
        {
            double cumulative = 0.0;
            int pick = estimators - 1;
            for (int k = 0; k < estimators; k++)
            {
                cumulative += weights[sortedOrder[(k * rows) + row]];
                if (cumulative >= half)
                {
                    pick = k;
                    break;
                }
            }

            result[row] = sortedValues[(pick * rows) + row];
        }

        return new Vector<T>(result);
    }

    /// <summary>
    /// Calculates the absolute error between the target values and predictions.
    /// </summary>
    /// <param name="y">The true target values.</param>
    /// <param name="predictions">The predicted values.</param>
    /// <returns>A vector of absolute errors for each sample.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the absolute error between the true target values and the predicted values
    /// for each sample. The absolute error is used in AdaBoost.R2 to evaluate the performance of
    /// each weak learner and to update the sample weights.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how far off each prediction is from the true value.
    /// 
    /// The absolute error is simply the absolute value of the difference between the actual value
    /// and the predicted value. For example:
    /// - If the true value is 10 and the prediction is 12, the error is |10-12| = 2
    /// - If the true value is 10 and the prediction is 7, the error is |10-7| = 3
    /// 
    /// This error measure treats over-predictions and under-predictions equally, focusing only on
    /// the magnitude of the error. These error values are used to determine which samples need more
    /// attention in the next round of training.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Draws row indices with replacement, each row with probability proportional to its
    /// weight: inverse-CDF sampling of the normalized cumulative weights into reusable buffers.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("In-place CDF and binary search for weighted bootstrap sampling.")]
    private void DrawWeightedBootstrap(double[] sampleWeights, double[] cdf, int[] drawn)
    {
        int n = sampleWeights.Length;
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            sum += sampleWeights[i];
            cdf[i] = sum;
        }
        if (sum > 0.0)
        {
            double invSum = 1.0 / sum;
            for (int i = 0; i < n; i++) cdf[i] *= invSum;
        }
        cdf[n - 1] = 1.0;

        int last = n - 1;
        for (int i = 0; i < drawn.Length; i++)
        {
            double u = _random.NextDouble();
            int idx = Array.BinarySearch(cdf, u);
            if (idx < 0) idx = ~idx;
            if (idx > last) idx = last;
            drawn[i] = idx;
        }
    }

    /// <summary>
    /// Calculates the weighted average error used in the AdaBoost.R2 algorithm.
    /// </summary>
    /// <param name="errors">The absolute errors for each sample.</param>
    /// <param name="sampleWeights">The weights assigned to each sample.</param>
    /// <returns>The weighted average error.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the weighted average error as defined in the AdaBoost.R2 algorithm.
    /// It first normalizes the errors by dividing by the maximum error, then computes a weighted
    /// average using the sample weights. This average error is used to determine the weight of
    /// the current weak learner in the ensemble and to decide whether to continue training.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how well (or poorly) a decision tree performed overall.
    /// 
    /// The process involves:
    /// 1. Finding the largest error in the predictions
    /// 2. Dividing all errors by this maximum error to normalize them to a 0-1 scale
    /// 3. Weighting these normalized errors by the importance of each sample
    /// 4. Calculating the weighted average to get a single error value for the tree
    /// 
    /// This average error value has an important role:
    /// - It determines how much influence the tree will have in the final ensemble
    /// - If it's too high (â‰¥ 0.5), the tree is considered too weak and training stops
    /// </para>
    /// </remarks>
    // Old methods replaced by CalculateAverageError(4-arg) and UpdateSampleWeightsInPlace above

    /// <summary>
    /// Updates the sample weights for the next iteration of AdaBoost.R2.
    /// </summary>
    /// <param name="sampleWeights">The current sample weights.</param>
    /// <param name="errors">The absolute errors for each sample.</param>
    /// <param name="beta">The beta value calculated from the weighted average error.</param>
    /// <returns>The updated sample weights.</returns>
    /// <remarks>
    /// <para>
    /// This method updates the sample weights for the next iteration of the AdaBoost.R2 algorithm.
    /// The weights are updated according to the formula: w_i = w_i * beta^(1 - e_i/max(e)),
    /// where w_i is the weight of sample i, e_i is the error of sample i, and max(e) is the maximum error.
    /// The weights are then normalized to sum to 1. This update increases the weights of samples
    /// with high relative errors, causing the next weak learner to focus more on those samples.
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts how important each training example will be 
    /// for the next decision tree.
    /// 
    /// The weight update process works like this:
    /// 1. Examples that were predicted accurately (small errors) get their weights reduced
    /// 2. Examples that were predicted poorly (large errors) get their weights increased
    /// 3. The beta parameter (which is based on the overall error) controls how aggressive this adjustment is
    /// 4. All weights are normalized to sum to 1, maintaining their relative importance
    /// 
    /// This weighting scheme is the key to AdaBoost's power:
    /// - It forces each new tree to focus on the examples that previous trees struggled with
    /// - It creates diversity in the ensemble, with each tree specializing in different aspects of the problem
    /// - It helps the overall model learn from its mistakes and continuously improve
    /// </para>
    /// </remarks>

    /// <summary>
    /// Calculates the feature importances across all trees in the ensemble asynchronously.
    /// </summary>
    /// <param name="numFeatures">The number of features in the input data.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the importance of each feature in making predictions, based on
    /// the trained ensemble of decision trees. The feature importance for each tree is weighted
    /// by the tree's weight in the ensemble, and then the weighted importances are summed across
    /// all trees. This provides insight into which features are most influential in the model's
    /// predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how important each input feature is
    /// for making accurate predictions.
    /// 
    /// Feature importance tells you which input variables have the most influence on the model's predictions.
    /// For example, if you're predicting house prices:
    /// - High feature importance for "square footage" would indicate that size strongly affects price
    /// - Low feature importance for "house color" would suggest color doesn't matter much for price
    /// 
    /// In AdaBoost.R2, the feature importance calculation:
    /// 1. Gets the importance of each feature from each decision tree
    /// 2. Weights these importances by how much influence each tree has in the ensemble
    /// 3. Combines them to get an overall importance score for each feature
    /// 
    /// This information is valuable for:
    /// - Understanding which factors drive your predictions
    /// - Simplifying your model by potentially removing unimportant features
    /// - Gaining insights into the underlying patterns in your data
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("Weighted feature importance accumulation across ensemble trees.")]
    protected override Task CalculateFeatureImportancesAsync(int numFeatures)
    {
        double totalWeight = 0.0;
        for (int k = 0; k < _ensemble.Count; k++)
        {
            totalWeight += NumOps.ToDouble(_ensemble[k].Weight);
        }

        var importances = new double[numFeatures];
        if (totalWeight > 0.0)
        {
            double invTotal = 1.0 / totalWeight;
            for (int k = 0; k < _ensemble.Count; k++)
            {
                var (tree, weight) = _ensemble[k];
                double w = NumOps.ToDouble(weight) * invTotal;
                for (int f = 0; f < numFeatures; f++)
                {
                    importances[f] += NumOps.ToDouble(tree.GetFeatureImportance(f)) * w;
                }
            }
        }

        var result = new T[numFeatures];
        for (int f = 0; f < numFeatures; f++) result[f] = NumOps.FromDouble(importances[f]);
        FeatureImportances = new Vector<T>(result);
        return Task.CompletedTask;
    }

    /// <summary>
    /// Gets metadata about the trained model.
    /// </summary>
    /// <returns>A <see cref="ModelMetaData{T}"/> object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the trained AdaBoost.R2 regression model, including
    /// the model type, configuration options, and feature importances.
    /// This information can be useful for model management, comparison, and documentation.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides information about the trained model,
    /// which can be useful for documentation or comparison with other models.
    /// 
    /// The metadata includes:
    /// - The type of model (AdaBoost.R2)
    /// - Configuration settings like the number of trees and their maximum depth
    /// - Feature importance scores
    /// 
    /// This information helps you keep track of different models you've trained and understand
    /// their characteristics without having to retrain or examine the internal structure.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfEstimators", _options.NumberOfEstimators },
                { "MaxDepth", _options.MaxDepth },
                { "MinSamplesSplit", _options.MinSamplesSplit },
                { "MaxFeatures", _options.MaxFeatures },
                { "FeatureImportances", FeatureImportances }
            }
        };
    }

}
