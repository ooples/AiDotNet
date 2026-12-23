using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Elastic Net Regression (combined L1 and L2 regularized linear regression),
/// which extends ordinary least squares by adding both L1 (Lasso) and L2 (Ridge) penalty terms.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Elastic Net Regression solves the following optimization problem:
/// minimize (1/2n) * ||y - Xw||^2 + alpha * l1_ratio * ||w||_1 + alpha * (1 - l1_ratio) * ||w||^2 / 2
///
/// Like Lasso, Elastic Net uses coordinate descent optimization because
/// the L1 penalty is not differentiable at zero.
///
/// Elastic Net combines the benefits of both Ridge and Lasso:
/// - Feature selection from L1 (can set coefficients to exactly zero)
/// - Stability with correlated features from L2 (groups correlated features together)
/// </para>
/// <para><b>For Beginners:</b> Elastic Net gives you the best of both worlds.
///
/// Lasso is great at selecting important features, but when features are correlated,
/// it tends to arbitrarily pick one and zero out the others. Ridge handles correlated
/// features well but doesn't do feature selection.
///
/// Elastic Net solves both problems:
/// - It can still set coefficients to zero (like Lasso) for feature selection
/// - It groups correlated features together (like Ridge) instead of picking arbitrarily
///
/// Example usage:
/// ```csharp
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 11.0, 15.1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ElasticNetRegression&lt;double&gt;(new ElasticNetRegressionOptions&lt;double&gt; { Alpha = 1.0, L1Ratio = 0.5 }))
///     .Build(features, targets);
///
/// var newFeatures = new Matrix&lt;double&gt;(new double[,] { { 9.0, 10.0 } });
/// var predictions = result.Predict(newFeatures);
///
/// // Check which features were selected (non-zero coefficients)
/// var selectedFeatures = result.GetActiveFeatureIndices();
/// ```
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var options = new ElasticNetRegressionOptions&lt;double&gt;();
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.1, 3.9, 6.2, 7.8, 10.1 });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ElasticNetRegression&lt;double&gt;(options))
///     .Build(features, targets);
/// var prediction = result.Predict(new Matrix&lt;double&gt;(new double[,] { { 11, 12 } }));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Regularization and Variable Selection via the Elastic Net", "https://doi.org/10.1111/j.1467-9868.2005.00503.x", Year = 2005, Authors = "Hui Zou, Trevor Hastie")]
public partial class ElasticNetRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Gets the configuration options specific to Elastic Net Regression.
    /// </summary>
    private new ElasticNetRegressionOptions<T> Options => (ElasticNetRegressionOptions<T>)base.Options;

    /// <summary>
    /// Stores the number of iterations used in the last training.
    /// </summary>
    private int _iterationsUsed;

    /// <summary>
    /// Initializes a new instance of the <see cref="ElasticNetRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Configuration options for Elastic Net Regression. If null, default options are used.</param>
    /// <param name="regularization">Optional additional regularization strategy.</param>
    /// <remarks>
    /// <para>
    /// Creates a new Elastic Net Regression model with the specified options. The primary regularization
    /// is controlled by the Alpha and L1Ratio parameters in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Elastic Net Regression model.
    ///
    /// You can customize the model by providing options:
    /// ```csharp
    /// // Create with default options (alpha = 1.0, l1_ratio = 0.5)
    /// var elasticNet = new ElasticNetRegression&lt;double&gt;();
    ///
    /// // Create with custom parameters (more Lasso-like)
    /// var options = new ElasticNetRegressionOptions&lt;double&gt; { Alpha = 1.0, L1Ratio = 0.7 };
    /// var elasticNet = new ElasticNetRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public ElasticNetRegression(ElasticNetRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new ElasticNetRegressionOptions<T>(), regularization)
    {
    }

    /// <summary>
    /// Trains the Elastic Net Regression model using coordinate descent optimization.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each sample.</param>
    /// <remarks>
    /// <para>
    /// Training uses coordinate descent optimization, which updates one coefficient at a time
    /// while holding others fixed. For each coefficient, the update uses a modified soft-thresholding
    /// operator that accounts for both L1 and L2 penalties.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions from your data.
    ///
    /// The training process uses coordinate descent similar to Lasso:
    /// 1. Start with all coefficients at zero (or warm start from previous solution)
    /// 2. For each feature, compute the optimal coefficient value
    /// 3. Apply soft thresholding with L1 penalty, scaled by L2 penalty
    /// 4. Repeat until coefficients stop changing significantly
    ///
    /// The L2 penalty makes the solution more stable and helps when features are correlated.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    /// <remarks>
    /// The weights are scaled to average 1, as in scikit-learn, so only their ratios matter and <c>Alpha</c> keeps its
    /// meaning.
    /// </remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        // Alpha multiplies the penalty next to a mean squared error over 2, as in scikit-learn; the solver's data term
        // is the weighted sum over the rows.
        double alpha = Options.Alpha
            * (sampleWeights is null ? x.Rows : sampleWeights.AsTensor().Cast<double>().ToArray().Sum());
        var (l1, l2) = GetPenalty();
        double[]? start = Options.WarmStart && Coefficients.Length > 0 && Coefficients.Length == x.Columns
            ? Coefficients.Select(NumOps.ToDouble).ToArray()
            : null;
        var fit = PenalizedLeastSquares.Fit(
            x, y, Options.UseIntercept, alpha * Options.L1Ratio + l1, alpha * (1.0 - Options.L1Ratio) + l2,
            sampleWeights, maxIterations: Options.MaxIterations, tolerance: Options.Tolerance, start: start);
        _iterationsUsed = fit.Iterations;
        SetLeastSquaresFit(fit);
    }

    /// <summary>
    /// Gets the number of iterations used in the last training.
    /// </summary>
    public int IterationsUsed => _iterationsUsed;

    /// <summary>
    /// Gets the number of non-zero coefficients (selected features).
    /// </summary>
    public int NumberOfSelectedFeatures => GetActiveFeatureIndices().Count();

    /// <summary>
    /// Gets metadata about the Elastic Net Regression model.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        metadata.AdditionalInfo["L1Ratio"] = Options.L1Ratio;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Tolerance"] = Options.Tolerance;
        metadata.AdditionalInfo["IterationsUsed"] = _iterationsUsed;
        metadata.AdditionalInfo["NumberOfSelectedFeatures"] = NumberOfSelectedFeatures;

        return metadata;
    }

}
