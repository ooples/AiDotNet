using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Lasso Regression (L1 regularized linear regression), which extends ordinary least squares
/// by adding a penalty term proportional to the absolute magnitude of the coefficients.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Lasso Regression solves the following optimization problem:
/// minimize (1/2n) * ||y - Xw||^2 + alpha * ||w||_1
///
/// Unlike Ridge Regression, Lasso uses coordinate descent optimization because
/// the L1 penalty is not differentiable at zero.
///
/// The L1 penalty can shrink coefficients exactly to zero, making Lasso
/// useful for automatic feature selection.
/// </para>
/// <para><b>For Beginners:</b> Lasso Regression automatically selects important features.
///
/// While Ridge Regression keeps all features but shrinks their coefficients,
/// Lasso can completely eliminate unimportant features by setting their
/// coefficients to zero. This is useful when:
/// - You have many features and want to identify the most important ones
/// - You want a simpler, more interpretable model
/// - You suspect only a few features actually matter
///
/// Example usage:
/// ```csharp
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 11.0, 15.1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LassoRegression&lt;double&gt;(new LassoRegressionOptions&lt;double&gt; { Alpha = 1.0 }))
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
/// var options = new LassoRegressionOptions&lt;double&gt;();
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2, 0 }, { 3, 4, 0 }, { 5, 6, 0 }, { 7, 8, 0 }, { 9, 10, 0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.1, 3.9, 6.2, 7.8, 10.1 });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LassoRegression&lt;double&gt;(options))
///     .Build(features, targets);
/// var prediction = result.Predict(new Matrix&lt;double&gt;(new double[,] { { 11, 12, 0 } }));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Regression)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Regression Shrinkage and Selection via the Lasso", "https://doi.org/10.1111/j.2517-6161.1996.tb02080.x")]
public partial class LassoRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Gets the configuration options specific to Lasso Regression.
    /// </summary>
    private new LassoRegressionOptions<T> Options => (LassoRegressionOptions<T>)base.Options;

    /// <summary>
    /// Stores the number of iterations used in the last training.
    /// </summary>
    private int _iterationsUsed;

    /// <summary>
    /// Initializes a new instance of the <see cref="LassoRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Configuration options for Lasso Regression. If null, default options are used.</param>
    /// <param name="regularization">Optional additional regularization strategy.</param>
    /// <remarks>
    /// <para>
    /// Creates a new Lasso Regression model with the specified options. The primary regularization
    /// is controlled by the Alpha parameter in the options.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Lasso Regression model.
    ///
    /// You can customize the model by providing options:
    /// ```csharp
    /// // Create with default options (alpha = 1.0)
    /// var lasso = new LassoRegression&lt;double&gt;();
    ///
    /// // Create with custom alpha (more aggressive feature selection)
    /// var options = new LassoRegressionOptions&lt;double&gt; { Alpha = 2.0 };
    /// var lasso = new LassoRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public LassoRegression(LassoRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new LassoRegressionOptions<T>(), regularization)
    {
    }

    /// <summary>
    /// Trains the Lasso Regression model using coordinate descent optimization.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each sample.</param>
    /// <remarks>
    /// <para>
    /// Training uses coordinate descent optimization, which updates one coefficient at a time
    /// while holding others fixed. For each coefficient, the update uses the soft-thresholding
    /// operator to apply the L1 penalty.
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions from your data.
    ///
    /// The training process uses an iterative algorithm called coordinate descent:
    /// 1. Start with all coefficients at zero (or warm start from previous solution)
    /// 2. For each feature, compute the optimal coefficient value
    /// 3. Apply "soft thresholding" which can set small values to exactly zero
    /// 4. Repeat until coefficients stop changing significantly
    ///
    /// This approach is slower than Ridge Regression's direct solution, but it's
    /// the only way to get exact zero coefficients for feature selection.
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
            x, y, Options.UseIntercept, alpha + l1, l2,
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
    /// Gets metadata about the Lasso Regression model.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        metadata.AdditionalInfo["MaxIterations"] = Options.MaxIterations;
        metadata.AdditionalInfo["Tolerance"] = Options.Tolerance;
        metadata.AdditionalInfo["IterationsUsed"] = _iterationsUsed;
        metadata.AdditionalInfo["NumberOfSelectedFeatures"] = NumberOfSelectedFeatures;

        return metadata;
    }

}
