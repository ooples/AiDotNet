using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Ridge Regression (L2 regularized linear regression), which extends ordinary least squares
/// by adding a penalty term proportional to the squared magnitude of the coefficients.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Ridge Regression solves the following optimization problem:
/// minimize ||y - Xw||^2 + alpha * ||w||^2
///
/// This has a closed-form solution: w = (X^T X + alpha * I)^(-1) X^T y
///
/// The L2 penalty shrinks coefficients toward zero but never sets them exactly to zero,
/// making Ridge Regression suitable for problems where all features are expected to contribute.
/// </para>
/// <para><b>For Beginners:</b> Ridge Regression is a safer version of linear regression.
///
/// Regular linear regression can become unstable when:
/// - You have many features relative to samples
/// - Some features are highly correlated with each other
/// - The data contains noise
///
/// Ridge Regression fixes these issues by adding a "penalty" for large coefficients:
/// - It prevents any single feature from dominating the prediction
/// - It makes the model more stable and reliable
/// - It typically improves predictions on new, unseen data
///
/// Think of it like putting rubber bands on a flexible ruler - the bands (regularization)
/// keep the ruler from bending too wildly (overfitting), while still allowing it to
/// follow the general trend of the data.
///
/// Example usage:
/// ```csharp
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 11.0, 15.1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RidgeRegression&lt;double&gt;(new RidgeRegressionOptions&lt;double&gt; { Alpha = 1.0 }))
///     .Build(features, targets);
///
/// var newFeatures = new Matrix&lt;double&gt;(new double[,] { { 9.0, 10.0 } });
/// var predictions = result.Predict(newFeatures);
/// ```
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create ridge regression with L2 regularization
/// var options = new RidgeRegressionOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2.1, 3.9, 6.2, 7.8, 10.1 });
///
/// // Train with L2 penalty to prevent overfitting
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RidgeRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for new input
/// var newFeatures = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newFeatures);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Ridge Regression: Biased Estimation for Nonorthogonal Problems", "https://doi.org/10.1080/00401706.1970.10488634")]
public class RidgeRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Gets the configuration options specific to Ridge Regression.
    /// </summary>
    private new RidgeRegressionOptions<T> Options => (RidgeRegressionOptions<T>)base.Options;

    /// <summary>
    /// Initializes a new instance of the <see cref="RidgeRegression{T}"/> class.
    /// </summary>
    /// <param name="options">Configuration options for Ridge Regression. If null, default options are used.</param>
    /// <param name="regularization">Optional additional regularization strategy.</param>
    /// <remarks>
    /// <para>
    /// Creates a new Ridge Regression model with the specified options. The primary regularization
    /// is controlled by the Alpha parameter in the options. An additional regularization strategy
    /// can be provided for more complex regularization schemes.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new Ridge Regression model.
    ///
    /// You can customize the model by providing options:
    /// ```csharp
    /// // Create with default options (alpha = 1.0)
    /// var ridge = new RidgeRegression&lt;double&gt;();
    ///
    /// // Create with custom alpha
    /// var options = new RidgeRegressionOptions&lt;double&gt; { Alpha = 0.5 };
    /// var ridge = new RidgeRegression&lt;double&gt;(options);
    /// ```
    /// </para>
    /// </remarks>
    public RidgeRegression(RidgeRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new RidgeRegressionOptions<T>(), regularization)
    {
    }

    /// <summary>
    /// Trains the Ridge Regression model using the provided training data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a sample and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each sample.</param>
    /// <remarks>
    /// <para>
    /// Training computes the closed-form solution:
    /// w = (X^T X + alpha * I)^(-1) X^T y
    ///
    /// This is numerically stable due to the regularization term, which ensures the matrix
    /// X^T X + alpha * I is always invertible (positive definite).
    /// </para>
    /// <para><b>For Beginners:</b> This method teaches the model to make predictions from your data.
    ///
    /// The training process:
    /// 1. Adds an intercept column (if UseIntercept = true)
    /// 2. Computes the optimal coefficients using a direct mathematical formula
    /// 3. Stores the coefficients for making predictions later
    ///
    /// Unlike some other methods, Ridge Regression has a direct solution - no iterative
    /// optimization is needed, making training fast and deterministic.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Each row's squared error is multiplied by its weight, so a weight of 2 is the same as having the row twice.
    /// </remarks>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        var (l1, l2) = GetPenalty();
        SetLeastSquaresFit(PenalizedLeastSquares.Fit(
            x, y, Options.UseIntercept, l1, Options.Alpha + l2, sampleWeights, ridgeSolver: RidgeSolver()));
    }

    /// <summary>The solver <see cref="RidgeRegressionOptions{T}.DecompositionType"/> asks for; null is Cholesky.</summary>
    private Func<Matrix<double>, Vector<double>, Vector<double>>? RidgeSolver() => Options.DecompositionType switch
    {
        MatrixDecompositionType.Cholesky => null,
        MatrixDecompositionType.Svd => (a, b) => new SvdDecomposition<double>(a).Solve(b),
        MatrixDecompositionType.Qr => (a, b) => new QrDecomposition<double>(a).Solve(b),
        MatrixDecompositionType.Lu => (a, b) => new LuDecomposition<double>(a).Solve(b),
        _ => throw new NotSupportedException(
            $"RidgeRegression supports the Cholesky, Svd, Qr and Lu decompositions, not {Options.DecompositionType}."),
    };

    /// <summary>
    /// Gets metadata about the Ridge Regression model.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        metadata.AdditionalInfo["DecompositionType"] = Options.DecompositionType.ToString();

        return metadata;
    }

}
