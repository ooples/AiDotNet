using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements polynomial regression, which extends linear regression by fitting a polynomial equation to the data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// Polynomial regression is useful when the relationship between variables is not linear.
/// It works by creating new features that are powers of the original features (x, x², x³, etc.),
/// then applying linear regression techniques to these expanded features.
///
/// Each feature gets its own powers. There are no interaction terms such as x1 * x2, unlike scikit-learn's
/// <c>PolynomialFeatures</c>, which adds them, so with several features the two give different predictions. Add the
/// products as columns of your own when features act together.
///
/// <b>For Beginners:</b> While linear regression fits a straight line to your data,
/// polynomial regression can fit curves, allowing it to capture more complex patterns.
/// </remarks>
/// <example>
/// <code>
/// var options = new PolynomialRegressionOptions&lt;double&gt;();
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 1.0, 4.1, 9.0, 16.2, 25.0 });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PolynomialRegression&lt;double&gt;(options))
///     .Build(features, targets);
/// var prediction = result.Predict(new Matrix&lt;double&gt;(new double[,] { { 6 } }));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Applied Linear Statistical Models", "https://doi.org/10.1080/00401706.1997.10485117")]
public partial class PolynomialRegression<T> : RegressionBase<T>
{
    private readonly PolynomialRegressionOptions<T> _polyOptions;

    /// <summary>
    /// Creates a new instance of the polynomial regression model.
    /// </summary>
    /// <param name="options">
    /// Configuration options for the polynomial regression model, including the degree of the polynomial.
    /// The degree determines how complex the curve can be (e.g., degree 2 allows for parabolas).
    /// </param>
    /// <param name="regularization">
    /// Optional regularization method to prevent overfitting. Regularization adds a penalty for large 
    /// coefficient values, which helps create a more generalizable model.
    /// </param>
    /// <remarks>
    /// <b>For Beginners:</b> The degree of the polynomial determines how "curvy" your model can be.
    /// A higher degree (like 3 or 4) allows for more complex curves but may lead to overfitting
    /// if you don't have enough data.
    /// </remarks>
    public PolynomialRegression(PolynomialRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new PolynomialRegressionOptions<T>(), regularization)
    {
        _polyOptions = options;
    }

    /// <summary>
    /// Trains the polynomial regression model using the provided input features and target values.
    /// </summary>
    /// <param name="x">
    /// The input feature matrix where each row represents a data point and each column represents a feature.
    /// </param>
    /// <param name="y">
    /// The target values vector where each element corresponds to a row in the input matrix.
    /// </param>
    /// <remarks>
    /// This method:
    /// 1. Transforms the original features into polynomial features (x, x², x³, etc.)
    /// 2. Adds a constant column for the intercept if specified in the options
    /// 3. Solves the least squares equation to find the optimal coefficients
    /// 
    /// <b>For Beginners:</b> Training means finding the best curve that fits your data points.
    /// The algorithm creates additional features by raising your original features to different powers,
    /// then finds the best combination of these features to predict your target values.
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
        TrainingFeatureCount = x.Columns;
        FitLeastSquares(CreatePolynomialFeatures(x), y, sampleWeights);
    }

    /// <summary>
    /// Creates polynomial features from the original input features.
    /// </summary>
    /// <param name="x">The original input feature matrix.</param>
    /// <returns>A new matrix with polynomial features up to the specified degree.</returns>
    /// <remarks>
    /// This method transforms each feature x into multiple features: x, x², x³, etc.,
    /// up to the degree specified in the options.
    /// </remarks>
    private Matrix<T> CreatePolynomialFeatures(Matrix<T> x)
    {
        return RegressionEngineOps2.PolynomialExpand(x, _polyOptions.Degree);
    }

    /// <summary>
    /// Makes predictions using the trained polynomial regression model.
    /// </summary>
    /// <param name="input">
    /// The input feature matrix where each row represents a data point to predict and each column represents a feature.
    /// </param>
    /// <returns>
    /// A vector of predicted values, one for each row in the input matrix.
    /// </returns>
    /// <remarks>
    /// <b>For Beginners:</b> Once the model is trained, this method uses the discovered polynomial equation
    /// to predict outcomes for new data points. It first transforms the input features into polynomial features,
    /// then applies the learned coefficients to make predictions.
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var polyInput = CreatePolynomialFeatures(input);
        return base.Predict(polyInput);
    }
}
