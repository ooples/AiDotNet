using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Poisson regression, a generalized linear model used for modeling count data and contingency tables.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Poisson regression is appropriate when the dependent variable represents counts, such as the number of occurrences
/// of an event in a fixed period of time or space. It assumes that the response variable follows a Poisson distribution
/// and uses a log link function to relate the expected value of the response to the linear predictor.
/// </para>
/// <para>
/// The model is fitted using iteratively reweighted least squares (IRLS), a form of maximum likelihood estimation.
/// </para>
/// <para>
/// For Beginners:
/// Poisson regression is used when you're trying to predict counts (like number of customer visits, number of accidents,
/// etc.). Unlike linear regression, it ensures predictions are always non-negative and can handle cases where the
/// variance increases with the mean, which is common in count data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Poisson regression for count data
/// var options = new PoissonRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, count targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3, 8, 15, 25, 40 });
///
/// // Train with log link function (predictions always non-negative)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new PoissonRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict count for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Generalized Linear Models", "https://doi.org/10.1007/978-1-4899-3242-6")]
public partial class PoissonRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the Poisson regression model.
    /// </summary>
    /// <value>
    /// Contains settings like maximum iterations and convergence tolerance.
    /// </value>
    private readonly PoissonRegressionOptions<T> _options;


    /// <summary>
    /// Shift applied to y to make it positive (0 if y was already positive).
    /// </summary>

    private T _yShift;


    /// <summary>
    /// Initializes a new instance of the PoissonRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Poisson regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the Poisson regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public PoissonRegression(PoissonRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new PoissonRegressionOptions<T>(), regularization)
    {
        _yShift = NumOps.Zero;
        _options = options;
    }

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>Fits the model by iteratively reweighted least squares.</summary>
    /// <remarks>
    /// The objective is half the weighted deviance plus the penalty of the configured regularizer: strength/2 times the
    /// squared coefficients for L2, strength times their absolute values for L1, and their mix for Elastic Net. The
    /// intercept is not penalized. A weight of 2 counts a row twice. Scikit-learn's <c>PoissonRegressor</c> with <c>alpha</c>
    /// is an L2 strength of <c>alpha</c> times the sum of the weights.
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The counts or rates, none below 0.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    /// <exception cref="ArgumentException">A target is below 0.</exception>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        var family = GeneralizedLinearFamily.Tweedie(1.0);
        var (l1, l2) = GetPenalty();
        var problem = GeneralizedLinearFit.Create(
            x, y, _options.UseIntercept, l1, l2, sampleWeights, _options.DecompositionType, family, GetType().Name);
        var fit = problem.Fit(family, GeneralizedLinearLink.Log, _options.MaxIterations, _options.Tolerance);
        TrainingFeatureCount = x.Columns;
        SetLeastSquaresFit(fit.ToLinearFit());
        _yShift = NumOps.Zero;
    }

    /// <summary>Predicts the expected count for every row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>The predicted means.</returns>
    public override Vector<T> Predict(Matrix<T> x)
    {
        var means = GeneralizedLinearFit.Invert(base.Predict(x), GeneralizedLinearLink.Log);

        // Only a model serialized before the target shift was removed carries one.
        return NumOps.GreaterThan(_yShift, NumOps.Zero)
            ? RegressionEngineOps2.AddScalar(means, NumOps.Negate(_yShift))
            : means;
    }
}
