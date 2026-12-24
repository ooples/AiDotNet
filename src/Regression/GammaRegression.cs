using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Gamma regression, a generalized linear model for positive continuous data with right-skewed distributions.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Gamma regression is appropriate when the response variable is positive continuous and often right-skewed,
/// with variance that increases with the mean. It's commonly used for modeling durations, costs, and other
/// positive quantities where the coefficient of variation is approximately constant.
/// </para>
/// <para>
/// The Gamma distribution has two parameters: shape (k) and scale (θ), with:
/// - Mean: μ = k × θ
/// - Variance: μ²/k = φ × μ², where φ = 1/k is the dispersion parameter
/// </para>
/// <para>
/// The model is fitted using iteratively reweighted least squares (IRLS), a form of maximum likelihood estimation.
/// </para>
/// <para>
/// For Beginners:
/// Gamma regression is used when you're trying to predict positive continuous values that are often right-skewed
/// (meaning most values are small but some are very large). Common examples include:
/// - Insurance claim amounts
/// - Hospital length of stay
/// - Income levels
/// - Time until an event occurs
/// - Costs and prices
///
/// Unlike linear regression which can predict negative values, Gamma regression ensures predictions are always
/// positive. It also handles the common pattern where larger values tend to be more variable.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Gamma regression for positive right-skewed data
/// var options = new GammaRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, positive targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 1.5, 4.2, 8.7, 15.3, 25.1 });
///
/// // Train with log link function (predictions always positive)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GammaRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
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
public partial class GammaRegression<T> : RegressionBase<T>
{

    /// <summary>
    /// Configuration options for the Gamma regression model.
    /// </summary>
    private readonly GammaRegressionOptions<T> _options;

    /// <summary>
    /// The estimated dispersion parameter (φ = 1/shape).
    /// </summary>
    private T _dispersion;

    // Older files can represent either mean or linear predictions. The importer chooses for unmarked files.
    private bool _predictsLinearly;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("GammaRegression._predictsLinearly", () => _predictsLinearly = _options.LegacyLinearPrediction);
    }

    /// <summary>
    /// Gets the estimated dispersion parameter.
    /// </summary>
    /// <value>
    /// The dispersion parameter φ, which controls the variance relative to the mean.
    /// For Gamma distribution, Variance = φ × μ².
    /// </value>
    /// <remarks>
    /// <para>
    /// Unless the options fix it, training estimates it from the Pearson residuals over the residual degrees of freedom. It is
    /// NaN when no degrees of freedom are left.
    /// Smaller values indicate less spread in the data relative to the mean.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The dispersion parameter tells you how spread out your data is relative to its average.
    /// A smaller dispersion means the predictions are more precise; a larger dispersion means
    /// there's more variability in the actual values around the predicted values.
    /// </para>
    /// </remarks>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Initializes a new instance of the GammaRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Gamma regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the Gamma regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public GammaRegression(GammaRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new GammaRegressionOptions<T>(), regularization)
    {
        _options = options;
        _dispersion = NumOps.FromDouble(_options.Dispersion ?? 1.0);
    }

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>Fits the model by iteratively reweighted least squares.</summary>
    /// <remarks>
    /// The objective is half the weighted deviance plus the penalty of the configured regularizer: strength/2 times the
    /// squared coefficients for L2, strength times their absolute values for L1, and their mix for Elastic Net. The
    /// intercept is not penalized. A weight of 2 counts a row twice. Scikit-learn's <c>GammaRegressor</c> with <c>alpha</c>
    /// is an L2 strength of <c>alpha</c> times the sum of the weights.
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets, all above 0.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    /// <exception cref="ArgumentException">A target is 0 or less.</exception>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        var family = GeneralizedLinearFamily.Tweedie(2.0);
        double? known = GeneralizedLinearFit.RequireDispersion(_options.Dispersion);
        var (l1, l2) = GetPenalty();
        var problem = GeneralizedLinearFit.Create(
            x, y, _options.UseIntercept, l1, l2, sampleWeights, _options.DecompositionType, family, GetType().Name);
        var fit = problem.Fit(family, Link, _options.MaxIterations, _options.Tolerance);
        TrainingFeatureCount = x.Columns;
        SetLeastSquaresFit(fit.ToLinearFit());
        _predictsLinearly = false;
        _dispersion = NumOps.FromDouble(known ?? problem.PearsonDispersion(family, fit));
    }

    private GeneralizedLinearLink Link => _options.LinkFunction switch
    {
        GammaLinkFunction.Log => GeneralizedLinearLink.Log,
        GammaLinkFunction.Inverse => GeneralizedLinearLink.OfPower(-1.0),
        GammaLinkFunction.Identity => GeneralizedLinearLink.Identity,
        _ => throw new NotSupportedException($"Unknown link function {_options.LinkFunction}."),
    };

    /// <summary>Predicts the mean of the target for every row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>The predicted means; NaN for a row whose linear predictor belongs to no mean under the link.</returns>
    public override Vector<T> Predict(Matrix<T> x)
        => _predictsLinearly ? base.Predict(x) : GeneralizedLinearFit.Invert(base.Predict(x), Link);
}
