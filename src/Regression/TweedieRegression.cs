using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Tweedie regression, a flexible generalized linear model that encompasses several distributions
/// (Poisson, Gamma, Inverse Gaussian) as special cases based on the power parameter.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Tweedie regression is a powerful family of distributions where variance is proportional to a power
/// of the mean: Var(Y) = φ × μ^p. The power parameter p determines which distribution family is used:
/// - p = 0: Normal/Gaussian (variance independent of mean)
/// - p = 1: Poisson (variance = mean)
/// - 1 &lt; p &lt; 2: Compound Poisson-Gamma (handles both zeros and positive continuous values)
/// - p = 2: Gamma (variance = mean²)
/// - p = 3: Inverse Gaussian (variance = mean³)
/// </para>
/// <para>
/// The compound Poisson-Gamma case (1 &lt; p &lt; 2) is particularly important for insurance modeling,
/// where data often has many exact zeros (no claim) mixed with positive continuous values (claim amounts).
/// </para>
/// <para>
/// The model is fitted using iteratively reweighted least squares (IRLS), a form of maximum likelihood estimation.
/// </para>
/// <para>
/// For Beginners:
/// Tweedie regression is like having a "dial" that lets you choose how the variability in your data
/// relates to the average. It's especially powerful because:
///
/// - Insurance claims: Many policies have zero claims, others have positive amounts
/// - Rainfall data: Many dry days (zero) plus positive rainfall amounts
/// - Healthcare costs: Some patients have zero costs, others have positive costs
/// - Sales data: Some products have zero sales, others have positive sales
///
/// With p between 1 and 2, Tweedie can naturally handle data that has both exact zeros and positive
/// continuous values - something that neither Poisson (counts only) nor Gamma (positive only) can do alone.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Tweedie regression for data with zeros and positive values
/// var options = new TweedieRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, mixed zero/positive targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 0.0, 3.5, 0.0, 12.4, 25.1 });
///
/// // Train with power-family variance function
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new TweedieRegression&lt;double&gt;(options))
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
public partial class TweedieRegression<T> : RegressionBase<T>
{
    /// <summary>
    /// Configuration options for the Tweedie regression model.
    /// </summary>
    private readonly TweedieRegressionOptions<T> _options;

    /// <summary>
    /// The estimated dispersion parameter φ.
    /// </summary>
    private T _dispersion;

    /// <summary>
    /// Gets the estimated dispersion parameter.
    /// </summary>
    /// <value>
    /// The dispersion parameter φ, which scales the variance: Var(Y) = φ × μ^p.
    /// </value>
    /// <remarks>
    /// <para>
    /// Unless the options fix it, training estimates it from the Pearson residuals over the residual degrees of freedom. It is
    /// NaN when no degrees of freedom are left.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The dispersion parameter tells you how spread out your data is relative to the
    /// mean raised to the power p. A smaller dispersion means more precise predictions.
    /// </para>
    /// </remarks>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Gets the power parameter used by this model.
    /// </summary>
    /// <value>The power parameter p that defines the variance-mean relationship.</value>
    /// <remarks>
    /// <para>
    /// This is the power parameter specified in the options during construction.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The power parameter determines which "type" of Tweedie distribution is being used.
    /// Common values are 1.5 for insurance data or 2 for always-positive data.
    /// </para>
    /// </remarks>
    public double PowerParameter => _options.PowerParameter;

    /// <summary>
    /// Initializes a new instance of the TweedieRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Tweedie regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// It validates that the power parameter is in a valid range.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the Tweedie regression model with your specified settings or uses
    /// default settings if none are provided. The most important setting is the power parameter,
    /// which should be chosen based on your data characteristics.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when the power parameter is in the invalid range (0, 1).</exception>
    public TweedieRegression(TweedieRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new TweedieRegressionOptions<T>(), regularization)
    {
        _options = options;
        _options.Validate();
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
    /// intercept is not penalized. A weight of 2 counts a row twice. Scikit-learn's <c>TweedieRegressor</c> with <c>alpha</c>
    /// is an L2 strength of <c>alpha</c> times the sum of the weights.
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets: above 0 for a power of 2 or more, not below 0 for a power from 1 to 2, any value otherwise.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    /// <exception cref="ArgumentException">A target is outside the range of the distribution.</exception>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        var family = GeneralizedLinearFamily.Tweedie(_options.PowerParameter);
        double? known = GeneralizedLinearFit.RequireDispersion(_options.Dispersion);
        var (l1, l2) = GetPenalty();
        var problem = GeneralizedLinearFit.Create(
            x, y, _options.UseIntercept, l1, l2, sampleWeights, _options.DecompositionType, family, GetType().Name);
        var fit = problem.Fit(family, Link, _options.MaxIterations, _options.Tolerance);
        TrainingFeatureCount = x.Columns;
        SetLeastSquaresFit(fit.ToLinearFit());
        _dispersion = NumOps.FromDouble(known ?? problem.PearsonDispersion(family, fit));
    }

    private GeneralizedLinearLink Link => _options.LinkFunction switch
    {
        TweedieLinkFunction.Log => GeneralizedLinearLink.Log,
        TweedieLinkFunction.Power => GeneralizedLinearLink.OfPower(1.0 - _options.PowerParameter),
        TweedieLinkFunction.Identity => GeneralizedLinearLink.Identity,
        _ => throw new NotSupportedException($"Unknown link function {_options.LinkFunction}."),
    };

    /// <summary>Predicts the mean of the target for every row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>The predicted means; NaN for a row whose linear predictor belongs to no mean under the link.</returns>
    public override Vector<T> Predict(Matrix<T> x) => GeneralizedLinearFit.Invert(base.Predict(x), Link);
}
