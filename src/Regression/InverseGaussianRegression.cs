using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Inverse Gaussian regression, a generalized linear model for positive continuous data
/// with variance proportional to the cube of the mean.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Inverse Gaussian distribution (also known as Wald distribution) is appropriate for modeling
/// positive continuous response variables with heavy right tails. It's commonly used for modeling
/// response times, waiting times, and first passage times.
/// </para>
/// <para>
/// The Inverse Gaussian distribution has two parameters: μ (mean) and λ (shape), with:
/// - Mean: μ
/// - Variance: μ³/λ = φ × μ³, where φ = 1/λ is the dispersion parameter
/// </para>
/// <para>
/// The model is fitted using iteratively reweighted least squares (IRLS), a form of maximum likelihood estimation.
/// </para>
/// <para>
/// For Beginners:
/// Inverse Gaussian regression is used when you're trying to predict positive continuous values that have
/// heavy right tails (meaning extreme large values are possible and have high variability). Common examples include:
/// - Response times in cognitive experiments
/// - Time until failure for mechanical systems
/// - First passage times in physics
/// - Waiting times in queuing systems
///
/// Compared to Gamma regression which has variance proportional to μ², Inverse Gaussian has variance
/// proportional to μ³, meaning it handles even heavier tails where large values are much more variable.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Inverse Gaussian regression for heavy right-tailed positive data
/// var options = new InverseGaussianRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, positive targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 0.8, 2.3, 5.1, 12.4, 28.7 });
///
/// // Train with IRLS for maximum likelihood estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new InverseGaussianRegression&lt;double&gt;(options))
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
public partial class InverseGaussianRegression<T> : RegressionBase<T>
{

    /// <summary>
    /// Configuration options for the Inverse Gaussian regression model.
    /// </summary>
    private readonly InverseGaussianRegressionOptions<T> _options;

    /// <summary>
    /// The estimated dispersion parameter (φ = 1/λ).
    /// </summary>
    private T _dispersion;

    // Older files can represent either mean or linear predictions. The importer chooses for unmarked files.
    private bool _predictsLinearly;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("InverseGaussianRegression._predictsLinearly", () => _predictsLinearly = _options.LegacyLinearPrediction);
    }

    /// <summary>
    /// Gets the estimated dispersion parameter.
    /// </summary>
    /// <value>
    /// The dispersion parameter φ, which controls the variance relative to the mean cubed.
    /// For Inverse Gaussian distribution, Variance = φ × μ³.
    /// </value>
    /// <remarks>
    /// <para>
    /// Unless the options fix it, training estimates it from the Pearson residuals over the residual degrees of freedom. It is
    /// NaN when no degrees of freedom are left.
    /// Smaller values indicate less spread in the data relative to the mean cubed.
    /// </para>
    /// <para>
    /// For Beginners:
    /// The dispersion parameter tells you how spread out your data is relative to its average cubed.
    /// A smaller dispersion means the predictions are more precise; a larger dispersion means
    /// there's more variability in the actual values around the predicted values.
    /// </para>
    /// </remarks>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Initializes a new instance of the InverseGaussianRegression class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the Inverse Gaussian regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// For Beginners:
    /// This constructor sets up the Inverse Gaussian regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data.
    /// </para>
    /// </remarks>
    public InverseGaussianRegression(InverseGaussianRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new InverseGaussianRegressionOptions<T>(), regularization)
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
    /// intercept is not penalized. A weight of 2 counts a row twice. Scikit-learn's <c>TweedieRegressor(power=3)</c> with <c>alpha</c>
    /// is an L2 strength of <c>alpha</c> times the sum of the weights.
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The targets, all above 0.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    /// <exception cref="ArgumentException">A target is 0 or less.</exception>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        var family = GeneralizedLinearFamily.Tweedie(3.0);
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
        InverseGaussianLinkFunction.Log => GeneralizedLinearLink.Log,
        InverseGaussianLinkFunction.InverseSquared => GeneralizedLinearLink.OfPower(-2.0, scale: -0.5),
        InverseGaussianLinkFunction.Inverse => GeneralizedLinearLink.OfPower(-1.0),
        InverseGaussianLinkFunction.Identity => GeneralizedLinearLink.Identity,
        _ => throw new NotSupportedException($"Unknown link function {_options.LinkFunction}."),
    };

    /// <summary>Predicts the mean of the target for every row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>The predicted means; NaN for a row whose linear predictor belongs to no mean under the link.</returns>
    public override Vector<T> Predict(Matrix<T> x)
        => _predictsLinearly ? base.Predict(x) : GeneralizedLinearFit.Invert(base.Predict(x), Link);
}
