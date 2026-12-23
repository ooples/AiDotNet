using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

using AiDotNet.Models.Parameters;
using AiDotNet.Models.Options;
namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Implements the Weibull Accelerated Failure Time (AFT) model for survival analysis.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The Weibull AFT model assumes survival times follow a Weibull distribution.
/// Unlike Cox models that model hazard ratios, AFT models directly model how covariates "accelerate"
/// or "decelerate" time to event. Coefficients can be interpreted as the effect on survival time.</para>
///
/// <para><b>The Model:</b>
/// log(T) = β₀ + β₁X₁ + ... + βₚXₚ + σε
/// where T is survival time, X are covariates, β are coefficients, σ is scale, and ε ~ extreme value distribution.</para>
///
/// <para><b>Interpretation:</b>
/// <list type="bullet">
/// <item>A positive coefficient means longer survival (protective effect)</item>
/// <item>A negative coefficient means shorter survival (risk factor)</item>
/// <item>exp(β) gives the multiplicative effect on survival time</item>
/// </list>
/// </para>
///
/// <para><b>Weibull distribution:</b>
/// <list type="bullet">
/// <item>Shape parameter κ controls hazard shape (κ &lt; 1: decreasing, κ = 1: constant, κ &gt; 1: increasing)</item>
/// <item>Scale parameter λ controls time scale</item>
/// </list>
/// </para>
///
/// <para><b>Reference:</b> Lawless (2003), Statistical Models and Methods for Lifetime Data</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <example>
/// <code>
/// // age and treatment arm per patient
/// var features = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// // months each patient was observed
/// var times = new Vector&lt;double&gt;(new double[] { 5.0, 12.0, 3.0, 18.0, 9.0, 21.0 });
/// // 1 = the event happened; 0 = censored, still fine when the study ended or lost to follow-up
/// var events = new Vector&lt;int&gt;(new int[] { 1, 0, 1, 0, 1, 1 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new WeibullAFT&lt;double&gt;(new WeibullAFTOptions { MaxIterations = 100, Tolerance = 1e-6 }))
///     .Build(features, times, events);
///
/// var risk = result.Predict(features);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.SurvivalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Survival Analysis: Techniques for Censored and Truncated Data", "https://doi.org/10.1007/b97377", Year = 2003, Authors = "John P. Klein, Melvin L. Moeschberger")]
public partial class WeibullAFT<T> : SurvivalModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>Intercept, scale, then the covariate coefficients -- the layout the hand-written pair used. The coefficients are registered LAST because they are the piece whose width the data decides: a fresh model has none and reports just the two scalars, and a restore sizes them from whatever follows those two.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(
            "parameters/00000000-intercept",
            new ScalarParameterSource<T>(() => Intercept, v => Intercept = v),
            ParameterSlotRole.LearnedState,
            ParameterAvailability.Fit);
        RegisterParameterComponent(
            "parameters/00000001-scale",
            new ScalarParameterSource<T>(() => Scale, v => Scale = v),
            ParameterSlotRole.LearnedState,
            ParameterAvailability.Fit);
        RegisterParameterComponent(
            "parameters/00000002-coefficients",
            new VectorFieldParameterSource<T>(
                () => Coefficients,
                value => Coefficients = value),
            ParameterSlotRole.LearnedState,
            ParameterAvailability.Fit);
    }
    /// <summary>
    /// Gets the regression coefficients (β).
    /// </summary>
    public Vector<T>? Coefficients { get; private set; }

    /// <summary>
    /// Gets the intercept term (β₀).
    /// </summary>
    public T Intercept { get; private set; }

    /// <summary>
    /// Gets the scale parameter (σ).
    /// </summary>
    public T Scale { get; private set; }

    /// <summary>
    /// Gets the shape parameter (κ = 1/σ).
    /// </summary>
    public T Shape => NumOps.Divide(NumOps.One, Scale);

    private readonly WeibullAFTOptions _options;

    /// <summary>
    /// Gets the maximum iterations for optimization.
    /// </summary>
    public int MaxIterations => _options.MaxIterations;

    /// <summary>
    /// Gets the tolerance for convergence.
    /// </summary>
    public double Tolerance => _options.Tolerance;

    /// <summary>
    /// Creates a new Weibull AFT model.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public WeibullAFT(WeibullAFTOptions? options = null)
        : base(options ?? new WeibullAFTOptions())
    {
        _options = (WeibullAFTOptions)SurvivalOptions;
        Intercept = NumOps.Zero;
        Scale = NumOps.One;
    }

    /// <summary>
    /// Fits the Weibull AFT model by maximizing the log-likelihood.
    /// </summary>
    /// <remarks>
    /// Newton-Raphson with step halving (see <see cref="SurvivalMaximumLikelihood"/>), as lifelines'
    /// WeibullAFTFitter does. Newton is affine-invariant, so unstandardized covariates converge in about ten
    /// iterations; the first-order ascent this replaces needed thousands and its default 100 iterations stopped far
    /// from the MLE (issue #2967).
    /// </remarks>
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        int n = x.Rows;
        int p = x.Columns;
        var engine = AiDotNetEngine.Current;

        // Newton-Raphson on the exact censored log-likelihood over [intercept, coefficients, log sigma] (the
        // parametrization lifelines fits).
        var logTimes = engine.TensorLog(engine.TensorClampMin(times.AsTensor(), NumOps.FromDouble(1e-10)))
            .Cast<double>().ToArray();
        var likelihood = new AftLogLikelihood(Tensor<T>.FromMatrix(x).Cast<double>().ToArray(), n, p, logTimes,
            events.ToArray(), AftErrorDistribution.ExtremeValue, _options.L2Penalty);
        var theta = SurvivalMaximumLikelihood.MaximizeWithL1(likelihood.Evaluate, likelihood.Start(), MaxIterations, Tolerance,
            Enumerable.Range(0, p + 2).Select(j => j >= 1 && j <= p ? _options.L1Penalty : 0.0).ToArray());

        // Validate the scale in the model's own numeric type before storing anything: prediction divides by it.
        var fittedScale = NumOps.FromDouble(Math.Exp(theta[p + 1]));
        double storedScale = NumOps.ToDouble(fittedScale);
        if (!AftLogLikelihood.IsUsableLogScale(theta[p + 1]) || !(storedScale > 0.0) || double.IsInfinity(storedScale))
        {
            throw new InvalidOperationException(
                $"The fit produced a scale of {storedScale}, which is not a usable positive finite value; the data " +
                "give no finite maximum likelihood estimate of the scale (for example, every log time fitted exactly).");
        }

        Intercept = NumOps.FromDouble(theta[0]);
        Scale = fittedScale;
        Coefficients = new Tensor<double>(new[] { p }, new Vector<double>(theta.Skip(1).Take(p).ToArray()))
            .Cast<T>().ToVector();

        // Store event times for prediction
        TrainedEventTimes = GetUniqueEventTimes(times, events);

        // Compute baseline survival
        if (TrainedEventTimes.Length > 0)
        {
            BaselineSurvivalFunction = WeibullSurvival(TrainedEventTimes.AsTensor(), NumOps.Exp(Intercept)).ToVector();
        }
    }

    /// <summary>
    /// Weibull survival S(t) = exp(-(t/lambda)^kappa) with kappa = 1/Scale, for one lambda.
    /// </summary>
    private Tensor<T> WeibullSurvival(Tensor<T> times, T lambda)
    {
        var engine = AiDotNetEngine.Current;
        T shape = NumOps.Divide(NumOps.One, Scale);
        return engine.TensorExp(engine.TensorNegate(engine.TensorPower(engine.TensorDivideScalar(times, lambda), shape)));
    }

    /// <summary>
    /// Predicts survival probabilities at specified times.
    /// </summary>
    public override Matrix<T> PredictSurvivalProbability(Matrix<T> x, Vector<T> times)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        x = ExtractCovariates(x);

        var coefficients = Coefficients ?? throw new InvalidOperationException("Model has not been fitted: Coefficients is null.");
        var engine = AiDotNetEngine.Current;
        var grid = new[] { x.Rows, times.Length };
        T shape = NumOps.Divide(NumOps.One, Scale);

        // Compute linear predictor and the subject's scale exp(η)
        var subjectScale = engine.TensorExp(LinearPredictor(Tensor<T>.FromMatrix(x), coefficients, Intercept))
            .Reshape(new[] { x.Rows, 1 });

        // Weibull survival: S(t|X) = exp(-(t/exp(η))^κ)
        var ratio = engine.TensorDivide(
            engine.TensorBroadcastTo(times.AsTensor().Reshape(new[] { 1, times.Length }), grid),
            engine.TensorBroadcastTo(subjectScale, grid));
        return engine.TensorExp(engine.TensorNegate(engine.TensorPower(ratio, shape))).ToMatrix();
    }

    /// <summary>
    /// Predicts hazard ratios (acceleration factors) relative to baseline.
    /// </summary>
    public override Vector<T> PredictHazardRatio(Matrix<T> x)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        x = ExtractCovariates(x);

        var coefficients = Coefficients ?? throw new InvalidOperationException("Model has not been fitted: Coefficients is null.");
        var engine = AiDotNetEngine.Current;
        T shape = NumOps.Divide(NumOps.One, Scale);

        // AFT acceleration factor: exp(-κ * Σβⱼxⱼ)
        // This is equivalent to hazard ratio for Weibull
        var eta = LinearPredictor(Tensor<T>.FromMatrix(x), coefficients, NumOps.Zero);
        return engine.TensorExp(engine.TensorMultiplyScalar(eta, NumOps.Negate(shape))).ToVector();
    }

    /// <summary>
    /// Gets the baseline survival function.
    /// </summary>
    public override Vector<T> GetBaselineSurvival(Vector<T> times)
    {
        EnsureFitted();

        return WeibullSurvival(times.AsTensor(), NumOps.Exp(Intercept)).ToVector();
    }

    /// <summary>
    /// Gets each subject's acceleration factor: how many times faster time runs than for a subject whose covariates are all 0.
    /// </summary>
    /// <param name="x">The subjects, in either layout that a prediction accepts.</param>
    /// <returns>exp(-x * coefficients) for each subject. Above 1, the event comes sooner.</returns>
    /// <remarks>
    /// <para>
    /// <b>lifelines uses the inverse:</b> its exp(coef) is exp(x * coefficients), the factor by which survival times get
    /// longer. Take 1 divided by this result to compare.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> With a factor of 2, a subject reaches every point of the survival curve, such as the median, in
    /// half the time.
    /// </para>
    /// </remarks>
    public Vector<T> PredictAccelerationFactor(Matrix<T> x)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        x = ExtractCovariates(x);

        var coefficients = Coefficients ?? throw new InvalidOperationException("Model has not been fitted: Coefficients is null.");
        var eta = LinearPredictor(Tensor<T>.FromMatrix(x), coefficients, NumOps.Zero);
        return AiDotNetEngine.Current.TensorExp(AiDotNetEngine.Current.TensorNegate(eta)).ToVector();
    }

    /// <inheritdoc/>
    private protected override Vector<T> HazardRatioAtTime(Matrix<T> differences, Vector<T>? reference, double time)
        => PredictHazardRatio(differences);

    /// <inheritdoc/>
    private protected override Vector<T>? LinearCoefficients => Coefficients;

    /// <summary>
    /// Predicts what <see cref="SurvivalModelOptions.PredictionType"/> asks for: the median survival time by default.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input) => PredictAsConfigured(input);

    /// <inheritdoc/>
    private protected override Vector<T> TimeFromFormula(Matrix<T> features, double share)
    {
        EnsureFitted();

        // Accepts either the covariates alone or the [event | covariates] design matrix Train takes.
        features = ExtractCovariates(features);

        var coefficients = Coefficients ?? throw new InvalidOperationException("Model has not been fitted: Coefficients is null.");
        var engine = AiDotNetEngine.Current;
        T shape = NumOps.Divide(NumOps.One, Scale);

        // S(t) = share at t = scale * (-ln(share))^(1/shape)
        T factor = NumOps.Power(NumOps.FromDouble(-Math.Log(share)), NumOps.Divide(NumOps.One, shape));
        var scale = engine.TensorExp(LinearPredictor(Tensor<T>.FromMatrix(features), coefficients, Intercept));
        return engine.TensorMultiplyScalar(scale, factor).ToVector();
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = new WeibullAFT<T>(new WeibullAFTOptions(_options));
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />

}
