using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

using AiDotNet.Models.Parameters;
using AiDotNet.Models.Options;
namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Implements the Log-Normal Accelerated Failure Time (AFT) model for survival analysis.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The Log-Normal AFT model assumes that the log of survival times
/// follows a normal distribution. This is appropriate when survival times have a bell-curve shape
/// after log-transformation, common in many biomedical and engineering applications.</para>
///
/// <para><b>The Model:</b>
/// log(T) = β₀ + β₁X₁ + ... + βₚXₚ + σε
/// where ε ~ N(0,1) is standard normal.</para>
///
/// <para><b>Interpretation:</b>
/// <list type="bullet">
/// <item>exp(β) gives the multiplicative effect on median survival time</item>
/// <item>A positive coefficient increases survival time (protective)</item>
/// <item>A negative coefficient decreases survival time (harmful)</item>
/// </list>
/// </para>
///
/// <para><b>When to use Log-Normal vs Weibull:</b>
/// <list type="bullet">
/// <item>Log-Normal: Hazard first increases then decreases (non-monotonic)</item>
/// <item>Weibull: Hazard is monotonic (increasing, decreasing, or constant)</item>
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
///     .ConfigureModel(new LogNormalAFT&lt;double&gt;(new LogNormalAFTOptions { MaxIterations = 100, Tolerance = 1e-6 }))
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
public partial class LogNormalAFT<T> : SurvivalModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>Intercept, scale, then the covariate coefficients, the same layout as WeibullAFT -- the two differ in their error distribution, not in what they fit.</remarks>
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
    /// Gets the intercept term (β₀ = μ).
    /// </summary>
    public T Intercept { get; private set; }

    /// <summary>
    /// Gets the scale parameter (σ).
    /// </summary>
    public T Scale { get; private set; }

    private readonly LogNormalAFTOptions _options;

    /// <summary>
    /// Gets the maximum iterations for optimization.
    /// </summary>
    public int MaxIterations => _options.MaxIterations;

    /// <summary>
    /// Gets the tolerance for convergence.
    /// </summary>
    public double Tolerance => _options.Tolerance;

    /// <summary>
    /// Creates a new Log-Normal AFT model.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public LogNormalAFT(LogNormalAFTOptions? options = null)
        : base(options ?? new LogNormalAFTOptions())
    {
        _options = (LogNormalAFTOptions)SurvivalOptions;
        Intercept = NumOps.Zero;
        Scale = NumOps.One;
    }

    /// <summary>
    /// Fits the Log-Normal AFT model using maximum likelihood estimation.
    /// </summary>
    /// <remarks>
    /// Newton-Raphson with step halving (see <see cref="SurvivalMaximumLikelihood"/>), as lifelines'
    /// LogNormalAFTFitter does. The fixed 0.1 gradient step this replaces never checked that the likelihood rose,
    /// and diverged on ordinary data (issue #2967).
    /// </remarks>
    protected override void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        int n = x.Rows;
        int p = x.Columns;
        var engine = AiDotNetEngine.Current;

        // Exact censored log-likelihood over [intercept, coefficients, log sigma], with log(1 - Phi) and the
        // inverse Mills ratio evaluated to double precision.
        var logTimes = engine.TensorLog(engine.TensorClampMin(times.AsTensor(), NumOps.FromDouble(1e-10)))
            .Cast<double>().ToArray();
        var likelihood = new AftLogLikelihood(Tensor<T>.FromMatrix(x).Cast<double>().ToArray(), n, p, logTimes,
            events.ToArray(), AftErrorDistribution.Normal);
        var theta = SurvivalMaximumLikelihood.Maximize(likelihood.Evaluate, likelihood.Start(), MaxIterations, Tolerance);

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
            var z = StandardizedLogTimes(engine.TensorLog(TrainedEventTimes.AsTensor()),
                Tensor<T>.CreateDefault(new[] { TrainedEventTimes.Length }, Intercept));
            BaselineSurvivalFunction = NormalUpperTail(z).Survival.ToVector();
        }
    }

    /// <summary>
    /// Computes z = (log t - mu) / sigma.
    /// </summary>
    private Tensor<T> StandardizedLogTimes(Tensor<T> logTimes, Tensor<T> mu)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorDivideScalar(engine.TensorSubtract(logTimes, mu), Scale);
    }

    /// <summary>
    /// Evaluates the standard normal upper tail 1 - Phi(z), its log, and the inverse Mills ratio
    /// phi(z) / (1 - Phi(z)).
    /// </summary>
    /// <remarks>
    /// Uses the Abramowitz and Stegun 7.1.26 form erfc(x) = P(t) exp(-x^2) directly for z &gt;= 0 rather
    /// than 1 - Phi(z): the subtraction cancels to 0 once z passes about 8 in double, after which the
    /// clamped survival made the inverse Mills ratio (and every gradient) explode. On the upper side
    /// the log and the ratio are formed analytically, so neither underflows.
    /// </remarks>
    private static (Tensor<T> Survival, Tensor<T> LogSurvival, Tensor<T> MillsRatio) NormalUpperTail(Tensor<T> z)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        int[] shape = z.Shape.ToArray();

        // x = |z| / sqrt(2), t = 1 / (1 + p x), P(t) = t (a1 + t (a2 + t (a3 + t (a4 + t a5))))
        var x = engine.TensorMultiplyScalar(engine.TensorAbs(z), numOps.FromDouble(1.0 / Math.Sqrt(2)));
        var t = engine.TensorReciprocal(engine.TensorAddScalar(
            engine.TensorMultiplyScalar(x, numOps.FromDouble(0.3275911)), numOps.One));
        var poly = engine.TensorMultiplyScalar(t, numOps.FromDouble(1.061405429));
        poly = engine.TensorMultiply(t, engine.TensorAddScalar(poly, numOps.FromDouble(-1.453152027)));
        poly = engine.TensorMultiply(t, engine.TensorAddScalar(poly, numOps.FromDouble(1.421413741)));
        poly = engine.TensorMultiply(t, engine.TensorAddScalar(poly, numOps.FromDouble(-0.284496736)));
        poly = engine.TensorMultiply(t, engine.TensorAddScalar(poly, numOps.FromDouble(0.254829592)));

        // Upper tail of |z|: Q(|z|) = 0.5 P(t) exp(-z^2 / 2)
        var halfPoly = engine.TensorMultiplyScalar(poly, numOps.FromDouble(0.5));
        var negHalfZSquared = engine.TensorMultiplyScalar(engine.TensorMultiply(z, z), numOps.FromDouble(-0.5));
        var tail = engine.TensorMultiply(halfPoly, engine.TensorExp(negHalfZSquared));
        var oneMinusTail = engine.TensorAddScalar(engine.TensorNegate(tail), numOps.One);

        var upper = engine.TensorAdd(
            engine.TensorGreaterThan(z, numOps.Zero),
            engine.TensorEquals(z, numOps.Zero));
        var survival = engine.TensorWhere(upper, tail, oneMinusTail);
        var logSurvival = engine.TensorWhere(upper,
            engine.TensorAdd(engine.TensorLog(halfPoly), negHalfZSquared),
            engine.TensorLog(oneMinusTail));

        // phi(z) = exp(-z^2 / 2) / sqrt(2 pi); on the upper side phi / Q = 1 / (sqrt(2 pi) * 0.5 P(t))
        T invSqrtTwoPi = numOps.FromDouble(1.0 / Math.Sqrt(2 * Math.PI));
        var phi = engine.TensorMultiplyScalar(engine.TensorExp(negHalfZSquared), invSqrtTwoPi);
        var millsRatio = engine.TensorWhere(upper,
            engine.TensorMultiplyScalar(engine.TensorReciprocal(halfPoly), invSqrtTwoPi),
            engine.TensorDivide(phi, oneMinusTail));

        return (survival.Reshape(shape), logSurvival.Reshape(shape), millsRatio.Reshape(shape));
    }

    /// <summary>
    /// Computes exp element-wise, returning MaxValue rather than infinity once the exponent reaches
    /// log(MaxValue) of <typeparamref name="T"/>.
    /// </summary>
    private Tensor<T> ExpAsFiniteNumeric(Tensor<T> exponent)
    {
        var engine = AiDotNetEngine.Current;
        T logMax = NumOps.Log(NumOps.MaxValue);
        int[] shape = exponent.Shape.ToArray();

        return engine.TensorWhere(
            engine.TensorAdd(engine.TensorGreaterThan(exponent, logMax), engine.TensorEquals(exponent, logMax)),
            Tensor<T>.CreateDefault(shape, NumOps.MaxValue),
            engine.TensorExp(exponent));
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

        // Linear predictor (mu_i) per subject against log(max(1e-10, t)) per time
        var mu = LinearPredictor(Tensor<T>.FromMatrix(x), coefficients, Intercept).Reshape(new[] { x.Rows, 1 });
        var logTimes = engine.TensorLog(engine.TensorClampMin(times.AsTensor(), NumOps.FromDouble(1e-10)))
            .Reshape(new[] { 1, times.Length });
        var z = StandardizedLogTimes(engine.TensorBroadcastTo(logTimes, grid), engine.TensorBroadcastTo(mu, grid));

        return NormalUpperTail(z).Survival.ToMatrix();
    }

    /// <summary>
    /// Not available: the hazard ratio of a log-normal model changes with time.
    /// </summary>
    /// <param name="x">The subjects.</param>
    /// <returns>Nothing; the method always throws.</returns>
    /// <exception cref="NotSupportedException">
    /// Always. Use <see cref="PredictAccelerationFactor"/>, which doesn't depend on time, or
    /// <see cref="SurvivalModelBase{T}.PredictHazardRatioAtTime"/>.
    /// </exception>
    public override Vector<T> PredictHazardRatio(Matrix<T> x)
        => throw new NotSupportedException(
            "The hazard ratio of a log-normal model changes with time, so there is no single value. Use " +
            "PredictAccelerationFactor(x), which doesn't depend on time, or PredictHazardRatioAtTime(x, time).");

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
        return ExpAsFiniteNumeric(AiDotNetEngine.Current.TensorNegate(eta)).ToVector();
    }

    /// <inheritdoc/>
    private protected override Vector<T> RiskScores(Matrix<T> x) => PredictAccelerationFactor(x);

    /// <inheritdoc/>
    private protected override Vector<T> HazardRatioAtTime(Matrix<T> differences, Vector<T>? reference, double time)
    {
        var coefficients = Coefficients ?? throw new InvalidOperationException("Model has not been fitted: Coefficients is null.");

        // h(t) = phi(z) / (1 - Phi(z)) / (sigma t) with z = (ln t - mu) / sigma: sigma t cancels in the ratio.
        double sigma = NumOps.ToDouble(Scale);
        T mu = reference is null ? Intercept : NumOps.Add(Intercept, coefficients.DotProduct(reference));
        double z0 = (Math.Log(time) - NumOps.ToDouble(mu)) / sigma;
        double compared = LogNormalHazard(z0);
        double[] eta = LinearPredictor(Tensor<T>.FromMatrix(differences), coefficients, NumOps.Zero).Cast<double>().ToArray();
        var ratios = Array.ConvertAll(eta, shift => Math.Exp(LogNormalHazard(z0 - (shift / sigma)) - compared));
        return new Tensor<double>(ratios, new[] { ratios.Length }).Cast<T>().ToVector();
    }

    /// <summary>ln(phi(z) / (1 - Phi(z))), in a form that doesn't underflow on either side.</summary>
    private static double LogNormalHazard(double z)
    {
        SurvivalMaximumLikelihood.NormalUpperTail(z, out double logSurvival, out double millsRatio);
        return z > 0.0 ? Math.Log(millsRatio) : (-0.5 * z * z) - (0.5 * Math.Log(2.0 * Math.PI)) - logSurvival;
    }

    /// <summary>
    /// Gets the baseline survival function.
    /// </summary>
    public override Vector<T> GetBaselineSurvival(Vector<T> times)
    {
        EnsureFitted();

        var engine = AiDotNetEngine.Current;
        var logTimes = engine.TensorLog(engine.TensorClampMin(times.AsTensor(), NumOps.FromDouble(1e-10)));
        var z = StandardizedLogTimes(logTimes, Tensor<T>.CreateDefault(new[] { times.Length }, Intercept));

        return NormalUpperTail(z).Survival.ToVector();
    }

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

        // S(t) = share at t = exp(mu - sigma * z), with z the standard normal quantile of share; z is 0 for the median.
        T intercept = NumOps.Subtract(Intercept,
            NumOps.Multiply(Scale, NumOps.FromDouble(StatisticalSpecialFunctions.InverseNormal(share))));
        return ExpAsFiniteNumeric(LinearPredictor(Tensor<T>.FromMatrix(features), coefficients, intercept)).ToVector();
    }

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var copy = new LogNormalAFT<T>(new LogNormalAFTOptions(_options));
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc />

}
