using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Represents a negative binomial regression model for count data that may exhibit overdispersion.
/// </summary>
/// <remarks>
/// <para>
/// Negative binomial regression is a type of generalized linear model used for modeling count data when the variance
/// exceeds the mean (overdispersion), which violates the assumption of Poisson regression. It extends Poisson regression
/// by adding a dispersion parameter that accounts for the extra variance in the data. The model uses a log link function
/// to ensure that predictions are always positive, as required for count data.
/// </para>
/// <para><b>For Beginners:</b> Negative binomial regression is a special model for predicting counts when your data shows more variation than expected.
/// 
/// Think of it like predicting the number of customer service calls a business receives each day:
/// - A simple model might assume consistent variation around the average (Poisson model)
/// - But real data often shows much more variation - some days have way more calls than expected
/// - Negative binomial regression handles this "extra randomness" by including a special adjustment (dispersion parameter)
/// 
/// For example, the model might predict that a business receives 15 calls per day on average, but also accounts for the fact
/// that some days might have 5 calls while others have 40, which is more extreme variation than simpler models would expect.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a negative binomial regression for overdispersed count data
/// var options = new NegativeBinomialRegressionOptions&lt;double&gt;();
///
/// // Prepare training data: 5 samples with 2 features, count targets
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 2, 5, 12, 28, 45 });
///
/// // Train with log link and dispersion parameter estimation
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NegativeBinomialRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict count for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 11, 12 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Generalized Linear Models", "https://doi.org/10.1007/978-1-4899-3242-6")]
public partial class NegativeBinomialRegression<T> : RegressionBase<T>, ITrainingNoticeSource
{
    /// <summary>The dispersion alpha of the variance <c>mu + alpha mu^2</c>.</summary>
    private T _dispersion;


    /// <summary>
    /// The configuration options for the negative binomial regression model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the behavior of the negative binomial regression algorithm during training, including
    /// parameters such as the maximum number of iterations, convergence tolerance, and the matrix decomposition method
    /// used for solving the linear system.
    /// </para>
    /// <para><b>For Beginners:</b> These are the settings that control how the model learns.
    /// 
    /// Key settings include:
    /// - How many attempts (iterations) the model makes to improve itself
    /// - How precise the model needs to be before it stops training
    /// - What mathematical method to use for calculations
    /// 
    /// These settings affect how quickly the model trains and how accurate it becomes.
    /// </para>
    /// </remarks>
    private readonly NegativeBinomialRegressionOptions<T> _options;

    /// <summary>
    /// Gets the dispersion alpha: the variance is <c>mu + alpha mu^2</c>. Unless the options fix it, training estimates it
    /// by maximum likelihood together with the coefficients.
    /// </summary>
    public T Dispersion => _dispersion;

    /// <summary>
    /// Initializes a new instance of the <see cref="NegativeBinomialRegression{T}"/> class with optional custom options and regularization.
    /// </summary>
    /// <param name="options">Custom options for the negative binomial regression algorithm. If null, default options are used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new negative binomial regression model with the specified options and regularization.
    /// If no options are provided, default values are used. Regularization helps prevent overfitting by penalizing
    /// large coefficient values. The closer the dispersion is to 0, the closer the model is to a Poisson model.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new negative binomial regression model with your chosen settings.
    /// 
    /// When creating the model:
    /// - You can provide custom settings (options) or use the defaults
    /// - You can add regularization, which helps prevent the model from memorizing the training data
    /// - The model starts with a dispersion value of 1 (standard amount of randomness)
    /// 
    /// The model will adjust the dispersion parameter during training based on the actual variation in your data.
    /// </para>
    /// </remarks>

    private T _yShift;

    private const string ReleasedModelNotice =
        "This negative binomial model was saved by AiDotNet 0.237.1 or earlier. As in that release, Predict returns the " +
        "logarithm of the expected count. A newly trained model returns the expected count itself.";

    // Set when a file of those releases was loaded; such a file says nothing about it.
    private bool _predictsLinearly;

    /// <inheritdoc />
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("NegativeBinomialRegression._yShift", () => _yShift = NumOps.Zero);
        RegisterLegacyPredictionScale(state, "NegativeBinomialRegression._predictsLinearly", linear =>
        {
            _predictsLinearly = linear;
            if (linear) System.Diagnostics.Trace.TraceWarning(ReleasedModelNotice);
        });
    }

    /// <summary>Says after loading a file of release 0.237.1 or earlier that its predictions are logarithms.</summary>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
        => _predictsLinearly ? new[] { ReleasedModelNotice } : Array.Empty<string>();


    public NegativeBinomialRegression(NegativeBinomialRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new NegativeBinomialRegressionOptions<T>(), regularization)
    {
        _yShift = NumOps.Zero;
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
    /// intercept is not penalized. A weight of 2 counts a row twice. With a
    /// dispersion to estimate, coefficients and dispersion are refitted in turn until neither moves.
    /// <para>
    /// A model loaded from a file of AiDotNet 0.237.1 or earlier returns the logarithm of the expected count, as that release
    /// did. The build result's training notices and a trace warning say so. Train it again to get the expected count.
    /// </para>
    /// </remarks>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The counts, none below 0.</param>
    /// <param name="sampleWeights">One weight per row, or null for 1 each.</param>
    /// <exception cref="ArgumentException">A count is below 0.</exception>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        double? known = GeneralizedLinearFit.RequireDispersion(_options.Dispersion);
        double alpha = known ?? 1.0;
        var family = GeneralizedLinearFamily.NegativeBinomial(alpha);
        var (l1, l2) = GetPenalty();
        var problem = GeneralizedLinearFit.Create(
            x, y, _options.UseIntercept, l1, l2, sampleWeights, _options.DecompositionType, family, GetType().Name);
        var fit = problem.Fit(family, GeneralizedLinearLink.Log, _options.MaxIterations, _options.Tolerance);
        if (known is null)
        {
            bool settled = false;
            for (int round = 0; round < _options.MaxIterations && !settled; round++)
            {
                double next = EstimateDispersionMle(problem.Target, fit.Means, problem.Weights, alpha);
                settled = Math.Abs(Math.Log(next) - Math.Log(alpha)) < _options.Tolerance;
                alpha = next;
                fit = problem.Fit(
                    GeneralizedLinearFamily.NegativeBinomial(alpha), GeneralizedLinearLink.Log,
                    _options.MaxIterations, _options.Tolerance, fit);
                settled &= fit.Converged && fit.Iterations <= 1;
            }

            if (!settled) fit = fit.NotConverged();
        }

        TrainingFeatureCount = x.Columns;
        SetLeastSquaresFit(fit.ToLinearFit());
        _predictsLinearly = false;
        _dispersion = NumOps.FromDouble(alpha);
        _yShift = NumOps.Zero;
    }

    /// <summary>
    /// The maximum-likelihood overdispersion alpha for fixed means, by Newton's method on log(1/alpha).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Newton's method for one scalar parameter; each pass sums digamma and trigamma terms, which have no engine op, over the rows.")]
    private static double EstimateDispersionMle(double[] counts, double[] mu, double[]? weights, double start)
    {
        const double MaxTheta = 1e8; // alpha below 1e-8 is the Poisson limit
        double t = Math.Log(Math.Min(MaxTheta, 1.0 / Math.Max(start, 1e-8)));
        for (int iteration = 0; iteration < 200; iteration++)
        {
            double theta = Math.Exp(t);
            double score = 0.0, curvature = 0.0;
            for (int i = 0; i < counts.Length; i++)
            {
                double weight = weights is null ? 1.0 : weights[i];
                if (weight == 0.0) continue;
                double tm = theta + mu[i];
                score += weight * (Digamma(counts[i] + theta) - Digamma(theta) + Math.Log(theta) + 1.0 - Math.Log(tm) - (counts[i] + theta) / tm);
                curvature += weight * (Trigamma(counts[i] + theta) - Trigamma(theta) + 1.0 / theta - 2.0 / tm + (counts[i] + theta) / (tm * tm));
            }

            // Derivatives with respect to t = log theta.
            double gradient = theta * score;
            double hessian = gradient + theta * theta * curvature;
            double step = hessian < 0 ? -gradient / hessian : Math.Sign(gradient);
            step = Math.Max(-2.0, Math.Min(2.0, step));
            t += step;
            if (t > Math.Log(MaxTheta))
            {
                t = Math.Log(MaxTheta);
                break;
            }

            if (Math.Abs(step) < 1e-12)
            {
                break;
            }
        }

        return 1.0 / Math.Exp(t);
    }

    private static double Digamma(double x)
    {
        double result = 0.0;
        while (x < 10.0)
        {
            result -= 1.0 / x;
            x += 1.0;
        }

        double x2 = 1.0 / (x * x);
        return result + Math.Log(x) - 0.5 / x - x2 * (1.0 / 12.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0 - x2 / 132.0))));
    }

    private static double Trigamma(double x)
    {
        double result = 0.0;
        while (x < 10.0)
        {
            result += 1.0 / (x * x);
            x += 1.0;
        }

        double x2 = 1.0 / (x * x);
        return result + 1.0 / x + x2 * (0.5 + 1.0 / x * (1.0 / 6.0 - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 / 30.0))));
    }

    /// <summary>Predicts the expected count for every row.</summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>The predicted means.</returns>
    public override Vector<T> Predict(Matrix<T> x)
    {
        var means = _predictsLinearly ? base.Predict(x) : GeneralizedLinearFit.Invert(base.Predict(x), GeneralizedLinearLink.Log);

        // Only a model serialized before the target shift was removed carries one.
        return NumOps.GreaterThan(_yShift, NumOps.Zero)
            ? RegressionEngineOps2.AddScalar(means, NumOps.Negate(_yShift))
            : means;
    }
}
