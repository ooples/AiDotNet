namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Negative Binomial Regression, a statistical model used for count data
/// that exhibits overdispersion (variance exceeding the mean).
/// </summary>
/// <remarks>
/// <para>
/// Negative Binomial Regression extends Poisson regression by introducing an additional parameter
/// that allows the variance to exceed the mean, making it suitable for overdispersed count data.
/// This model is appropriate when analyzing count outcomes (like number of events, occurrences, or items)
/// that show greater variability than would be expected under a Poisson distribution. The model is
/// typically fitted using maximum likelihood estimation, optimized through iterative methods such as
/// Fisher scoring or Newton-Raphson iterations.
/// </para>
/// <para><b>For Beginners:</b> Negative Binomial Regression is a specialized technique for analyzing
/// count data - data where you're counting how many times something happens.
/// 
/// While Poisson regression is commonly used for count data, it assumes that the mean and variance are equal.
/// In real-world data, we often see more variability than Poisson allows for:
/// 
/// Think of it like predicting daily customer counts at a restaurant:
/// - Some days might have 50 customers, others 150, with an average of 100
/// - Poisson would expect most days to be fairly close to 100
/// - But real data often shows more extreme values (very busy days, very slow days)
/// - Negative Binomial can handle this extra variability
/// 
/// This model is particularly useful when:
/// - You're counting events (visits, purchases, accidents, etc.)
/// - Your data shows "clumping" or extra variation
/// - Some counts are much higher or lower than the average would suggest
/// 
/// This class lets you configure how the model learns from your data to make accurate predictions
/// despite this extra variability.
/// </para>
/// </remarks>
public class NegativeBinomialRegressionOptions<T> : RegressionOptions<T>, ILegacyGlmOptions
{
    /// <summary>Initializes the default settings.</summary>
    public NegativeBinomialRegressionOptions()
    {
    }

    /// <summary>Copies the regression settings and model-specific options.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public NegativeBinomialRegressionOptions(NegativeBinomialRegressionOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        LegacyLinearPrediction = other.LegacyLinearPrediction;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
        DecompositionType = other.DecompositionType;
        Dispersion = other.Dispersion;
    }

    /// <summary>Gets or sets how to interpret older checkpoints that do not identify their prediction scale.</summary>
    /// <value>
    /// Use <see langword="true"/> for the linear score of releases through 0.237.1 or <see langword="false"/>
    /// for the mean returned by later development builds. The default, <see langword="null"/>, rejects an
    /// ambiguous import. Training and checkpoints with a known scale ignore this setting.
    /// </value>
    public bool? LegacyLinearPrediction { get; set; }

    /// <summary>
    /// Gets or sets the maximum number of iterations allowed for the optimization algorithm.
    /// </summary>
    /// <value>The maximum number of iterations, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// This parameter sets an upper limit on how many iterations the optimization algorithm will perform
    /// when fitting the model. The algorithm may terminate earlier if convergence is achieved based on
    /// the tolerance value. In Negative Binomial Regression, each iteration updates both the regression
    /// coefficients and the dispersion parameter to better fit the training data. The appropriate number
    /// of iterations depends on the complexity of the data and the initial values used.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many attempts the algorithm makes
    /// to fine-tune the model before giving up.
    /// 
    /// Imagine you're adjusting the seasoning in a recipe:
    /// - Each "iteration" is like tasting the dish and adding a little more of this or that
    /// - You keep making adjustments until you're satisfied with the taste
    /// - This parameter is your maximum number of taste-and-adjust cycles
    /// 
    /// The default value of 100 means the algorithm will make at most 100 attempts to improve its model.
    /// 
    /// You might want to increase this value if:
    /// - Your model is complex or has many features
    /// - You notice the model hasn't fully converged when training completes
    /// - You see in the logs that the algorithm is still making significant improvements
    ///   when it reaches iteration 100
    /// 
    /// You might want to decrease this value if:
    /// - You need faster training times
    /// - You're doing preliminary exploration
    /// - Your model converges quickly anyway
    /// 
    /// The algorithm might stop before reaching this maximum if it determines that additional
    /// iterations won't significantly improve the model (based on the Tolerance setting).
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the convergence tolerance that determines when the optimization algorithm should stop.
    /// </summary>
    /// <value>The convergence tolerance, defaulting to 0.000001 (1e-6).</value>
    /// <remarks>
    /// <para>
    /// Training stops when a step changes the linear predictor by less than this, relative to its own size (for the log
    /// link: in absolute terms, which is a relative change of the predicted mean).
    /// </para>
    /// <para><b>For Beginners:</b> A smaller value gives more exact coefficients and needs a few more steps. The default
    /// of one millionth is exact enough for almost every use.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the matrix decomposition type to use when solving the weighted least squares problem.
    /// </summary>
    /// <value>The matrix decomposition type, defaulting to QR decomposition.</value>
    /// <remarks>
    /// <para>
    /// QR, the default, factorizes the weighted features themselves, which keeps the most digits. Every other choice
    /// factorizes the normal equations, which is faster on many rows but squares the condition number. With an L2 penalty
    /// QR stands for the Cholesky solver of ridge regression, and an L1 penalty is solved by coordinate descent whatever
    /// is set here.
    /// </para>
    /// <para><b>For Beginners:</b> This is the mathematical method that solves the equations of each step. The default works
    /// well; you rarely need to change it.
    /// </para>
    /// </remarks>
    public MatrixDecompositionType DecompositionType { get; set; } = MatrixDecompositionType.Qr;

    /// <summary>
    /// Gets or sets a fixed dispersion, or null to estimate it.
    /// </summary>
    /// <value>The dispersion, defaulting to null.</value>
    /// <remarks>
    /// <para>
    /// The variance of the count is <c>mu + dispersion mu^2</c>. Null estimates it by maximum likelihood together with the
    /// coefficients, as statsmodels' <c>NegativeBinomial</c> does. A fixed value gives the generalized linear model of
    /// statsmodels' <c>GLM</c> with the <c>NegativeBinomial(alpha)</c> family.
    /// </para>
    /// <para><b>For Beginners:</b> The dispersion says how far the values spread around their average. Leave this at null
    /// and training works it out from your data. Set it only when you know the value, for example from an earlier study.
    /// </para>
    /// </remarks>
    public double? Dispersion { get; set; }
}
