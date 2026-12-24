namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Inverse Gaussian Regression, a generalized linear model for positive continuous data
/// with variance proportional to the cube of the mean.
/// </summary>
/// <remarks>
/// <para>
/// The Inverse Gaussian distribution (also known as Wald distribution) is appropriate for modeling
/// positive continuous response variables, particularly those with heavy right tails. The variance
/// is proportional to μ³, making it suitable when larger values have much more variability than
/// smaller values.
/// </para>
/// <para><b>For Beginners:</b> Inverse Gaussian regression is designed for predicting positive continuous
/// values where the data has a heavy right tail (extreme large values are possible).
///
/// It's useful when:
/// - Your target values are always positive (never zero or negative)
/// - Larger values tend to be much more variable than smaller values
/// - The data has a heavier tail than Gamma distribution
///
/// Examples:
/// - Response times in cognitive experiments
/// - Time until failure for certain mechanical systems
/// - First passage times in physics
/// - Waiting times in queuing systems
///
/// Compared to Gamma regression, Inverse Gaussian assumes even more variability for large values.
/// </para>
/// </remarks>
public class InverseGaussianRegressionOptions<T> : RegressionOptions<T>, ILegacyGlmOptions
{
    /// <summary>Initializes the default settings.</summary>
    public InverseGaussianRegressionOptions()
    {
    }

    /// <summary>Copies the regression settings and model-specific options.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public InverseGaussianRegressionOptions(InverseGaussianRegressionOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        LegacyLinearPrediction = other.LegacyLinearPrediction;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
        LinkFunction = other.LinkFunction;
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
    /// Gets or sets the maximum number of iterations for the IRLS algorithm.
    /// </summary>
    /// <value>The maximum iterations, defaulting to 100.</value>
    /// <remarks>
    /// <para>
    /// The Inverse Gaussian regression model is fitted using Iteratively Reweighted Least Squares (IRLS).
    /// This controls how many iterations are allowed before stopping.
    /// </para>
    /// <para><b>For Beginners:</b> This limits how many refinement steps the algorithm takes.
    /// The default of 100 works well for most datasets. Increase it for complex data or if
    /// you get convergence warnings.
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the convergence tolerance for the IRLS algorithm.
    /// </summary>
    /// <value>The convergence threshold, defaulting to 1e-6.</value>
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
    /// Gets or sets the link function type for the Inverse Gaussian GLM.
    /// </summary>
    /// <value>The link function type, defaulting to Log.</value>
    /// <remarks>
    /// <para>
    /// The link function relates the linear predictor to the expected value of the response.
    /// - Log: ln(μ) = Xβ, most commonly used, ensures positive predictions
    /// - InverseSquared: -1/(2μ²) = Xβ, the canonical link for Inverse Gaussian
    /// - Inverse: 1/μ = Xβ, alternative link
    /// - Identity: μ = Xβ (requires constraints to ensure positivity)
    /// </para>
    /// <para><b>For Beginners:</b> The link function determines how predictions are computed:
    /// - Log link (default): Most common, ensures positive predictions naturally
    /// - InverseSquared link: The "canonical" link for Inverse Gaussian, sometimes better fits
    /// - Inverse link: Alternative that's also commonly used
    /// - Identity link: Use with caution, may predict negative values
    ///
    /// Stick with Log link unless you have a specific reason to change it.
    /// </para>
    /// </remarks>
    public InverseGaussianLinkFunction LinkFunction { get; set; } = InverseGaussianLinkFunction.Log;

    /// <summary>
    /// Gets or sets the matrix decomposition type for solving the linear system.
    /// </summary>
    /// <value>The decomposition type, defaulting to QR.</value>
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
    /// The variance of the target is the dispersion times <c>mu^3</c>. It scales the variance only: the fitted
    /// coefficients and the predictions do not depend on it. Null estimates it from the Pearson residuals.
    /// </para>
    /// <para><b>For Beginners:</b> The dispersion says how far the values spread around their average. Leave this at null
    /// and training works it out from your data. Set it only when you know the value, for example from an earlier study.
    /// </para>
    /// </remarks>
    public double? Dispersion { get; set; }
}

/// <summary>
/// Link functions for Inverse Gaussian regression.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The link function transforms the expected response to the scale
/// where linear prediction happens. Different links make different assumptions about
/// how predictors affect the response.
/// </para>
/// </remarks>
public enum InverseGaussianLinkFunction
{
    /// <summary>
    /// Log link: ln(μ) = Xβ. Most commonly used, ensures positive predictions.
    /// </summary>
    Log,

    /// <summary>
    /// Inverse squared link: -1/(2μ²) = Xβ. The canonical link for Inverse Gaussian distribution.
    /// </summary>
    InverseSquared,

    /// <summary>
    /// Inverse link: 1/μ = Xβ. Alternative link function.
    /// </summary>
    Inverse,

    /// <summary>
    /// Identity link: μ = Xβ. Linear predictions, may require constraints.
    /// </summary>
    Identity
}
