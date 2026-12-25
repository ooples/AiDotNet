using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Generalized Additive Models (GAMs), which are flexible regression models
/// that combine multiple simple functions to model complex relationships.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Generalized Additive Models extend linear regression by allowing non-linear relationships between
/// predictors and the target variable. They work by fitting a separate smooth function (typically a spline)
/// for each predictor variable and then adding these functions together. This approach maintains much of
/// the interpretability of linear models while allowing for more flexible relationships.
/// </para>
/// <para><b>For Beginners:</b> Think of a Generalized Additive Model as a more flexible version of linear
/// regression. In linear regression, you assume each input feature has a straight-line relationship with
/// your target variable (like y = mx + b from high school math). GAMs relax this assumption by allowing
/// each feature to have its own curved relationship with the target. 
/// 
/// For example, if you're predicting house prices, a linear model might assume that price increases by a
/// fixed amount for each additional square foot. A GAM could capture that small houses might see a bigger
/// price increase per square foot than very large houses, where additional space might add less value.
/// 
/// GAMs achieve this flexibility while still being relatively easy to interpret compared to "black box"
/// models like neural networks, because you can visualize how each individual feature affects the prediction.
/// They're a good middle ground between simple linear models and complex machine learning algorithms.</para>
/// </remarks>
public class GeneralizedAdditiveModelOptions<T> : RegressionOptions<T>
{
    /// <summary>Initializes the default settings.</summary>
    public GeneralizedAdditiveModelOptions()
    {
    }

    /// <summary>Copies the regression settings and model-specific options.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GeneralizedAdditiveModelOptions(GeneralizedAdditiveModelOptions<T> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Seed = other.Seed;
        DecompositionMethod = other.DecompositionMethod;
        UseIntercept = other.UseIntercept;
        NumSplines = other.NumSplines;
        Degree = other.Degree;
        Smoothing = other.Smoothing;
        SmoothingCandidates = other.SmoothingCandidates?.ToArray() ?? Array.Empty<double>();
        SelectionPenalty = other.SelectionPenalty;
        PenaltyOrder = other.PenaltyOrder;
        Distribution = other.Distribution;
        Link = other.Link;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
    }

    /// <summary>
    /// Gets or sets the number of splines each feature's curve is built from.
    /// </summary>
    /// <value>The number of splines, defaulting to 20, as in pyGAM. It must be larger than <see cref="Degree"/>.</value>
    /// <remarks>
    /// <para>
    /// The smoothing decides how wiggly a curve is; the number of splines only has to be large enough not to limit it.
    /// </para>
    /// <para><b>For Beginners:</b> Think of a flexible ruler held by this many pins. Extra pins do no harm, because
    /// <see cref="Smoothing"/> keeps the ruler from bending too much.
    /// </para>
    /// </remarks>
    public int NumSplines { get; set; } = 20;

    /// <summary>
    /// Gets or sets the degree of the splines.
    /// </summary>
    /// <value>The degree, defaulting to 3 (cubic).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> 1 joins straight pieces, 2 and 3 give smooth curves, and 0 gives steps. Cubic splines are
    /// the usual choice.
    /// </para>
    /// </remarks>
    public int Degree { get; set; } = 3;

    /// <summary>
    /// Gets or sets the strength of the smoothing, or null to choose it from the data.
    /// </summary>
    /// <value>The strength, defaulting to 0.6, as in pyGAM.</value>
    /// <remarks>
    /// <para>
    /// It multiplies the squared differences of neighbouring spline coefficients (pyGAM's <c>lam</c>). With null, training
    /// fits the model once per value in <see cref="SmoothingCandidates"/> and keeps the one with the lowest generalized
    /// cross-validation score, or, for the Poisson and binomial distributions, the lowest unbiased risk estimate. That is
    /// pyGAM's <c>gridsearch</c>.
    /// </para>
    /// <para><b>For Beginners:</b> 0 lets the curves follow every wiggle of the data; a very large value turns them into
    /// straight lines. If you are unsure, set null and let the data decide. It takes longer to train.
    /// </para>
    /// </remarks>
    public double? Smoothing { get; set; } = 0.6;

    /// <summary>
    /// Gets or sets the strengths tried when <see cref="Smoothing"/> is null.
    /// </summary>
    /// <value>Eleven values from 0.001 to 1000, evenly spaced on a logarithmic scale, as in pyGAM.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More values find a slightly better smoothing and take longer.
    /// </para>
    /// </remarks>
    public double[] SmoothingCandidates { get; set; } =
        Enumerable.Range(0, 11).Select(i => Math.Pow(10.0, -3.0 + 0.6 * i)).ToArray();

    /// <summary>
    /// Gets or sets how much each degree of freedom costs when the smoothing is chosen from the data.
    /// </summary>
    /// <value>The factor, defaulting to 1.4, as in pyGAM.</value>
    /// <remarks>
    /// <para>
    /// A factor of 1 is plain generalized cross-validation, which tends to undersmooth; Kim and Gu (2004) recommend 1.4.
    /// </para>
    /// <para><b>For Beginners:</b> A larger value prefers smoother curves.
    /// </para>
    /// </remarks>
    public double SelectionPenalty { get; set; } = 1.4;

    /// <summary>
    /// Gets or sets the order of the differences the smoothing penalizes.
    /// </summary>
    /// <value>The order, defaulting to 2.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the shape a curve takes when the smoothing is very strong: a constant for 1, a
    /// straight line for 2, a parabola for 3. With 0 the coefficients themselves shrink towards 0.
    /// </para>
    /// </remarks>
    public int PenaltyOrder { get; set; } = 2;

    /// <summary>
    /// Gets or sets the distribution of the target.
    /// </summary>
    /// <value>The distribution, defaulting to <see cref="AdditiveModelDistribution.Normal"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use Poisson for counts, Gamma for positive amounts and Binomial for yes and no.
    /// </para>
    /// </remarks>
    public AdditiveModelDistribution Distribution { get; set; } = AdditiveModelDistribution.Normal;

    /// <summary>
    /// Gets or sets what the sum of the effects stands for.
    /// </summary>
    /// <value>The link, defaulting to <see cref="AdditiveModelLink.Automatic"/>, the usual one for the distribution.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave this alone unless you know that you need another scale.
    /// </para>
    /// </remarks>
    public AdditiveModelLink Link { get; set; } = AdditiveModelLink.Automatic;

    /// <summary>
    /// Gets or sets the most reweighting steps of a fit.
    /// </summary>
    /// <value>The number of steps, defaulting to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The normal distribution needs two steps and the others usually fewer than ten.
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets when a fit counts as converged.
    /// </summary>
    /// <value>The tolerance, defaulting to 1e-6.</value>
    /// <remarks>
    /// <para>
    /// Training stops when a step changes the sum of the effects by less than this, relative to its own size (for the log and
    /// logit links: in absolute terms).
    /// </para>
    /// <para><b>For Beginners:</b> A smaller value gives a more exact fit after a few more steps.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>Checks that the options fit together.</summary>
    /// <exception cref="ArgumentOutOfRangeException">An option is outside its range.</exception>
    /// <exception cref="ArgumentException">The link doesn't suit the distribution, or there is no smoothing to try.</exception>
    public void Validate()
    {
        if (Degree < 0) throw new ArgumentOutOfRangeException(nameof(Degree), Degree, "The degree must not be negative.");
        if (NumSplines <= Degree)
        {
            throw new ArgumentOutOfRangeException(nameof(NumSplines), NumSplines, $"There must be more splines than their degree, {Degree}.");
        }

        if (PenaltyOrder < 0 || PenaltyOrder >= NumSplines)
        {
            throw new ArgumentOutOfRangeException(
                nameof(PenaltyOrder), PenaltyOrder, $"The order must be at least 0 and less than {nameof(NumSplines)}.");
        }

        if (!(SelectionPenalty > 0.0) || double.IsInfinity(SelectionPenalty))
        {
            throw new ArgumentOutOfRangeException(nameof(SelectionPenalty), SelectionPenalty, "The factor must be positive and finite.");
        }

        var smoothings = Smoothing is { } smoothing ? new[] { smoothing } : SmoothingCandidates;
        if (smoothings is null || smoothings.Length == 0)
        {
            throw new ArgumentException($"Set {nameof(Smoothing)} or give at least one of {nameof(SmoothingCandidates)}.");
        }

        if (smoothings.Any(value => !(value >= 0.0) || double.IsInfinity(value)))
        {
            throw new ArgumentOutOfRangeException(nameof(Smoothing), "A smoothing must be finite and not negative.");
        }

        if (Distribution == AdditiveModelDistribution.Binomial && Link is not (AdditiveModelLink.Automatic or AdditiveModelLink.Logit))
        {
            throw new ArgumentException("A binomial model needs the logit link to keep probabilities between zero and one.", nameof(Link));
        }

        if (Link == AdditiveModelLink.Logit && Distribution != AdditiveModelDistribution.Binomial)
        {
            throw new ArgumentException("The logit link needs the binomial distribution.");
        }
    }
}
