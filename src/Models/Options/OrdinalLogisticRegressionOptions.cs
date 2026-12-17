using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <see cref="AiDotNet.Classification.Ordinal.OrdinalLogisticRegression{T}"/>, the
/// proportional odds (cumulative logit) model fitted by Newton's method on the exact likelihood.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>The fit is deterministic and needs no optimizer, learning rate or seed: these settings only bound the
/// Newton iterations and choose the optional L2 penalty on the coefficients.</para>
/// <para><b>For Beginners:</b> The defaults give the plain maximum-likelihood fit that statsmodels' OrderedModel
/// and R's polr compute; most users never need to change them.</para>
/// </remarks>
public class OrdinalLogisticRegressionOptions<T> : ClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the maximum number of Newton iterations.
    /// </summary>
    /// <value>At least 1; default 1000. A fit normally converges in under 20.</value>
    public int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the convergence tolerance on half the Newton decrement of the mean negative log-likelihood.
    /// </summary>
    /// <value>A positive finite number; default 1e-6.</value>
    public double Tolerance { get; set; } = 1e-6;

    /// <summary>
    /// Gets or sets the L2 penalty strength λ: the fit minimizes the summed negative log-likelihood plus
    /// 0.5 · λ · ||β||² (the thresholds are not penalized).
    /// </summary>
    /// <value>A non-negative finite number; default 0, the plain maximum-likelihood fit.</value>
    [PaperDefault(0.0, Source = "McCullagh 1980, Sec. 2: the proportional odds model is fitted by unpenalized maximum likelihood")]
    public double Regularization { get; set; } = 0.0;
}
