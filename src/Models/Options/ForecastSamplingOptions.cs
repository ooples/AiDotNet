using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// How quantile forecasts past a model's trained horizon are sampled: many possible futures are drawn step by step, each
/// step from the model's forecast for the values drawn before it, and the quantiles are taken over them.
/// </summary>
/// <remarks>
/// <para>
/// Up to the trained horizon the model's own quantiles are returned and none of this applies.
/// </para>
/// <para><b>For Beginners:</b> Nobody knows which future will happen, so the model plays out many of them. The further
/// ahead, the more they spread, and the range they cover is the forecast's uncertainty.</para>
/// <para><b>Reference:</b> Drawing each step from the forecast after the values drawn before it is ancestral sampling, as in
/// Salinas et al., "DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks", 2020,
/// https://arxiv.org/abs/1704.04110. The defaults are this library's own: 1000 futures keep the random error of a 10% or 90%
/// quantile of a normal forecast at about 5% of its standard deviation, and 256 at once only limits the memory.</para>
/// </remarks>
public class ForecastSamplingOptions
{
    /// <summary>Creates the default settings.</summary>
    public ForecastSamplingOptions()
    {
    }

    /// <summary>Copies other settings, including their tails.</summary>
    /// <param name="other">The settings to copy.</param>
    public ForecastSamplingOptions(ForecastSamplingOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        Samples = other.Samples;
        Seed = other.Seed;
        Interpolation = other.Interpolation;
        LowerTail = other.LowerTail is null ? null : new ForecastTailOptions(other.LowerTail);
        UpperTail = other.UpperTail is null ? null : new ForecastTailOptions(other.UpperTail);
        MaxPathsPerBatch = other.MaxPathsPerBatch;
    }

    /// <summary>The number of futures drawn. More give steadier quantiles and take longer.</summary>
    /// <value>
    /// Null (the default) draws 1000, or for a forecaster that always samples, such as DeepAR, the number in its own options.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Like asking more people in a survey: the answer wobbles less, at the cost of time. Four times
    /// as many futures halve the wobble.</para>
    /// </remarks>
    public int? Samples { get; set; }

    /// <summary>Gets or sets the random seed, or null (the default) to draw different futures on every call.</summary>
    /// <value>Null by default: every call draws new futures.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set any number to get exactly the same forecast every time, for example in a test or a report.</para>
    /// </remarks>
    public int? Seed { get; set; }

    /// <summary>
    /// Gets or sets how values between two trained levels are read, or null (the default) for
    /// <see cref="ForecastQuantileInterpolation.NormalScale"/>. Only for a model that forecasts quantile levels.
    /// </summary>
    /// <value>Null by default, which reads them on the scale of a normal distribution: exact when the forecast is normal.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A model may only know its 10%, 50% and 90% values. This says how to guess the ones in
    /// between, such as the 70% value.</para>
    /// </remarks>
    public ForecastQuantileInterpolation? Interpolation { get; set; }

    /// <summary>
    /// Gets or sets what lies below the lowest trained level, or null (the default) for a normal tail. Only for a model
    /// that forecasts quantile levels.
    /// </summary>
    /// <value>Null by default: a normal tail that starts at the lowest trained level.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model says nothing about its most extreme low values. This says how far down they may
    /// go.</para>
    /// </remarks>
    public ForecastTailOptions? LowerTail { get; set; }

    /// <summary>
    /// Gets or sets what lies above the highest trained level, or null (the default) for a normal tail. Only for a model
    /// that forecasts quantile levels.
    /// </summary>
    /// <value>Null by default: a normal tail that starts at the highest trained level.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The same for the most extreme high values, such as rare peaks in demand.</para>
    /// </remarks>
    public ForecastTailOptions? UpperTail { get; set; }

    /// <summary>
    /// Gets or sets how many futures the model runs on at once. Fewer take less memory and more time.
    /// </summary>
    /// <value>256 by default, this library's own choice.</value>
    /// <remarks>
    /// With a seed, a model that forecasts quantile levels gives the same forecast for any number here. One that draws from its
    /// own distribution, such as DeepAR, draws other futures when they are split into other batches.
    /// <para><b>For Beginners:</b> Lower it only if a long forecast runs out of memory.</para>
    /// </remarks>
    public int MaxPathsPerBatch { get; set; } = 256;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A number is out of range.</exception>
    /// <exception cref="InvalidOperationException">A tail has a setting of another kind of tail.</exception>
    public void Validate()
    {
        if (Samples is < 1) throw new ArgumentOutOfRangeException(nameof(Samples), Samples, "At least one sample is needed.");
        if (MaxPathsPerBatch < 1)
            throw new ArgumentOutOfRangeException(nameof(MaxPathsPerBatch), MaxPathsPerBatch, "A batch holds at least one path.");
        if (Interpolation is < ForecastQuantileInterpolation.NormalScale or > ForecastQuantileInterpolation.Linear)
            throw new ArgumentOutOfRangeException(nameof(Interpolation), Interpolation, "Unknown interpolation.");
        LowerTail?.Validate();
        UpperTail?.Validate();
    }
}
