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
    public int? Samples { get; set; }

    /// <summary>Gets or sets the random seed, or null (the default) to draw different futures on every call.</summary>
    public int? Seed { get; set; }

    /// <summary>
    /// Gets or sets how values between two trained levels are read, or null (the default) for
    /// <see cref="ForecastQuantileInterpolation.NormalScale"/>. Only for a model that forecasts quantile levels.
    /// </summary>
    public ForecastQuantileInterpolation? Interpolation { get; set; }

    /// <summary>
    /// Gets or sets what lies below the lowest trained level, or null (the default) for a normal tail. Only for a model
    /// that forecasts quantile levels.
    /// </summary>
    public ForecastTailOptions? LowerTail { get; set; }

    /// <summary>
    /// Gets or sets what lies above the highest trained level, or null (the default) for a normal tail. Only for a model
    /// that forecasts quantile levels.
    /// </summary>
    public ForecastTailOptions? UpperTail { get; set; }

    /// <summary>
    /// Gets or sets how many futures the model runs on at once. Defaults to 256. Fewer take less memory and more time; the
    /// forecast is the same.
    /// </summary>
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
