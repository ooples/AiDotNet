using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Controls the sample paths used to estimate future quantiles.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Each path represents one possible future. The model uses each new draw
/// as history for its next step. The spread across paths describes the forecast's uncertainty.</para>
/// <para>A model that predicts fixed quantile levels returns its own forecasts through the trained horizon.
/// Sampling extends those forecasts beyond it. A model such as DeepAR can sample at every step.
/// Set the inherited <see cref="ModelOptions.Seed"/> to repeat the draws. The default of null leaves the
/// random stream to the forecaster.</para>
/// <para><b>Reference.</b> Salinas et al. (2020) describe sequential sampling in
/// <a href="https://arxiv.org/abs/1704.04110">DeepAR</a>. AiDotNet chooses the general sampler's path
/// and batch counts to balance quantile resolution, work and memory.</para>
/// </remarks>
public class ForecastSamplingOptions : ModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public ForecastSamplingOptions()
    {
    }

    /// <summary>Copies other settings, including their tails.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public ForecastSamplingOptions(ForecastSamplingOptions other)
        : base(other)
    {
        Samples = other.Samples;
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
    /// <para><b>For Beginners:</b> With 1,000 paths, about ten draws fall in each outer one percent of
    /// the forecast distribution. Increase the count for more stable estimates of rare outcomes.</para>
    /// </remarks>
    public int? Samples { get; set; }

    /// <summary>Gets or sets how to interpolate between trained quantile levels.</summary>
    /// <value>Null by default, selecting <see cref="ForecastQuantileInterpolation.NormalScale"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A model might give the 10th and 50th percentiles but omit the 25th.
    /// The default places intermediate percentiles on a normal probability scale. Choose
    /// <see cref="ForecastQuantileInterpolation.Linear"/> to interpolate directly between probabilities.</para>
    /// </remarks>
    public ForecastQuantileInterpolation? Interpolation { get; set; }

    /// <summary>Gets or sets how to draw values below the lowest trained quantile.</summary>
    /// <value>Null by default, selecting a normal lower tail.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If the lowest forecast is the 10th percentile, this rule describes
    /// what happens in the lowest ten percent of draws. It leaves the upper tail unchanged.</para>
    /// </remarks>
    public ForecastTailOptions? LowerTail { get; set; }

    /// <summary>Gets or sets how to draw values above the highest trained quantile.</summary>
    /// <value>Null by default, selecting a normal upper tail.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the model reports up to the 90th percentile, this rule describes
    /// the largest ten percent of draws. Choose it independently of the lower tail.</para>
    /// </remarks>
    public ForecastTailOptions? UpperTail { get; set; }

    /// <summary>Gets or sets the maximum number of paths evaluated together.</summary>
    /// <value>A positive count. The default of 256 splits the general sampler's 1,000 paths into four batches.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Lower this limit to reduce temporary memory. The model makes more calls
    /// to cover the same paths, keeping the same sequence of draws for a fixed seed.</para>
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
