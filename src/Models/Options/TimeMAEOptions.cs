using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TimeMAE (Masked Autoencoder for Time Series).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TimeMAE applies masked autoencoding to time series, randomly masking patches of the input
/// and training a transformer to reconstruct the missing patches, learning rich temporal representations.
/// </para>
/// <para>
/// <b>Reference:</b> Cheng et al., "TimeMAE: Self-Supervised Representations of Time Series with Decoupled Masked Autoencoders", 2023.
/// </para>
/// </remarks>
public class TimeMAEOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>Creates options with the default values.</summary>
    public TimeMAEOptions()
    {
        DropoutRate = 0.2;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public TimeMAEOptions(TimeMAEOptions<T> other) : base(other)
    {
        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength; ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength; HiddenDimension = other.HiddenDimension;
        NumEncoderLayers = other.NumEncoderLayers; NumDecoderLayers = other.NumDecoderLayers;
        NumHeads = other.NumHeads; MaskRatio = other.MaskRatio;LearningRate = other.LearningRate;
        NumFeatures = other.NumFeatures;
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 512;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Number of time steps in each patch the series is split into.</summary>
    public int PatchLength { get; set; } = 16;
    /// <summary>Width of the model's hidden representations.</summary>
    /// <value>Defaults to the paper's embedding size, 64 (Cheng et al., Sec. 4.1.4).</value>
    public int HiddenDimension { get; set; } = 64;
    /// <summary>Number of encoder layers.</summary>
    public int NumEncoderLayers { get; set; } = 6;
    /// <summary>Number of decoder layers.</summary>
    public int NumDecoderLayers { get; set; } = 2;
    /// <summary>Number of attention heads.</summary>
    /// <value>Defaults to the paper's 4 (Sec. 4.1.4).</value>
    public int NumHeads { get; set; } = 4;
    /// <summary>Fraction of patches masked in each training series.</summary>
    /// <value>Defaults to the paper's 60% (Sec. 4.1.4).</value>
    public double MaskRatio { get; set; } = 0.6;

    /// <summary>Gets or sets the Adam learning rate used for native training.</summary>
    /// <value>Defaults to the paper's 0.001, "without any additional tricky settings" (Sec. 4.1.4).</value>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the number of variables in the series.
    /// </summary>
    /// <value>Defaults to 1. With more, series are [batch, time steps, variables] and so are the forecasts.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single price history has 1 feature; open, high, low, close and volume together have
    /// 5. Each patch covers all of them, so the model learns how they move together.</para>
    /// <para>As in the paper's patch encoder, a convolution over all input channels (Cheng et al. 2023, Sec. 3).</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;
}
