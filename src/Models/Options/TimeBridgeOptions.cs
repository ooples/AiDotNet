using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TimeBridge (Non-Stationarity Matters for Time Series Foundation Models).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TimeBridge takes the drift out of the attention between the patches of one variable and keeps it in the attention
/// between variables.
/// </para>
/// <para>
/// <b>Reference:</b> "TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting", 2024.
/// </para>
/// </remarks>
public class TimeBridgeOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public TimeBridgeOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public TimeBridgeOptions(TimeBridgeOptions<T> other) : base(other)
    {
        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        HiddenDimension = other.HiddenDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        IntermediateSize = other.IntermediateSize;
        BridgeDimension = other.BridgeDimension;
        NumFeatures = other.NumFeatures;
        UseStationarityGating = other.UseStationarityGating;
        LearningRate = other.LearningRate;
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 512;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Number of time steps in each patch the series is split into. It must divide <see cref="ContextLength"/>.</summary>
    public int PatchLength { get; set; } = 16;
    /// <summary>Width of the model's hidden representations.</summary>
    public int HiddenDimension { get; set; } = 512;
    /// <summary>Number of attention layers around the one patch sampling layer.</summary>
    /// <remarks>
    /// With one variable all of them are Integrated Attention (between the patches of a variable). With several, half of
    /// them, rounded down, are Cointegrated Attention (between the variables). The paper picks both numbers per data set;
    /// this division is AiDotNet's own.
    /// </remarks>
    public int NumLayers { get; set; } = 6;
    /// <summary>Number of attention heads.</summary>
    public int NumHeads { get; set; } = 8;
    /// <summary>Width of the feed-forward layer inside each transformer block.</summary>
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets how many patches the patch sampling layer leaves between the two kinds of attention.
    /// </summary>
    /// <value>Defaults to 32, the number of patches of the default context.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller number condenses the past more, which makes the attention between variables
    /// and the forecast head cheaper.</para>
    /// </remarks>
    public int BridgeDimension { get; set; } = 32;

    /// <summary>
    /// Gets or sets whether Integrated Attention computes its scores from patches whose moving average is taken out.
    /// </summary>
    /// <value>Defaults to true, as published.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave it on unless the series has no drift. It keeps the model from linking two
    /// patches only because both sit at the same level.</para>
    /// </remarks>
    public bool UseStationarityGating { get; set; } = true;

    /// <summary>Gets or sets how many variables each time step has.</summary>
    /// <value>Defaults to 1. With more, series are [batch, time steps, variables] and so are the forecasts.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single price history has 1 feature; open, high, low, close and volume together have
    /// 5. With several, and <see cref="NumLayers"/> of at least 2, the forecast of each one uses the others.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>Gets or sets the Adam learning rate used for native training.</summary>
    /// <value>Defaults to 0.0001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes each time it learns. Lower it if
    /// the loss rises instead of falling.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;
}
