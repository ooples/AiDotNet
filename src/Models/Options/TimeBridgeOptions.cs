using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;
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
        IntegratedAttentionLayers = other.IntegratedAttentionLayers;
        PatchSamplingLayers = other.PatchSamplingLayers;
        CointegratedAttentionLayers = other.CointegratedAttentionLayers;
        AttentionDropoutRate = other.AttentionDropoutRate;
        FrequencyLossWeight = other.FrequencyLossWeight;
        NumHeads = other.NumHeads;
        IntermediateSize = other.IntermediateSize;
        BridgeDimension = other.BridgeDimension;
        NumFeatures = other.NumFeatures;
        UseStationarityGating = other.UseStationarityGating;
        LearningRate = other.LearningRate;
        PatchEmbeddingFactory = other.PatchEmbeddingFactory;
        IntegratedAttentionFactory = other.IntegratedAttentionFactory;
        PatchSamplingFactory = other.PatchSamplingFactory;
        CointegratedAttentionFactory = other.CointegratedAttentionFactory;
        ForecastHeadFactory = other.ForecastHeadFactory;
    }

    /// <summary>Number of past time steps the model reads as context.</summary>
    public int ContextLength { get; set; } = 512;
    /// <summary>Number of future time steps to forecast.</summary>
    public int ForecastHorizon { get; set; } = 96;
    /// <summary>Number of time steps in each patch the series is split into. It must divide <see cref="ContextLength"/>.</summary>
    public int PatchLength { get; set; } = 16;
    /// <summary>Width of the model's hidden representations.</summary>
    public int HiddenDimension { get; set; } = 512;
    /// <summary>Gets or sets the number of Integrated Attention layers, between the patches of one variable.</summary>
    /// <value>Defaults to 1, as in the official code. The paper (Liu et al. 2024, Table 8) uses 3 for ETTh1, ETTh2, ETTm1
    /// and ETTm2, and 1 for Weather, Solar, Electricity and Traffic.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These layers learn how earlier parts of a series relate to later ones. Use more when
    /// the data has few variables with strong patterns of their own.</para>
    /// </remarks>
    public int IntegratedAttentionLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of patch sampling layers, which condense each variable's patches to
    /// <see cref="BridgeDimension"/>.</summary>
    /// <value>Defaults to 1, which the paper's runs use for every data set. 0 keeps all patches, and
    /// <see cref="BridgeDimension"/> then has no effect.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Leave it at 1 unless the series is so short that nothing should be condensed.</para>
    /// </remarks>
    public int PatchSamplingLayers { get; set; } = 1;

    /// <summary>Gets or sets the number of Cointegrated Attention layers, between the variables.</summary>
    /// <value>Defaults to 0, as in the official code: each variable is then forecast from its own past only. The paper
    /// (Table 8) uses 0 for ETTh1, ETTh2, ETTm1 and ETTm2, 1 for Weather and Solar, 2 for Electricity and 3 for
    /// Traffic.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set it to 1 or more when <see cref="NumFeatures"/> is above 1 and the variables move
    /// together over time, as related share prices do.</para>
    /// </remarks>
    public int CointegratedAttentionLayers { get; set; }

    /// <summary>Gets or sets the dropout on the attention weights, next to
    /// <see cref="TimeSeriesFoundationModelOptions.DropoutRate"/> everywhere else.</summary>
    /// <value>Defaults to 0.15, as in the official code, whose other dropout is 0. It uses 0.1 for Electricity and 0.15 for
    /// the other data sets. Must be in [0, 1).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> While training, a random part of the links between patches is ignored, which keeps the
    /// model from relying on any single one.</para>
    /// </remarks>
    public double AttentionDropoutRate { get; set; } = 0.15;

    /// <summary>Gets or sets the share of the training loss that compares the forecast's frequencies.</summary>
    /// <value>Defaults to 0.2, as in the official code. The paper (Table 8) uses 0.35 for ETTh1, ETTh2, ETTm1, ETTm2 and
    /// Traffic, 0.2 for Electricity, 0.1 for Weather and 0.05 for Solar. Must be in [0, 1].</value>
    /// <remarks>
    /// <para>The loss is (1 - weight) times the mean absolute error over time plus weight times the mean absolute error of
    /// the Fourier coefficients (Appendix E). At 0 it is the mean absolute error alone. A loss function given to the
    /// model's constructor replaces all of it, and this option then has no effect.</para>
    /// <para><b>For Beginners:</b> A higher value rewards getting the rhythm of the series right (daily or weekly cycles),
    /// a lower one getting each single value right.</para>
    /// </remarks>
    public double FrequencyLossWeight { get; set; } = 0.2;

    /// <summary>Number of attention heads.</summary>
    public int NumHeads { get; set; } = 8;
    /// <summary>Width of the feed-forward layer inside each transformer block.</summary>
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets how many patches the patch sampling layer leaves between the two kinds of attention.
    /// </summary>
    /// <value>Defaults to 32, the number of patches of the default context. The paper (Table 8) condenses 30 patches to 12
    /// for Weather and Solar, to 4 for Electricity and to 8 for Traffic, and keeps their number for the ETT data sets.</value>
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
    /// 5. With <see cref="CointegratedAttentionLayers"/> of 1 or more, the forecast of each one uses the others.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>Gets or sets the Adam learning rate used for native training.</summary>
    /// <value>Defaults to 0.0001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes each time it learns. Lower it if
    /// the loss rises instead of falling.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets a function that builds the layers that read the patches, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>They read [batch x features, patches, <see cref="PatchLength"/>] and must return
    /// [batch x features, patches, <see cref="HiddenDimension"/>]. The model's dropout still follows them.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> The first layers turn each short piece of the series into a list of numbers the rest of the network works with.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? PatchEmbeddingFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds each Integrated Attention layer, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>Called <see cref="IntegratedAttentionLayers"/> times, which must be at least 1. The layers read
    /// [batch x features, patches, <see cref="HiddenDimension"/>] and must return the same shape. They replace the whole layer:
    /// attention, feed-forward, residuals, normalization, dropout and <see cref="UseStationarityGating"/>.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to relate the pieces of one series to each other in another way.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? IntegratedAttentionFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds each patch sampling layer, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>Called <see cref="PatchSamplingLayers"/> times, which must be at least 1. The layers read
    /// [batch x features, patches, <see cref="HiddenDimension"/>] and must return
    /// [batch x features, <see cref="BridgeDimension"/>, <see cref="HiddenDimension"/>].</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to condense the past into fewer pieces in another way.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? PatchSamplingFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds each Cointegrated Attention layer, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>Called <see cref="CointegratedAttentionLayers"/> times, which must be at least 1. The layers read
    /// [batch x patches, features, <see cref="HiddenDimension"/>] and must return the same shape. They replace the whole layer:
    /// attention, feed-forward, residuals, normalization and dropout.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> Use this to relate the variables to each other in another way.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? CointegratedAttentionFactory { get; set; }

    /// <summary>
    /// Gets or sets a function that builds the layers that give the forecast, or null for the published layers.
    /// </summary>
    /// <value>Null by default. The layers run in order, each on the output of the one before.</value>
    /// <remarks>
    /// <para>They read [batch x features, patches x <see cref="HiddenDimension"/>] and must return
    /// [batch x features, <see cref="ForecastHorizon"/>], on the normalized scale. The patches are those left after the patch
    /// sampling.</para>
    /// <para>
    /// The function is called for every model built from these options, clones included, and must create new layers on
    /// every call. A saved model records that this option was set but not the function, so set the same one on the model
    /// that loads it. It cannot be combined with layers in the architecture.
    /// </para>
    /// <para><b>For Beginners:</b> The last layers turn what the network learned about the past into the forecast values.</para>
    /// </remarks>
    public Func<IEnumerable<ILayer<T>>>? ForecastHeadFactory { get; set; }
}
