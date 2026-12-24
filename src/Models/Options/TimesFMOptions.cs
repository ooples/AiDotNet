using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the TimesFM (Time Series Foundation Model).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// TimesFM is Google's foundation model for time series forecasting. It uses a decoder-only
/// transformer architecture pre-trained on a massive dataset of diverse time series, enabling
/// zero-shot and few-shot forecasting across different domains without fine-tuning.
/// </para>
/// <para><b>For Beginners:</b> TimesFM is a pre-trained model for general-purpose forecasting:
///
/// <b>What is a Foundation Model?</b>
/// Like GPT for text, foundation models for time series are:
/// - Pre-trained on massive, diverse datasets
/// - Can generalize to new forecasting tasks without fine-tuning
/// - Work across different domains (finance, weather, retail, etc.)
///
/// <b>Zero-Shot Forecasting:</b>
/// TimesFM can forecast a time series it has never seen before:
/// - No training required on your specific data
/// - Just provide historical values and get predictions
/// - Works because it learned general patterns during pre-training
///
/// <b>Architecture:</b>
/// TimesFM uses a decoder-only transformer (like GPT):
/// - Processes historical time steps as "tokens"
/// - Each token attends to all previous tokens
/// - Generates forecast tokens autoregressively
///
/// <b>Input Patching:</b>
/// Instead of processing one time step at a time, TimesFM:
/// - Groups consecutive time steps into "patches"
/// - Each patch becomes one input token
/// - Reduces sequence length, enables longer context
///
/// <b>When to Use:</b>
/// - Quick forecasting without model training
/// - New domains with limited historical data
/// - Baseline comparisons for custom models
/// </para>
/// <para>
/// <b>Reference:</b> Das et al., "A decoder-only foundation model for time-series forecasting", 2024.
/// https://arxiv.org/abs/2310.10688
/// </para>
/// </remarks>
public class TimesFMOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>
    /// Initializes a new instance of the <see cref="TimesFMOptions{T}"/> class with default values.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a default TimesFM configuration optimized for
    /// general-purpose time series forecasting.
    /// </para>
    /// </remarks>
    public TimesFMOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a copy of existing options.
    /// </para>
    /// </remarks>
    public TimesFMOptions(TimesFMOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        Seed = other.Seed;
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        HiddenDimension = other.HiddenDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        DropoutRate = other.DropoutRate;
        UsePretrainedWeights = other.UsePretrainedWeights;
        MaxContextLength = other.MaxContextLength;
        OutputPatchLength = other.OutputPatchLength;
        NumQuantiles = other.NumQuantiles;
        QuantileHeadDimension = other.QuantileHeadDimension;
    }

    /// <summary>
    /// Gets or sets the context length (input sequence length).
    /// </summary>
    /// <value>The context length, defaulting to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model can look at.
    /// TimesFM supports longer contexts than typical models due to patching.
    /// 512 time steps is a good default for most applications.
    /// </para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>The forecast horizon, defaulting to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future to predict.
    /// TimesFM can generate forecasts of variable length.
    /// </para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for input tokenization.
    /// </summary>
    /// <value>The patch length, defaulting to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many consecutive time steps are grouped into one token.
    /// - Larger patches = fewer tokens = faster but less granular
    /// - Smaller patches = more tokens = slower but more detailed
    ///
    /// The number of tokens = ContextLength / PatchLength.
    /// With defaults: 512 / 32 = 16 tokens for the transformer.
    /// </para>
    /// </remarks>
    public int PatchLength { get; set; } = 32;

    /// <summary>
    /// Gets or sets the output patch length for the per-patch forecast head.
    /// </summary>
    /// <value>The output patch length, defaulting to 128 per Das et al. 2024.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how many future time steps each
    /// patch of the model predicts at once. One patch's hidden state is
    /// projected through a small shared head into a block of <c>OutputPatchLength</c>
    /// future points. Larger values let a single patch cover a longer forecast
    /// window (so the model can emit its full horizon in one step) at the cost
    /// of a wider, more expensive output head. Shorter values make the head
    /// cheaper but require concatenating predictions from more patches to
    /// reach the same horizon.</para>
    /// <para>
    /// Per Das et al. 2024 "A decoder-only foundation model for time-series
    /// forecasting": the output head applies a shared Dense(hiddenDim
    /// → output_patch_length) per patch. Each patch's hidden state predicts
    /// <c>output_patch_length</c> future points. With the paper default of
    /// output_patch_length=128, a single last-patch's head is enough to cover
    /// a 96-step horizon; longer horizons concatenate more patches.
    /// </para>
    /// </remarks>
    public int OutputPatchLength { get; set; } = 128;

    /// <summary>
    /// Gets or sets the hidden dimension of the transformer.
    /// </summary>
    /// <value>The hidden dimension, defaulting to 256.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size.
    /// Larger dimensions = more capacity but more computation.
    /// The pre-trained model uses specific dimensions.
    /// </para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>The number of layers, defaulting to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How deep the transformer stack is.
    /// More layers = more capacity but more computation.
    /// </para>
    /// </remarks>
    public int NumLayers { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>The number of heads, defaulting to 4.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multi-head attention allows the model to attend to
    /// different patterns simultaneously. Each head learns different relationships.
    /// </para>
    /// </remarks>
    public int NumHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the dropout rate for regularization.
    /// </summary>
    /// <value>The dropout rate, defaulting to 0.1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Dropout helps prevent overfitting.
    /// For pre-trained models, this is mainly used during fine-tuning.
    /// </para>
    /// </remarks>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets whether to use pre-trained weights.
    /// </summary>
    /// <value>True to use pre-trained weights, defaulting to true.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When true, the model loads weights from pre-training.
    /// Set to false to train from scratch (not recommended for most use cases).
    /// </para>
    /// </remarks>
    public bool UsePretrainedWeights { get; set; } = true;

    /// <summary>
    /// Gets or sets the maximum context length for TimesFM 2.5.
    /// </summary>
    /// <value>Defaults to 16384. TimesFM 2.5 supports up to 16K time steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> TimesFM 2.5 extends the context window from 512 to 16,384
    /// time steps, allowing the model to leverage much longer historical data for improved
    /// predictions on data with long-term dependencies.
    /// </para>
    /// </remarks>
    public int MaxContextLength { get; set; } = 16384;

    /// <summary>
    /// Gets or sets the number of quantiles for TimesFM 2.5 continuous quantile forecasting.
    /// </summary>
    /// <value>Defaults to 9.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> TimesFM 2.5 adds a quantile forecasting head that directly
    /// outputs quantile estimates for uncertainty quantification. More quantiles give finer
    /// uncertainty estimation.
    /// </para>
    /// </remarks>
    public int NumQuantiles { get; set; } = 9;

    /// <summary>
    /// Gets or sets the hidden dimension for the quantile forecasting head.
    /// </summary>
    /// <value>Defaults to 256.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal dimension of the MLP that produces quantile
    /// predictions. A larger dimension provides more capacity for learning complex
    /// quantile functions.
    /// </para>
    /// </remarks>
    public int QuantileHeadDimension { get; set; } = 256;
}
