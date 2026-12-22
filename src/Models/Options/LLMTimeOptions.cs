using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for LLM-Time (Zero-Shot Time Series Forecasting via LLM Tokenization).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLM-Time writes a series as digit tokens and samples their continuation from a language model. The paper uses pretrained
/// language models (GPT-3, LLaMA-2); the native model is a decoder over the digits alone and has to be trained.
/// </para>
/// <para><b>For Beginners:</b> The numbers are written out like "3 2 , 3 5 , 3 8 ," and the model writes the next ones, as a
/// language model continues a sentence. These options set how precisely numbers are written, how many continuations are
/// sampled, and how varied they are.
/// </para>
/// <para>
/// <b>Reference:</b> Gruver et al., "Large Language Models Are Zero-Shot Time Series Forecasters", NeurIPS 2023.
/// </para>
/// </remarks>
public class LLMTimeOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public LLMTimeOptions()
    {
        DropoutRate = 0.0;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The instance to copy from.</param>
    public LLMTimeOptions(LLMTimeOptions<T> other) : base(other)
    {
        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        HiddenDimension = other.HiddenDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        ModelSize = other.ModelSize;
        NumDecimalPlaces = other.NumDecimalPlaces;
        NumSamples = other.NumSamples;
        Temperature = other.Temperature;
    }

    /// <summary>
    /// Gets or sets the maximum number of historical time steps for the text prompt.
    /// </summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past values are included in the text prompt.
    /// Limited by the LLM's context window (each number uses multiple text tokens).</para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of future time steps to forecast.
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future values the language model writes.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the hidden dimension of the LLM backbone.
    /// </summary>
    /// <value>Defaults to 768.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The width of the language model. It must be divisible by <see cref="NumHeads"/>, with an
    /// even result.</para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 768;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Must match the pretrained LLM architecture.</para>
    /// </remarks>
    public int NumLayers { get; set; } = 12;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Must match the pretrained LLM architecture.</para>
    /// </remarks>
    public int NumHeads { get; set; } = 12;

    /// <summary>
    /// Gets or sets the model size variant.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Controls which LLM checkpoint to use.
    /// Larger models give better forecasts but cost more to run.</para>
    /// </remarks>
    public FoundationModelSize ModelSize { get; set; } = FoundationModelSize.Base;

    /// <summary>
    /// Gets or sets the number of decimal places for numeric-to-text conversion.
    /// </summary>
    /// <value>Defaults to 3.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Controls precision of the text representation.
    /// More decimals = more precision but more tokens per number, which is slower. The series is scaled to values around 1
    /// first, so 3 keeps about three significant digits. Between 0 and 8.</para>
    /// </remarks>
    public int NumDecimalPlaces { get; set; } = 3;

    /// <summary>
    /// Gets or sets the number of samples for probabilistic forecasting.
    /// </summary>
    /// <value>Defaults to 20.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The model writes this many continuations. Their median is the point forecast and their
    /// quantiles are the quantile forecasts. More samples give better uncertainty estimates but take longer.</para>
    /// </remarks>
    public int NumSamples { get; set; } = 20;

    /// <summary>
    /// Gets or sets the LLM sampling temperature.
    /// </summary>
    /// <value>Defaults to 0.7.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Controls randomness in the LLM's predictions.
    /// Lower values (e.g., 0.1) make predictions more deterministic;
    /// higher values (e.g., 1.0) produce more diverse samples.
    /// 0.7 is the published default. 0 always takes the likeliest token, so all samples are equal.</para>
    /// </remarks>
    public double Temperature { get; set; } = 0.7;
}
