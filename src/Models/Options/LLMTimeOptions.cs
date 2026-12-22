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
public class LLMTimeOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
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
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _modelSize = other._modelSize;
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
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 768;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Must match the pretrained LLM architecture.</para>
    /// </remarks>
    public int NumLayers
    {
        get => _numLayers ?? Preset?.Layers ?? 12;
        set => _numLayers = value;
    }

    private int? _numLayers;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Must match the pretrained LLM architecture.</para>
    /// </remarks>
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 12;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="HiddenDimension"/>, <see cref="NumLayers"/> and <see cref="NumHeads"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>The authors do not use the names of <see cref="FoundationModelSize"/>; matching them to the enum is AiDotNet's choice:</para>
    /// <list type="bullet">
    /// <item>Small: LLaMA 2 7B (width 4096, 32 layers, 32 heads)</item>
    /// <item>Base: LLaMA 2 13B (5120, 40, 40)</item>
    /// <item>Large: LLaMA 2 70B (8192, 80, 64)</item>
    /// </list>
    /// <para>LLMTime (Gruver et al. 2023) has no sizes of its own: it forecasts with an existing language model, LLaMA 2 among
    /// them. All three are far larger than the defaults, which match none of them.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize ModelSize
    {
        get => _modelSize ?? FoundationModelSize.Base;
        set
        {
            _ = PresetFor(value);
            _modelSize = value;
        }
    }

    private FoundationModelSize? _modelSize;

    private (int Width, int Layers, int Heads)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Width, int Layers, int Heads) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Small => (4096, 32, 32),
            FoundationModelSize.Base => (5120, 40, 40),
            FoundationModelSize.Large => (8192, 80, 64),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "LLMTime was published in the sizes Small, Base, Large."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not LLMTimeOptions<T> other) return;
        _modelSize = other._modelSize;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
    }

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
