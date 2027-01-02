using AiDotNet.Attributes;
using System;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TOTEM (TOkenized Time Series EMbeddings).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TOTEM learns discrete tokenized representations for time series via VQ-VAE,
/// enabling the use of discrete token-based methods (like LLMs) on continuous time series data.
/// </para>
/// <para><b>For Beginners:</b> TOTEM bridges continuous time series and discrete tokens:
///
/// <b>Vector Quantization (VQ-VAE):</b>
/// TOTEM maintains a learned codebook of discrete "patterns". Each segment of your time
/// series is matched to the nearest codebook entry, converting continuous values into
/// discrete tokens. This allows LLM-style methods to work on time series.
///
/// <b>Key Advantages:</b>
/// - Converts continuous time series to discrete tokens for LLM compatibility
/// - Multiple codebooks capture different aspects of temporal patterns
/// - The tokenizer learns to rebuild the series, while the forecaster learns from the tokens
/// </para>
/// <para>
/// <b>Reference:</b> Talukder et al., "TOTEM: TOkenized Time Series EMbeddings for General Time Series Analysis", 2024.
/// </para>
/// </remarks>
[PaperDefault(nameof(DropoutRate), 0.0, Source = "Talukder et al. 2024, authors' TOTEM code, "
    + "forecasting/train_forecaster.py: XcodeYtimeDecoder(..., dropout=0.0), the forecaster over the tokens")]
public class TOTEMOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public TOTEMOptions()
    {
        DropoutRate = 0.0; // As in the authors' forecaster.
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The instance to copy from.</param>
    public TOTEMOptions(TOTEMOptions<T> other)
        : base(other)
    {
        ContextLength = other.ContextLength; ForecastHorizon = other.ForecastHorizon;
        HiddenDimension = other.HiddenDimension; NumLayers = other.NumLayers;
        NumHeads = other.NumHeads; CodebookSize = other.CodebookSize;
        CodebookDimension = other.CodebookDimension; NumCodebooks = other.NumCodebooks;
        LearningRate = other.LearningRate;
        TotalTrainingSteps = other.TotalTrainingSteps;
    }

    /// <summary>
    /// Gets or sets the number of historical time steps used as input context.
    /// </summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How much history the VQ-VAE encoder processes.</para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of future time steps to forecast.
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future steps the decoder reconstructs.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the hidden dimension of the transformer layers. The tokenizer's convolutions are twice as wide.
    /// </summary>
    /// <value>Defaults to 64, as in the authors' code.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Internal representation size. Must be divisible by <see cref="NumHeads"/>.</para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 4, as in the authors' code.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Depth of the forecaster.</para>
    /// </remarks>
    public int NumLayers { get; set; } = 4;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 4, as in the authors' code.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head captures different temporal relationships.</para>
    /// </remarks>
    public int NumHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the number of entries in each codebook.
    /// </summary>
    /// <value>Defaults to 256, as in the paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many discrete "patterns" each codebook can represent.
    /// Larger codebooks capture more patterns but are harder to train.</para>
    /// </remarks>
    public int CodebookSize { get; set; } = 256;

    /// <summary>
    /// Gets or sets the dimension of each codebook entry.
    /// </summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The vector size of each codebook entry.</para>
    /// </remarks>
    public int CodebookDimension { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of parallel codebooks (product quantization).
    /// </summary>
    /// <value>Defaults to 1, as in the paper.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multiple codebooks work together to represent each
    /// time step. More codebooks = more expressive representations but more parameters.</para>
    /// </remarks>
    public int NumCodebooks { get; set; } = 1;

    /// <summary>
    /// Gets or sets the peak Adam learning rate for forecasting.
    /// </summary>
    /// <value>Defaults to 1e-4, the rate used by the official forecasting pipeline.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes each time it learns. Lower it if
    /// training becomes unstable.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets the number of optimizer steps in the forecasting OneCycle schedule.
    /// </summary>
    /// <value>
    /// Defaults to 100, matching the official 100-epoch recipe for a one-batch-per-epoch
    /// training stream. Set this to epochs multiplied by batches per epoch for larger data sets.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this to the total number of optimizer updates so the
    /// OneCycle schedule reaches its final learning rate at the end of training.</para>
    /// </remarks>
    public int TotalTrainingSteps { get; set; } = 100;
}
