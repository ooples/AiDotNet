using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for VisionTS (Visual Masked Autoencoders as Zero-Shot Time Series Forecasters).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VisionTS repurposes Visual Masked Autoencoders (MAE) for time series forecasting,
/// demonstrating that vision foundation models can transfer effectively to the time
/// series domain through cross-modal transfer.
/// </para>
/// <para><b>For Beginners:</b> VisionTS brings image AI to time series:
///
/// <b>Cross-Modal Transfer:</b>
/// VisionTS converts time series into 2D image-like representations, then uses
/// a pretrained Visual MAE (originally trained on images) to process them. This
/// leverages the massive pretraining of vision models for time series tasks.
///
/// <b>How It Works:</b>
/// 1. Convert time series to 2D patch grid (like an image)
/// 2. Mask some patches (MAE-style)
/// 3. Use the pretrained ViT encoder to process visible patches
/// 4. Decode masked patches to reconstruct/forecast the series
/// </para>
/// <para>
/// <b>Reference:</b> "VisionTS: Visual Masked Autoencoders as Zero-Shot Time Series Forecasters",
/// ICML 2025.
/// </para>
/// </remarks>
public class VisionTSOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public VisionTSOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    public VisionTSOptions(VisionTSOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        _modelSize = other._modelSize;
        ImageHeight = other.ImageHeight;
        ImageWidth = other.ImageWidth;
        LearningRate = other.LearningRate;
    }

    /// <summary>
    /// Gets or sets the context length.
    /// </summary>
    /// <value>Defaults to 512.</value>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the forecast horizon.
    /// </summary>
    /// <value>Defaults to 96.</value>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for 2D patch grid conversion.
    /// </summary>
    /// <value>Defaults to 16.</value>
    public int PatchLength
    {
        get => _patchLength ?? Preset?.Patch ?? 16;
        set => _patchLength = value;
    }

    private int? _patchLength;

    /// <summary>
    /// Gets or sets the hidden dimension of the ViT encoder.
    /// </summary>
    /// <value>Defaults to 768.</value>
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
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 12;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets the intermediate size.
    /// </summary>
    /// <value>Defaults to 3072.</value>
    public int IntermediateSize
    {
        get => _intermediateSize ?? Preset?.FeedForward ?? 3072;
        set => _intermediateSize = value;
    }

    private int? _intermediateSize;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="PatchLength"/>, <see cref="HiddenDimension"/>, <see cref="NumLayers"/>, <see cref="NumHeads"/> and <see cref="IntermediateSize"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>The masked autoencoders VisionTS forecasts with. Base and Large are the authors' names; XLarge for Huge is AiDotNet's choice:</para>
    /// <list type="bullet">
    /// <item>Base: MAE ViT-Base (patch 16, width 768, 12 layers, 12 heads), equal to the defaults</item>
    /// <item>Large: MAE ViT-Large (16, 1024, 24, 16)</item>
    /// <item>XLarge: MAE ViT-Huge (14, 1280, 32, 16)</item>
    /// </list>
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

    private (int Patch, int Width, int Layers, int Heads, int FeedForward)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Patch, int Width, int Layers, int Heads, int FeedForward) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Base => (16, 768, 12, 12, 3072),
            FoundationModelSize.Large => (16, 1024, 24, 16, 4096),
            FoundationModelSize.XLarge => (14, 1280, 32, 16, 5120),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "VisionTS was published in the sizes Base, Large, XLarge."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not VisionTSOptions<T> other) return;
        _modelSize = other._modelSize;
        _patchLength = other._patchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
    }

    /// <summary>
    /// Gets or sets the image height for 2D conversion.
    /// </summary>
    /// <value>Defaults to 224 (standard ViT input).</value>
    public int ImageHeight { get; set; } = 224;

    /// <summary>
    /// Gets or sets the image width for 2D conversion.
    /// </summary>
    /// <value>Defaults to 224 (standard ViT input).</value>
    public int ImageWidth { get; set; } = 224;

    /// <summary>
    /// Gets or sets the Adam learning rate used by the paper's one-epoch
    /// LayerNorm-only full-shot fine-tuning recipe.
    /// </summary>
    /// <value>Defaults to <c>0.0001</c>, the full-shot rate reported by VisionTS.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how quickly the small set of unfrozen
    /// LayerNorm parameters changes during fine-tuning.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.0001;
}
