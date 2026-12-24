using System;
using System.Collections.Generic;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for MOMENT (Multi-task Optimization through Masked Encoding for
/// Time series) foundation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// MOMENT is a multi-task time series foundation model from Carnegie Mellon University.
/// It uses a T5-based encoder-only transformer with patch embeddings and RevIN
/// (Reversible Instance Normalization) to handle diverse time series tasks including
/// forecasting, anomaly detection, classification, imputation, and embedding generation.
/// </para>
/// <para><b>For Beginners:</b> MOMENT is like a Swiss Army knife for time series:
///
/// <b>Key Innovation — Multi-Task Architecture:</b>
/// Unlike most time series models that only do forecasting, MOMENT handles 5 tasks:
/// 1. <b>Forecasting</b>: Predict future values
/// 2. <b>Anomaly Detection</b>: Find unusual patterns via reconstruction
/// 3. <b>Classification</b>: Label time series segments
/// 4. <b>Imputation</b>: Fill in missing values
/// 5. <b>Embedding</b>: Generate vector representations
///
/// <b>How It Works:</b>
/// - Divides input into patches (like Vision Transformer for images)
/// - Applies RevIN to handle different scales and distributions
/// - Uses a T5-style transformer encoder to process patches
/// - Task-specific heads generate outputs for each task type
///
/// <b>Model Sizes:</b>
/// - Small (~40M params): Fast experiments
/// - Base (~385M params): Strong general-purpose performance
/// - Large (~1B+ params): Maximum capacity
/// </para>
/// <para>
/// <b>Reference:</b> Goswami et al., "MOMENT: A Family of Open Time-Series Foundation Models",
/// ICML 2024. https://arxiv.org/abs/2402.03885
/// </para>
/// </remarks>
public class MOMENTOptions<T> : TimeSeriesFoundationModelOptions, IConfigurationCopyCompletion
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public MOMENTOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MOMENTOptions(MOMENTOptions<T> other) : base(other)
    {
        ContextLength = other.ContextLength;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
        _modelSize = other._modelSize;
        Task = other.Task;
        NumClasses = other.NumClasses;
        NumFeatures = other.NumFeatures;
        MaskRatio = other.MaskRatio;
    }

    /// <summary>
    /// Gets or sets the context length (input sequence length).
    /// </summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many past time steps the model can look at.
    /// MOMENT works best with 512 time steps.
    /// </para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the forecast horizon (prediction length).
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future to predict.
    /// </para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for input tokenization.
    /// </summary>
    /// <value>Defaults to 64.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOMENT groups consecutive time steps into patches.
    /// With context=512 and patch=64, the model processes 8 patches.
    /// </para>
    /// </remarks>
    public int PatchLength { get; set; } = 64;

    /// <summary>
    /// Gets or sets the hidden dimension of the T5 transformer.
    /// </summary>
    /// <value>Defaults to 1024 (the Large model).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The internal representation size of the transformer.
    /// Larger values increase capacity but require more memory.
    /// </para>
    /// </remarks>
    public int HiddenDimension
    {
        get => _hiddenDimension ?? Preset?.Width ?? 1024;
        set => _hiddenDimension = value;
    }

    private int? _hiddenDimension;

    /// <summary>
    /// Gets or sets the number of transformer encoder layers.
    /// </summary>
    /// <value>Defaults to 24 (the Large model).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How deep the transformer stack is.
    /// More layers = more capacity but more computation.
    /// </para>
    /// </remarks>
    public int NumLayers
    {
        get => _numLayers ?? Preset?.Layers ?? 24;
        set => _numLayers = value;
    }

    private int? _numLayers;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 16 (the Large model).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Multi-head attention allows the model to attend to
    /// different patterns simultaneously.
    /// </para>
    /// </remarks>
    public int NumHeads
    {
        get => _numHeads ?? Preset?.Heads ?? 16;
        set => _numHeads = value;
    }

    private int? _numHeads;

    /// <summary>
    /// Gets or sets the intermediate size for the feed-forward network.
    /// </summary>
    /// <value>Defaults to 4096 (4x hidden dimension).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The expansion factor in the MLP blocks.
    /// </para>
    /// </remarks>
    public int IntermediateSize
    {
        get => _intermediateSize ?? Preset?.FeedForward ?? 4096;
        set => _intermediateSize = value;
    }

    private int? _intermediateSize;

    /// <summary>
    /// Gets or sets the published model whose sizes to use.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Large"/> until it is set. Until then the sizes keep their own defaults.</value>
    /// <remarks>
    /// <para>Setting it fills in <see cref="HiddenDimension"/>, <see cref="NumLayers"/>, <see cref="NumHeads"/> and <see cref="IntermediateSize"/>. A size you set yourself always
    /// wins, whether you set it before or after this.</para>
    /// <para>These are the names the authors use:</para>
    /// <list type="bullet">
    /// <item>Small: MOMENT-Small, 40M parameters (width 512, 6 layers, 8 heads)</item>
    /// <item>Base: MOMENT-Base, 125M (768, 12, 12)</item>
    /// <item>Large: MOMENT-Large, 385M (1024, 24, 16), equal to the defaults</item>
    /// </list>
    /// <para>The sizes are the paper's (Goswami et al. 2024, Sec. 3). The released AutonLab/MOMENT-1 checkpoints differ: their
    /// feed-forward sizes are 1024, 2048 and 2816, and the small one has 8 layers and 6 heads.</para>
    /// <para><b>For Beginners:</b> Larger models can learn more but need more memory and time. Pick a published size to get
    /// all of its settings at once, then change single ones if you like.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The model was not published in that size.</exception>
    public FoundationModelSize ModelSize
    {
        get => _modelSize ?? FoundationModelSize.Large;
        set
        {
            _ = PresetFor(value);
            _modelSize = value;
        }
    }

    private FoundationModelSize? _modelSize;

    private (int Width, int Layers, int Heads, int FeedForward)? Preset => _modelSize is { } size ? PresetFor(size) : null;

    private static (int Width, int Layers, int Heads, int FeedForward) PresetFor(FoundationModelSize size)
        => size switch
        {
            FoundationModelSize.Small => (512, 6, 8, 2048),
            FoundationModelSize.Base => (768, 12, 12, 3072),
            FoundationModelSize.Large => (1024, 24, 16, 4096),
            _ => throw new ArgumentOutOfRangeException(nameof(size), size, "MOMENT was published in the sizes Small, Base, Large."),
        };

    /// <summary>A clone assigns every size, which would mark each as chosen; it takes what was chosen from its source.</summary>
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        if (source is not MOMENTOptions<T> other) return;
        _modelSize = other._modelSize;
        _hiddenDimension = other._hiddenDimension;
        _numLayers = other._numLayers;
        _numHeads = other._numHeads;
        _intermediateSize = other._intermediateSize;
    }

    /// <summary>
    /// Gets or sets the active task for the model.
    /// </summary>
    /// <value>Defaults to <see cref="TimeSeriesFoundationModelTask.Forecasting"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOMENT supports multiple tasks. The task picks the output head that Predict and
    /// training use: forecasting gives the next <see cref="ForecastHorizon"/> values, classification one score per class
    /// (<see cref="NumClasses"/>), imputation and anomaly detection a reconstruction of the input window, and embedding
    /// one vector per series.
    /// </para>
    /// </remarks>
    public TimeSeriesFoundationModelTask Task { get; set; } = TimeSeriesFoundationModelTask.Forecasting;

    /// <summary>
    /// Gets or sets the number of classification classes (for classification task only).
    /// </summary>
    /// <value>Defaults to null (not applicable unless using classification task).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Only needed when <see cref="Task"/> is
    /// <see cref="TimeSeriesFoundationModelTask.Classification"/>. Set this to the
    /// number of categories you want to classify into. When it is set, Classify must be asked for the same number.
    /// </para>
    /// </remarks>
    public int? NumClasses { get; set; }

    /// <summary>
    /// Gets or sets the number of variables in the series.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single price history has 1 feature; open, high, low, close and volume together have
    /// 5. The encoder reads each variable on its own; the classification head joins them, as in the published code.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the share of patches hidden in each training step of the imputation task.
    /// </summary>
    /// <value>Defaults to 0.3 (30% of patches are masked).</value>
    /// <remarks>
    /// <para>The loss then covers the hidden patches only. 0 trains on the reconstruction of the whole window.</para>
    /// <para><b>For Beginners:</b> During pretraining and imputation, a portion of patches
    /// are masked and the model learns to reconstruct them. 0.3 means 30% are masked.
    /// </para>
    /// </remarks>
    public double MaskRatio { get; set; } = 0.3;

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">Thrown when the model dimensions, mask ratio or task are invalid.</exception>
    public override void Validate()
    {
        base.Validate();
        var errors = new List<string>();

        if (ContextLength < 1)
            errors.Add("ContextLength must be at least 1.");
        if (NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");
        if (ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (PatchLength < 1)
            errors.Add("PatchLength must be at least 1.");
        else if (ContextLength % PatchLength != 0)
            errors.Add("ContextLength must be divisible by PatchLength.");
        if (HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (NumLayers < 1)
            errors.Add("NumLayers must be at least 1.");
        if (NumHeads < 1)
            errors.Add("NumHeads must be at least 1.");
        else if (HiddenDimension % NumHeads != 0)
            errors.Add("HiddenDimension must be divisible by NumHeads.");
        if (IntermediateSize < 1)
            errors.Add("IntermediateSize must be at least 1.");
        if (!(MaskRatio >= 0 && MaskRatio < 1))
            errors.Add("MaskRatio must be in [0, 1).");
        if (!Enum.IsDefined(typeof(TimeSeriesFoundationModelTask), Task))
            errors.Add("Unknown MOMENT task.");
        if (NumClasses is < 2 || (Task == TimeSeriesFoundationModelTask.Classification && NumClasses is null))
            errors.Add("Classification requires NumClasses. When supplied, it must be at least 2.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid MOMENT options: {string.Join(", ", errors)}");
    }
}
