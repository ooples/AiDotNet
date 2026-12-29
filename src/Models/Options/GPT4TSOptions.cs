using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for GPT4TS (One Fits All: Power General Time Series Analysis by Pretrained LM).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GPT4TS uses a frozen GPT-2 backbone with task-specific heads for time series forecasting,
/// classification, and anomaly detection. It demonstrates that pretrained language models
/// transfer effectively to time series tasks without fine-tuning the backbone.
/// </para>
/// <para><b>For Beginners:</b> GPT4TS repurposes GPT-2 (a language model) for time series:
///
/// <b>How It Works:</b>
/// 1. Time series are split into patches (like "words")
/// 2. Patches are fed through a frozen GPT-2 backbone (no weight updates)
/// 3. A lightweight task-specific head is trained on top
///
/// <b>Key Advantages:</b>
/// - Leverages pretrained language model knowledge
/// - Only the small task head needs training (fast + low data)
/// - Supports multiple tasks: forecasting, classification, anomaly detection
///
/// <b>When to Use:</b>
/// - When you have limited training data (the frozen backbone provides strong priors)
/// - When you need multi-task support from a single model
/// </para>
/// <para>
/// <b>Reference:</b> Zhou et al., "One Fits All: Power General Time Series Analysis by Pretrained LM", 2023.
/// </para>
/// </remarks>
public class GPT4TSOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public GPT4TSOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    /// <param name="other">The instance to copy from.</param>
    public GPT4TSOptions(GPT4TSOptions<T> other) : base(other)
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
        Task = other.Task;
        FreezeBackbone = other.FreezeBackbone;
        NumFeatures = other.NumFeatures;
        NumClasses = other.NumClasses;
    }

    /// <summary>
    /// Gets or sets the number of historical time steps used as input context.
    /// </summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How much historical data the model sees. Must be
    /// divisible by <see cref="PatchLength"/>.</para>
    /// </remarks>
    public int ContextLength { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of future time steps to forecast.
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How far into the future the model predicts.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the patch length for input tokenization.
    /// </summary>
    /// <value>Defaults to 16.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Time series are split into non-overlapping patches of this
    /// size, similar to how text is split into tokens. Smaller patches capture finer detail
    /// but produce more tokens.</para>
    /// </remarks>
    public int PatchLength { get; set; } = 16;

    /// <summary>
    /// Gets or sets the hidden dimension of the GPT-2 backbone.
    /// </summary>
    /// <value>Defaults to 768 (GPT-2 base).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This should match the pretrained GPT-2 model size.
    /// GPT-2 base uses 768, GPT-2 medium uses 1024.</para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 768;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 12 (GPT-2 base).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Should match the pretrained GPT-2 model. GPT-2 base has 12 layers.</para>
    /// </remarks>
    public int NumLayers { get; set; } = 12;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 12 (GPT-2 base).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Should match the pretrained GPT-2 model. GPT-2 base has 12 heads.</para>
    /// </remarks>
    public int NumHeads { get; set; } = 12;


    /// <summary>
    /// Gets or sets the downstream task for the model.
    /// </summary>
    /// <value>Defaults to <see cref="TimeSeriesFoundationModelTask.Forecasting"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The task picks the model's output head, and with it what Predict returns and what
    /// training targets look like:
    /// forecasting gives the next <see cref="ForecastHorizon"/> values, classification one score per class
    /// (<see cref="NumClasses"/>), imputation and anomaly detection a reconstruction of the input window. As in the
    /// paper's code, the last two read one token per time step, so <see cref="PatchLength"/> does not apply to them.
    /// Embedding is not a GPT4TS task.</para>
    /// </remarks>
    public TimeSeriesFoundationModelTask Task { get; set; } = TimeSeriesFoundationModelTask.Forecasting;

    /// <summary>
    /// Gets or sets whether training leaves the attention and feed-forward weights of the backbone unchanged.
    /// </summary>
    /// <value>Defaults to false: every weight trains.</value>
    /// <remarks>
    /// <para>The paper freezes these weights of a pretrained GPT-2 and trains the layer norms, the input embedding and
    /// the head. A model built here starts from random weights, for which freezing would keep the attention random, so
    /// it is off unless asked for.</para>
    /// <para><b>For Beginners:</b> Set this to true after loading pretrained weights, to keep what they learned and
    /// adapt only the small remaining part to your data. Leave it false when training from scratch.</para>
    /// </remarks>
    public bool FreezeBackbone { get; set; }

    /// <summary>
    /// Gets or sets the number of variables in the series.
    /// </summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single price history has 1 feature; open, high, low, close and volume together have
    /// 5. Forecasting treats each variable as a series of its own; the other tasks read them together.</para>
    /// </remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the number of classes the classification head scores.
    /// </summary>
    /// <value>Defaults to null. Required, and at least 2, when <see cref="Task"/> is
    /// <see cref="TimeSeriesFoundationModelTask.Classification"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this to the number of categories: 2 for "up or down", 3 for "buy, hold or
    /// sell".</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Applies only when Task is TimeSeriesFoundationModelTask.Classification; the default fixture runs Forecasting.")]
    public int? NumClasses { get; set; }

    /// <inheritdoc/>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when a size is not positive, when classification has fewer
    /// than two classes, or when the task is one GPT4TS has no head for.</exception>
    public override void Validate()
    {
        base.Validate();
        if (Task is not (TimeSeriesFoundationModelTask.Forecasting or TimeSeriesFoundationModelTask.Classification
            or TimeSeriesFoundationModelTask.Imputation or TimeSeriesFoundationModelTask.AnomalyDetection))
            throw new ArgumentOutOfRangeException(nameof(Task), Task, "GPT4TS has no head for this task.");
        if (ContextLength < 1) throw new ArgumentOutOfRangeException(nameof(ContextLength));
        if (ForecastHorizon < 1) throw new ArgumentOutOfRangeException(nameof(ForecastHorizon));
        if (PatchLength < 1) throw new ArgumentOutOfRangeException(nameof(PatchLength));
        if ((Task is TimeSeriesFoundationModelTask.Forecasting or TimeSeriesFoundationModelTask.Classification)
            && ContextLength % PatchLength != 0)
            throw new ArgumentException("ContextLength must be divisible by PatchLength.", nameof(PatchLength));
        if (HiddenDimension < 1) throw new ArgumentOutOfRangeException(nameof(HiddenDimension));
        if (NumLayers < 1) throw new ArgumentOutOfRangeException(nameof(NumLayers));
        if (NumHeads < 1) throw new ArgumentOutOfRangeException(nameof(NumHeads));
        if (HiddenDimension % NumHeads != 0)
            throw new ArgumentException("HiddenDimension must be divisible by NumHeads.", nameof(NumHeads));
        if (NumFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(NumFeatures), NumFeatures, "There must be at least one feature.");
        if (NumClasses is < 2)
            throw new ArgumentOutOfRangeException(nameof(NumClasses), NumClasses, "There must be at least two classes.");
        if (Task == TimeSeriesFoundationModelTask.Classification && NumClasses is null)
            throw new ArgumentOutOfRangeException(nameof(NumClasses), NumClasses, "Classification needs the number of classes.");
    }
}
