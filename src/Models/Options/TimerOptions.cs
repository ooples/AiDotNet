using AiDotNet.ModelLoading.Pretrained;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Timer, a decoder-only transformer that generates a series patch by patch.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// Timer reads a series in patches that do not overlap and predicts the patch after each of them, as a language model
/// predicts the next word. The defaults are the released 84M-parameter model, thuml/timer-base-84m.
/// </para>
/// <para><b>For Beginners:</b> A patch is a short piece of the series, 96 values by default. Timer reads the past patches,
/// writes the next one, reads that too, and goes on until the forecast is long enough. For a model of your own, set smaller
/// dimensions: the published ones take a large data set and a long time to train.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "Timer: Generative Pre-trained Transformers Are Large Time Series Models", 2024.
/// https://arxiv.org/abs/2402.02368
/// </para>
/// </remarks>
public class TimerOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes the options with the released model's settings.
    /// </summary>
    public TimerOptions()
    {
    }

    /// <summary>
    /// Initializes the options by copying another instance.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public TimerOptions(TimerOptions<T> other) : base(other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        NumFeatures = other.NumFeatures;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        LearningRateDecay = other.LearningRateDecay;
        ContextLength = other.ContextLength;
        ContextStride = other.ContextStride;
        RenormalizeWholeContext = other.RenormalizeWholeContext;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        OutputPatchLengths = (int[])other.OutputPatchLengths.Clone();
        HiddenDimension = other.HiddenDimension;
        IntermediateSize = other.IntermediateSize;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        MaskRatio = other.MaskRatio;
        Pretrained = other.Pretrained;
    }

    /// <summary>
    /// Gets or sets the number of series read together.
    /// </summary>
    /// <value>Defaults to 1. Each series is forecast on its own by the same network, as published.</value>
    public int NumFeatures { get; set; } = 1;

    /// <summary>
    /// Gets or sets the AdamW learning rate.
    /// </summary>
    /// <value>Defaults to 3e-5, the published rate for training on a forecasting task.</value>
    public double LearningRate { get; set; } = 3e-5;

    /// <summary>
    /// Gets or sets AdamW's weight decay.
    /// </summary>
    /// <value>Defaults to 0.01.</value>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets the factor the learning rate is multiplied by after every epoch.
    /// </summary>
    /// <value>Defaults to 0.5, as published for training on a forecasting task.</value>
    public double LearningRateDecay { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the most values of the history the model reads.
    /// </summary>
    /// <value>Defaults to 2880, thirty of the released model's patches.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A longer history is cut to its newest values. The model reads whole patches, so a few of the
    /// oldest values are also left out when the length is not a multiple of <see cref="PatchLength"/>.</para>
    /// </remarks>
    public int ContextLength { get; set; } = 2880;

    /// <summary>
    /// Gets or sets how many of the oldest values are dropped at once when history and forecast together pass
    /// <see cref="ContextLength"/>.
    /// </summary>
    /// <value>Defaults to 0: nothing is dropped and the model keeps reading everything, as the released code does. Otherwise a
    /// multiple of <see cref="PatchLength"/> below <see cref="ContextLength"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Matters for long forecasts only. Every drop makes the model read its shortened history
    /// again, so dropping more at once is faster and dropping less keeps more of the history.</para>
    /// </remarks>
    public int ContextStride { get; set; }

    /// <summary>
    /// Gets or sets whether every step normalizes history and forecast together.
    /// </summary>
    /// <value>Defaults to false, the released behaviour.</value>
    /// <remarks>
    /// <para>
    /// The released code normalizes what each step reads. It remembers the earlier patches, so after the first step it reads
    /// the newest patches only, and normalizes them by their own mean and deviation. When true, every step reads and
    /// normalizes the whole context again. The first patch of a forecast is the same either way; later ones differ.
    /// </para>
    /// <para><b>For Beginners:</b> Leave it off to get the forecasts of the published model. Turned on, all patches share one
    /// scale, so a change of level between patches stays visible to the model, but long forecasts are slower.</para>
    /// </remarks>
    public bool RenormalizeWholeContext { get; set; }

    /// <summary>
    /// Gets or sets the number of values to forecast.
    /// </summary>
    /// <value>Defaults to 96.</value>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the number of values in a patch.
    /// </summary>
    /// <value>Defaults to 96, as released.</value>
    public int PatchLength { get; set; } = 96;

    /// <summary>
    /// Gets or sets how many values each output head predicts after a patch.
    /// </summary>
    /// <value>Defaults to one head of 96 values, as released. Multiples of <see cref="PatchLength"/>, ascending.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With several heads the model learns to predict all these lengths, and a forecast takes the
    /// longest one that still fits, so it needs fewer steps.</para>
    /// </remarks>
    public int[] OutputPatchLengths { get; set; } = { 96 };

    /// <summary>
    /// Gets or sets the model width.
    /// </summary>
    /// <value>Defaults to 1024, as released.</value>
    public int HiddenDimension { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the inner width of the feed-forward networks.
    /// </summary>
    /// <value>Defaults to 2048, as released.</value>
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the number of decoder blocks.
    /// </summary>
    /// <value>Defaults to 8, as released.</value>
    public int NumLayers { get; set; } = 8;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 8, as released. <see cref="HiddenDimension"/> divided by it must be a whole, even number.</value>
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the share of values hidden by <c>Timer.MaskedPretraining</c>.
    /// </summary>
    /// <value>Defaults to 0.4.</value>
    public double MaskRatio { get; set; } = 0.4;

    /// <summary>
    /// Gets or sets the released weights to start from.
    /// </summary>
    /// <value>Defaults to null: random weights.</value>
    public PretrainedSource? Pretrained { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        RequirePositive(NumFeatures, nameof(NumFeatures));
        RequirePositive(ContextLength, nameof(ContextLength));
        RequirePositive(ForecastHorizon, nameof(ForecastHorizon));
        RequirePositive(PatchLength, nameof(PatchLength));
        RequirePositive(HiddenDimension, nameof(HiddenDimension));
        RequirePositive(IntermediateSize, nameof(IntermediateSize));
        RequirePositive(NumLayers, nameof(NumLayers));
        RequirePositive(NumHeads, nameof(NumHeads));
        if (PatchLength > ContextLength)
            throw new ArgumentOutOfRangeException(
                nameof(PatchLength), PatchLength, $"A patch cannot be longer than the context of {ContextLength} values.");
        if (HiddenDimension % NumHeads != 0 || HiddenDimension / NumHeads % 2 != 0)
            throw new ArgumentException(
                $"HiddenDimension ({HiddenDimension}) divided by NumHeads ({NumHeads}) must be a whole, even number.", nameof(NumHeads));
        if (ContextStride < 0 || ContextStride % PatchLength != 0 || (ContextStride > 0 && ContextStride >= ContextLength))
            throw new ArgumentOutOfRangeException(
                nameof(ContextStride), ContextStride,
                $"The stride must be 0 or a multiple of the patch length ({PatchLength}) below the context length ({ContextLength}).");
        if (OutputPatchLengths is null || OutputPatchLengths.Length == 0)
            throw new ArgumentException("Timer needs at least one output length.", nameof(OutputPatchLengths));
        for (int i = 0; i < OutputPatchLengths.Length; i++)
            if (OutputPatchLengths[i] <= 0 || OutputPatchLengths[i] % PatchLength != 0
                || (i > 0 && OutputPatchLengths[i] <= OutputPatchLengths[i - 1]))
                throw new ArgumentException(
                    $"The output lengths must be ascending multiples of the patch length ({PatchLength}); got {string.Join(", ", OutputPatchLengths)}.",
                    nameof(OutputPatchLengths));
        if (double.IsNaN(MaskRatio) || MaskRatio < 0 || MaskRatio >= 1)
            throw new ArgumentOutOfRangeException(nameof(MaskRatio), MaskRatio, "The mask ratio must be in [0, 1).");
    }

    private static void RequirePositive(int value, string name)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
    }
}
