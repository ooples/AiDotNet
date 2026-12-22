using System;
using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for TOTO (Datadog's Time Series Foundation Model for Observability).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TOTO is Datadog's domain-specific time series foundation model optimized for IT operations,
/// infrastructure monitoring, and observability. Pre-trained on 1 trillion data points from
/// the Datadog observability platform, it excels at SRE metrics and anomaly detection.
/// </para>
/// <para>
/// <b>Reference:</b> Cohen et al., "This Time is Different: An Observability Perspective on Time Series Foundation Models"
/// (Toto 1.0), 2025. https://arxiv.org/abs/2505.14766. The defaults are the paper's Table 6 and the configuration of the
/// released Toto-Open-Base-1.0 model.
/// </para>
/// </remarks>
public class TOTOOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>Creates options with the default values.</summary>
    public TOTOOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public TOTOOptions(TOTOOptions<T> other) : base(other)
    {
        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        ContextStride = other.ContextStride;
        ForecastHorizon = other.ForecastHorizon;
        PatchLength = other.PatchLength;
        HiddenDimension = other.HiddenDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        IntermediateSize = other.IntermediateSize;
        ModelSize = other.ModelSize;
        LearningRate = other.LearningRate;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        WeightDecay = other.WeightDecay;
        WarmupSteps = other.WarmupSteps;
        StableSteps = other.StableSteps;
        TotalTrainingSteps = other.TotalTrainingSteps;
        NumFeatures = other.NumFeatures;
        SpacewiseLayerCadence = other.SpacewiseLayerCadence;
        NumMixtureComponents = other.NumMixtureComponents;
        NumSamples = other.NumSamples;
        NllLossWeight = other.NllLossWeight;
        RobustLossDelta = other.RobustLossDelta;
    }

    /// <summary>Gets or sets the most recent time steps the model reads.</summary>
    /// <value>Defaults to 4096, the longest context of the released model.</value>
    /// <remarks><para><b>For Beginners:</b> This is how much recent history Toto sees at once.</para></remarks>
    public int ContextLength { get; set; } = 4096;

    /// <summary>Gets or sets how many of the oldest time steps are dropped at once when the history and the sampled steps no
    /// longer fit in <see cref="ContextLength"/>.</summary>
    /// <value>Defaults to 0, which drops nothing: the sequence grows past the context. Otherwise it must be a multiple of
    /// <see cref="PatchLength"/> and smaller than <see cref="ContextLength"/>.</value>
    /// <remarks>
    /// <para>Every model defaults to what its authors' code does. The official TOTO code never drops anything while it samples,
    /// hence 0 here. The official Kronos code drops its oldest candle at every step once the context is full, hence 1 in
    /// <see cref="KronosOptions{T}"/>.</para>
    /// <para>At 0 the memory grows with the forecast. For each <see cref="PatchLength"/> forecast steps, every sample path of
    /// every series keeps 2 x <see cref="HiddenDimension"/> numbers in each layer that attends over time. With the default
    /// sizes and 32-bit numbers that is about 17 MB per 64 steps and 1.1 GB per 4096 steps, for one series and its 256
    /// paths. The history is stored once for all paths. A stride above 0 stops the growth at one context per path, which is
    /// the same 1.1 GB, so it saves memory only for forecasts longer than the context; a lower <see cref="NumSamples"/>
    /// always saves memory.</para>
    /// <para>After a drop the model reads the shortened window again, separately for every path; the patches between two drops
    /// reuse the work of the patch before. A larger stride reads it again less often, but leaves fewer steps to forecast
    /// from.</para>
    /// <para><b>For Beginners:</b> Leave this at 0 unless you forecast further ahead than the context is long and run out of
    /// memory. Then try a quarter of the context length.</para>
    /// </remarks>
    public int ContextStride { get; set; }

    /// <summary>Gets or sets the number of future time steps of a forecast.</summary>
    /// <value>Defaults to 96.</value>
    /// <remarks><para><b>For Beginners:</b> This is how far into the future one call predicts.</para></remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>Gets or sets the number of series of one sample, which are forecast together.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks><para><b>For Beginners:</b> Set this to the number of columns when several related measurements are forecast at once; the model can then use one to predict another.</para></remarks>
    public int NumFeatures { get; set; } = 1;

    /// <summary>Gets or sets the time steps per patch.</summary>
    /// <value>Defaults to 64, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Each token summarizes this many adjacent time points, and the model predicts this many at a time.</para></remarks>
    public int PatchLength { get; set; } = 64;

    /// <summary>Gets or sets the transformer width.</summary>
    /// <value>Defaults to 768, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> This is the width of every transformer token.</para></remarks>
    public int HiddenDimension { get; set; } = 768;

    /// <summary>Gets or sets the number of transformer layers.</summary>
    /// <value>Defaults to 12, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> More layers let the model learn deeper temporal patterns.</para></remarks>
    public int NumLayers { get; set; } = 12;

    /// <summary>Gets or sets the number of attention heads. Each head must get an even width.</summary>
    /// <value>Defaults to 12, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Heads let attention examine several relationships in parallel.</para></remarks>
    public int NumHeads { get; set; } = 12;

    /// <summary>Gets or sets the width inside the SwiGLU feed-forward block.</summary>
    /// <value>Defaults to 3072, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> This is the width of each layer's feed-forward block.</para></remarks>
    public int IntermediateSize { get; set; } = 3072;

    /// <summary>Gets or sets which layers attend across the series of a sample instead of along time: every n-th one, or none for -1.</summary>
    /// <value>Defaults to 12, so the last of the 12 layers does, as in the released model.</value>
    /// <remarks><para><b>For Beginners:</b> A smaller number lets the series influence each other more often. It matters only with more than one feature.</para></remarks>
    public int SpacewiseLayerCadence { get; set; } = 12;

    /// <summary>Gets or sets the number of Student-t distributions in the mixture predicted for each future step.</summary>
    /// <value>Defaults to 24, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> More distributions let the forecast take more complex shapes, such as two likely values.</para></remarks>
    public int NumMixtureComponents { get; set; } = 24;

    /// <summary>Gets or sets the number of sample paths a forecast draws.</summary>
    /// <value>Defaults to 256, as in the paper's evaluation.</value>
    /// <remarks><para><b>For Beginners:</b> The forecast and its quantiles are read from this many simulated futures. More paths are slower and less noisy.</para></remarks>
    public int NumSamples { get; set; } = 256;

    /// <summary>Gets or sets the weight of the negative log-likelihood in the training loss; the robust loss gets the rest.</summary>
    /// <value>Defaults to 0.5755, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> A higher value favors realistic ranges, a lower one favors an accurate middle.</para></remarks>
    public double NllLossWeight { get; set; } = 0.5755;

    /// <summary>Gets or sets the scale of the robust loss, log(1 + (error / delta)^2 / 2), on the normalized series.</summary>
    /// <value>Defaults to 0.1010, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Errors much larger than this count only a little more than errors of this size, so outliers do not dominate.</para></remarks>
    public double RobustLossDelta { get; set; } = 0.1010;

    /// <summary>Gets or sets the public size label for this configuration.</summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>.</value>
    /// <remarks><para><b>For Beginners:</b> This label describes the default paper-scale configuration.</para></remarks>
    public FoundationModelSize ModelSize { get; set; } = FoundationModelSize.Base;

    /// <summary>Gets or sets AdamW's peak learning rate.</summary>
    /// <value>Defaults to 0.0005, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> This controls the largest optimizer update after warmup.</para></remarks>
    public double LearningRate { get; set; } = 0.0005;

    /// <summary>Gets or sets AdamW's first moment coefficient.</summary>
    /// <value>Defaults to 0.9579, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Beta1 smooths the recent gradient direction.</para></remarks>
    public double Beta1 { get; set; } = 0.9579;

    /// <summary>Gets or sets AdamW's second moment coefficient.</summary>
    /// <value>Defaults to 0.9581, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Beta2 smooths recent squared gradients for stable scaling.</para></remarks>
    public double Beta2 { get; set; } = 0.9581;

    /// <summary>Gets or sets AdamW's decoupled weight decay.</summary>
    /// <value>Defaults to 0.0014, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Weight decay discourages unnecessarily large weights.</para></remarks>
    public double WeightDecay { get; set; } = 0.0014;

    /// <summary>Gets or sets the number of linear learning-rate warmup steps.</summary>
    /// <value>Defaults to 6784, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> Warmup gradually raises the update size at the start of training.</para></remarks>
    public int WarmupSteps { get; set; } = 6784;

    /// <summary>Gets or sets the number of steps at the peak learning rate, between the warmup and the decay.</summary>
    /// <value>Defaults to 112255, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> This is the main part of training, at full speed.</para></remarks>
    [OptionBehaviourExempt("It moves the start of the decay, which lies after the warmup of 6784 steps; the generated test trains for a few steps. TotoPaperTests covers the schedule.")]
    public int StableSteps { get; set; } = 112255;

    /// <summary>Gets or sets the training steps of the whole schedule. The learning rate decays after the warmup and the stable steps.</summary>
    /// <value>Defaults to 135001, as in Table 6 of the paper.</value>
    /// <remarks><para><b>For Beginners:</b> It must be at least <see cref="WarmupSteps"/> plus <see cref="StableSteps"/>; lower those too for a short run.</para></remarks>
    public int TotalTrainingSteps { get; set; } = 135001;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (ContextStride != 0 && (PatchLength < 1 || ContextStride < 0 || ContextStride >= ContextLength || ContextStride % PatchLength != 0))
            throw new ArgumentOutOfRangeException(nameof(ContextStride), ContextStride,
                $"The context stride must be 0, or a multiple of PatchLength ({PatchLength}) smaller than ContextLength ({ContextLength}).");
    }
}
