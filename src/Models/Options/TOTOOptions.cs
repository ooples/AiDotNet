using System;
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
/// <b>Reference:</b> Cohen et al., "Toto: Time Series Optimized Transformer for Observability", 2024 (arXiv 2407.07874), for
/// the network; Cohen et al., "This Time is Different: An Observability Perspective on Time Series Foundation Models", 2025
/// (arXiv 2505.14766), for the optimizer and its schedule.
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
        DecaySteps = other.DecaySteps;
        MinLearningRate = other.MinLearningRate;
    }

    /// <summary>Gets or sets the maximum historical context used for forecasting.</summary>
    /// <value>Defaults to 2048 samples.</value>
    /// <remarks><para><b>For Beginners:</b> This is how much recent history Toto sees at once.</para></remarks>
    public int ContextLength { get; set; } = 2048;

    /// <summary>Gets or sets the number of future samples produced by the native forecast head.</summary>
    /// <value>Defaults to 96 samples.</value>
    /// <remarks><para><b>For Beginners:</b> This is how far into the future one call predicts.</para></remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>Gets or sets the causal patch size.</summary>
    /// <value>Defaults to 32, matching Appendix A, Table A.1 of the Toto paper.</value>
    /// <remarks><para><b>For Beginners:</b> Each token summarizes this many adjacent time points.</para></remarks>
    public int PatchLength { get; set; } = 32;

    /// <summary>Gets or sets the transformer embedding dimension.</summary>
    /// <value>Defaults to 512, matching Appendix A, Table A.1 of the Toto paper.</value>
    /// <remarks><para><b>For Beginners:</b> This is the width of every transformer token.</para></remarks>
    public int HiddenDimension { get; set; } = 512;

    /// <summary>Gets or sets the number of transformer layers.</summary>
    /// <value>Defaults to 24, matching Appendix A, Table A.1 of the Toto paper.</value>
    /// <remarks><para><b>For Beginners:</b> More layers let the model learn deeper temporal patterns.</para></remarks>
    public int NumLayers { get; set; } = 24;

    /// <summary>Gets or sets the number of attention heads.</summary>
    /// <value>Defaults to 8, matching Appendix A, Table A.1 of the Toto paper.</value>
    /// <remarks><para><b>For Beginners:</b> Heads let attention examine several relationships in parallel.</para></remarks>
    public int NumHeads { get; set; } = 8;

    /// <summary>Gets or sets the transformer MLP dimension.</summary>
    /// <value>Defaults to 2048, matching Appendix A, Table A.1 of the Toto paper.</value>
    /// <remarks><para><b>For Beginners:</b> This is the width of each layer's feed-forward block.</para></remarks>
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>Gets or sets the public size label for this configuration.</summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>.</value>
    /// <remarks><para><b>For Beginners:</b> This label describes the default paper-scale configuration.</para></remarks>
    public FoundationModelSize ModelSize { get; set; } = FoundationModelSize.Base;

    /// <summary>Gets or sets AdamW's learning rate after the warmup, held through the steady phase.</summary>
    /// <value>Defaults to 0.0005 (Cohen et al. 2025, Table 6).</value>
    /// <remarks><para><b>For Beginners:</b> This is the largest step size the training uses.</para></remarks>
    public double LearningRate { get; set; } = 0.0005;

    /// <summary>Gets or sets AdamW's first moment coefficient.</summary>
    /// <value>Defaults to 0.9579 (Cohen et al. 2025, Table 6).</value>
    /// <remarks><para><b>For Beginners:</b> Beta1 controls how much earlier gradients steady the current step.</para></remarks>
    public double Beta1 { get; set; } = 0.9579;

    /// <summary>Gets or sets AdamW's second moment coefficient.</summary>
    /// <value>Defaults to 0.9581 (Cohen et al. 2025, Table 6).</value>
    /// <remarks><para><b>For Beginners:</b> Beta2 smooths recent squared gradients for stable scaling.</para></remarks>
    public double Beta2 { get; set; } = 0.9581;

    /// <summary>Gets or sets AdamW's decoupled weight decay.</summary>
    /// <value>Defaults to 0.0014 (Cohen et al. 2025, Table 6).</value>
    /// <remarks><para><b>For Beginners:</b> Weight decay discourages unnecessarily large weights.</para></remarks>
    public double WeightDecay { get; set; } = 0.0014;

    /// <summary>Gets or sets how many steps the learning rate rises linearly to <see cref="LearningRate"/>.</summary>
    /// <value>Defaults to 6,784 (Cohen et al. 2025, Table 6); 0 starts at the full rate.</value>
    /// <remarks><para><b>For Beginners:</b> Warmup gradually raises the update size at the start of training.</para></remarks>
    public int WarmupSteps { get; set; } = 6784;

    /// <summary>Gets or sets how many steps after the warmup train at <see cref="LearningRate"/>.</summary>
    /// <value>Defaults to 112,255 (Cohen et al. 2025, Table 6).</value>
    /// <remarks><para><b>For Beginners:</b> The long middle part of the training, at a constant step size.</para></remarks>
    public int StableSteps { get; set; } = 112255;

    /// <summary>Gets or sets how many steps the learning rate then falls to <see cref="MinLearningRate"/>.</summary>
    /// <value>Defaults to 15,962 (Cohen et al. 2025, Table 6).</value>
    /// <remarks>
    /// <para>The rate follows 1 - sqrt(progress), as the official code does: it drops fast at first, then slowly.</para>
    /// <para><b>For Beginners:</b> Smaller and smaller steps at the end let the model settle. For a shorter run, reduce
    /// all three lengths so that they add up to your number of steps.</para>
    /// </remarks>
    public int DecaySteps { get; set; } = 15962;

    /// <summary>Gets or sets the rate the warmup rises from and the decay ends at.</summary>
    /// <value>Defaults to 0.00001, the official code's default; the paper does not state one.</value>
    /// <remarks><para><b>For Beginners:</b> The smallest step size the training uses.</para></remarks>
    public double MinLearningRate { get; set; } = 1e-5;

    /// <summary>Checks the settings, throwing when one is out of range.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when an optimizer or schedule setting is out of range.</exception>
    public override void Validate()
    {
        base.Validate();
        Require(LearningRate > 0.0 && !double.IsInfinity(LearningRate), nameof(LearningRate), LearningRate, "finite and positive");
        Require(MinLearningRate >= 0.0 && MinLearningRate <= LearningRate, nameof(MinLearningRate), MinLearningRate, "between 0 and LearningRate");
        Require(Beta1 >= 0.0 && Beta1 < 1.0, nameof(Beta1), Beta1, "in [0, 1)");
        Require(Beta2 >= 0.0 && Beta2 < 1.0, nameof(Beta2), Beta2, "in [0, 1)");
        Require(WeightDecay >= 0.0 && !double.IsInfinity(WeightDecay), nameof(WeightDecay), WeightDecay, "finite and non-negative");
        Require(WarmupSteps >= 0, nameof(WarmupSteps), WarmupSteps, "non-negative");
        Require(StableSteps >= 0, nameof(StableSteps), StableSteps, "non-negative");
        Require(DecaySteps >= 0, nameof(DecaySteps), DecaySteps, "non-negative");
        Require((long)WarmupSteps + StableSteps + DecaySteps is > 0 and <= int.MaxValue, nameof(StableSteps), StableSteps,
            "chosen so that the three phases add up to between 1 and int.MaxValue steps");
    }

    private static void Require(bool valid, string name, object value, string rule)
    {
        if (!valid) throw new ArgumentOutOfRangeException(name, value, $"{name} must be {rule}.");
    }
}
