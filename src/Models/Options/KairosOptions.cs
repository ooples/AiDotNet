using System;
using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Kairos (Adaptive and Generalizable Time Series Foundation Model).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kairos uses a Mixture-of-Size Encoder with adaptive tokenization that adjusts patch
/// granularity based on local information density. This parameter-efficient approach
/// handles diverse time series characteristics without fixed tokenization.
/// </para>
/// <para><b>For Beginners:</b> Kairos adapts its tokenization to your data:
///
/// <b>Adaptive Tokenization:</b>
/// Unlike fixed-size patching, Kairos uses multiple patch sizes simultaneously and
/// a learned router decides which granularity is best for each segment. Dense/volatile
/// regions get fine-grained tokens; smooth regions get coarse tokens.
///
/// <b>Mixture-of-Size Encoder:</b>
/// Multiple encoder branches process patches at different sizes, then a gating
/// mechanism combines the results based on local information density.
/// </para>
/// <para>
/// <b>Reference:</b> "Kairos: Towards Adaptive and Generalizable Time Series Foundation Models", 2025.
/// https://arxiv.org/abs/2509.25826
/// </para>
/// </remarks>
public class KairosOptions<T> : TimeSeriesFoundationModelOptions
{
    /// <summary>
    /// Initializes a new instance with default values.
    /// </summary>
    public KairosOptions()
    {
        DropoutRate = 0.1;
    }

    /// <summary>
    /// Initializes a new instance by copying from another instance.
    /// </summary>
    public KairosOptions(KairosOptions<T> other) : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // Seed is declared on ModelOptions rather than in this file, so a copy constructor
        // written from the local declarations alone misses it. Losing it on a clone silently
        // changes deterministic initialization.
        ContextLength = other.ContextLength;
        QuantileLevels = (double[])other.QuantileLevels.Clone();
        UseHorizonLossWeights = other.UseHorizonLossWeights;
        ForecastHorizon = other.ForecastHorizon;
        PatchSizes = (int[])other.PatchSizes.Clone();
        HiddenDimension = other.HiddenDimension;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        IntermediateSize = other.IntermediateSize;
        ModelSize = other.ModelSize;
        LearningRate = other.LearningRate;
        WarmupSteps = other.WarmupSteps;
    }

    /// <summary>
    /// Gets or sets the quantile levels the model predicts for every future step, in increasing order.
    /// </summary>
    /// <value>Defaults to 0.1, 0.2, ..., 0.9, as in the official configuration.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A level of 0.9 is the value the future should stay below 90% of the time. The model learns
    /// exactly these levels, and a forecast can ask only for them. The level nearest to 0.5 is the point forecast.</para>
    /// </remarks>
    public double[] QuantileLevels { get; set; } = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 };

    /// <summary>
    /// Gets or sets whether the training loss counts early future steps more than late ones.
    /// </summary>
    /// <value>Defaults to true, the logarithmic weights of the paper (Equation 9).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The near future is easier to learn, so the paper lets it guide training more. Set this to
    /// false to count every step equally.</para>
    /// </remarks>
    public bool UseHorizonLossWeights { get; set; } = true;

    /// <summary>
    /// Gets or sets the context length.
    /// </summary>
    /// <value>Defaults to 1024.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many historical time steps the model sees.</para>
    /// </remarks>
    public int ContextLength { get; set; } = 1024;

    /// <summary>
    /// Gets or sets the forecast horizon.
    /// </summary>
    /// <value>Defaults to 96.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future steps to predict.</para>
    /// </remarks>
    public int ForecastHorizon { get; set; } = 96;

    /// <summary>
    /// Gets or sets the multiple patch sizes for adaptive tokenization.
    /// </summary>
    /// <value>Defaults to [8, 16, 32, 64].</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Kairos processes input at multiple granularities
    /// simultaneously. The router learns which granularity is best for each region.
    /// </para>
    /// </remarks>
    public int[] PatchSizes { get; set; } = [8, 16, 32, 64];

    /// <summary>
    /// Gets or sets the hidden dimension.
    /// </summary>
    /// <value>Defaults to 512.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Internal representation size. Must be divisible by <see cref="NumHeads"/>.</para>
    /// </remarks>
    public int HiddenDimension { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of transformer layers.
    /// </summary>
    /// <value>Defaults to 12.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More layers allow deeper pattern recognition.</para>
    /// </remarks>
    public int NumLayers { get; set; } = 12;

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    /// <value>Defaults to 8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each head focuses on different aspects of the input.</para>
    /// </remarks>
    public int NumHeads { get; set; } = 8;

    /// <summary>
    /// Gets or sets the intermediate size for the feed-forward network.
    /// </summary>
    /// <value>Defaults to 2048.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Size of the hidden layer in each feed-forward block. Typically 4x hidden dimension.</para>
    /// </remarks>
    public int IntermediateSize { get; set; } = 2048;

    /// <summary>
    /// Gets or sets the peak Adam learning rate used when no optimizer is supplied.
    /// </summary>
    /// <value>Defaults to 1e-3.</value>
    /// <remarks>
    /// The Kairos paper names no optimizer or learning rate (see the model's PaperOptimizer record), so this
    /// is the library's Adam default, not a value from the paper.
    /// </remarks>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets how many optimizer steps the learning rate ramps linearly up to <see cref="LearningRate"/>.
    /// </summary>
    /// <value>Defaults to 3,000: 1% of the paper's 300,000 pretraining steps.</value>
    /// <remarks>
    /// <para>
    /// A convention, not the paper's: linear warmup is the standard start for transformer pretraining
    /// (Vaswani et al. 2017), and the paper states none. Without it the first Adam step moves every one of the
    /// default model's ~40M parameters by the full rate at once, which raised the loss (1.4165 to 2.2952 on the
    /// conformance fixture) where a smaller step lowers it. Set 0 to train at the peak rate from the first step.
    /// </para>
    /// </remarks>
    public int WarmupSteps { get; set; } = 3000;

    /// <summary>
    /// Gets or sets the model size variant.
    /// </summary>
    /// <value>Defaults to <see cref="FoundationModelSize.Base"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Controls overall model capacity. Larger models handle more complex data.</para>
    /// </remarks>
    public FoundationModelSize ModelSize { get; set; } = FoundationModelSize.Base;
}
