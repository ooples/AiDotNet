using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GriffinLanguageModel.
/// </summary>
public class GriffinOptions : SequenceModelOptions
{
    /// <summary>
    /// Gets or sets the RG-LRU width. The default 320 is 1.25x the default
    /// model width of 256 (matching the published Griffin/Hawk ratio).
    /// </summary>
    public int RecurrenceDimension { get; set; } = 320;

    /// <summary>
    /// Gets or sets the AdamW learning rate. The paper tunes this value by
    /// model scale rather than publishing a single universal value.
    /// </summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the decoupled AdamW weight decay.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets AdamW's first-moment decay.</summary>
    public double Beta1 { get; set; } = 0.9;

    /// <summary>Gets or sets AdamW's second-moment decay.</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets AdamW's numerical-stability epsilon.</summary>
    public double Epsilon { get; set; } = 1e-8;

    /// <summary>Gets or sets whether global-norm gradient clipping is enabled.</summary>
    public bool EnableGradientClipping { get; set; } = true;

    /// <summary>Gets or sets the maximum gradient norm.</summary>
    public double MaxGradientNorm { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets how many keys each local-attention query sees, its own position included.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Griffin's attention blocks only look back this many tokens; older
    /// context reaches them through the recurrent blocks. De et al. (2024) use 1024.</para>
    /// </remarks>
    public int LocalAttentionWindowSize { get; set; } = 256;

    /// <summary>Initializes an options instance with default values.</summary>
    public GriffinOptions()
    {
        VocabSize = 16384;
        ModelDimension = 256;
        NumLayers = 4;
        NumHeads = 8;
        // De et al. (2024): two RG-LRU blocks per local-attention block.
        AttentionInterval = 3;
        MaxSequenceLength = 512;
    }

    /// <summary>Initializes an options instance by copying inherited configuration.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public GriffinOptions(GriffinOptions other) : base(other)
    {
        LocalAttentionWindowSize = other.LocalAttentionWindowSize;
        RecurrenceDimension = other.RecurrenceDimension;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        Epsilon = other.Epsilon;
        EnableGradientClipping = other.EnableGradientClipping;
        MaxGradientNorm = other.MaxGradientNorm;
    }

    /// <summary>
    /// Throws if a required model dimension or consumed training setting is invalid.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is non-positive, or a consumed numeric setting is
    /// non-finite or outside its supported range. The message identifies the invalid property.
    /// </exception>
    internal void Validate()
    {
        ValidateCore(requiresHeads: true, requiresState: false);
        if (ModelDimension % NumHeads != 0)
            throw new ArgumentException(
                $"ModelDimension ({ModelDimension}) must be divisible by NumHeads ({NumHeads}).", nameof(NumHeads));
        Require(LocalAttentionWindowSize, nameof(LocalAttentionWindowSize));
        RequireNonNegative(AttentionInterval, nameof(AttentionInterval));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(WeightDecay, nameof(WeightDecay));
        RequireDecayCoefficient(Beta1, nameof(Beta1));
        RequireDecayCoefficient(Beta2, nameof(Beta2));
        Require(Epsilon, nameof(Epsilon));
        if (EnableGradientClipping)
        {
            Require(MaxGradientNorm, nameof(MaxGradientNorm));
        }
    }
}
