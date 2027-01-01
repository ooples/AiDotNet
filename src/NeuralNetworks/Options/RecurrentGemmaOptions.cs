using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the RecurrentGemmaLanguageModel.
/// </summary>
/// <remarks>
/// <para>
/// Every value here is a PAPER DEFAULT assigned in the constructor rather than baked into a property
/// initializer, so a caller can replace any of them without having to reconstruct the rest. The
/// defaults reproduce RecurrentGemma (Botev et al., 2024); the type carried no settings at all before,
/// so the model silently inherited whatever the base supplied.
/// </para>
/// </remarks>
[PaperDefault(nameof(VocabSize), 256000, Source = "Botev et al. 2024, Table 1 and Sec. 3.1: a vocabulary of 256k tokens")]
public class RecurrentGemmaOptions : SequenceModelOptions
{
    /// <summary>
    /// Gets or sets whether the input embeddings are multiplied by the square root of the model width.
    /// </summary>
    /// <remarks>
    /// RecurrentGemma, Section 2: "multiply the input embeddings by a constant equal to the square root
    /// of model width." The paper notes the constant is NOT applied to the output, which is why this
    /// scales the embedding layer only and leaves the LM head alone.
    /// </remarks>
    public bool ScaleEmbeddingsBySqrtWidth { get; set; }

    // NOT EXPOSED: the paper's third measure, "we do not apply weight decay to the parameters of the
    // recurrent (RG-LRU) layers during training" (Section 2). AdamW here applies decay to the whole
    // flat parameter vector and has no per-parameter-group exclusion, so honouring it needs a decay
    // mask on the shared optimizer rather than a property on this type. A setting that silently did
    // nothing would be worse than its absence, so it is left out until the optimizer can enforce it.

    /// <summary>Gets or sets the AdamW learning rate.</summary>
    public double LearningRate { get; set; }

    /// <summary>Gets or sets the decoupled AdamW weight decay.</summary>
    public double WeightDecay { get; set; }

    /// <summary>Gets or sets AdamW's first-moment decay.</summary>
    public double Beta1 { get; set; }

    /// <summary>Gets or sets AdamW's second-moment decay.</summary>
    public double Beta2 { get; set; }

    /// <summary>Gets or sets AdamW's numerical-stability epsilon.</summary>
    public double Epsilon { get; set; }

    /// <summary>Gets or sets whether global-norm gradient clipping is enabled.</summary>
    public bool EnableGradientClipping { get; set; }

    /// <summary>Gets or sets the maximum gradient norm.</summary>
    public double MaxGradientNorm { get; set; }

    /// <summary>Initializes an options instance with the paper's defaults.</summary>
    public RecurrentGemmaOptions()
    {
        // RecurrentGemma, Section 2.
        ScaleEmbeddingsBySqrtWidth = true;

        // Shared with the Griffin/Hawk siblings, which build the same RG-LRU stack.
        LearningRate = 1e-4;
        WeightDecay = 0.01;
        Beta1 = 0.9;
        Beta2 = 0.999;
        Epsilon = 1e-8;
        EnableGradientClipping = true;
        MaxGradientNorm = 1.0;
        VocabSize = 256000;
        ModelDimension = 256;
        NumLayers = 4;
        // Botev et al. 2024, Table 1: 10 heads at width 2560 and 16 at 4096, which is 256 features per head. The
        // default width here is 256, so one head.
        NumHeads = 1;
        // De et al. 2024 (Griffin), Sec. 3: two recurrent blocks, then one local-attention block.
        AttentionInterval = 3;
        MaxSequenceLength = 512;
    }

    /// <summary>Initializes an options instance by copying another.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public RecurrentGemmaOptions(RecurrentGemmaOptions other) : base(other)
    {
        ScaleEmbeddingsBySqrtWidth = other.ScaleEmbeddingsBySqrtWidth;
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
        RequireNonNegative(AttentionInterval, nameof(AttentionInterval));
        // Heads are read only when the stack has an attention block: block i (from 0) is attention when
        // (i + 1) % AttentionInterval == 0, as CreateGriffinLayers places them. Settings saved before the model had
        // attention blocks carry interval 0 and no heads, and a stack shorter than the interval has no attention either.
        bool hasAttention = AttentionInterval > 0 && NumLayers >= AttentionInterval;
        ValidateCore(requiresHeads: hasAttention, requiresState: false);
        if (hasAttention && ModelDimension % NumHeads != 0)
            throw new ArgumentException(
                $"ModelDimension ({ModelDimension}) must be divisible by NumHeads ({NumHeads}).", nameof(NumHeads));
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
