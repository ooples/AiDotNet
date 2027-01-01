using AiDotNet.VisionLanguage.Encoders;

namespace AiDotNet.VisionLanguage.Generative;

/// <summary>
/// Base configuration options for generative vision-language models.
/// </summary>
/// <remarks>
/// <para>
/// It adds <see cref="ArchitectureType"/> to <see cref="GenerativeVLMCoreOptions"/> for the models whose decoder design
/// can be chosen.
/// </para>
/// <para><b>For Beginners:</b> These options configure the Generative model. Default values follow the original paper settings.</para>
/// </remarks>
public class GenerativeVLMOptions : GenerativeVLMCoreOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public GenerativeVLMOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public GenerativeVLMOptions(GenerativeVLMOptions other)
        : base(other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        ArchitectureType = other.ArchitectureType;
    }

    /// <summary>Gets or sets the generative architecture type.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Qwen2-VL has a fixed causal-multimodal decoder behind an MLP merger; its constructor rejects changing ArchitectureType.", ModelType = typeof(AiDotNet.VisionLanguage.InstructionTuned.Qwen2VL<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("LLaVA-NeXT has a fixed causal-multimodal decoder behind an MLP projector; its constructor rejects changing ArchitectureType.", ModelType = typeof(AiDotNet.VisionLanguage.InstructionTuned.LLaVANeXT<>))]
    public GenerativeArchitectureType ArchitectureType { get; set; } =
        GenerativeArchitectureType.EncoderDecoder;
}
