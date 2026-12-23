using AiDotNet.VisionLanguage.InstructionTuned;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Options for QVQ-72B. The defaults are <c>Qwen/QVQ-72B-Preview</c>, which is Qwen2-VL-72B trained to reason: the options are
/// Qwen2-VL's, with that model's sizes and prompt.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Set <see cref="Qwen2VLOptions.Pretrained"/> to
/// <c>PretrainedSource.HuggingFace("Qwen/QVQ-72B-Preview")</c> and leave the rest. The model writes its reasoning before its
/// result, so give it room with <see cref="Generative.GenerativeVLMOptions.MaxGenerationLength"/>.</para>
/// </remarks>
public class QVQ72BOptions : Qwen2VLOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public QVQ72BOptions(QVQ72BOptions other) : base(other)
    {
    }

    /// <summary>Initializes a new instance with the published model's values.</summary>
    public QVQ72BOptions()
    {
        DecoderDim = 8192;
        NumDecoderLayers = 80;
        DecoderNumHeads = 64;
        DecoderNumKeyValueHeads = 8;
        DecoderFfnDim = 29568;
        MaxSequenceLength = 128000;
        // max_new_tokens in the model card's example.
        MaxGenerationLength = 8192;
        LanguageModelName = "Qwen2-72B";
        SystemPrompt = "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. You should think step-by-step.";
    }
}
