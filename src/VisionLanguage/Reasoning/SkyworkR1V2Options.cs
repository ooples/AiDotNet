namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>Options for Skywork R1V2. The defaults are <c>Skywork/Skywork-R1V2-38B</c>; the report gives no learning rate or weight
/// decay for supervised training, so those are Skywork R1V's.</summary>
public class SkyworkR1V2Options : SkyworkR1VOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SkyworkR1V2Options(SkyworkR1V2Options other) : base(other)
    {
    }

    /// <summary>Initializes a new instance with the published model's values.</summary>
    public SkyworkR1V2Options()
    {
        LanguageModelName = "QwQ-32B";
        MaxSequenceLength = 40960;
        DropPathRate = 0.4;
        // The system message of the published conversation template: "You are Skywork-R1V, a multimodal large language model
        // developed by Kunlun Wanwei".
        SystemPrompt = "你是Skywork-R1V，是由昆仑万维开发的多模态大语言模型";
    }
}
