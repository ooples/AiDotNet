using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Skywork R1V2: Skywork R1V's network with QwQ-32B as its language model, trained with preferences and reinforcement learning.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Skywork R1V2 (Skywork AI, 2025) has the network of <see cref="SkyworkR1V{T}"/>; its language model, its conversation format and its
/// context length are others. The defaults are <c>Skywork/Skywork-R1V2-38B</c> with the settings of its published inference script. An
/// answer holds the reasoning, then <c>&lt;/think&gt;</c>, then the result.
/// </para>
/// <para>
/// Training here is supervised and changes the projector alone, which the report found to work best. The report itself trains with
/// mixed preference optimization and reinforcement learning, which are not part of this class.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"Skywork R1V2: Multimodal Hybrid Reinforcement Learning for Reasoning" (Skywork AI, 2025),
/// https://arxiv.org/abs/2504.16656</item></list></para>
/// <para><b>For Beginners:</b> Use it like <see cref="SkyworkR1V{T}"/>, for questions about a picture that need thought. It is the newer of
/// the two and better at visual reasoning, and needs as much memory.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 152064);
///
/// var model = new SkyworkR1V2&lt;float&gt;(architecture, new SkyworkR1V2Options
/// {
///     Pretrained = PretrainedSource.HuggingFace("Skywork/Skywork-R1V2-38B"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string reasoning = model.Answer(new[] { image }, "Which bar of the chart is wrong?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Skywork R1V2: Multimodal Hybrid Reinforcement Learning for Reasoning",
    "https://arxiv.org/abs/2504.16656",
    Year = 2025,
    Authors = "Skywork AI"
)]
public partial class SkyworkR1V2<T> : SkyworkR1V<T>
{
    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public SkyworkR1V2(NeuralNetworkArchitecture<T> architecture, string modelPath, SkyworkR1V2Options? options = null)
        : base(architecture, modelPath, options ?? new SkyworkR1V2Options())
    {
    }

    /// <summary>Builds the network from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for AdamW with the options' learning rate and weight decay.</param>
    public SkyworkR1V2(NeuralNetworkArchitecture<T> architecture, SkyworkR1V2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ?? new SkyworkR1V2Options(), optimizer)
    {
    }

    private protected override string EndToken => "<|im_end|>";

    private protected override void WriteSystem(VisualPrompt<T> prompt, string message) => prompt.Text("<|im_start|>system\n" + message + MessageEnd);

    private protected override string UserStart => "<|im_start|>user\n";

    private protected override string AssistantStart => "<|im_start|>assistant\n<think>\n";

    private protected override string MessageEnd => EndToken;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = base.GetModelMetadata();
        m.Name = IsOnnxMode ? "Skywork-R1V2-ONNX" : "Skywork-R1V2-Native";
        m.Description = "Skywork R1V2: a reasoning language model taught to see (Skywork AI, 2025)";
        m.AdditionalInfo["Architecture"] = "Skywork-R1V2";
        return m;
    }
}
