using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Kimi-VL-Thinking: Kimi-VL trained to reason at length before it answers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kimi-VL-Thinking (Kimi Team, 2025) is Kimi-VL trained further on long chains of thought and with reinforcement learning. Its
/// network is <see cref="KimiVL{T}"/>'s; it reads larger images and writes longer answers. The defaults are
/// <c>moonshotai/Kimi-VL-A3B-Thinking-2506</c>. An answer holds the reasoning between <c>◁think▷</c> and <c>◁/think▷</c>, and the
/// result after it. Training here is supervised, as the report's step before reinforcement learning; the reinforcement learning
/// itself is not part of this class.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"Kimi-VL Technical Report" (Kimi Team, 2025), https://arxiv.org/abs/2504.07491</item></list></para>
/// <para><b>For Beginners:</b> Use it for hard questions about a picture, such as a geometry problem. It thinks aloud first and ends
/// with its answer, so it takes longer than <see cref="KimiVL{T}"/>.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 163840);
///
/// var model = new KimiVLThinking&lt;float&gt;(architecture, new KimiVLThinkingOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("moonshotai/Kimi-VL-A3B-Thinking-2506"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string reasoning = model.Answer(new[] { image }, "What is the value of the angle x?");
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
    "Kimi-VL Technical Report",
    "https://arxiv.org/abs/2504.07491",
    Year = 2025,
    Authors = "Kimi Team"
)]
public partial class KimiVLThinking<T> : KimiVL<T>
{
    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public KimiVLThinking(NeuralNetworkArchitecture<T> architecture, string modelPath, KimiVLThinkingOptions? options = null)
        : base(architecture, modelPath, options ?? new KimiVLThinkingOptions())
    {
    }

    /// <summary>Builds the network from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for Muon with the options' learning rate and weight decay.</param>
    public KimiVLThinking(NeuralNetworkArchitecture<T> architecture, KimiVLThinkingOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ?? new KimiVLThinkingOptions(), optimizer)
    {
    }

    // The model card's temperature.
    private protected override double PublishedTemperature => 0.8;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = base.GetModelMetadata();
        m.Name = IsOnnxMode ? "Kimi-VL-Thinking-ONNX" : "Kimi-VL-Thinking-Native";
        m.Description = "Kimi-VL-Thinking: Kimi-VL trained to reason step by step (Kimi Team, 2025)";
        m.AdditionalInfo["Architecture"] = "Kimi-VL-Thinking";
        return m;
    }
}
