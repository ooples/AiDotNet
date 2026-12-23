using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.InstructionTuned;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// QVQ-72B: answers questions about images by reasoning step by step in writing.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// QVQ-72B-Preview (Qwen Team, 2024) is Qwen2-VL-72B trained further to reason. Its published network is Qwen2-VL's, so this
/// class is <see cref="Qwen2VL{T}"/> with the published sizes and system prompt. The answer holds the reasoning, with the result at
/// its end. Qwen published the weights and how to run them, but not how they were trained: training here follows Qwen2-VL's class,
/// not a published recipe of QVQ's.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"QVQ: To See the World with Wisdom" (Qwen Team, 2024), https://qwenlm.github.io/blog/qvq-72b-preview/</item>
/// <item>Model card and configuration: https://huggingface.co/Qwen/QVQ-72B-Preview</item></list></para>
/// <para><b>For Beginners:</b> Show the model a picture with a hard question, such as a geometry problem. It thinks aloud first
/// and ends with its answer. The full model needs about 150 GB of memory at 16 bits per weight.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 152064);
///
/// var model = new QVQ72B&lt;float&gt;(architecture, new QVQ72BOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("Qwen/QVQ-72B-Preview"),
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
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "QVQ: To See the World with Wisdom",
    "https://qwenlm.github.io/blog/qvq-72b-preview/",
    Year = 2024,
    Authors = "Qwen Team"
)]
public partial class QVQ72B<T> : Qwen2VL<T>
{
    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public QVQ72B(NeuralNetworkArchitecture<T> architecture, string modelPath, QVQ72BOptions? options = null)
        : base(architecture, modelPath, options ?? new QVQ72BOptions())
    {
    }

    /// <summary>Builds the network from its options, with the published weights when they name them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for AdamW with the options' learning rate and weight decay.</param>
    public QVQ72B(NeuralNetworkArchitecture<T> architecture, QVQ72BOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ?? new QVQ72BOptions(), optimizer)
    {
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = base.GetModelMetadata();
        m.Name = IsOnnxMode ? "QVQ-72B-ONNX" : "QVQ-72B-Native";
        m.Description = "QVQ-72B: Qwen2-VL-72B trained to reason step by step (Qwen Team, 2024)";
        m.AdditionalInfo["Architecture"] = "QVQ-72B";
        return m;
    }
}
