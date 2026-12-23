using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// OWL-ViT: finds the objects that words, or a picture of an example, describe.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// OWL-ViT (Minderer et al. 2022) takes CLIP's image and text encoders and lets every image patch predict one box. A box's
/// score for a query is the similarity of its patch to the query's text embedding, so any words can be searched for.
/// </para>
/// <para>
/// The network, preprocessing and inference follow the official code (google-research/scenic, <c>projects/owl_vit</c>), and
/// checkpoints use the names of Hugging Face's port. The paper crops, flips and mosaics its training images; prepare images
/// that way yourself if you want that.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Simple Open-Vocabulary Object Detection with Vision Transformers" (Minderer et al., 2022)</item></list></para>
/// <para><b>For Beginners:</b> Ask for "cat" or "remote control" and get a box around each one, with a score between 0 and 1.
/// Set the option Tokenizer to CLIP's tokenizer first; it turns words into the numbers the model reads.</para>
/// </remarks>
/// <example>
/// <code>
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, 64, 64);
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputHeight: 768, inputWidth: 768, inputDepth: 3, outputSize: 768);
/// var options = new OWLViTOptions { Tokenizer = ClipTokenizerFactory.FromPretrained("vocab.json", "merges.txt") };
/// var model = new OWLViT&lt;double&gt;(architecture, options);
/// var detections = model.Ground(image, "cat . remote control .");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Simple Open-Vocabulary Object Detection with Vision Transformers",
    "https://arxiv.org/abs/2205.06230",
    Year = 2022,
    Authors = "Minderer et al."
)]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 5e-5, Beta1 = 0.9, Beta2 = 0.999, ReferenceBatchSize = 256,
                MinLearningRate = 0, WarmupSteps = 1000, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Minderer et al. 2022, section 3 and table A3, detection training of ViT-B/32: Adam with beta1 0.9 and "
                        + "beta2 0.999, learning rate 5e-5 (2e-6 for the text encoder), cosine decay over 140,000 steps, batch "
                        + "size 256. The official configuration adds 1,000 warmup steps and clips gradients to norm 1.")]
public partial class OWLViT<T> : OpenVocabularyDetectorBase<T>
{
    private readonly OWLViTOptions _options;

    /// <summary>Creates the model its options describe, untrained.</summary>
    /// <param name="architecture">The input and output shape.</param>
    /// <param name="options">The options; the paper's B/32 model when omitted.</param>
    /// <param name="optimizer">The optimizer; the paper's Adam when omitted.</param>
    public OWLViT(NeuralNetworkArchitecture<T> architecture, OWLViTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ??= new OWLViTOptions())
    {
        _options = options;
        UseOptimizer(optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, warmupStepsOverride: _options.WarmupSteps,
                learningRateOverride: _options.LearningRate, trainingStepsOverride: _options.TrainingSteps)
            ?? throw new InvalidOperationException("OWL-ViT declares its paper recipe."));
    }
}
