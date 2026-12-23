using AiDotNet.Attributes;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>Configuration options for OWL-ViT (Minderer et al. 2022), which finds the objects words or an example describe.</summary>
/// <remarks>
/// <para>The defaults are the paper's B/32 model. For L/14 set ImageSize 840, PatchSize 14, VisionDim 1024, VisionLayers 24,
/// VisionHeads 16, VisionIntermediateSize 4096, TextDim 768, TextHeads 12, TextIntermediateSize 3072, ProjectionDim 768 and
/// LearningRate 2e-5.</para>
/// <para><b>For Beginners:</b> For the paper's model you only need to supply CLIP's tokenizer.</para>
/// </remarks>
public class OWLViTOptions : OpenVocabularyDetectorOptions
{
    /// <summary>Initializes a new instance with the paper's B/32 configuration.</summary>
    public OWLViTOptions()
    {
        ImageSize = 768;
        PatchSize = 32;
        VisionDim = 768;
        VisionLayers = 12;
        VisionHeads = 12;
        VisionIntermediateSize = 3072;
        TextDim = 512;
        TextHeads = 8;
        TextIntermediateSize = 2048;
        ProjectionDim = 512;
        LearningRate = 5e-5;
        TrainingPromptTemplates = (string[])ComputerVision.Segmentation.OpenVocabulary.PromptEnsemble<double>.ImageNetTemplates.Clone();
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OWLViTOptions(OWLViTOptions other)
        : base(other)
    {
        TrainingSteps = other.TrainingSteps;
    }

    /// <summary>Gets or sets the steps over which the learning rate falls to zero along a cosine (140,000).</summary>
    [PaperDefault(140000, Source = "Minderer et al. 2022, table A3: ViT-B/32 trains for 140,000 steps")]
    public int TrainingSteps { get; set; } = 140000;
}
