using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>
/// OWLv2: OWL-ViT that also scores how much each box looks like an object, and that learns from boxes another detector drew.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// OWLv2 (Minderer et al. 2023) trains on ordinary images with their captions. An existing detector looks for every run of
/// words of the caption (<see cref="PseudoLabel"/>), and the model trains on what it finds. To train faster it skips the image
/// patches with the least contrast and predicts boxes only for the patches most likely to show an object.
/// </para>
/// <para>
/// The network, preprocessing and inference follow the official code (google-research/scenic, <c>projects/owl_vit</c>), and
/// checkpoints use the names of Hugging Face's port. The paper joins training images to mosaics; prepare images that way
/// yourself if you want that.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "Scaling Open-Vocabulary Object Detection" (Minderer et al., 2023)</item></list></para>
/// <para><b>For Beginners:</b> Use it like <see cref="OWLViT{T}"/>. It can also find the main object of an example picture
/// without being told where it is, and learn from images that only have a caption.</para>
/// </remarks>
/// <example>
/// <code>
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, 64, 64);
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputHeight: 1008, inputWidth: 1008, inputDepth: 3, outputSize: 1024);
/// var options = new OWLv2Options { Tokenizer = ClipTokenizerFactory.FromPretrained("vocab.json", "merges.txt") };
/// var model = new OWLv2&lt;double&gt;(architecture, options);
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
    "Scaling Open-Vocabulary Object Detection",
    "https://arxiv.org/abs/2306.09683",
    Year = 2023,
    Authors = "Minderer et al."
)]
[PaperOptimizer(OptimizerKind.Adafactor, LearningRate = 2e-5, Beta1 = 0.9, Beta2 = 0.999, ReferenceBatchSize = 256,
                WarmupSteps = 1000, MaxGradientNorm = 1.0,
                Source = "Minderer et al. 2023, appendix A.6 and A.7, CLIP L/14: the Adafactor variant of Zhai et al. 2022 "
                        + "(first moment 0.9, second-moment decay at most 0.999), learning rate 2e-5 (2e-6 for the text encoder), "
                        + "inverse square-root decay with a timescale of 10,000 steps, batch size 256; warmup and clipping as "
                        + "OWL-ViT.")]
public partial class OWLv2<T> : OpenVocabularyDetectorBase<T>
{
    private readonly OWLv2Options _options;

    /// <summary>Creates the model its options describe, untrained.</summary>
    /// <param name="architecture">The input and output shape.</param>
    /// <param name="options">The options; the paper's CLIP L/14 model when omitted.</param>
    /// <param name="optimizer">The optimizer; the paper's Adafactor when omitted.</param>
    public OWLv2(NeuralNetworkArchitecture<T> architecture, OWLv2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture, options ??= new OWLv2Options())
    {
        _options = options;
        UseOptimizer(optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this, new AdafactorOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdafactorOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                UseRelativeStepSize = false,
                Beta1 = 0.9,
                MaxBeta2 = 0.999,
                UpdateClippingThreshold = double.PositiveInfinity,   // that variant does not limit the update's size
                EnableGradientClipping = true,
                MaxGradientNorm = 1.0,
                LearningRateScheduler = new LambdaLRScheduler(_options.LearningRate, InverseSquareRoot(_options.WarmupSteps, _options.LearningRateTimescale)),
                SchedulerStepMode = SchedulerStepMode.StepPerBatch,
            })));
    }

    private protected override OwlConfiguration Configure(OwlConfiguration shared, OpenVocabularyDetectorOptions options)
        => options is OWLv2Options own ? Configured(shared, own) : throw new ArgumentException("OWLv2 needs OWLv2Options.", nameof(options));

    /// <summary>The settings OWLv2 adds to those of its shared options.</summary>
    internal static OwlConfiguration Configured(OwlConfiguration shared, OWLv2Options options)
        => shared with { Objectness = true, TokenDropRate = options.TokenDropRate, InstanceTopK = options.InstanceTopK };

    // A linear warmup times 1 / sqrt(1 + steps after it / timescale).
    private static Func<int, double> InverseSquareRoot(int warmup, int timescale)
        => step => Math.Min(1.0, (step + 1.0) / Math.Max(1, warmup)) / Math.Sqrt(1.0 + Math.Max(0, step - warmup) / (double)timescale);

    /// <summary>
    /// Makes a training sample from an image and the text that came with it: <paramref name="annotator"/> looks for every run
    /// of the caption's words, and its confident boxes become the labels, each with the words that fit best.
    /// </summary>
    /// <param name="annotator">A trained detector, usually <see cref="OWLViT{T}"/>.</param>
    /// <param name="image">One RGB image <c>[3, H, W]</c> with values in 0..1.</param>
    /// <param name="caption">Any text about the image, such as "two cats sleeping on a pink couch".</param>
    /// <returns>The sample to pass to <c>Train</c> or <c>AiModelBuilder.Build(samples)</c>, or null when no box is confident
    /// enough (<see cref="OWLv2Options.PseudoLabelImageThreshold"/>) to use the image.</returns>
    public GroundingSample<T>? PseudoLabel(OpenVocabularyDetectorBase<T> annotator, Tensor<T> image, string caption)
    {
        if (annotator is null) throw new ArgumentNullException(nameof(annotator));
        var queries = OwlQueries.Distinct(OwlCaptionQueries.Of(caption, _options.MaxPseudoQueries, _options.MaxPseudoQueryWords));
        if (queries.Count == 0) return null;
        var found = annotator.Find(image, queries, _options.PseudoLabelThreshold, int.MaxValue);
        // Score, left, top, right and bottom of each box.
        var values = ConversionsHelper.ToDoubles<T>(found.SelectMany(d => new[] { d.Score, d.X1, d.Y1, d.X2, d.Y2 }).ToArray());
        if (!Enumerable.Range(0, found.Count).Any(i => values[5 * i] >= _options.PseudoLabelImageThreshold)) return null;
        static double Inside(double v) => Math.Min(1.0, Math.Max(0.0, v));
        var boxes = found
            .Select((d, i) => new GroundingBox(d.Phrase, Inside(values[5 * i + 1]), Inside(values[5 * i + 2]), Inside(values[5 * i + 3]), Inside(values[5 * i + 4])))
            .Where(b => b.X1 < b.X2 && b.Y1 < b.Y2).ToList();
        return boxes.Count == 0 ? null : new GroundingSample<T>(image, string.Join(" . ", queries), boxes);
    }
}
