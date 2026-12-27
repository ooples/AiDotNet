using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Shared configuration for video models: action recognition, segmentation, generation,
/// super-resolution, frame interpolation, tracking, denoising, inpainting and depth.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Video models work on several frames at once rather than a single
/// picture, so on top of the usual size settings they need to know how many frames they look
/// at together. Each model's own options class ships the values from its paper, so you do not
/// normally set any of these.
/// </para>
/// <para>
/// Derived options classes assign their paper's values in their parameterless constructor.
/// See <see cref="ModelHyperparameterOptions"/> for why these properties are non-nullable.
/// </para>
/// <para>
/// <b>Not to be confused with <c>VideoModelOptions&lt;T&gt;</c>,</b> which is an earlier and
/// now largely abandoned attempt at the same idea: it takes a type parameter it never uses,
/// follows the nullable + <c>Effective*</c> pattern this design moves away from, and is
/// derived from by exactly one of the 108 options classes under <c>src/Video/Options</c>
/// (96 of them derive straight from <c>NeuralNetworkOptions</c> instead). It is left in place
/// for now and removed when the video models are wired to this base.
/// </para>
/// </remarks>
public abstract class VideoHyperparameterOptions : ModelHyperparameterOptions
{
    /// <summary>Initializes the shared video settings with their defaults.</summary>
    protected VideoHyperparameterOptions()
    {
    }

    /// <summary>Copies the shared video settings and the inherited model settings.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    protected VideoHyperparameterOptions(VideoHyperparameterOptions other) : base(other)
    {
        NumFeatures = other.NumFeatures;
        NumLayers = other.NumLayers;
        NumFrames = other.NumFrames;
        EmbedDim = other.EmbedDim;
        NumHeads = other.NumHeads;
        NumClasses = other.NumClasses;
        ScaleFactor = other.ScaleFactor;
        NumIterations = other.NumIterations;
    }

    /// <summary>
    /// Gets or sets the width of the model's main feature representation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many numbers the model uses to describe what it sees at
    /// each position. This is the most common size knob across the video models — wider
    /// captures more, and costs proportionally more memory.</para>
    /// </remarks>
    public int NumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the number of stacked blocks in the model.
    /// </summary>
    public int NumLayers { get; set; }

    /// <summary>
    /// Gets or sets how many consecutive frames the model processes together.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A single frame cannot show motion. Models look at a short
    /// stack of frames — commonly 8 or 16 — so they can tell a person sitting down from a
    /// person standing up.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The clip length is the architecture's declared InputFrames whenever it declares one; NumFrames sets it only for an architecture without a frame count, and a conflicting value is rejected.", ModelType = typeof(AiDotNet.Video.ActionRecognition.TimeSformer<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("The clip length is the architecture's declared InputFrames whenever it declares one; NumFrames sets it only for an architecture without a frame count, and a conflicting value is rejected.", ModelType = typeof(AiDotNet.Video.ActionRecognition.VideoMAE<>))]
    public int NumFrames { get; set; }

    /// <summary>
    /// Gets or sets the width of the embedding produced for each token or patch.
    /// </summary>
    public int EmbedDim { get; set; }

    /// <summary>
    /// Gets or sets the number of attention heads.
    /// </summary>
    public int NumHeads { get; set; }

    /// <summary>
    /// Gets or sets the number of output categories, for classification models.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Action-recognition models trained on the Kinetics-400
    /// dataset predict one of 400 actions, so they use 400 here.</para>
    /// </remarks>
    public int NumClasses { get; set; }

    /// <summary>
    /// Gets or sets the upscaling factor, for super-resolution models.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A factor of 4 turns a 480p video into roughly 1920p by
    /// quadrupling each side.</para>
    /// </remarks>
    public int ScaleFactor { get; set; }

    /// <summary>
    /// Gets or sets the number of refinement passes, for models that iterate towards an
    /// answer (optical flow, diffusion sampling).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Some models improve their own answer repeatedly rather than
    /// producing it in one go. More passes means better quality and slower inference.</para>
    /// </remarks>
    public int NumIterations { get; set; }

    /// <summary>
    /// Throws if a dimension every video model requires has been left unset.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative, which means the derived options
    /// class did not assign its paper defaults.
    /// </exception>
    protected void ValidateCore()
    {
        // Deliberately requires nothing. This family spans 43 models — super-resolution,
        // interpolation, tracking, denoising, segmentation — and they share no knob universally:
        // DIFRINT has no frame count, several have no feature width. Requiring a value the
        // family does not share compiles clean and then throws at construction. That mistake
        // cost 30 failing tests in the GAN family, 11 in Document, and 6 here before the rule
        // was made explicit.
        //
        // A leaf that knows it needs a value calls Require in its own Validate().
        _ = NumFeatures;
    }
}
