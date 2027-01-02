namespace AiDotNet.Models.Options;

/// <summary>Base class of every model's options: the settings shared by all models, such as the random seed.</summary>
public abstract class ModelOptions
{
    /// <summary>Initializes the shared model settings with their defaults.</summary>
    protected ModelOptions()
    {
    }

    /// <summary>Copies the settings owned by this base class.</summary>
    /// <param name="other">The source options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    protected ModelOptions(ModelOptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
    }

    /// <summary>
    /// Gets or sets the random seed for reproducibility.
    /// </summary>
    /// <value>
    /// The random seed value, or null if randomness should not be controlled.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is like setting the starting point for a random number generator.
    /// If you set a specific seed value, the "random" decisions the algorithm makes will be the same each time you run it.
    /// This is useful when you want consistent results or when debugging. If left as null (the default),
    /// the algorithm will make truly random decisions each time it runs.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("WebRTC's detector starts from published Gaussians and draws nothing at random. "
        + "WebRTCVadPaperTests.Decisions_AreThoseOfTheOriginalCode checks it.", ModelType = typeof(AiDotNet.Audio.VoiceActivity.WebRTCVad<>))]
    [AiDotNet.Attributes.OptionBehaviourExempt("A tempogram starts from the published equations and draws nothing at random. "
        + "TempogramPaperTests.Tempogram_MatchesTheEquationsAndTheirGradients checks it.", ModelType = typeof(AiDotNet.Audio.MusicAnalysis.Tempogram<>))]
    public int? Seed { get; set; }

    /// <summary>
    /// Gets or sets the decay of an exponential moving average (EMA) of the trained weights, kept as a separate copy of
    /// the model; 0 (the default) keeps no copy.
    /// </summary>
    /// <value>A value in [0, 1). After every optimizer step the copy becomes
    /// <c>decay * copy + (1 - decay) * weights</c>. With 0 the copy would equal the weights, so none is kept.</value>
    /// <remarks>
    /// <para>
    /// Neural networks (every model built on <c>NeuralNetworkBase</c>) keep the copy on every training path: each
    /// <c>Train</c> call, gradient accumulation and the builder's in-memory and streaming training, because they all
    /// update through the same optimizer-step hook. The copy starts from the weights before the first step and is saved,
    /// loaded and cloned with the model. Models fitted in closed form take no optimizer steps and keep no copy.
    /// </para>
    /// <para>
    /// Self-distillation models (DINOv3) use the copy as their teacher at every step, as their papers do; other models
    /// only use it for predictions when <see cref="EvalWithEmaWeights"/> is set (Polyak and Juditsky 1992; the
    /// "model EMA" many vision and diffusion papers evaluate).
    /// </para>
    /// <para><b>For Beginners:</b> the averaged copy changes slowly and smooths out the noise of individual training
    /// steps, so it often predicts better than the latest weights. Typical values are 0.99 to 0.9999.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("The average alone changes no prediction of a model that does not read it: it "
        + "is seen through EvalWithEmaWeights or a self-distillation teacher. WeightEmaTests checks the update, "
        + "evaluation, save and reload.")]
    public virtual double EmaDecay { get; set; }

    /// <summary>
    /// Whether <see cref="EmaDecay"/> controls the generic base weight average in <c>NeuralNetworkBase</c>.
    /// Derived options whose <see cref="EmaDecay"/> governs a model-specific average (such as a codebook or
    /// distillation target) return <see langword="false"/> so the base class does not maintain a duplicate average.
    /// </summary>
    internal virtual bool UsesBaseWeightEma => true;

    /// <summary>
    /// Gets or sets whether predictions use the averaged weights that <see cref="EmaDecay"/> keeps, rather than the
    /// latest weights. Has no effect while <see cref="EmaDecay"/> is 0, since the average then equals the weights.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> turn this on to evaluate and deploy the smoothed weights, as papers that report
    /// "EMA weights" do. Training still updates the latest weights.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Without an EmaDecay the average equals the weights, so this changes no "
        + "prediction on its own. WeightEmaTests checks that predictions use the averaged weights when both are set.")]
    public bool EvalWithEmaWeights { get; set; }
}
