namespace AiDotNet.ComputerVision.Segmentation.Referring;

/// <summary>
/// Configuration options for VideoLISA video reasoning segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the VideoLISA model. The defaults are the released
/// VideoLISA-3.8B (showlab/VideoLISA, <c>ZechenBai/VideoLISA-3.8B</c>): LISA's design on LLaVA-Phi-3-mini (CLIP
/// ViT-L/14 at 336, a two-layer GELU projector, Phi-3-mini with LoRA) and SAM ViT-H, reading 50 sparse and 4 dense
/// frames.</para>
/// </remarks>
public class VideoLISAOptions : LISAOptions
{
    /// <summary>Gets or sets the AdamW learning rate used by native training. Default: 3e-4.</summary>
    public double LearningRate { get; set; } = 3e-4;

    /// <summary>Gets or sets the AdamW weight-decay coefficient used by native training. Default: 0.</summary>
    public double WeightDecay { get; set; }

    /// <summary>Gets or sets the frames sampled for the LLM, each pooled to one token (<c>num_frames_sparse</c>). Default: 50.</summary>
    public int SparseFrames { get; set; } = 50;

    /// <summary>Gets or sets the sampled frames whose every token the LLM reads (<c>num_frames_dense</c>). Default: 4.</summary>
    public int DenseFrames { get; set; } = 4;

    /// <summary>Initializes a new instance with default values.</summary>
    public VideoLISAOptions()
    {
        ClipImageSize = 336;
        LlmVocabSize = 32039;
        LlmHidden = 3072;
        LlmLayers = 32;
        LlmHeads = 32;
        LlmIntermediate = 8192;
        LlmRmsEpsilon = 1e-5;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public VideoLISAOptions(VideoLISAOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        SparseFrames = other.SparseFrames;
        DenseFrames = other.DenseFrames;
            EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
}

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a LISA setting is invalid (<see cref="LISAOptions.Validate"/>), when the vocabulary cannot hold
    /// Phi-3's added tokens, or when the frame counts or optimizer settings are invalid.
    /// </exception>
    public new void Validate()
    {
        base.Validate();
        if (LlmVocabSize < 259 + VideoLISA<double>.AddedTokens)
            throw new ArgumentException("The vocabulary must hold LLaMA's byte pieces and Phi-3's added tokens.", nameof(LlmVocabSize));
        if (SparseFrames < 1 || DenseFrames < 1 || DenseFrames > SparseFrames)
            throw new ArgumentException("VideoLISA reads at least one sparse frame and between one and that many dense frames.", nameof(SparseFrames));
        if (LearningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(LearningRate), "LearningRate must be positive.");
        if (WeightDecay < 0)
            throw new ArgumentOutOfRangeException(nameof(WeightDecay), "WeightDecay cannot be negative.");
    }
}
