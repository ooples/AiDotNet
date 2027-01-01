using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.SpeechRecognition.ConformerFamily;

/// <summary>
/// Configuration options for the Squeezeformer speech recognition model.
/// </summary>
/// <remarks>
/// <para>Squeezeformer (Kim et al., 2022) improves Conformer with a temporal U-Net structure,
/// micro-macro design (pre-norm instead of post-norm), and depthwise separable downsampling
/// for efficient computation with better accuracy.</para>
/// </remarks>
public class SqueezeformerOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SqueezeformerOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SqueezeformerOptions(SqueezeformerOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        // INHERITED FROM ModelOptions, AND THEREFORE EASY TO MISS. Every declared property is copied
        // below; Seed is not declared here, so it was silently dropped and a copied configuration
        // produced a DIFFERENT model from the one it was copied from -- the failure mode that costs
        // the most to diagnose, because the two configurations compare equal on everything visible.
        Seed = other.Seed;

        SampleRate = other.SampleRate;
        MaxAudioLengthSeconds = other.MaxAudioLengthSeconds;
        EncoderDim = other.EncoderDim;
        NumEncoderLayers = other.NumEncoderLayers;
        NumAttentionHeads = other.NumAttentionHeads;
        FeedForwardExpansionFactor = other.FeedForwardExpansionFactor;
        NumMels = other.NumMels;
        _vocabSize = other._vocabSize;
        ModelPath = other.ModelPath;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
        DropoutRate = other.DropoutRate;
        PeakLearningRate = other.PeakLearningRate;
        WarmupSteps = other.WarmupSteps;
        PeakHoldSteps = other.PeakHoldSteps;
        LearningRateDecayPower = other.LearningRateDecayPower;
        WeightDecay = other.WeightDecay;
        Language = other.Language;
        // CLONED, NOT SHARED. `Vocabulary = other.Vocabulary` hands the copy the SAME array
        // instance, so a later write through either options object is seen by both -- the copy
        // constructor exists precisely to prevent that coupling, and for a reference type a bare
        // assignment does not. Null is preserved as null rather than becoming an empty array,
        // which would silently change "unset" into "set to nothing".
        Vocabulary = (string[])other.Vocabulary.Clone();
        UseLayerNormalization = other.UseLayerNormalization;
    }

    /// <summary>Gets or sets the sample rate, in Hz, that input audio is expected at.</summary>
    public int SampleRate { get; set; } = 16000;
    /// <summary>Gets or sets the longest clip, in seconds, of the reference configuration. It is informational: input is neither trimmed nor rejected by length.</summary>
    public int MaxAudioLengthSeconds { get; set; } = 30;
    /// <summary>Gets or sets the hidden width of the encoder.</summary>
    public int EncoderDim { get; set; } = 512;
    /// <summary>Gets or sets the number of encoder layers.</summary>
    public int NumEncoderLayers { get; set; } = 16;
    /// <summary>Gets or sets the number of heads in each attention layer.</summary>
    public int NumAttentionHeads { get; set; } = 8;
    /// <summary>Gets or sets the inner width of each feed-forward block as a multiple of the encoder width.</summary>
    public int FeedForwardExpansionFactor { get; set; } = 4;
    /// <summary>Gets or sets the number of mel filterbank channels in the input features.</summary>
    public int NumMels { get; set; } = 80;
    /// <summary>Number of output tokens the model predicts over, blank (token 0) included.</summary>
    /// <remarks>The length of <see cref="Vocabulary"/> unless set, so the network has one output for every token it can write.
    /// Set it only to train on token ids whose texts the list does not hold.</remarks>
    public int VocabSize
    {
        get => _vocabSize ?? Vocabulary.Length;
        set => _vocabSize = value;
    }

    private int? _vocabSize;
    /// <summary>Gets or sets the path of the pretrained ONNX model. The ONNX constructor sets it from its modelPath argument; setting it here does not load a model.</summary>
    public string? ModelPath { get; set; }
    /// <summary>Gets or sets the ONNX Runtime settings used when the model is loaded from an ONNX file.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();
    /// <summary>Gets or sets the dropout probability of the native layers during training.</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>
    /// Gets or sets the PEAK learning rate for the Noam-annealed schedule.
    /// </summary>
    /// <value>
    /// Defaults to 2e-3, the paper's peak rate for the SMALL variant (appendix A.1 gives 2e-3, 1.5e-3
    /// and {1, 0.5}e-3 for the small, medium and large variants respectively).
    /// </value>
    /// <remarks>
    /// In the paper this is the peak of a warmup-hold-decay schedule rather than a constant rate.
    /// <see cref="WarmupSteps"/>, <see cref="PeakHoldSteps"/>, and
    /// <see cref="LearningRateDecayPower"/> configure the other three terms of that published formula.
    /// </remarks>
    public double PeakLearningRate { get; set; } = 2e-3;

    /// <summary>
    /// Gets or sets the warmup steps for the extended Noam learning-rate schedule.
    /// </summary>
    /// <remarks>
    /// The paper specifies 20 warmup epochs. The model-level API receives optimizer steps rather than
    /// a dataset, so the default maps one explicit <c>Train</c> call to one epoch. Dataset trainers must
    /// set this to <c>20 * stepsPerEpoch</c>.
    /// </remarks>
    public int WarmupSteps { get; set; } = 20;

    /// <summary>Gets or sets how many optimizer steps hold the peak learning rate after warmup.</summary>
    /// <remarks>The paper uses 160 epochs; dataset trainers should set this to <c>160 * stepsPerEpoch</c>.</remarks>
    public int PeakHoldSteps { get; set; } = 160;

    /// <summary>Gets or sets the polynomial decay power after the peak-hold phase.</summary>
    /// <value>Defaults to 1.0, the Squeezeformer paper setting.</value>
    public double LearningRateDecayPower { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets AdamW's decoupled weight decay.
    /// </summary>
    /// <value>
    /// Defaults to 5e-4 — "We use AdamW optimizer with weight decay 5e-4 for all models"
    /// (appendix A.1). Note this is an order of magnitude below AdamW's usual 0.01 default.
    /// </value>
    public double WeightDecay { get; set; } = 5e-4;

    /// <summary>
    /// Gets or sets whether the native encoder normalises with LayerNorm rather
    /// than BatchNorm. Defaults to true, which is what the paper specifies and
    /// what every other normalisation stage in this encoder already uses.
    /// </summary>
    /// <remarks>
    /// BatchNormalization needs a batch to have statistics. At batch size 1 it
    /// falls back to an affine pass-through, so it damps nothing -- and the three
    /// BatchNorm stages in this encoder were the only ones not already LayerNorm.
    /// Measured: the generated fixture trains to a NaN forward pass
    /// (DifferentInputs_AfterTraining reported "L2 distance = NaN", the collapse
    /// signature). The sibling EfficientConformer threads the same flag and does
    /// not fail. Set false to restore the previous BatchNorm topology.
    /// </remarks>
    public bool UseLayerNormalization { get; set; } = true;

    /// <summary>Gets or sets the language code (for example "en") reported for a transcript when none is passed or detected.</summary>
    public string Language { get; set; } = "en";
    /// <summary>Gets or sets the token strings, indexed by token id, that native transcripts are spelled with. Index 0 is the CTC blank and "|" separates words.</summary>
    public string[] Vocabulary { get; set; } = GetDefaultVocabulary();
    private static string[] GetDefaultVocabulary() => new[] { "<blank>", "<pad>", "<s>", "</s>", "<unk>", "|", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "'", " " };
}
