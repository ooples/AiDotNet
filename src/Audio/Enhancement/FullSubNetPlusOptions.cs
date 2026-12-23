using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the FullSubNet+ (Full-Band and Sub-Band Fusion Network Plus) model.
/// </summary>
/// <remarks>
/// <para>
/// FullSubNet+ (Chen et al., ICASSP 2022) improves upon FullSubNet by using a channel-attention-based
/// full-band model and redesigned sub-band inputs. It achieves state-of-the-art speech enhancement
/// on the DNS Challenge dataset with PESQ 3.25 and STOI 0.96 at 16 kHz.
/// </para>
/// <para>
/// <b>For Beginners:</b> FullSubNet+ is a two-part neural network that cleans up noisy audio:
/// <list type="number">
/// <item>The "full-band" part looks at all frequencies together to understand the overall pattern</item>
/// <item>The "sub-band" part focuses on small frequency ranges for fine detail</item>
/// <item>The two parts share information to get the best of both worlds</item>
/// </list>
/// Think of it like cleaning a painting: one person looks at the whole picture for context,
/// while another works on details, and they coordinate together.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "FullSubNet+: Channel Attention FullSubNet with Complex Spectrograms" (Chen et al., ICASSP 2022)</item>
/// <item>Repository: https://github.com/RookieJunChen/FullSubNet-plus</item>
/// </list>
/// </para>
/// </remarks>
public class FullSubNetPlusOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Follows FftSize until it is set.
        if (source is FullSubNetPlusOptions other) _numFreqBins = other._numFreqBins;
    }

    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a stream reads it: a chunk is enhanced with the second before it. FullSubNetPlusPaperTests.SampleRate_SetsHowMuchAStreamRemembers checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the FFT window size.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(512, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int FftSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets the number of samples between frames.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it. FullSubNetPlusPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    [AiDotNet.Attributes.PaperDefault(256, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int HopLength { get; set; } = 256;

    /// <summary>
    /// Gets or sets the number of frequencies. It follows <see cref="FftSize"/> until it is set.
    /// </summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FftSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    #endregion

    #region Full-Band Model

    /// <summary>
    /// Gets or sets the number of stacks in each full-band extractor. A stack is four temporal convolution blocks that reach 1, 2, 5 and 9 frames far.
    /// </summary>
    public int FullBandLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of channels inside those blocks.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(512, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int FullBandHiddenSize { get; set; } = 512;

    /// <summary>
    /// Gets or sets whether the network weighs every frequency before the full-band extractors.
    /// </summary>
    public bool UseChannelAttention { get; set; } = true;

    /// <summary>
    /// Gets or sets how many frames each convolution of the channel attention reads.
    /// </summary>
    public int[] AttentionKernelSizes { get; set; } = [3, 5, 10];

    #endregion

    #region Sub-Band Model

    /// <summary>
    /// Gets or sets the number of LSTMs that go over every frequency.
    /// </summary>
    public int SubBandLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets the number of units in those LSTMs.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(384, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int SubBandHiddenSize { get; set; } = 384;

    /// <summary>
    /// Gets or sets how many neighbors on each side the LSTMs see of a frequency.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(15, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int NumNeighborSubBands { get; set; } = 15;

    /// <summary>
    /// Gets or sets how many later frames the mask of a frame may depend on.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(2, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int LookAheadFrames { get; set; } = 2;

    /// <summary>
    /// Gets or sets how many times fewer frequencies of each recording the LSTMs train on, once a batch has more recordings than this.
    /// </summary>
    /// <remarks>The recordings of a batch take turns, so that every frequency is trained. 1 trains on all of them.</remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only training on larger batches reads it. FullSubNetPlusPaperTests.TrainingBandGroups_ChangeLargeBatches checks it.")]
    [AiDotNet.Attributes.PaperDefault(2, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public int TrainingBandGroups { get; set; } = 2;

    #endregion

    #region Enhancement

    /// <summary>
    /// Gets or sets the enhancement strength (0.0 = no enhancement, 1.0 = maximum).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it. FullSubNetPlusPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double EnhancementStrength { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether the full-band extractors read the real and imaginary parts too, not only the magnitude.
    /// </summary>
    public bool UseComplexSpectrogram { get; set; } = true;

    #endregion

    #region Model Loading

    /// <summary>
    /// Gets or sets the path to a pre-trained ONNX model file.
    /// </summary>
    public string? ModelPath { get; set; }

    /// <summary>
    /// Gets or sets ONNX runtime options.
    /// </summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Gets or sets the initial learning rate.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "The authors' train.toml (RookieJunChen/FullSubNet-plus).")]
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    public double WeightDecay { get; set; } = 0.0;

    #endregion
}
