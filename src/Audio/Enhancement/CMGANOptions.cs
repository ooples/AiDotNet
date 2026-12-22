using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the CMGAN (Conformer-based Metric GAN) speech enhancement model.
/// </summary>
/// <remarks>
/// <para>
/// CMGAN (Cao et al., INTERSPEECH 2022) combines a conformer-based generator with a metric
/// discriminator for high-quality speech enhancement. It achieves PESQ 3.41 and STOI 0.97
/// on the VoiceBank-DEMAND dataset, outperforming previous GAN-based methods.
/// </para>
/// <para>
/// <b>For Beginners:</b> CMGAN uses a "competition" strategy to enhance speech:
/// <list type="number">
/// <item>A "generator" network tries to clean up noisy audio</item>
/// <item>A "discriminator" network judges how realistic the cleaned audio sounds</item>
/// <item>They train together: the generator gets better at fooling the discriminator</item>
/// <item>The result is very natural-sounding enhanced speech</item>
/// </list>
/// The "Conformer" part means it uses a mix of attention (looking at the whole signal)
/// and convolution (looking at local patterns), getting the best of both approaches.
/// </para>
/// <para>
/// <b>References:</b>
/// <list type="bullet">
/// <item>Paper: "CMGAN: Conformer-based Metric GAN for Speech Enhancement" (Cao et al., INTERSPEECH 2022)</item>
/// <item>Repository: https://github.com/ruizhecao96/CMGAN</item>
/// </list>
/// </para>
/// <para>The defaults are the published ones. The metric discriminator is not implemented; training uses the paper's other losses.</para>
/// </remarks>
public class CMGANOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // Sizes that follow another option until they are set.
        if (source is CMGANOptions other)
        {
            _numFreqBins = other._numFreqBins;
        }
    }

    #region Audio Preprocessing

    /// <summary>
    /// Gets or sets the audio sample rate in Hz.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. CMGANPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the FFT window size.
    /// </summary>
    public int FftSize { get; set; } = 400;

    /// <summary>
    /// Gets or sets the hop length between frames.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. CMGANPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public int HopLength { get; set; } = 100;

    /// <summary>
    /// Gets or sets the number of frequency bins. It follows <see cref="FftSize"/> until it is set.
    /// </summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FftSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    /// <summary>
    /// Gets or sets the power-law compression exponent applied to the input spectrogram.
    /// </summary>
    /// <value>The exponent, defaulting to 0.3 (the paper value).</value>
    /// <remarks>
    /// <para>CMGAN compresses the magnitude spectrogram as <c>|X|^c</c> before the encoder and
    /// applies the matching inverse <c>|.|^(1/c)</c> on reconstruction. Cao et al.,
    /// INTERSPEECH 2022 (arXiv:2203.15149) use <c>c = 0.3</c>, which is the default here.
    /// Set to <c>1.0</c> to disable compression entirely.</para>
    /// <para><b>For Beginners:</b> Speech spectrograms have a huge dynamic range — loud parts
    /// are thousands of times larger than quiet ones, so a network trained on raw magnitudes
    /// mostly learns the loud parts and neglects quiet detail. Raising every value to a power
    /// below 1 pulls the loud and quiet parts closer together so the model pays attention to
    /// both, and the inverse is applied afterwards to restore the true levels.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only the training loss and enhancing a recording read it. CMGANPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double PowerLawCompressionExponent { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the most seconds the network sees at once. Longer recordings are cleaned in pieces of this length.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Memory grows with the square of this length, because every moment is compared with every other.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. CMGANPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double SegmentSeconds { get; set; } = 16;

    #endregion

    #region Generator Architecture

    /// <summary>
    /// Gets or sets the number of Conformer encoder layers.
    /// </summary>
    /// <remarks>
    /// <para>Conformer layers combine self-attention and convolution for both global and local
    /// pattern recognition in the time-frequency domain.</para>
    /// <para>Paper default: the CMGAN generator uses FOUR two-stage conformer blocks
    /// (Cao et al., INTERSPEECH 2022, arXiv:2203.15149). This previously defaulted to 2,
    /// which is half the published depth.</para>
    /// </remarks>
    public int NumConformerLayers { get; set; } = 4;

    /// <summary>
    /// Gets or sets the Conformer hidden dimension.
    /// </summary>
    /// <remarks>
    /// <para>Paper default: 64 channels (Cao et al., INTERSPEECH 2022, arXiv:2203.15149,
    /// Sec. "Experimental setup"). This previously defaulted to 256 — FOUR TIMES the published
    /// width — which made the model both unfaithful to the paper and needlessly expensive:
    /// CMGAN was 54 s of training probes on the A-C shard largely because of this.</para>
    /// </remarks>
    public int ConformerDim { get; set; } = 64;

    /// <summary>
    /// Gets or sets the number of attention heads in Conformer layers.
    /// </summary>
    public int NumAttentionHeads { get; set; } = 4;

    /// <summary>
    /// Gets or sets the convolution kernel size in Conformer layers.
    /// </summary>
    public int ConformerKernelSize { get; set; } = 31;

    /// <summary>
    /// Gets or sets the number of U-Net encoder channels.
    /// </summary>
    /// <remarks>
    /// <para>CMGAN uses a U-Net structure where the encoder compresses the spectrogram and
    /// the decoder reconstructs it, with skip connections preserving detail.</para>
    /// </remarks>
    [Obsolete("The encoder has ConformerDim channels throughout. This value is ignored.")]
    public int[] EncoderChannels { get; set; } = [16, 32, 64, 128, 256];

    /// <summary>
    /// Gets or sets the decoder kernel size.
    /// </summary>
    [Obsolete("The decoders' kernels are the published ones. This value is ignored.")]
    public int DecoderKernelSize { get; set; } = 5;

    #endregion

    #region Discriminator

    /// <summary>
    /// Gets or sets whether to use the metric discriminator during training.
    /// </summary>
    [Obsolete("The metric discriminator is not implemented. This value is ignored.")]
    public bool UseDiscriminator { get; set; } = true;

    /// <summary>
    /// Gets or sets the discriminator learning rate.
    /// </summary>
    [Obsolete("The metric discriminator is not implemented. This value is ignored.")]
    public double DiscriminatorLearningRate { get; set; } = 5e-4;

    #endregion

    #region Enhancement

    /// <summary>
    /// Gets or sets the enhancement strength (0.0 = no enhancement, 1.0 = maximum).
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. CMGANPaperTests.StrengthPhaseAndNoiseProfile_ChangeTheResult checks it.")]
    public double EnhancementStrength { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the dropout rate.
    /// </summary>
    public double DropoutRate { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets whether to enhance both magnitude and phase.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it; Predict takes spectrograms. CMGANPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public bool EnhancePhase { get; set; } = true;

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
    /// Gets or sets the generator learning rate.
    /// </summary>
    public double LearningRate { get; set; } = 5e-4;

    /// <summary>
    /// Gets or sets the weight decay for regularization.
    /// </summary>
    public double WeightDecay { get; set; } = 0.01;

    #endregion
}
