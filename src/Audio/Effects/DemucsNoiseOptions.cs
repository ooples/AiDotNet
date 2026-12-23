using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// Configuration options for the Demucs for Noise model.
/// </summary>
/// <remarks>
/// <para>
/// Demucs for Noise (Defossez et al., 2020, Meta) adapts the Demucs architecture
/// (originally for music source separation) for real-time noise suppression. It operates
/// in the time domain with a U-Net encoder-decoder structure and skip connections,
/// achieving high-quality noise removal at low latency (40ms).
/// </para>
/// <para>
/// <b>For Beginners:</b> Demucs for Noise is like using a music separator to pull apart
/// "speech" and "noise" tracks from a recording. The original Demucs separates vocals,
/// drums, bass, and other instruments. This version separates clean speech from background
/// noise - perfect for cleaning up phone calls, podcasts, and video meetings.
/// </para>
/// </remarks>
public class DemucsNoiseOptions : ModelOptions
{
    #region Audio

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a stream reads it: a chunk is enhanced with the second before it. DemucsNoisePaperTests.SampleRate_SetsHowMuchAStreamRemembers checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>
    /// Gets or sets the audio channels of a recording. With more than one, recordings are [channels, samples].
    /// </summary>
    public int NumChannels { get; set; } = 1;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the model variant ("small", "base", "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>
    /// Gets or sets the channels of the first encoder layer. The authors publish models with 48 and 64.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(48, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int HiddenChannels { get; set; } = 48;

    /// <summary>Gets or sets the encoder/decoder depth (number of layers).</summary>
    [AiDotNet.Attributes.PaperDefault(5, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int Depth { get; set; } = 5;

    /// <summary>Gets or sets the kernel size for the encoder convolutions.</summary>
    [AiDotNet.Attributes.PaperDefault(8, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int KernelSize { get; set; } = 8;

    /// <summary>
    /// Gets or sets the stride of the encoder and decoder convolutions.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(4, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int Stride { get; set; } = 4;

    /// <summary>
    /// Gets or sets the number of LSTM layers between the encoder and the decoder.
    /// </summary>
    public int NumLSTMLayers { get; set; } = 2;

    /// <summary>
    /// Gets or sets how much wider every encoder layer is than the one before it.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(2, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int ChannelGrowth { get; set; } = 2;

    /// <summary>
    /// Gets or sets how much higher than the recording the sample rate inside the network is: 1, 2 or 4.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(4, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public int Resample { get; set; } = 4;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    [AiDotNet.Attributes.PaperDefault(3e-4, Source = "The released dns48 configuration (facebookresearch/denoiser).")]
    public double LearningRate { get; set; } = 3e-4;

    #endregion
}
