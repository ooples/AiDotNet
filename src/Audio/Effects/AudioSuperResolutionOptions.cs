using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Effects;

/// <summary>
/// Configuration options for the Audio Super-Resolution model.
/// </summary>
/// <remarks>
/// <para>
/// Audio Super-Resolution (Kuleshov et al., 2017; Li et al., 2021) upsamples low-resolution
/// audio to high-resolution audio using neural networks. It predicts the missing high-frequency
/// content that was lost during compression or low-quality recording, effectively converting
/// 8 kHz telephone audio to 44.1 kHz studio quality, or recovering detail lost in MP3 compression.
/// </para>
/// <para>
/// <b>For Beginners:</b> Audio Super-Resolution is like AI-powered upscaling for sound.
/// Just as image super-resolution makes blurry photos sharper, audio super-resolution makes
/// low-quality audio sound clearer and more detailed.
///
/// Common uses:
/// - Upscaling old telephone recordings (8 kHz -> 44.1 kHz)
/// - Recovering quality from heavily compressed audio (MP3 at 64 kbps)
/// - Enhancing voice recordings from cheap microphones
/// - Restoring bandwidth-limited historical recordings
/// </para>
/// </remarks>
public class AudioSuperResolutionOptions : ModelOptions
{
    #region Audio

    /// <summary>Gets or sets the input sample rate in Hz (low resolution).</summary>
    public int InputSampleRate { get; set; } = 4000;

    /// <summary>Gets or sets the output sample rate in Hz (high resolution).</summary>
    public int OutputSampleRate { get; set; } = 16000;

    /// <summary>Gets or sets how many times more samples the output has than the input: <see cref="OutputSampleRate"/> over <see cref="InputSampleRate"/>.</summary>
    public int UpsampleFactor { get; set; } = 4;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the model variant ("small", "base", "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the number of downsampling blocks, and of upsampling blocks. Each halves or doubles the length.</summary>
    [AiDotNet.Attributes.PaperDefault(8, Source = "Kuleshov et al. 2017 and the authors' code: eight blocks each way, dropout 0.5, Adam at 1e-4.")]
    public int NumResBlocks { get; set; } = 8;

    /// <summary>Gets or sets the filters of the blocks, from the first downsampling block on. The last value counts for all blocks after it.</summary>
    public int[] Filters { get; set; } = [128, 384, 512, 512, 512, 512, 512, 512];

    /// <summary>Gets or sets the kernel sizes of the blocks and then of the bottleneck. The last value counts for all after it.</summary>
    public int[] KernelSizes { get; set; } = [65, 33, 17, 9, 9, 9, 9, 9, 9];

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    [AiDotNet.Attributes.PaperDefault(1e-4, Source = "Kuleshov et al. 2017 and the authors' code: eight blocks each way, dropout 0.5, Adam at 1e-4.")]
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the dropout rate of the bottleneck and the upsampling blocks.</summary>
    [AiDotNet.Attributes.PaperDefault(0.5, Source = "Kuleshov et al. 2017 and the authors' code: eight blocks each way, dropout 0.5, Adam at 1e-4.")]
    public double DropoutRate { get; set; } = 0.5;

    #endregion
}
