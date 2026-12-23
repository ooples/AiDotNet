using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Classification;

/// <summary>
/// Configuration options for the CRNN (Convolutional Recurrent Neural Network) Sound Event Detector.
/// </summary>
/// <remarks>
/// <para>
/// CRNN for SED (Cakir et al., 2017) combines convolutional layers for spectral feature extraction
/// with recurrent layers (GRU/LSTM) for temporal modeling. It is the standard baseline architecture
/// for the DCASE Sound Event Detection challenge and achieves strong results on AudioSet, ESC-50,
/// and URBAN-SED benchmarks. The model processes mel spectrograms through CNN blocks, then models
/// temporal dependencies with bidirectional GRU layers, producing frame-level event probabilities.
/// </para>
/// <para>
/// <b>For Beginners:</b> CRNN is a classic and reliable approach to detecting sounds over time.
/// Think of it in two stages:
///
/// 1. <b>CNN stage</b>: Looks at the spectrogram like a picture, finding patterns like "this
///    frequency pattern looks like a dog bark" or "this shape looks like a piano note"
/// 2. <b>RNN stage</b>: Reads the patterns over time like reading a sentence, understanding
///    "the dog bark started, continued, and then stopped"
///
/// This combination makes CRNN good at both identifying what sounds are present AND when they
/// happen. It's simpler than Transformer-based models but still very effective.
/// </para>
/// </remarks>
public class CRNNEventDetectorOptions : ModelOptions
{
    #region Audio Preprocessing

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 44100;

    /// <summary>Gets or sets the FFT window size.</summary>
    public int FftSize { get; set; } = 1764;

    /// <summary>Gets or sets the hop length between FFT frames.</summary>
    public int HopLength { get; set; } = 882;

    /// <summary>Gets or sets the number of mel filterbank channels.</summary>
    [AiDotNet.Attributes.PaperDefault(40, Source = "Cakir et al. 2017: 40 ms frames with half overlap, 40 mel bands, three 256-filter 5x5 blocks and one GRU layer, dropout 0.25.")]
    public int NumMels { get; set; } = 40;

    /// <summary>Gets or sets the minimum frequency for mel filterbank.</summary>
    public int FMin { get; set; }

    /// <summary>Gets or sets the maximum frequency for mel filterbank.</summary>
    public int FMax { get; set; } = 22050;

    #endregion

    #region CNN Architecture

    /// <summary>Gets or sets the model variant ("small", "base", "large").</summary>
    public string Variant { get; set; } = "base";

    /// <summary>Gets or sets the number of CNN channels per block.</summary>
    /// <remarks>
    /// <para>One number for each convolutional block. The published detector has three blocks of 256.</para>
    /// </remarks>
    public int[] CNNChannels { get; set; } = [256, 256, 256];

    /// <summary>Gets or sets the side of each block's square convolution kernel; a positive odd number, so "same"
    /// padding keeps every frame and bin.</summary>
    [AiDotNet.Attributes.PaperDefault(5, Source = "Cakir et al. 2017: 40 ms frames with half overlap, 40 mel bands, three 256-filter 5x5 blocks and one GRU layer, dropout 0.25.")]
    public int CNNKernelSize { get; set; } = 5;

    /// <summary>Gets or sets the max-pooling factor of each convolutional block, on the frequency axis only (frames are
    /// kept, so detection stays frame-level). The last value counts for all blocks after it. At least one bin must remain.</summary>
    public int[] PoolSizes { get; set; } = [5, 4, 2];

    #endregion

    #region RNN Architecture

    /// <summary>Gets or sets the RNN hidden size.</summary>
    /// <remarks>
    /// <para>Size of the GRU/LSTM hidden state. Larger values capture more temporal context
    /// but increase computation. 128-256 is typical for SED tasks.</para>
    /// </remarks>
    [AiDotNet.Attributes.PaperDefault(256, Source = "Cakir et al. 2017: 40 ms frames with half overlap, 40 mel bands, three 256-filter 5x5 blocks and one GRU layer, dropout 0.25.")]
    public int RNNHiddenSize { get; set; } = 256;

    /// <summary>Gets or sets the number of RNN layers.</summary>
    public int NumRNNLayers { get; set; } = 1;

    /// <summary>Gets or sets whether to use bidirectional RNN.</summary>
    /// <remarks>
    /// <para>The published detector reads forward only. Reading both ways also uses the future context, at twice the
    /// computation.</para>
    /// </remarks>
    public bool Bidirectional { get; set; }

    #endregion

    #region Detection

    /// <summary>Gets or sets the confidence threshold for event detection.</summary>
    public double Threshold { get; set; } = 0.5;

    /// <summary>Gets or sets the window size in seconds for detection.</summary>
    public double DetectionWindowSize { get; set; } = 10.0;

    /// <summary>Gets or sets the window overlap ratio (0-1).</summary>
    public double WindowOverlap { get; set; } = 0.5;

    /// <summary>Gets or sets custom event labels. If null, uses AudioSet-527 labels.</summary>
    public string[]? CustomLabels { get; set; }

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to a pre-trained ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets the dropout rate.</summary>
    [AiDotNet.Attributes.PaperDefault(0.25, Source = "Cakir et al. 2017: 40 ms frames with half overlap, 40 mel bands, three 256-filter 5x5 blocks and one GRU layer, dropout 0.25.")]
    public double DropoutRate { get; set; } = 0.25;

    /// <summary>Gets or sets the label smoothing factor e in [0, 1): training targets y become y (1 - e) + e / 2.</summary>
    public double LabelSmoothing { get; set; } = 0.0;

    #endregion
}
