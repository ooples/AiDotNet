using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Fingerprinting;

/// <summary>
/// Configuration options for the GraFPrint graph-based audio fingerprinting model.
/// </summary>
/// <remarks>
/// <para>
/// GraFPrint uses graph neural networks to model spectro-temporal relationships in audio for
/// robust fingerprinting. It constructs a graph from spectrogram features where nodes represent
/// time-frequency points and edges capture local relationships, then applies GNN layers to
/// produce compact fingerprint embeddings.
/// </para>
/// <para>
/// <b>For Beginners:</b> GraFPrint treats a song's spectrogram as a network (graph) of connected
/// sound points, then uses a special AI called a graph neural network to turn that network into
/// a fingerprint. This approach captures how different parts of the sound relate to each other,
/// making it very robust to distortions like noise or tempo changes.
/// </para>
/// </remarks>
public class GraFPrintOptions : ModelOptions
{
    #region Audio

    /// <summary>Gets or sets the expected audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the number of mel filterbank channels.</summary>
    [AiDotNet.Attributes.PaperDefault(64, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int NumMels { get; set; } = 64;

    /// <summary>Gets or sets the FFT window size.</summary>
    [AiDotNet.Attributes.PaperDefault(1024, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int FftSize { get; set; } = 1024;

    /// <summary>Gets or sets the hop length between frames.</summary>
    [AiDotNet.Attributes.PaperDefault(512, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int HopLength { get; set; } = 512;

    /// <summary>Gets or sets the segment duration in seconds.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The probe gives spectrograms, not recordings. GraFPrintPaperTests.Segments_MatchTheReference checks it.")]
    [AiDotNet.Attributes.PaperDefault(1.0, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public double SegmentDurationSec { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the part of a segment that the next one repeats. Every segment of a recording has its own fingerprint.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The probe gives spectrograms, not recordings. GraFPrintPaperTests.Recordings_AreFoundByTheirSegments checks it.")]
    [AiDotNet.Attributes.PaperDefault(0.9, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public double SegmentOverlap { get; set; } = 0.9;

    #endregion

    #region Architecture

    /// <summary>Gets or sets the fingerprint embedding dimension.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("An architecture with an output size, as the fixture's, decides the width. GraFPrintPaperTests.EmbeddingDim_IsTheWidthUnlessTheArchitectureGivesOne checks it.")]
    [AiDotNet.Attributes.PaperDefault(128, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int EmbeddingDim { get; set; } = 128;

    /// <summary>Gets or sets the GNN hidden dimension.</summary>
    public int GnnHiddenDim { get; set; } = 256;

    /// <summary>Gets or sets the number of GNN layers.</summary>
    public int NumGnnLayers { get; set; } = 6;

    /// <summary>Gets or sets the k-nearest neighbors for graph construction.</summary>
    [AiDotNet.Attributes.PaperDefault(3, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int KNeighbors { get; set; } = 3;

    /// <summary>Gets or sets the learned peak-extractor output channels.</summary>
    [AiDotNet.Attributes.PaperDefault(8, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int PeakFilters { get; set; } = 8;

    /// <summary>Gets or sets the frequency-only stride in the learned peak extractor.</summary>
    [AiDotNet.Attributes.PaperDefault(2, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int PeakStride { get; set; } = 2;

    /// <summary>Gets or sets the square peak-extractor convolution kernel size.</summary>
    [AiDotNet.Attributes.PaperDefault(7, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int PeakKernelSize { get; set; } = 7;

    /// <summary>Gets or sets the graph encoder readout width before the SimCLR projector.</summary>
    [AiDotNet.Attributes.PaperDefault(1024, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int EncoderEmbeddingDim { get; set; } = 1024;

    /// <summary>Gets or sets the projector hidden-width multiplier relative to the fingerprint size.</summary>
    [AiDotNet.Attributes.PaperDefault(32, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int ProjectionExpansion { get; set; } = 32;

    /// <summary>Gets or sets the maximum stochastic-depth rate across graph blocks.</summary>
    public double DropoutRate { get; set; }

    /// <summary>
    /// Optional global L2 gradient clipping threshold. The official GraFPrint
    /// training loop does not clip gradients, so the paper-faithful default is
    /// zero (disabled). Set a positive value only as an explicit deployment
    /// safeguard.
    /// </summary>
    public double MaxGradNorm { get; set; } = 0.0;

    #endregion

    #region Matching

    /// <summary>
    /// Gets or sets the cosine similarity threshold for considering a fingerprint match.
    /// </summary>
    public double MatchThreshold { get; set; } = 0.7;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>
    /// Adam learning rate from the official GraFPrint configuration.
    /// </summary>
    [AiDotNet.Attributes.PaperDefault(8e-5, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public double LearningRate { get; set; } = 8e-5;

    /// <summary>
    /// Maximum step count for cosine annealing. The official recipe uses 400.
    /// </summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The rate falls once an epoch and the probe takes a few steps. GraFPrintPaperTests.LearningRate_FallsAlongTheReleasedCosine checks it.")]
    [AiDotNet.Attributes.PaperDefault(400, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public int LRSchedulerTMax { get; set; } = 400;

    /// <summary>Gets or sets the cosine scheduler's minimum learning rate.</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("The rate falls once an epoch and the probe takes a few steps. GraFPrintPaperTests.LearningRate_FallsAlongTheReleasedCosine checks it.")]
    [AiDotNet.Attributes.PaperDefault(7e-7, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public double MinimumLearningRate { get; set; } = 7e-7;

    /// <summary>Gets or sets the contrastive loss temperature.</summary>
    [AiDotNet.Attributes.PaperDefault(0.05, Source = "GraFPrint's released configuration (config/grafp.yaml).")]
    public double Temperature { get; set; } = 0.05;

    #endregion
}
