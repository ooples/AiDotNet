using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.Audio.Enhancement;

/// <summary>
/// Configuration options for the Spiking-FullSubNet model.
/// </summary>
/// <remarks>
/// <para>
/// Spiking-FullSubNet (Hao et al., 2024) enhances speech with neurons that only fire or stay silent. A full-band model reads the low
/// frequencies together, and one sub-band model per frequency band writes a filter for every small group of frequencies. The defaults
/// are those of the network that the authors released.
/// </para>
/// <para>
/// <b>For Beginners:</b> This model works like the brain's neurons - they "fire" or "don't fire"
/// (binary spikes) instead of using continuous values. This makes it much more energy-efficient
/// while still cleaning up noisy audio effectively. Great for battery-powered devices.
/// </para>
/// </remarks>
public class SpikingFullSubNetOptions : ModelOptions, IConfigurationCopyCompletion
{
    /// <inheritdoc />
    void IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        // These follow other options until they are set.
        if (source is not SpikingFullSubNetOptions other) return;
        _numFreqBins = other._numFreqBins;
        _fullBandInputSize = other._fullBandInputSize;
        _bandEdges = (int[]?)other._bandEdges?.Clone();
        _bandGroupSizes = (int[]?)other._bandGroupSizes?.Clone();
        _numNeighborFrequencies = other._numNeighborFrequencies;
    }

    #region Audio

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    [AiDotNet.Attributes.PaperDefault(16000, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    [AiDotNet.Attributes.OptionBehaviourExempt("Only a stream reads it: a chunk is enhanced with the second before it. SpikingFullSubNetPaperTests.SampleRate_SetsHowMuchAStreamRemembers checks it.")]
    public int SampleRate { get; set; } = 16000;

    /// <summary>Gets or sets the FFT size.</summary>
    [AiDotNet.Attributes.PaperDefault(512, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    public int FftSize { get; set; } = 512;

    /// <summary>Gets or sets the number of samples between frames.</summary>
    [AiDotNet.Attributes.PaperDefault(128, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    public int HopLength { get; set; } = 128;

    /// <summary>Gets or sets the number of frequencies. It follows <see cref="FftSize"/> until it is set.</summary>
    public int NumFreqBins
    {
        get => _numFreqBins ?? ((FftSize / 2) + 1);
        set => _numFreqBins = value;
    }

    private int? _numFreqBins;

    /// <summary>Gets or sets the power of the magnitudes that the network reads.</summary>
    public double MagnitudeExponent { get; set; } = 0.5;

    #endregion

    #region Architecture

    /// <summary>Gets or sets how many of the lowest frequencies the full-band model reads. Unless it is set, it is a quarter of them.</summary>
    /// <remarks>The model's output repeats over all frequencies but the highest, so this must divide their number.</remarks>
    public int FullBandInputSize
    {
        get => _fullBandInputSize ?? Divisor(NumFreqBins - 1, (NumFreqBins - 1) / 4);
        set => _fullBandInputSize = value;
    }

    private int? _fullBandInputSize;

    /// <summary>Gets or sets the number of neurons in each full-band layer.</summary>
    [AiDotNet.Attributes.PaperDefault(320, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    public int FullBandHiddenSize { get; set; } = 320;

    /// <summary>Gets or sets the number of neurons in each sub-band layer.</summary>
    [AiDotNet.Attributes.PaperDefault(224, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    public int SubBandHiddenSize { get; set; } = 224;

    /// <summary>Gets or sets the number of full-band layers.</summary>
    public int NumFullBandLayers { get; set; } = 2;

    /// <summary>Gets or sets the number of layers in each sub-band model.</summary>
    public int NumSubBandLayers { get; set; } = 2;

    /// <summary>Gets or sets the frequencies where the bands start, and where the last one ends. Unless they are set, the bands start at 0,
    /// an eighth and half of the frequencies.</summary>
    /// <remarks>The last one is one less than <see cref="NumFreqBins"/>: the highest frequency passes through.</remarks>
    public int[] BandEdges
    {
        get
        {
            if (_bandEdges is not null) return _bandEdges;
            int bins = NumFreqBins - 1;
            return [0, Math.Max(1, bins / 8), bins / 2, bins];
        }
        set => _bandEdges = value;
    }

    private int[]? _bandEdges;

    /// <summary>Gets or sets how many frequencies each band treats at once. Unless they are set, a group is a quarter of the first band, a third
    /// of the second and half of the last.</summary>
    /// <remarks>A band must consist of whole groups.</remarks>
    public int[] BandGroupSizes
    {
        get
        {
            if (_bandGroupSizes is not null) return _bandGroupSizes;
            var edges = BandEdges;
            int bins = NumFreqBins - 1;
            int Group(int band, int share) => band + 1 < edges.Length ? Divisor(edges[band + 1] - edges[band], bins / share) : 1;
            return [Group(0, 32), Group(1, 8), Group(2, 4)];
        }
        set => _bandGroupSizes = value;
    }

    private int[]? _bandGroupSizes;

    /// <summary>Gets or sets how many frequencies on each side of a group its neurons see too.</summary>
    public int NumNeighborFrequencies
    {
        get => _numNeighborFrequencies ?? Math.Max(0, Math.Min(15, NumFreqBins - 2));
        set => _numNeighborFrequencies = value;
    }

    private int? _numNeighborFrequencies;

    /// <summary>Gets or sets how many frames each band's filters reach over: the current one and those before it.</summary>
    public int[] BandFilterFrames { get; set; } = [5, 3, 1];

    /// <summary>Gets or sets whether a neuron's gate has the weights of its input, which halves the network.</summary>
    public bool ShareGateWeights { get; set; } = true;

    /// <summary>Gets or sets the potential at which a neuron fires.</summary>
    public double SpikingThreshold { get; set; } = 0.0;

    /// <summary>Gets or sets the enhancement strength (0.0-1.0).</summary>
    [AiDotNet.Attributes.OptionBehaviourExempt("Only enhancing a recording reads it. SpikingFullSubNetPaperTests.AudioOptions_ChangeTheEnhancement checks it.")]
    public double EnhancementStrength { get; set; } = 1.0;

    #endregion

    #region Model Loading

    /// <summary>Gets or sets the path to the ONNX model file.</summary>
    public string? ModelPath { get; set; }

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    #endregion

    #region Training

    /// <summary>Gets or sets the learning rate.</summary>
    [AiDotNet.Attributes.PaperDefault(1e-3, Source = "The network the authors released (haoxiangsnr/spiking-fullsubnet).")]
    public double LearningRate { get; set; } = 1e-3;

    /// <summary>Gets or sets what each operation that a spike sets off adds to the training loss.</summary>
    /// <remarks>A larger value makes the neurons fire less, which saves energy.</remarks>
    public double SynapticOperationWeight { get; set; } = 1e-8;

    #endregion

    // The greatest common divisor, so that defaults fit any number of frequencies.
    private static int Divisor(int whole, int wanted)
    {
        int a = Math.Max(1, whole), b = Math.Max(1, wanted);
        while (b != 0) (a, b) = (b, a % b);
        return a;
    }
}
