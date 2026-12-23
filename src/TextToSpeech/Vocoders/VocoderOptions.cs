using AiDotNet.Models.Options;
using AiDotNet.Onnx;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>The options every neural vocoder uses: its mel front end, its optimizer and its ONNX session.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> A vocoder turns a mel spectrogram into a waveform. These settings describe the spectrogram
/// it reads and how it learns; the settings of one architecture are on that model's own options class.</para>
/// </remarks>
public class VocoderOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public VocoderOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public VocoderOptions(VocoderOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SampleRate = other.SampleRate;
        MelChannels = other.MelChannels;
        // A derived hop is the product of strides its own copy constructor restores later, so only the slot is copied.
        _hopSize = other.HopSize;
        FftSize = other.FftSize;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
    }

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 22050;

    /// <summary>Gets or sets the number of mel-spectrogram frequency channels.</summary>
    public int MelChannels { get; set; } = 80;

    /// <summary>Gets or sets the waveform samples per mel frame.</summary>
    public virtual int HopSize { get => _hopSize; set => _hopSize = value; }
    private int _hopSize = 256;

    /// <summary>Gets or sets the FFT size of the mel spectrogram.</summary>
    public int FftSize { get; set; } = 1024;

    /// <summary>Gets or sets the learning rate.</summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the weight decay.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();
}
