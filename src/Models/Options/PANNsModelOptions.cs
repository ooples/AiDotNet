namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for PANNs (Pretrained Audio Neural Networks) models
/// (Kong et al. 2020).
/// </summary>
/// <remarks>
/// <para>
/// Defaults follow the published CNN14 recipe (Kong et al. 2020 §3): 64 mel
/// bands spanning 50-14000 Hz, 32 kHz sample rate, 1024-sample STFT window,
/// 320-sample hop, six CNN stages (64→128→256→512→1024→2048 channels),
/// temporal pooling, an embedding head, and a 527-class AudioSet classifier.
/// </para>
/// <para><b>For Beginners:</b> PANNs is a family of pretrained convolutional
/// networks for audio tagging. CNN14 is the canonical balanced-accuracy
/// variant. The defaults here reproduce the AudioSet-pretrained checkpoint;
/// you usually only override <c>NumClasses</c> when fine-tuning on a
/// different label set.</para>
/// </remarks>
public class PANNsModelOptions : AudioNeuralNetworkOptions
{
    /// <summary>Initializes a new instance with PANNs CNN14 defaults.</summary>
    public PANNsModelOptions() { }

    /// <summary>
    /// Initializes a new instance by copying every property from
    /// <paramref name="other"/>. Throws when <paramref name="other"/> is null.
    /// </summary>
    /// <param name="other">Source options to copy. Must not be null.</param>
    public PANNsModelOptions(PANNsModelOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        // Inherited properties — base classes don't expose a copy ctor.
        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        SampleRate = other.SampleRate;
        StftWindowSize = other.StftWindowSize;
        HopLength = other.HopLength;
        NumMelBands = other.NumMelBands;
        NumClasses = other.NumClasses;
        EmbeddingDim = other.EmbeddingDim;
        BaseChannels = other.BaseChannels;
        NumBlocks = other.NumBlocks;
        DropoutRate = other.DropoutRate;
        HeadDropoutRate = other.HeadDropoutRate;
        LearningRate = other.LearningRate;
        EnableGradientClipping = other.EnableGradientClipping;
        MaxGradientNorm = other.MaxGradientNorm;
        MinFrequency = other.MinFrequency;
        MaxFrequency = other.MaxFrequency;
        ReturnTimestamps = other.ReturnTimestamps;
        MaxGradNorm = other.MaxGradNorm;
    }

    /// <summary>Audio sample rate in Hz used by the STFT frontend.</summary>
    /// <value>Default 32000 — the PANNs CNN14 training rate (Kong et al. 2020).</value>
    /// <remarks><para><b>For Beginners:</b> How many audio samples per
    /// second. PANNs was trained at 32 kHz; downsampling to 16 kHz will lose
    /// the high-frequency band the CNN14 filters expect.</para></remarks>
    public int SampleRate { get; init; } = 32_000;

    /// <summary>STFT window size in samples (analysis frame length).</summary>
    /// <value>Default 1024 (paper §3, ≈ 32 ms at 32 kHz).</value>
    /// <remarks><para><b>For Beginners:</b> The STFT slides this many
    /// samples and runs an FFT. Larger windows give sharper frequency
    /// resolution but smear out time. 1024 is the CNN14 default.</para></remarks>
    public int StftWindowSize { get; init; } = 1024;

    /// <summary>STFT hop length in samples between successive frames.</summary>
    /// <value>Default 320 (paper §3, ≈ 10 ms at 32 kHz).</value>
    /// <remarks><para><b>For Beginners:</b> How far the analysis window
    /// shifts between frames. 10 ms is the canonical default.</para></remarks>
    public int HopLength { get; init; } = 320;

    /// <summary>Number of mel filterbank bands per spectrogram frame.</summary>
    /// <value>Default 64 (paper §3).</value>
    /// <remarks><para><b>For Beginners:</b> Mel-spaced frequency bins
    /// (perceptually-uniform). PANNs CNN14 was trained with 64 bands; the
    /// pretrained weights expect this exact value.</para></remarks>
    public int NumMelBands { get; init; } = 64;

    /// <summary>Lowest frequency represented by the mel filterbank, in Hz.</summary>
    /// <value>Default 50 Hz, matching the released CNN14 frontend.</value>
    public double MinFrequency { get; init; } = 50.0;

    /// <summary>Highest frequency represented by the mel filterbank, in Hz.</summary>
    /// <value>Default 14000 Hz, matching the released CNN14 frontend.</value>
    /// <remarks>Must not exceed half of <see cref="SampleRate"/>.</remarks>
    public double MaxFrequency { get; init; } = 14000.0;

    /// <summary>Number of output classes for the classification head.</summary>
    /// <value>Default 527 (the AudioSet ontology PANNs trained on).</value>
    /// <remarks><para><b>For Beginners:</b> Set this to your label count
    /// when fine-tuning on a non-AudioSet dataset.</para></remarks>
    public int NumClasses { get; init; } = 527;

    /// <summary>Embedding dimension produced before the classification head.</summary>
    /// <value>Default 2048 (CNN14, after the global pooling step).</value>
    /// <remarks><para><b>For Beginners:</b> Size of the pooled audio
    /// embedding emitted by the CNN trunk. CNN14 produces 2048; other
    /// PANNs variants emit 512 or 1024.</para></remarks>
    public int EmbeddingDim { get; init; } = 2048;

    /// <summary>Number of channels in the first CNN14 convolution block.</summary>
    /// <value>Default 64; subsequent blocks double this width independently of <see cref="EmbeddingDim"/>.</value>
    /// <remarks><para><b>For Beginners:</b> Lower values create a smaller PANNs variant while
    /// preserving the same double-convolution block design.</para></remarks>
    public int BaseChannels { get; init; } = 64;

    /// <summary>Number of double-convolution blocks in the native PANNs backbone.</summary>
    /// <value>Default 6, reproducing CNN14's 64, 128, 256, 512, 1024, 2048 stages.</value>
    /// <remarks><para><b>For Beginners:</b> CNN14 has six blocks (twelve convolution layers),
    /// followed by two fully connected layers, hence the name CNN14.</para></remarks>
    public int NumBlocks { get; init; } = 6;

    /// <summary>Dropout rate inside the CNN blocks.</summary>
    /// <value>Default 0.2 (paper §3).</value>
    /// <remarks><para><b>For Beginners:</b> Dropout randomly zeroes a
    /// fraction of activations during training to discourage overfitting.
    /// 0.2 is the PANNs CNN14 default; tune up to 0.5 if you see severe
    /// overfitting on a small dataset.</para></remarks>
    public double DropoutRate { get; init; } = 0.2;

    /// <summary>Dropout rate used around the fully connected embedding head.</summary>
    /// <value>Default 0.5, matching the released CNN14 implementation.</value>
    public double HeadDropoutRate { get; init; } = 0.5;

    /// <summary>Adam learning rate used for native training.</summary>
    /// <value>Default 1e-3, matching the published CNN14 training recipe.</value>
    public double LearningRate { get; init; } = 1e-3;

    /// <summary>Whether the native Adam optimizer clips the global gradient norm.</summary>
    /// <value>Disabled by default to preserve the paper training recipe.</value>
    public bool EnableGradientClipping { get; init; }

    /// <summary>Maximum global gradient norm when clipping is enabled.</summary>
    public double MaxGradientNorm { get; init; } = 1.0;
}
