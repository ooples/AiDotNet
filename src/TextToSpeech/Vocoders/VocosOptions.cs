namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>Options for Vocos (Siuzdak 2024): a ConvNeXt backbone at frame rate whose head predicts STFT magnitude and
/// phase, inverted by the iSTFT, trained against multi-period and multi-resolution discriminators.</summary>
/// <remarks>
/// <para>
/// Defaults are the paper's (§3.2–3.3, §4.1): 24 kHz LibriTTS audio with 100-band mel input from a 1024-point FFT with
/// hop 256; a 512-wide backbone of 8 ConvNeXt blocks with a 1536-wide bottleneck; the hinge loss, feature matching and
/// the mel L1; AdamW (β = 0.9, 0.999) at 2e-4 with a cosine decay over 1M steps per network; 16,384-sample segments,
/// batch 16; HiFi-GAN's multi-period discriminator.
/// </para>
/// <para>What the paper leaves open follows gemelo-ai/vocos (<c>configs/vocos.yaml</c>, <c>experiment.py</c>): λ_mel = 45;
/// the multi-resolution terms weighted 0.1; adversarial and feature-matching terms averaged per discriminator family.
/// Where that code differs from the paper on the discriminators, the defaults follow the code the released models were
/// trained with: five-band complex resolution discriminators and feature matching summed over the layers
/// (<see cref="MultiBandResolutionDiscriminators"/>, <see cref="AverageFeatureLayers"/>). It also trains with β = 0.8, 0.9
/// at 5e-4;
/// mel features from torchaudio's <c>MelSpectrogram</c> (centred, magnitude, HTK scale) with <c>log(max(x, 1e-7))</c>;
/// the magnitude clipped at 100.</para>
/// <para><b>For Beginners:</b> These options configure the Vocos model. Default values follow the original paper settings.</para>
/// </remarks>
[Newtonsoft.Json.JsonConverter(typeof(SavedVocoderOptionsConverter))]
public class VocosOptions : VocoderOptions
{
    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public VocosOptions(VocosOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        ConvNeXtDim = other.ConvNeXtDim;
        NumBackboneBlocks = other.NumBackboneBlocks;
        IntermediateDim = other.IntermediateDim;
        DiscriminatorPeriods = (int[])other.DiscriminatorPeriods.Clone();
        DiscriminatorWidthDivisor = other.DiscriminatorWidthDivisor;
        ResolutionDiscriminatorChannels = other.ResolutionDiscriminatorChannels;
        ResolutionFftSizes = (int[])other.ResolutionFftSizes.Clone();
        ResolutionHopSizes = (int[])other.ResolutionHopSizes.Clone();
        ResolutionWindowSizes = (int[])other.ResolutionWindowSizes.Clone();
        MelLossWeight = other.MelLossWeight;
        ResolutionLossWeight = other.ResolutionLossWeight;
        MultiBandResolutionDiscriminators = other.MultiBandResolutionDiscriminators;
        AverageFeatureLayers = other.AverageFeatureLayers;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        CosineSteps = other.CosineSteps;
        SegmentSize = other.SegmentSize;
        SamplingSeed = other.SamplingSeed;
    }

    /// <summary>Creates the paper's configuration.</summary>
    public VocosOptions()
    {
        SampleRate = 24000;
        MelChannels = 100;
        HopSize = 256;
        FftSize = 1024;
        LearningRate = 2e-4;
        WeightDecay = 0.01;
    }

    /// <summary>Gets or sets the backbone width d (512).</summary>
    public int ConvNeXtDim { get; set; } = 512;

    /// <summary>Gets or sets the ConvNeXt blocks (8).</summary>
    public int NumBackboneBlocks { get; set; } = 8;

    /// <summary>Gets or sets the bottleneck width (1536).</summary>
    public int IntermediateDim { get; set; } = 1536;

    /// <summary>Gets or sets the period discriminators' periods (2, 3, 5, 7, 11).</summary>
    public int[] DiscriminatorPeriods { get; set; } = [2, 3, 5, 7, 11];

    /// <summary>Gets or sets a divisor on the period discriminators' widths (1: the paper's).</summary>
    public int DiscriminatorWidthDivisor { get; set; } = 1;

    /// <summary>Gets or sets the resolution discriminators' channels (32).</summary>
    public int ResolutionDiscriminatorChannels { get; set; } = 32;

    /// <summary>Gets or sets the resolution discriminators' FFT sizes (2048, 1024, 512).</summary>
    [AiDotNet.Models.SavedIntArray]
    public int[] ResolutionFftSizes { get; set; } = [2048, 1024, 512];

    /// <summary>Gets or sets the resolution discriminators' hops (512, 256, 128: a quarter of the FFT
    /// sizes).</summary>
    [AiDotNet.Models.SavedIntArray]
    public int[] ResolutionHopSizes { get; set; } = [512, 256, 128];

    /// <summary>Gets or sets the resolution discriminators' windows (2048, 1024, 512).</summary>
    [AiDotNet.Models.SavedIntArray]
    public int[] ResolutionWindowSizes { get; set; } = [2048, 1024, 512];

    /// <summary>Gets or sets whether each resolution discriminator reads the real and imaginary parts of the spectrogram in
    /// five frequency bands, as the official code does (true), instead of the whole magnitude spectrogram, as the paper
    /// describes by citing UnivNet. UnivNet's own resolutions are FFT sizes 1024, 2048, 512, hops 120, 240, 50 and windows
    /// 600, 1200, 240.</summary>
    public bool MultiBandResolutionDiscriminators { get; set; } = true;

    /// <summary>Gets or sets whether the feature-matching loss averages over a discriminator's layers, as the paper's
    /// formula does, instead of summing over them, as the official code does (false).</summary>
    public bool AverageFeatureLayers { get; set; }

    /// <summary>Gets or sets λ_mel (45).</summary>
    public double MelLossWeight { get; set; } = 45.0;

    /// <summary>Gets or sets the weight of the resolution discriminators' terms (0.1).</summary>
    public double ResolutionLossWeight { get; set; } = 0.1;

    /// <summary>Gets or sets AdamW's β₁ (0.9).</summary>
    public double Beta1 { get; set; } = 0.9;

    /// <summary>Gets or sets AdamW's β₂ (0.999).</summary>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>Gets or sets the steps of each network's cosine decay (1,000,000).</summary>
    public int CosineSteps { get; set; } = 1_000_000;

    /// <summary>Gets or sets the training segment in samples (16,384).</summary>
    public int SegmentSize { get; set; } = 16384;

    /// <summary>Gets or sets the seed of the training draws and the reference initialization.</summary>
    public int SamplingSeed { get; set; }

    internal override string AddedNetworkSettings => FormattableString.Invariant(
        $"bands={MultiBandResolutionDiscriminators},fft={string.Join(",", ResolutionFftSizes)},hop={string.Join(",", ResolutionHopSizes)},window={string.Join(",", ResolutionWindowSizes)}");

    private protected override void UseSettingsOfOlderRelease(ICollection<string> savedNames)
    {
        if (!savedNames.Contains(nameof(MultiBandResolutionDiscriminators))) MultiBandResolutionDiscriminators = false;
        if (!savedNames.Contains(nameof(AverageFeatureLayers))) AverageFeatureLayers = true;
        // The three arrays describe one set of resolutions. Preserve it if either the file or caller supplied it.
        if (savedNames.Contains(nameof(ResolutionFftSizes)) || savedNames.Contains(nameof(ResolutionHopSizes))
            || savedNames.Contains(nameof(ResolutionWindowSizes))) return;
        var current = new VocosOptions();
        if (!ResolutionFftSizes.SequenceEqual(current.ResolutionFftSizes) || !ResolutionHopSizes.SequenceEqual(current.ResolutionHopSizes)
            || !ResolutionWindowSizes.SequenceEqual(current.ResolutionWindowSizes)) return;
        ResolutionFftSizes = [1024, 2048, 512];
        ResolutionHopSizes = [120, 240, 50];
        ResolutionWindowSizes = [600, 1200, 240];
    }
}
