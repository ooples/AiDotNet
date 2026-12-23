using AiDotNet.Tokenization.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Settings of <see cref="XTTSv2{T}"/>. The defaults are the paper's; where the paper gives none, the source is named.</summary>
/// <remarks>
/// <para><c>HiddenDim</c>, <c>NumDecoderLayers</c> and <c>NumHeads</c> size the GPT-2 decoder, <c>NumEncoderLayers</c> counts the
/// conditioning encoder's attention layers, and <c>VocabSize</c> the text tokens. <c>LearningRate</c> and <c>WeightDecay</c> are the
/// GPT-2 decoder's.</para>
/// <para><b>For Beginners:</b> the defaults build the full-size model. For a first try, make the widths and layer counts much smaller.</para>
/// </remarks>
public class XTTSv2Options : TtsModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public XTTSv2Options()
    {
        SampleRate = 24000;
        HopSize = 256;
        FftSize = 1024;
        MelChannels = 80;
        HiddenDim = 1024;
        NumEncoderLayers = 6;
        NumDecoderLayers = 30;
        NumHeads = 16;
        VocabSize = 6681;
        MaxTextLength = 402;
        DropoutRate = 0.0;
        LearningRate = 5e-5;
        WeightDecay = 0.01;
    }

    /// <summary>Copies another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public XTTSv2Options(XTTSv2Options other) : base(other)
    {
        TrainingStage = other.TrainingStage;
        AnalysisSampleRate = other.AnalysisSampleRate;
        MelMaxFrequency = other.MelMaxFrequency;
        TrainedCodes = other.TrainedCodes;
        KeptCodes = other.KeptCodes;
        CodeWidth = other.CodeWidth;
        AutoencoderTopWidth = other.AutoencoderTopWidth;
        AutoencoderBottomWidth = other.AutoencoderBottomWidth;
        AutoencoderResidualBlocks = other.AutoencoderResidualBlocks;
        CommitmentWeight = other.CommitmentWeight;
        CodebookDecay = other.CodebookDecay;
        AutoencoderLearningRate = other.AutoencoderLearningRate;
        AutoencoderWeightAveraging = other.AutoencoderWeightAveraging;
        ConditioningVectors = other.ConditioningVectors;
        ResamplerLayers = other.ResamplerLayers;
        ConditioningSeconds = other.ConditioningSeconds;
        MaxAudioCodes = other.MaxAudioCodes;
        TextLossWeight = other.TextLossWeight;
        AudioLossWeight = other.AudioLossWeight;
        LearningRateMilestones = (int[])other.LearningRateMilestones.Clone();
        LearningRateFactor = other.LearningRateFactor;
        BatchSize = other.BatchSize;
        GradientAccumulationSteps = other.GradientAccumulationSteps;
        DecoderWidth = other.DecoderWidth;
        UpsampleRates = (int[])other.UpsampleRates.Clone();
        UpsampleKernels = (int[])other.UpsampleKernels.Clone();
        ResidualKernels = (int[])other.ResidualKernels.Clone();
        ResidualDilations = (int[])other.ResidualDilations.Clone();
        SpeakerEmbeddingWidth = other.SpeakerEmbeddingWidth;
        SpeakerEncoderChannels = (int[])other.SpeakerEncoderChannels.Clone();
        DiscriminatorWidthDivisor = other.DiscriminatorWidthDivisor;
        DecoderSegmentSamples = other.DecoderSegmentSamples;
        DecoderLearningRate = other.DecoderLearningRate;
        DecoderLearningRateDecay = other.DecoderLearningRateDecay;
        MelLossWeight = other.MelLossWeight;
        FeatureMatchingWeight = other.FeatureMatchingWeight;
        SpeakerConsistencyWeight = other.SpeakerConsistencyWeight;
        Temperature = other.Temperature;
        TopK = other.TopK;
        TopP = other.TopP;
        RepetitionPenalty = other.RepetitionPenalty;
        Seed = other.Seed;
        TextTokenizer = other.TextTokenizer;
    }

    /// <summary>The part a new model trains first. <see cref="XTTSv2{T}.TrainingStage"/> changes it later.</summary>
    public XTTSv2TrainingStage TrainingStage { get; set; } = XTTSv2TrainingStage.AudioCodes;

    /// <summary>The sample rate of the mel spectrograms the autoencoder and the conditioning encoder read (Sec. 2: 22.05 kHz).</summary>
    public int AnalysisSampleRate { get; set; } = 22050;

    /// <summary>The highest mel frequency in Hz. The paper gives none; 8000 is HiFi-GAN's.</summary>
    public double MelMaxFrequency { get; set; } = 8000;

    // ---- the autoencoder

    /// <summary>The codes the autoencoder is trained with (Sec. 2: 8192).</summary>
    public int TrainedCodes { get; set; } = 8192;

    /// <summary>The most used codes that remain after its training (Sec. 2: 1024).</summary>
    public int KeptCodes { get; set; } = 1024;

    /// <summary>The width of a code's vector (Tortoise, Table 1: 256).</summary>
    public int CodeWidth { get; set; } = 256;

    /// <summary>The width after the first downsampling convolution (Tortoise, Table 1: 512).</summary>
    public int AutoencoderTopWidth { get; set; } = 512;

    /// <summary>The width after the second downsampling convolution (Tortoise, Table 1: 1024).</summary>
    public int AutoencoderBottomWidth { get; set; } = 1024;

    /// <summary>The residual blocks in the encoder and in the decoder. No paper gives the number; one comes close to the 13M parameters of Sec. 2.</summary>
    public int AutoencoderResidualBlocks { get; set; } = 1;

    /// <summary>The weight of the commitment loss. Tortoise gives none; 0.25 is the original autoencoder's (arXiv:1711.00937, Sec. 3.2).</summary>
    public double CommitmentWeight { get; set; } = 0.25;

    /// <summary>How much of a code's moving average each step keeps (arXiv:1711.00937, App. A.1: 0.99).</summary>
    public double CodebookDecay { get; set; } = 0.99;

    /// <summary>The autoencoder's learning rate (Tortoise, Table 1: 3e-4).</summary>
    public double AutoencoderLearningRate { get; set; } = 3e-4;

    /// <summary>How much of the autoencoder's averaged weights each step keeps, or 0 to turn the averaging off.</summary>
    /// <remarks>
    /// <para>The averaged weights are the ones used after training. XTTS (Sec. 2) trains its autoencoder as Tortoise does, and
    /// Tortoise averages the weights at a rate of 0.999 instead of lowering the learning rate (arXiv:2305.07243, Table 1). For the first
    /// steps the average is the plain mean of the weights so far; that is this library's choice.</para>
    /// <para><b>For Beginners:</b> averaging over many steps smooths out the jumps of single steps.</para>
    /// </remarks>
    public double AutoencoderWeightAveraging { get; set; } = 0.999;

    // ---- the GPT-2 decoder

    /// <summary>The vectors a reference recording becomes (Sec. 2: 32).</summary>
    public int ConditioningVectors { get; set; } = 32;

    /// <summary>The Perceiver Resampler's layers. The paper gives none; two come close to the 443M parameters of Sec. 2.</summary>
    public int ResamplerLayers { get; set; } = 2;

    /// <summary>The longest part of a reference recording that is read, in seconds (Tortoise, App. B.2: 6).</summary>
    public double ConditioningSeconds { get; set; } = 6;

    /// <summary>The most audio codes in a sequence (Tortoise, App. B.2: 604, about 27 seconds).</summary>
    public int MaxAudioCodes { get; set; } = 604;

    /// <summary>The weight of the loss on the next text token (Tortoise, Table 2: 0.01).</summary>
    public double TextLossWeight { get; set; } = 0.01;

    /// <summary>The weight of the loss on the next audio code (Tortoise, Table 2: 1).</summary>
    public double AudioLossWeight { get; set; } = 1.0;

    /// <summary>The steps at which the learning rate falls (Sec. 3.3).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] LearningRateMilestones { get; set; } = { 5000, 150000, 300000 };

    /// <summary>The factor at each of these steps (Sec. 3.3: 0.5).</summary>
    public double LearningRateFactor { get; set; } = 0.5;

    /// <summary>The samples of one batch in the <see cref="XTTSv2TrainingStage.LanguageModel"/> stage (Sec. 3.3: 4).</summary>
    public int BatchSize { get; set; } = 4;

    /// <summary>The batches whose gradients are averaged into one step in that stage (Sec. 3.3: 16).</summary>
    /// <remarks>
    /// <para>With the defaults, every 64th sample changes the weights. <c>AiModelBuilder</c> also makes a step with
    /// the samples left over at the end of an epoch; if you train the model yourself, call <see cref="XTTSv2{T}.CompleteTrainingStep"/>. Memory use doesn't grow with the number of samples.</para>
    /// <para><b>For Beginners:</b> with little data, set this and <see cref="BatchSize"/> to 1, so that every sample counts at once.</para>
    /// </remarks>
    public int GradientAccumulationSteps { get; set; } = 16;

    // ---- the waveform decoder

    /// <summary>The width of the first convolution (HiFi-GAN V1: 512).</summary>
    public int DecoderWidth { get; set; } = 512;

    /// <summary>The upsampling factors (HiFi-GAN V1). Their product is the hop size.</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] UpsampleRates { get; set; } = { 8, 8, 2, 2 };

    /// <summary>The kernels of the upsampling layers (HiFi-GAN V1).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] UpsampleKernels { get; set; } = { 16, 16, 4, 4 };

    /// <summary>The kernels of the parallel residual blocks (HiFi-GAN V1).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] ResidualKernels { get; set; } = { 3, 7, 11 };

    /// <summary>The dilations inside every residual block (HiFi-GAN V1).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] ResidualDilations { get; set; } = { 1, 3, 5 };

    /// <summary>The width of the speaker embedding. The paper gives none; 512 is this library's choice.</summary>
    public int SpeakerEmbeddingWidth { get; set; } = 512;

    /// <summary>The speaker encoder's four widths (arXiv:2009.14153, Table 1).</summary>
    [JsonProperty(ObjectCreationHandling = ObjectCreationHandling.Replace)]
    public int[] SpeakerEncoderChannels { get; set; } = { 32, 64, 128, 256 };

    /// <summary>Divides the discriminators' widths, for small models. 1 gives HiFi-GAN's.</summary>
    public int DiscriminatorWidthDivisor { get; set; } = 1;

    /// <summary>The samples the waveform decoder trains on in one step, a multiple of the hop size. The paper gives none; about one second is this library's choice.</summary>
    public int DecoderSegmentSamples { get; set; } = 24064;

    /// <summary>The learning rate of the waveform decoder and its discriminators (Sec. 3.3: 2e-4).</summary>
    public double DecoderLearningRate { get; set; } = 2e-4;

    /// <summary>The factor on that learning rate after each epoch (Sec. 3.3: 0.999875).</summary>
    public double DecoderLearningRateDecay { get; set; } = 0.999875;

    /// <summary>The weight of the mel loss (HiFi-GAN: 45).</summary>
    public double MelLossWeight { get; set; } = 45;

    /// <summary>The weight of the feature matching loss (HiFi-GAN: 2).</summary>
    public double FeatureMatchingWeight { get; set; } = 2;

    /// <summary>The weight of the speaker consistency loss. The paper gives none; 9 is YourTTS's (arXiv:2112.02418), which it follows.</summary>
    public double SpeakerConsistencyWeight { get; set; } = 9;

    // ---- synthesis

    /// <summary>The sampling temperature (Sec. 4: 0.75).</summary>
    public double Temperature { get; set; } = 0.75;

    /// <summary>The number of codes that stay candidates (Sec. 4: 50).</summary>
    public int TopK { get; set; } = 50;

    /// <summary>The probability the remaining candidates share (Sec. 4: 0.85).</summary>
    public double TopP { get; set; } = 0.85;

    /// <summary>How strongly codes that were already written are held back; 1 turns it off (Sec. 4: 10).</summary>
    public double RepetitionPenalty { get; set; } = 10;

    /// <summary>The seed of synthesis and of the training segments.</summary>
    public int Seed { get; set; }

    /// <summary>Turns text into token ids below <c>VocabSize</c>. Without it, only token ids can be read.</summary>
    /// <remarks>The paper romanizes Korean, Japanese and Chinese text first; do the same before you pass such text.</remarks>
    [JsonIgnore]
    public ITokenizer? TextTokenizer { get; set; }

    internal int CodeSamples => 4 * HopSize;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range or doesn't fit another one.</exception>
    public void Validate()
    {
        foreach (var (value, name) in new[]
        {
            (SampleRate, nameof(SampleRate)), (AnalysisSampleRate, nameof(AnalysisSampleRate)), (HopSize, nameof(HopSize)),
            (FftSize, nameof(FftSize)), (MelChannels, nameof(MelChannels)), (HiddenDim, nameof(HiddenDim)),
            (NumEncoderLayers, nameof(NumEncoderLayers)), (NumDecoderLayers, nameof(NumDecoderLayers)), (NumHeads, nameof(NumHeads)),
            (VocabSize, nameof(VocabSize)), (MaxTextLength, nameof(MaxTextLength)), (KeptCodes, nameof(KeptCodes)), (CodeWidth, nameof(CodeWidth)),
            (AutoencoderTopWidth, nameof(AutoencoderTopWidth)), (AutoencoderBottomWidth, nameof(AutoencoderBottomWidth)),
            (ConditioningVectors, nameof(ConditioningVectors)), (ResamplerLayers, nameof(ResamplerLayers)), (MaxAudioCodes, nameof(MaxAudioCodes)),
            (SpeakerEmbeddingWidth, nameof(SpeakerEmbeddingWidth)), (DiscriminatorWidthDivisor, nameof(DiscriminatorWidthDivisor)),
            (DecoderSegmentSamples, nameof(DecoderSegmentSamples)), (TopK, nameof(TopK)), (BatchSize, nameof(BatchSize)),
            (GradientAccumulationSteps, nameof(GradientAccumulationSteps)),
        })
            if (value < 1) throw new ArgumentException($"{name} must be at least 1, got {value}.");
        foreach (var (value, name) in new[]
        {
            (LearningRate, nameof(LearningRate)), (AutoencoderLearningRate, nameof(AutoencoderLearningRate)),
            (DecoderLearningRate, nameof(DecoderLearningRate)), (LearningRateFactor, nameof(LearningRateFactor)),
            (DecoderLearningRateDecay, nameof(DecoderLearningRateDecay)), (ConditioningSeconds, nameof(ConditioningSeconds)),
            (Temperature, nameof(Temperature)), (RepetitionPenalty, nameof(RepetitionPenalty)), (AudioLossWeight, nameof(AudioLossWeight)),
        })
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentException($"{name} must be a positive number, got {value}.");
        foreach (var (value, name) in new[]
        {
            (WeightDecay, nameof(WeightDecay)), (CommitmentWeight, nameof(CommitmentWeight)), (TextLossWeight, nameof(TextLossWeight)),
            (MelLossWeight, nameof(MelLossWeight)), (FeatureMatchingWeight, nameof(FeatureMatchingWeight)),
            (SpeakerConsistencyWeight, nameof(SpeakerConsistencyWeight)),
        })
            if (!(value >= 0) || double.IsInfinity(value)) throw new ArgumentException($"{name} must be a number of at least 0, got {value}.");
        if (!Enum.IsDefined(typeof(XTTSv2TrainingStage), TrainingStage)) throw new ArgumentException($"{nameof(TrainingStage)} {TrainingStage} doesn't exist.");
        if (AutoencoderResidualBlocks < 0) throw new ArgumentException($"{nameof(AutoencoderResidualBlocks)} can't be negative.");
        if (!(CodebookDecay >= 0 && CodebookDecay < 1)) throw new ArgumentException($"{nameof(CodebookDecay)} must be at least 0 and below 1.");
        if (!(AutoencoderWeightAveraging >= 0 && AutoencoderWeightAveraging < 1))
            throw new ArgumentException($"{nameof(AutoencoderWeightAveraging)} must be at least 0 and below 1.");
        if (!(TopP > 0 && TopP <= 1)) throw new ArgumentException($"{nameof(TopP)} must be above 0 and at most 1.");
        if (DropoutRate != 0.0) throw new ArgumentException($"{nameof(DropoutRate)} must be 0: the paper names no dropout.");
        if (KeptCodes > TrainedCodes) throw new ArgumentException($"{nameof(KeptCodes)} ({KeptCodes}) can't be larger than {nameof(TrainedCodes)} ({TrainedCodes}).");
        if (HiddenDim % NumHeads != 0) throw new ArgumentException($"{nameof(HiddenDim)} ({HiddenDim}) must divide by {nameof(NumHeads)} ({NumHeads}).");
        if (FftSize < HopSize) throw new ArgumentException($"{nameof(FftSize)} ({FftSize}) can't be smaller than {nameof(HopSize)} ({HopSize}).");
        if (!(MelMaxFrequency > 0) || MelMaxFrequency > AnalysisSampleRate / 2.0)
            throw new ArgumentException($"{nameof(MelMaxFrequency)} must be above 0 and at most half of {nameof(AnalysisSampleRate)}.");
        AllPositive(UpsampleRates, nameof(UpsampleRates));
        AllPositive(UpsampleKernels, nameof(UpsampleKernels));
        AllPositive(ResidualKernels, nameof(ResidualKernels));
        AllPositive(ResidualDilations, nameof(ResidualDilations));
        AllPositive(SpeakerEncoderChannels, nameof(SpeakerEncoderChannels));
        if (SpeakerEncoderChannels.Length != 4) throw new ArgumentException($"{nameof(SpeakerEncoderChannels)} needs four widths.");
        if (ResidualKernels.Any(kernel => kernel % 2 == 0)) throw new ArgumentException($"{nameof(ResidualKernels)} must be odd.");
        if (UpsampleKernels.Length != UpsampleRates.Length)
            throw new ArgumentException($"{nameof(UpsampleKernels)} and {nameof(UpsampleRates)} need the same length.");
        for (int i = 0; i < UpsampleRates.Length; i++)
            if (UpsampleKernels[i] < UpsampleRates[i] || (UpsampleKernels[i] - UpsampleRates[i]) % 2 != 0)
                throw new ArgumentException($"Upsampling kernel {UpsampleKernels[i]} must be at least its rate {UpsampleRates[i]} and differ from it by an even number.");
        if (UpsampleRates.Aggregate(1L, (product, rate) => product * rate) != HopSize)
            throw new ArgumentException($"The product of {nameof(UpsampleRates)} must be {nameof(HopSize)} ({HopSize}).");
        if (DecoderWidth < 1 || DecoderWidth >> UpsampleRates.Length < 1)
            throw new ArgumentException($"{nameof(DecoderWidth)} ({DecoderWidth}) is halved {UpsampleRates.Length} times and must stay at least 1.");
        if (DecoderSegmentSamples % HopSize != 0)
            throw new ArgumentException($"{nameof(DecoderSegmentSamples)} ({DecoderSegmentSamples}) must be a multiple of {nameof(HopSize)} ({HopSize}).");
        AllPositive(LearningRateMilestones, nameof(LearningRateMilestones));
        for (int i = 1; i < LearningRateMilestones.Length; i++)
            if (LearningRateMilestones[i] <= LearningRateMilestones[i - 1]) throw new ArgumentException($"{nameof(LearningRateMilestones)} must increase.");
    }

    private static void AllPositive(int[] values, string name)
    {
        if (values is null || values.Length == 0 || values.Any(value => value < 1)) throw new ArgumentException($"{name} needs positive numbers.");
    }
}
