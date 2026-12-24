using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes and training settings that <see cref="PixelToSequence.Pix2Struct{T}"/> and
/// <see cref="PixelToSequence.MATCHA{T}"/> share: both are the same network with other published sizes and weights.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> To use a published model, set <see cref="PretrainedModelPath"/> to the folder of its checkpoint and
/// the sizes to those of that checkpoint. To train on your own pages, the defaults are the authors' training settings; set
/// <see cref="TrainingSteps"/> and <see cref="WarmupSteps"/> to fit the number of steps you plan.</para>
/// </remarks>
[PaperDefault(nameof(MaxSequenceLength), 128, Source = "Lee et al. 2023, Sec. 3.2: the decoder sequence length is 128 tokens")]
[PaperDefault(nameof(PatchSize), 16, Source = "Lee et al. 2023, App. A: patches of 16 x 16 pixels")]
public abstract class Pix2StructFamilyOptions : DocumentNeuralNetworkOptions
{
    /// <summary>Sets what every published model of the family has in common.</summary>
    protected Pix2StructFamilyOptions()
    {
        PatchSize = 16;
        MaxSequenceLength = 128;
        VocabSize = 50244;
        MaxGradNorm = 0;
    }

    /// <summary>Folder with a Hugging Face checkpoint of the model, and its tokenizer, to start from; null starts from random
    /// weights.</summary>
    /// <remarks>The folder must exist; nothing is downloaded. Google publishes its Pix2Struct, MatCha and DePlot checkpoints under
    /// the Apache 2.0 licence.</remarks>
    public string? PretrainedModelPath { get; set; }

    /// <summary>Patches a page is scaled to: the page grows or shrinks, keeping its shape, until as many as possible fit.</summary>
    public int MaxPatches { get; set; }

    /// <summary>Channels of the page images (default 3). A page with one channel is repeated to three.</summary>
    public int Channels { get; set; } = 3;

    /// <summary>Width of the feed-forward blocks.</summary>
    public int FeedForwardDim { get; set; }

    /// <summary>Width of one attention head (default 64).</summary>
    public int KeyValueDim { get; set; } = 64;

    /// <summary>Rows of the tables that hold an embedding for every patch row and every patch column (default 4096).</summary>
    public int MaxPositions { get; set; } = 4096;

    /// <summary>Buckets of the decoder's relative positions (default 32).</summary>
    public int RelativeAttentionBuckets { get; set; } = 32;

    /// <summary>Distance between two tokens from which all distances share one bucket (default 128).</summary>
    public int RelativeAttentionMaxDistance { get; set; } = 128;

    /// <summary>Epsilon of the normalizations (default 1e-6).</summary>
    public double LayerNormEpsilon { get; set; } = 1e-6;

    /// <summary>Dropout while training (default 0, as in the authors' configuration).</summary>
    public double DropoutRate { get; set; }

    /// <summary>Highest learning rate of the default optimizer (default 0.01, for Adafactor).</summary>
    [PaperDefault(1e-2, Source = "Lee et al. 2023, Sec. 3.2: linear warmup of 1000 steps to 0.01")]
    public double LearningRate { get; set; } = 1e-2;

    /// <summary>Steps over which the learning rate rises from 0 to <see cref="LearningRate"/> (default 1000).</summary>
    [PaperDefault(1000, Source = "Lee et al. 2023, Sec. 3.2: linear warmup of 1000 steps to 0.01")]
    public int WarmupSteps { get; set; } = 1000;

    /// <summary>Steps after which the learning rate has fallen back to 0 along a half cosine (default 10000).</summary>
    [PaperDefault(10000, Source = "Lee et al. 2023, App. D, Table 5: 10000 finetuning steps for most tasks")]
    public int TrainingSteps { get; set; } = 10000;

    /// <summary>Fraction of every weight the default optimizer takes off at each step (default 1e-5).</summary>
    public double WeightDecay { get; set; } = 1e-5;

    /// <summary>Weight of the squared log normalizer, which keeps the scores from drifting (default 1e-4). It belongs to the default
    /// loss; another loss function runs alone.</summary>
    public double ZLoss { get; set; } = 1e-4;

    /// <summary>The value of a white pixel in the pages you pass (default 1; use 255 for byte images). Only the header that shows a
    /// question needs it: the page itself is standardized.</summary>
    public double WhiteLevel { get; set; } = 1.0;

    /// <summary>
    /// Draws a question as an image <c>[3, height, width]</c> with values from 0 (black) to 1 (white); null uses the built-in bitmap
    /// font.
    /// </summary>
    /// <remarks>
    /// The published models read questions as text drawn above the page, in 36 point Arial. The library cannot ship that font, so its
    /// built-in one has the same height but other letter shapes. For the published accuracy, draw the text with Arial here: black on
    /// white, a margin of 5 pixels, lines of at most 80 characters.
    /// </remarks>
    public Func<string, Tensor<double>>? QuestionRenderer { get; set; }

    /// <summary>Throws if a value does not describe a network.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or sizes contradict each other.</exception>
    public void Validate()
    {
        Require(PatchSize, nameof(PatchSize));
        Require(MaxPatches, nameof(MaxPatches));
        Require(Channels, nameof(Channels));
        Require(MaxSequenceLength, nameof(MaxSequenceLength));
        Require(VocabSize, nameof(VocabSize));
        Require(HiddenDim, nameof(HiddenDim));
        Require(FeedForwardDim, nameof(FeedForwardDim));
        Require(KeyValueDim, nameof(KeyValueDim));
        Require(NumHeads, nameof(NumHeads));
        Require(NumEncoderLayers, nameof(NumEncoderLayers));
        Require(NumDecoderLayers, nameof(NumDecoderLayers));
        Require(MaxPositions, nameof(MaxPositions));
        Require(RelativeAttentionBuckets, nameof(RelativeAttentionBuckets));
        Require(RelativeAttentionMaxDistance, nameof(RelativeAttentionMaxDistance));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        Require(LearningRate, nameof(LearningRate));
        Require(TrainingSteps, nameof(TrainingSteps));
        Require(WhiteLevel, nameof(WhiteLevel));
        RequireNonNegative(WarmupSteps, nameof(WarmupSteps));
        RequireNonNegative(ZLoss, nameof(ZLoss));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));   // 0 switches clipping off.
        RequireDecayCoefficient(WeightDecay, nameof(WeightDecay));
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        if (WarmupSteps > TrainingSteps)
            throw new ArgumentException($"WarmupSteps is {WarmupSteps}, more than the {TrainingSteps} TrainingSteps.", OptionsParameterName);
        ValidateCore();
    }
}
