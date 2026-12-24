using AiDotNet.Models.Options;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes, page preparation and training settings that <see cref="PixelToSequence.Donut{T}"/> and
/// <see cref="PixelToSequence.Nougat{T}"/> share: both are a Swin Transformer that reads a page and an mBART decoder that writes text.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> To use a published model, set <see cref="PretrainedModelPath"/> to the folder of its checkpoint and
/// the sizes to those of that checkpoint. To train on your own pages, the defaults are the authors' settings; a smaller page
/// (<c>ImageHeight</c> and <c>ImageWidth</c>) trains much faster.</para>
/// </remarks>
public abstract class DonutFamilyOptions : DocumentNeuralNetworkOptions
{
    /// <summary>Sets what every published model of the family has in common.</summary>
    protected DonutFamilyOptions()
    {
        PatchSize = 4;
        HiddenDim = 1024;
        NumHeads = 16;
    }

    /// <summary>Folder with a Hugging Face checkpoint of the model, and its tokenizer, to start from; null starts from random
    /// weights.</summary>
    /// <remarks>The folder must exist; nothing is downloaded. A checkpoint for texts of another length than
    /// <c>MaxSequenceLength</c> is fitted to it. Donut's checkpoints are under the MIT licence; Nougat's allow non-commercial use only.</remarks>
    public string? PretrainedModelPath { get; set; }

    /// <summary>Width of the encoder's first stage (default 128); each further stage doubles it.</summary>
    public int EmbedDim { get; set; } = 128;

    /// <summary>Blocks of each encoder stage (default 2, 2, 14, 2).</summary>
    public int[] EncoderDepths { get; set; } = { 2, 2, 14, 2 };

    /// <summary>Attention heads of each encoder stage (default 4, 8, 16, 32).</summary>
    public int[] EncoderHeads { get; set; } = { 4, 8, 16, 32 };

    /// <summary>Side of an attention window in patches.</summary>
    public int WindowSize { get; set; }

    /// <summary>Width of the encoder's feed-forward blocks, as a multiple of the stage's width (default 4).</summary>
    public double MlpRatio { get; set; } = 4.0;

    /// <summary>Chance that training skips the last encoder block; it rises from 0 at the first (default 0.1).</summary>
    public double DropPathRate { get; set; } = 0.1;

    /// <summary>Width of the decoder's feed-forward blocks (default 4096).</summary>
    public int FeedForwardDim { get; set; } = 4096;

    /// <summary>Dropout of the decoder's embeddings and block outputs while training (default 0.1).</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Epsilon of the normalizations (default 1e-5).</summary>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>Whether the output layer reuses the word embeddings.</summary>
    public bool TieWordEmbeddings { get; set; }

    /// <summary>Id every text starts with when no prompt is given (default 0).</summary>
    public int StartTokenId { get; set; }

    /// <summary>Id that pads texts (default 1).</summary>
    public int PadTokenId { get; set; } = 1;

    /// <summary>Id that ends a text (default 2).</summary>
    public int EndTokenId { get; set; } = 2;

    /// <summary>Id of the unknown word piece, which the model never writes (default 3); null allows every word piece.</summary>
    public int? UnknownTokenId { get; set; } = 3;

    /// <summary>
    /// Special tokens to add to the vocabulary, such as those of your own task or fields; each gets a new row in the word tables.
    /// </summary>
    /// <remarks>They get the ids after <c>VocabSize</c>, in this order, and the tokenizer you pass learns them. Keep the list when you
    /// load a model that was trained with it.</remarks>
    public IReadOnlyList<string> AdditionalTokens { get; set; } = Array.Empty<string>();

    /// <summary>Turns a page by a quarter if its long side is not the long side of the model's page (default false).</summary>
    public bool AlignLongAxis { get; set; }

    /// <summary>Whether training puts the page at a random place in the model's page; otherwise, and when writing, it is centred
    /// (default true).</summary>
    public bool RandomPadding { get; set; } = true;

    /// <summary>The value of a white pixel in the pages you pass (default 1; use 255 for byte images).</summary>
    public double WhiteLevel { get; set; } = 1.0;

    /// <summary>What is taken off each channel of a page with values from 0 to 1 (default: ImageNet's mean).</summary>
    /// <remarks>The authors' code uses ImageNet's mean and deviation. The settings file in Hugging Face's copy of Donut says 0.5 for
    /// both; use that for a model fine-tuned there.</remarks>
    public double[] ImageMean { get; set; } = { 0.485, 0.456, 0.406 };

    /// <summary>What each channel is then divided by (default: ImageNet's deviation).</summary>
    public double[] ImageStd { get; set; } = { 0.229, 0.224, 0.225 };

    /// <summary>Highest learning rate of the default optimizer.</summary>
    public double LearningRate { get; set; }

    /// <summary>Throws if a value does not describe a network.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or sizes contradict each other.</exception>
    public virtual void Validate()
    {
        Require(ImageHeight, nameof(ImageHeight));
        Require(ImageWidth, nameof(ImageWidth));
        Require(PatchSize, nameof(PatchSize));
        Require(EmbedDim, nameof(EmbedDim));
        Require(WindowSize, nameof(WindowSize));
        Require(MlpRatio, nameof(MlpRatio));
        Require(HiddenDim, nameof(HiddenDim));
        Require(FeedForwardDim, nameof(FeedForwardDim));
        Require(NumHeads, nameof(NumHeads));
        Require(NumDecoderLayers, nameof(NumDecoderLayers));
        Require(VocabSize, nameof(VocabSize));
        Require(MaxSequenceLength, nameof(MaxSequenceLength));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        Require(WhiteLevel, nameof(WhiteLevel));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));   // 0 switches clipping off.
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        RequireDecayCoefficient(DropPathRate, nameof(DropPathRate));
        if (EncoderDepths is not { Length: > 0 } || EncoderDepths.Any(depth => depth <= 0))
            throw new ArgumentException("EncoderDepths needs at least one stage, and every stage a block.", OptionsParameterName);
        if (EncoderHeads is null || EncoderHeads.Length != EncoderDepths.Length)
            throw new ArgumentException($"EncoderHeads must name the heads of each of the {EncoderDepths.Length} encoder stages.", OptionsParameterName);
        for (int stage = 0; stage < EncoderHeads.Length; stage++)
            if (EncoderHeads[stage] <= 0 || (EmbedDim << stage) % EncoderHeads[stage] != 0)
                throw new ArgumentException($"{EncoderHeads[stage]} heads do not divide the width {EmbedDim << stage} of encoder stage {stage + 1}.", OptionsParameterName);
        if (HiddenDim % NumHeads != 0)
            throw new ArgumentException($"{NumHeads} heads do not divide the decoder's width of {HiddenDim}.", OptionsParameterName);
        int shrink = PatchSize << (EncoderDepths.Length - 1);
        if (Math.Min(ImageHeight, ImageWidth) < WindowSize * shrink)
            throw new ArgumentException(
                $"A page of {ImageHeight} x {ImageWidth} pixels is smaller than one window of the last encoder stage, {WindowSize * shrink} pixels.", OptionsParameterName);
        if (ImageMean is not { Length: 3 } || ImageStd is not { Length: 3 } || ImageStd.Any(deviation => !(deviation > 0)))
            throw new ArgumentException("ImageMean and ImageStd need three values, and the deviations must be positive.", OptionsParameterName);
        foreach (var (id, name) in new[] { (StartTokenId, nameof(StartTokenId)), (PadTokenId, nameof(PadTokenId)), (EndTokenId, nameof(EndTokenId)), (UnknownTokenId ?? 0, nameof(UnknownTokenId)) })
            if (id < 0 || id >= VocabSize) throw new ArgumentException($"{name} is {id}, outside the vocabulary of {VocabSize}.", OptionsParameterName);
        if (AdditionalTokens is null || AdditionalTokens.Any(string.IsNullOrWhiteSpace) || AdditionalTokens.Distinct().Count() != AdditionalTokens.Count)
            throw new ArgumentException("AdditionalTokens must be different texts that are not empty.", OptionsParameterName);
        ValidateCore();
    }
}
