using AiDotNet.Document.LayoutAware;
using AiDotNet.Models.Options;

namespace AiDotNet.Document.Options;

/// <summary>
/// Settings that the encoders reading words with their places on the page share: task, sizes, dropout, checkpoint folder and
/// learning rate.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="Task"/>, the number of classes and
/// <see cref="PretrainedModelPath"/> need a value.</para>
/// </remarks>
public abstract class LayoutDocumentOptions : DocumentNeuralNetworkOptions
{
    private int? _maxPositionEmbeddings;
    private int? _intermediateDim;
    private double? _attentionDropoutRate;
    private double? _classifierDropoutRate;

    /// <summary>What the model is asked for (default: a class for every token).</summary>
    public LayoutDocumentTask Task { get; set; } = LayoutDocumentTask.TokenClassification;

    /// <summary>Folder with a Hugging Face checkpoint of the model, and its tokenizer, to start from; null starts from random
    /// weights.</summary>
    /// <remarks>
    /// The folder must exist; nothing is downloaded. Check the licence of the checkpoint you choose: Microsoft publishes the
    /// LayoutLMv2, LayoutLMv3 and LayoutXLM weights under CC BY-NC-SA 4.0, which rules out commercial use, and LayoutLM's under
    /// the MIT licence, as are the LiLT authors' weights.
    /// </remarks>
    public string? PretrainedModelPath { get; set; }

    /// <summary>Width of the feed-forward blocks (default: four times <see cref="DocumentNeuralNetworkOptions.HiddenDim"/>, 3072 in
    /// the Base models).</summary>
    public int IntermediateDim { get => _intermediateDim ?? 4 * HiddenDim; set => _intermediateDim = value; }

    /// <summary>Rows of the position table (default: <see cref="DocumentNeuralNetworkOptions.MaxSequenceLength"/>, plus RoBERTa's two
    /// reserved rows in models built on RoBERTa).</summary>
    public int MaxPositionEmbeddings { get => _maxPositionEmbeddings ?? MaxSequenceLength + ReservedPositions; set => _maxPositionEmbeddings = value; }

    /// <summary>Rows of the box tables: one more than the largest coordinate (default 1024).</summary>
    public int MaxBoxPositionEmbeddings { get; set; } = 1024;

    /// <summary>Id of the padding token, which attention does not see (1 in RoBERTa's vocabularies, 0 in BERT's).</summary>
    public int PaddingTokenId { get; set; }

    /// <summary>Epsilon of the layer normalizations.</summary>
    public double LayerNormEpsilon { get; set; }

    /// <summary>Dropout of the hidden states (default 0.1).</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Dropout of the attention probabilities (default: <see cref="DropoutRate"/>).</summary>
    public double AttentionDropoutRate { get => _attentionDropoutRate ?? DropoutRate; set => _attentionDropoutRate = value; }

    /// <summary>Dropout before the output layer, and inside a two-layer head (default: <see cref="DropoutRate"/>).</summary>
    public double ClassifierDropoutRate { get => _classifierDropoutRate ?? DropoutRate; set => _classifierDropoutRate = value; }

    /// <summary>Learning rate of the default optimizer.</summary>
    public double LearningRate { get; set; }

    /// <summary>
    /// Gets or sets whether token input whose last axis is 5 is packed layout rows
    /// <c>(tokenId, x0, y0, x1, y1)</c>: <c>[seq, 5]</c> or <c>[batch, seq, 5]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The shape cannot tell these apart from a batch of five-token sequences (<c>[batch, 5]</c>) or from a page
    /// image five pixels wide (<c>[channels, height, 5]</c>), so the representation is stated here. When
    /// <c>true</c> (the default, the layout family's packed-row convention), such input is split into token IDs
    /// and boxes. When <c>false</c>, rank-1/2 input is always token IDs and rank-3 input is always a page image.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this on if you pass each word as one row of its token ID and its four box
    /// coordinates. Turn it off if you pass plain token IDs and a sequence may be exactly five tokens long.</para>
    /// </remarks>
    public bool PackedLayoutRows { get; set; } = true;

    /// <summary>Position rows no token uses: RoBERTa counts from the padding id + 1.</summary>
    private protected virtual int ReservedPositions => 0;

    /// <summary>Checks the shared settings.</summary>
    private protected void ValidateLayout()
    {
        Require(NumClasses, nameof(NumClasses));
        Require(MaxSequenceLength, nameof(MaxSequenceLength));
        Require(HiddenDim, nameof(HiddenDim));
        Require(IntermediateDim, nameof(IntermediateDim));
        Require(NumLayers, nameof(NumLayers));
        Require(NumHeads, nameof(NumHeads));
        Require(VocabSize, nameof(VocabSize));
        Require(MaxBoxPositionEmbeddings, nameof(MaxBoxPositionEmbeddings));
        Require(LayerNormEpsilon, nameof(LayerNormEpsilon));
        Require(LearningRate, nameof(LearningRate));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));   // 0 switches clipping off.
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        RequireDecayCoefficient(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireDecayCoefficient(ClassifierDropoutRate, nameof(ClassifierDropoutRate));
        if (MaxSequenceLength > MaxPositionEmbeddings - ReservedPositions)
            throw new ArgumentException(
                $"MaxSequenceLength is {MaxSequenceLength}, but {MaxPositionEmbeddings} position rows hold {MaxPositionEmbeddings - ReservedPositions} tokens.", OptionsParameterName);
        ValidateCore();
    }
}
