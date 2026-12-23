using AiDotNet.Attributes;
using AiDotNet.Document.LayoutAware;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes, task and training settings of <see cref="LiLT{T}"/>. The defaults are the published <c>lilt-roberta-en-base</c>
/// (MIT licence) with FUNSD's seven classes.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="LayoutDocumentOptions.Task"/>, the number of classes and
/// <see cref="LayoutDocumentOptions.PretrainedModelPath"/> need a value. For documents in other languages, set
/// <see cref="TextBackbone"/> to <c>infoxlm-base</c>.</para>
/// </remarks>
[PaperDefault(nameof(MaxSequenceLength), 512, Source = "Wang et al. 2022, Sec. 3.1: maximum sequence length N = 512")]
[PaperDefault(nameof(LearningRate), 2e-5, Source = "Wang et al. 2022, Sec. 3.1: learning rate 2e-5")]
[PaperDefault(nameof(NumHeads), 12, Source = "Wang et al. 2022, Sec. 3.1: 12 attention heads")]
[PaperDefault(nameof(ChannelShrinkRatio), 4, Source = "Wang et al. 2022, Sec. 3.1: the layout stream has hidden size 192, a quarter of the text stream's 768")]
public class LiLTOptions : LayoutDocumentOptions
{
    private string _textBackbone = "roberta-base";
    private int? _coordinateSize;
    private int? _shapeSize;

    /// <summary>Creates the options of lilt-roberta-en-base.</summary>
    public LiLTOptions()
    {
        NumClasses = 7;
        MaxSequenceLength = 512;
        HiddenDim = 768;
        NumLayers = 12;
        NumHeads = 12;
        PaddingTokenId = 1;
        LayerNormEpsilon = 1e-5;
        LearningRate = 2e-5;
        TextBackbone = "roberta-base";
    }

    /// <summary>
    /// The text model whose vocabulary the text stream reads: <c>roberta-base</c> (default) for English, or
    /// <c>infoxlm-base</c> / <c>xlm-roberta-base</c> for many languages.
    /// </summary>
    /// <remarks>Setting it also sets <see cref="DocumentNeuralNetworkOptions.VocabSize"/>; set that afterwards for another
    /// vocabulary of the same kind.</remarks>
    /// <exception cref="ArgumentException">The name is not one of these.</exception>
    public string TextBackbone
    {
        get => _textBackbone;
        set
        {
            VocabSize = value switch
            {
                "roberta-base" => 50265,
                "infoxlm-base" or "xlm-roberta-base" => 250002,
                _ => throw new ArgumentException($"Unknown text backbone '{value}': use roberta-base, infoxlm-base or xlm-roberta-base.", nameof(value)),
            };
            _textBackbone = value;
        }
    }

    /// <summary>How many times narrower the layout stream is than the text stream (default 4).</summary>
    public int ChannelShrinkRatio { get; set; } = 4;

    /// <summary>Width of each embedding of a box's left, top, right and bottom (default: a sixth of the hidden width, 128 in
    /// Base).</summary>
    public int CoordinateSize { get => _coordinateSize ?? (HiddenDim + 3) / 6; set => _coordinateSize = value; }

    /// <summary>Width of the embeddings of a box's height and width (default: half of what the coordinates leave, 128 in Base).</summary>
    public int ShapeSize { get => _shapeSize ?? (HiddenDim - (4 * CoordinateSize)) / 2; set => _shapeSize = value; }

    /// <summary>Throws if a value does not describe a network.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or sizes contradict each other.</exception>
    public void Validate()
    {
        Require(ChannelShrinkRatio, nameof(ChannelShrinkRatio));
        Require(CoordinateSize, nameof(CoordinateSize));
        Require(ShapeSize, nameof(ShapeSize));
        ValidateLayout();
    }

    private protected override int ReservedPositions => PaddingTokenId + 1;
}
