using AiDotNet.Document.LayoutAware;
using AiDotNet.Attributes;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes, task and training settings of <see cref="LayoutLMv3{T}"/>. The defaults are LayoutLMv3-Base fine-tuned on FUNSD.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="LayoutDocumentOptions.Task"/>, the number of classes and
/// <see cref="LayoutDocumentOptions.PretrainedModelPath"/> need a value. Microsoft's published checkpoints are under CC BY-NC-SA 4.0, which rules out
/// commercial use.</para>
/// </remarks>
[PaperDefault(nameof(NumLayers), 12, Source = "Huang et al. 2022, Sec. 3.1: LayoutLMv3-Base has 12 layers")]
[PaperDefault(nameof(NumHeads), 12, Source = "Huang et al. 2022, Sec. 3.1: 12-head self-attention")]
[PaperDefault(nameof(HiddenDim), 768, Source = "Huang et al. 2022, Sec. 3.1: hidden size D = 768")]
[PaperDefault(nameof(IntermediateDim), 3072, Source = "Huang et al. 2022, Sec. 3.1: 3,072 intermediate size")]
[PaperDefault(nameof(MaxSequenceLength), 512, Source = "Huang et al. 2022, Sec. 3.1: maximum sequence length L = 512")]
[PaperDefault(nameof(ImageSize), 224, Source = "Huang et al. 2022, Sec. 3.1: C x H x W = 3 x 224 x 224")]
[PaperDefault(nameof(PatchSize), 16, Source = "Huang et al. 2022, Sec. 3.1: P = 16")]
[PaperDefault(nameof(LearningRate), 1e-5, Source = "Huang et al. 2022, Sec. 3.3: fine-tuned on FUNSD with a learning rate of 1e-5")]
public class LayoutLMv3Options : LayoutDocumentOptions
{
    private int? _coordinateSize;
    private int? _shapeSize;

    /// <summary>Creates the options of LayoutLMv3-Base with FUNSD's seven classes.</summary>
    public LayoutLMv3Options()
    {
        NumClasses = 7;
        ImageSize = 224;
        MaxSequenceLength = 512;
        HiddenDim = 768;
        NumLayers = 12;
        NumHeads = 12;
        VocabSize = 50265;
        PatchSize = 16;
        PaddingTokenId = 1;
        LayerNormEpsilon = 1e-5;
        LearningRate = 1e-5;   // The paper's for FUNSD.
    }

    /// <summary>Width of each embedding of a box's left, top, right and bottom (default: a sixth of the hidden width, 128 in Base and
    /// 171 in Large).</summary>
    public int CoordinateSize { get => _coordinateSize ?? (HiddenDim + 3) / 6; set => _coordinateSize = value; }

    /// <summary>Width of the embeddings of a box's height and width (default: half of what the coordinates leave, 128 in Base and 170
    /// in Large).</summary>
    public int ShapeSize { get => _shapeSize ?? (HiddenDim - (4 * CoordinateSize)) / 2; set => _shapeSize = value; }

    /// <summary>Buckets that relative token positions share (default 32).</summary>
    public int RelativePositionBuckets { get; set; } = 32;

    /// <summary>Distance from which relative positions share the last bucket (default 128).</summary>
    public int MaxRelativePosition { get; set; } = 128;

    /// <summary>Buckets that relative box coordinates share (default 64).</summary>
    public int RelativeBoxBuckets { get; set; } = 64;

    /// <summary>Distance from which relative box coordinates share the last bucket (default 256).</summary>
    public int MaxRelativeBoxDistance { get; set; } = 256;

    /// <summary>Whether training changes the scores of relative positions and boxes (default false: Hugging Face's code keeps them as
    /// loaded).</summary>
    /// <remarks>Set it when training from random weights, where fixed scores are random too.</remarks>
    public bool TrainAttentionBias { get; set; }

    /// <summary>Whether the token classifier has a hidden tanh layer. Null (default) follows the official rule: from 10 classes on. The
    /// other tasks always have it.</summary>
    public bool? TwoLayerTokenHead { get; set; }

    private protected override int ReservedPositions => PaddingTokenId + 1;

    internal bool UsesTwoLayerHead => TwoLayerTokenHead ?? NumClasses >= 10;

    /// <summary>Throws if a value does not describe a network.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or sizes contradict each other.</exception>
    public void Validate()
    {
        Require(ImageSize, nameof(ImageSize));
        Require(PatchSize, nameof(PatchSize));
        Require(CoordinateSize, nameof(CoordinateSize));
        Require(ShapeSize, nameof(ShapeSize));
        ValidateLayout();
    }
}
