using AiDotNet.Attributes;
using AiDotNet.Document.LayoutAware;

namespace AiDotNet.Document.Options;

/// <summary>
/// Sizes, task and training settings of <see cref="LayoutLM{T}"/>. The defaults are the published
/// <c>layoutlm-base-uncased</c> (MIT licence) with FUNSD's seven classes.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Usually only <see cref="LayoutDocumentOptions.Task"/>, the number of classes and
/// <see cref="LayoutDocumentOptions.PretrainedModelPath"/> need a value.</para>
/// </remarks>
[PaperDefault(nameof(NumLayers), 12, Source = "Xu et al. 2020, Sec. 3.4: a 12-layer Transformer")]
[PaperDefault(nameof(HiddenDim), 768, Source = "Xu et al. 2020, Sec. 3.4: 768 hidden sizes")]
[PaperDefault(nameof(NumHeads), 12, Source = "Xu et al. 2020, Sec. 3.4: 12 attention heads")]
[PaperDefault(nameof(LearningRate), 5e-5, Source = "Xu et al. 2020, Sec. 3.5, Form Understanding: a learning rate of 5e-5")]
public class LayoutLMOptions : LayoutDocumentOptions
{
    /// <summary>Creates the options of layoutlm-base-uncased.</summary>
    public LayoutLMOptions()
    {
        NumClasses = 7;
        MaxSequenceLength = 512;
        HiddenDim = 768;
        NumLayers = 12;
        NumHeads = 12;
        VocabSize = 30522;
        PaddingTokenId = 0;
        LayerNormEpsilon = 1e-12;
        LearningRate = 5e-5;
    }

    /// <summary>Rows of the segment table (default 2, BERT's). Every token is in segment 0, as in the official code.</summary>
    public int TypeVocabSize { get; set; } = 2;

    /// <summary>Throws if a value does not describe a network.</summary>
    /// <exception cref="ArgumentException">A size is not positive, or sizes contradict each other.</exception>
    public void Validate()
    {
        Require(TypeVocabSize, nameof(TypeVocabSize));
        ValidateLayout();
    }
}
