using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the Word2Vec model.
/// </summary>
public class Word2VecOptions : EmbeddingModelOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public Word2VecOptions()
    {
        VocabSize = 10000;
        EmbeddingDimension = 100;
        MaxSequenceLength = 512;
        MaxGradNorm = 1.0;
    }

    /// <summary>
    /// Gets or sets the largest distance between a word and its context (5 by default).
    /// </summary>
    [PaperDefault(5, Source = "Mikolov et al. 2013, Sec. 4: context size 5")]
    public int WindowSize { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether each window's size is drawn between 1 and <see cref="WindowSize"/>, so near words count more
    /// (true by default).
    /// </summary>
    public bool UseDynamicWindow { get; set; } = true;

    /// <summary>
    /// Gets or sets skip-gram (default) or CBOW.
    /// </summary>
    public Word2VecType Type { get; set; } = Word2VecType.SkipGram;

    /// <summary>
    /// Gets or sets how many random words each prediction is compared with (5 by default); 0 turns negative sampling off.
    /// </summary>
    [PaperDefault(5, Source = "Mikolov et al. 2013, Sec. 2.2: 5 to 20 noise words for small training sets")]
    public int NegativeSamples { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether hierarchical softmax is trained as well, or instead when <see cref="NegativeSamples"/> is 0
    /// (false by default).
    /// </summary>
    public bool UseHierarchicalSoftmax { get; set; }

    /// <summary>
    /// Gets or sets the share of the corpus above which a word is skipped at random; 0 keeps every word.
    /// The default 1e-3 is the official program's.
    /// </summary>
    public double SubsamplingThreshold { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets how often training goes over the corpus (5 by default).
    /// </summary>
    public int Epochs { get; set; } = 5;

    /// <summary>
    /// Gets or sets the learning rate at the start; it falls linearly to nearly 0. Null (default) takes the official
    /// program's: 0.025 for skip-gram, 0.05 for CBOW.
    /// </summary>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Gets or sets the id that fills up short sentences. It is left out of training. Null (default) when every id is a word.
    /// </summary>
    public int? PadTokenId { get; set; }

    /// <summary>
    /// Gets or sets the seed of the training's random choices; null takes the architecture's seed, or a new one each time.
    /// </summary>
    public int? Seed { get; set; }

    /// <summary>
    /// Throws if a value is out of range.
    /// </summary>
    /// <exception cref="ArgumentException">A value is out of range.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(WindowSize, nameof(WindowSize));
        Require(Epochs, nameof(Epochs));
        if (NegativeSamples < 0)
            throw new ArgumentException($"{nameof(NegativeSamples)} is {NegativeSamples}, but it cannot be negative.");
        if (NegativeSamples == 0 && !UseHierarchicalSoftmax)
            throw new ArgumentException($"Set {nameof(NegativeSamples)} above 0 or turn on {nameof(UseHierarchicalSoftmax)}: the model needs one of them to train.");
        if (!(SubsamplingThreshold >= 0) || double.IsInfinity(SubsamplingThreshold))
            throw new ArgumentException($"{nameof(SubsamplingThreshold)} is {SubsamplingThreshold}, but it must be 0 or a positive number.");
        if (LearningRate is { } rate) Require(rate, nameof(LearningRate));
    }
}
