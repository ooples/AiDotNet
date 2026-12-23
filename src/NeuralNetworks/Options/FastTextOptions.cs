using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the FastText model.
/// </summary>
public class FastTextOptions : EmbeddingModelOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public FastTextOptions()
    {
        VocabSize = 10000;
        BucketSize = 2000000;
        MinNgramLength = 3;
        MaxNgramLength = 6;
        EmbeddingDimension = 100;
        MaxSequenceLength = 512;
        MaxGradNorm = 1.0;
    }

    /// <summary>
    /// Gets or sets how many hash buckets the character n-grams share (2,000,000 by default).
    /// </summary>
    [PaperDefault(2000000, Source = "Bojanowski et al. 2017, Sec. 3.2: K = 2 * 10^6")]
    public int BucketSize { get; set; }

    /// <summary>
    /// Gets or sets the shortest character n-gram a word is split into.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Bojanowski et al. 2017 (section 3.2) extract every n-gram with 3 &lt;= n &lt;= 6 from the word
    /// wrapped in the boundary symbols &lt; and &gt;. The default is that paper's 3.
    /// </para>
    /// <para><b>For Beginners:</b> FastText understands a word partly through its pieces, so "where"
    /// also contributes "&lt;wh", "whe", "her" and so on. This is the length of the shortest piece.</para>
    /// </remarks>
    [PaperDefault(3, Source = "Bojanowski et al. 2017, Sec. 3.2: all n-grams for 3 <= n <= 6")]
    public int MinNgramLength { get; set; }

    /// <summary>
    /// Gets or sets the longest character n-gram a word is split into; 0 turns subwords off.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The default is the paper's 6. As in the reference implementation (its <c>maxn</c> setting),
    /// 0 disables subwords, leaving a plain word-embedding model.
    /// </para>
    /// </remarks>
    [PaperDefault(6, Source = "Bojanowski et al. 2017, Sec. 3.2: all n-grams for 3 <= n <= 6")]
    public int MaxNgramLength { get; set; }

    /// <summary>
    /// Gets or sets the largest distance between a word and its context (5 by default).
    /// </summary>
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
    public int NegativeSamples { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether hierarchical softmax is trained as well, or instead when <see cref="NegativeSamples"/> is 0
    /// (false by default).
    /// </summary>
    public bool UseHierarchicalSoftmax { get; set; }

    /// <summary>
    /// Gets or sets the share of the corpus above which a word is skipped at random; 0 keeps every word.
    /// The default 1e-4 is the paper's (Sec. 4.3).
    /// </summary>
    public double SubsamplingThreshold { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets how often training goes over the corpus (5 by default).
    /// </summary>
    public int Epochs { get; set; } = 5;

    /// <summary>
    /// Gets or sets the learning rate at the start; it falls linearly to nearly 0 (0.05 by default).
    /// </summary>
    [PaperDefault(0.05, Source = "Bojanowski et al. 2017, Sec. 4.3: step size 0.05")]
    public double LearningRate { get; set; } = 0.05;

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
        if (MaxNgramLength != 0 && (MinNgramLength < 1 || MaxNgramLength < MinNgramLength))
        {
            throw new ArgumentException(
                $"FastText n-gram lengths must satisfy 1 <= MinNgramLength <= MaxNgramLength, or MaxNgramLength = 0 to " +
                $"turn subwords off; got MinNgramLength={MinNgramLength}, MaxNgramLength={MaxNgramLength}.");
        }
        if (MaxNgramLength != 0) Require(BucketSize, nameof(BucketSize));
        Require(WindowSize, nameof(WindowSize));
        Require(Epochs, nameof(Epochs));
        if (NegativeSamples < 0)
            throw new ArgumentException($"{nameof(NegativeSamples)} is {NegativeSamples}, but it cannot be negative.");
        if (NegativeSamples == 0 && !UseHierarchicalSoftmax)
            throw new ArgumentException($"Set {nameof(NegativeSamples)} above 0 or turn on {nameof(UseHierarchicalSoftmax)}: the model needs one of them to train.");
        if (!(SubsamplingThreshold >= 0) || double.IsInfinity(SubsamplingThreshold))
            throw new ArgumentException($"{nameof(SubsamplingThreshold)} is {SubsamplingThreshold}, but it must be 0 or a positive number.");
        Require(LearningRate, nameof(LearningRate));
    }
}
