using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GloVe model.
/// </summary>
public class GloVeOptions : EmbeddingModelOptions
{
    /// <summary>
    /// Creates options with the model's defaults.
    /// </summary>
    public GloVeOptions()
    {
        VocabSize = 10000;
        EmbeddingDimension = 100;
        MaxSequenceLength = 512;
        MaxGradNorm = 1.0;
    }

    /// <summary>
    /// Gets or sets how many words on each side of a word are counted as its co-occurring context (10 by default, the
    /// symmetric 10-word window of Pennington et al. 2014, Sec. 4.2). A pair <c>d</c> words apart adds <c>1/d</c> to
    /// the co-occurrence count, as in the Stanford <c>cooccur</c> tool.
    /// </summary>
    [PaperDefault(10, Source = "Pennington et al. 2014, Sec. 4.2: a context window of ten words to the left and ten words to the right, with decreasing weighting 1/d")]
    public int WindowSize { get; set; } = 10;

    /// <summary>
    /// Gets or sets the count <c>x_max</c> at which the weighting <c>f(x) = (x / x_max)^alpha</c> saturates at 1
    /// (100 by default, Pennington et al. 2014, Eq. 9).
    /// </summary>
    [PaperDefault(100.0, Source = "Pennington et al. 2014, Sec. 4.2: x_max = 100 for all experiments")]
    public double XMax { get; set; } = 100.0;

    /// <summary>
    /// Gets or sets the exponent <c>alpha</c> of the weighting <c>f(x) = (x / x_max)^alpha</c> (0.75 by default,
    /// Pennington et al. 2014, Eq. 9).
    /// </summary>
    [PaperDefault(0.75, Source = "Pennington et al. 2014, Sec. 3 and 4.2: alpha = 3/4 for all experiments")]
    public double Alpha { get; set; } = 0.75;

    /// <summary>
    /// Gets or sets whether the words on both sides are counted (true by default) or only those to the left.
    /// </summary>
    public bool Symmetric { get; set; } = true;

    /// <summary>
    /// Gets or sets how often training goes over the counts. The default is the paper's 50 for vectors of fewer than 300
    /// values; it uses 100 for larger ones.
    /// </summary>
    [PaperDefault(50, Source = "Pennington et al. 2014, Sec. 4.2: 50 iterations for vectors smaller than 300 dimensions, and 100 iterations otherwise")]
    public int Epochs { get; set; } = 50;

    /// <summary>
    /// Gets or sets the learning rate of AdaGrad (0.05 by default).
    /// </summary>
    [PaperDefault(0.05, Source = "Pennington et al. 2014, Sec. 4.2: AdaGrad with initial learning rate of 0.05")]
    public double LearningRate { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the largest size of one gradient value (100 by default, as in the official program).
    /// </summary>
    public double GradientClipValue { get; set; } = 100;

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
        Require(XMax, nameof(XMax));
        Require(Alpha, nameof(Alpha));
        Require(Epochs, nameof(Epochs));
        Require(LearningRate, nameof(LearningRate));
        Require(GradientClipValue, nameof(GradientClipValue));
    }
}
