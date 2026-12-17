using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GloVe model.
/// </summary>
public class GloVeOptions : EmbeddingModelOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="GloVeOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// Carried over unchanged. Whether each matches the published paper is verified, and
    /// corrected where it does not, in a later phase of issue #2090.
    /// </para>
    /// </remarks>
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
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        Require(WindowSize, nameof(WindowSize));
        Require(XMax, nameof(XMax));
        Require(Alpha, nameof(Alpha));
    }
}
