using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>What the convolutional image classifiers have in common: published weights and their training recipe.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> Every setting has the published value, so you only change what you want to differ. To start
/// from a trained network instead of random weights, set <see cref="WeightsFile"/>.</para>
/// </remarks>
public abstract class ImageClassifierOptions : ModelHyperparameterOptions
{
    /// <summary>Creates the published settings.</summary>
    protected ImageClassifierOptions()
    {
        // The published training code clips no gradients.
        MaxGradNorm = 0;
    }

    /// <summary>Copies every setting.</summary>
    /// <param name="other">The settings to copy.</param>
    protected ImageClassifierOptions(ImageClassifierOptions other)
        : base(other)
    {
        WeightsFile = other.WeightsFile;
        LoadClassifier = other.LoadClassifier;
        LabelSmoothing = other.LabelSmoothing;
    }

    /// <summary>A checkpoint in torchvision's format (<c>.pth</c>, <c>.pt</c> or <c>.safetensors</c>) to load the weights
    /// from; null starts from random weights.</summary>
    /// <remarks>The network must have the checkpoint's variant and width; its shapes are checked. The file is read once,
    /// when the network is built: a saved network carries its own weights.</remarks>
    public string? WeightsFile { get; set; }

    /// <summary>Whether <see cref="WeightsFile"/> also gives the final layer. Turn it off to train the network on your own
    /// classes: that layer then starts from random weights. True by default.</summary>
    public bool LoadClassifier { get; set; } = true;

    /// <summary>The share of each training target that is spread evenly over all classes. It applies to the default loss
    /// only; a loss you pass in gets the targets as they are.</summary>
    public double LabelSmoothing { get; set; }

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    public virtual void Validate()
    {
        if (WeightsFile is not null && string.IsNullOrWhiteSpace(WeightsFile))
            throw new ArgumentException("WeightsFile must be a path, or null for random weights.", nameof(WeightsFile));
        if (!(LabelSmoothing >= 0 && LabelSmoothing < 1))
            throw new ArgumentOutOfRangeException(nameof(LabelSmoothing), LabelSmoothing, "Label smoothing must be at least 0 and below 1.");
    }

    private protected static void ValidateRate(double rate, string name)
    {
        if (!(rate >= 0 && rate < 1)) throw new ArgumentOutOfRangeException(name, rate, "A dropout rate must be at least 0 and below 1.");
    }
}
