using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the GRUNeuralNetwork.
/// </summary>
public class GRUOptions : ModelHyperparameterOptions, AiDotNet.Models.ISavedOptionsUpgrade, AiDotNet.Models.IPendingOptionsMigration
{
    private const string PaperOptimizerKey = "TrainsWithPaperOptimizer";

    /// <summary>
    /// Whether the network comes from a file of a release whose default optimizer was Adam in its AMSGrad form. Such a network trains on with it.
    /// </summary>
    internal bool TrainsWithOlderOptimizer { get; private set; }

    string? AiDotNet.Models.IPendingOptionsMigration.PendingMigrationKey => TrainsWithOlderOptimizer ? null : PaperOptimizerKey;

    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        if (savedNames is null) throw new ArgumentNullException(nameof(savedNames));
        TrainsWithOlderOptimizer = !savedNames.Contains(PaperOptimizerKey);
    }

    /// <summary>Creates the options with their defaults.</summary>
    /// <remarks>
    /// Gradients are not clipped by default, as in other libraries. Set <see cref="ModelHyperparameterOptions.MaxGradNorm"/> to a
    /// positive value to clip them.
    /// </remarks>
    public GRUOptions()
    {
        MaxGradNorm = 0;
    }

    /// <summary>
    /// Gets or sets the factor on every step of the default optimizer. Default: <c>1</c>, Adadelta's own step
    /// (Zeiler 2012), which Cho et al. (2014) train with.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes when it corrects itself.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the width of every recurrent layer in the default stack. Null derives it from the input size and
    /// the architecture's complexity.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// <para><b>For Beginners:</b> How many numbers the network keeps as its memory of the sequence so far.</para>
    /// </remarks>
    public int? HiddenSize { get; set; }

    /// <summary>
    /// Gets or sets how many recurrent layers the default stack has. Null derives it from the architecture's complexity.
    /// </summary>
    /// <remarks>
    /// <para>Used only when the architecture supplies no layers of its own.</para>
    /// </remarks>
    public int? NumLayers { get; set; }

    /// <summary>
    /// Gets or sets the share of values dropped between recurrent layers during training. Default: <c>0</c>;
    /// Cho et al. (2014) use no dropout.
    /// </summary>
    /// <remarks>
    /// <para>Each recurrent layer, the last one included, is followed by dropout.</para>
    /// </remarks>
    public double DropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether the first layer adds the two directions, each at the full hidden width. Null does so
    /// for sequence classification and sequence-to-sequence tasks unless the architecture's complexity is simple.
    /// </summary>
    public bool? Bidirectional { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        Require(LearningRate, nameof(LearningRate));
        if (HiddenSize is int hidden) Require(hidden, nameof(HiddenSize));
        if (NumLayers is int layers) Require(layers, nameof(NumLayers));
        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
    }
}
