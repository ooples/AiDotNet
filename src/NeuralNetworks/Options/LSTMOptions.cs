using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the LSTMNeuralNetwork.
/// </summary>
public class LSTMOptions : ModelHyperparameterOptions
{
    /// <summary>
    /// Gets or sets learning rate. Default: <c>0.001</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How big a step the model takes when it corrects itself.</para>
    /// </remarks>
    public double LearningRate { get; set; } = 0.001;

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
    /// Gets or sets the share of values dropped between recurrent layers during training. Default: <c>0</c>.
    /// </summary>
    /// <remarks>
    /// <para>The last recurrent layer has none after it, as in PyTorch.</para>
    /// </remarks>
    public double DropoutRate { get; set; }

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
