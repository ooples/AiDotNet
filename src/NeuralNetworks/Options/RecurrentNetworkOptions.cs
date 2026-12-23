using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Settings shared by <see cref="LSTMNeuralNetwork{T}"/> and <see cref="GRUNeuralNetwork{T}"/>. They describe the default
/// layers; a network built from <c>NeuralNetworkArchitecture.Layers</c> uses those layers as they are.
/// </summary>
public abstract class RecurrentNetworkOptions : ModelHyperparameterOptions
{
    /// <summary>Creates the settings with their defaults.</summary>
    protected RecurrentNetworkOptions()
    {
    }

    /// <summary>Copies another instance's settings.</summary>
    /// <param name="other">The settings to copy.</param>
    protected RecurrentNetworkOptions(RecurrentNetworkOptions other) : base(other)
    {
        HiddenSizes = (int[]?)other.HiddenSizes?.Clone();
        Bidirectional = other.Bidirectional;
        DropoutRate = other.DropoutRate;
        ReturnSequences = other.ReturnSequences;
        LearningRate = other.LearningRate;
    }

    /// <summary>
    /// Gets or sets the number of units of each recurrent layer, first layer first. Default: <c>null</c>, which chooses
    /// them from the architecture's complexity and sizes.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More units remember more. <c>[128, 64]</c> stacks two layers: the first has 128 units
    /// and the second, which reads the first one's output, has 64.</para>
    /// </remarks>
    public int[]? HiddenSizes { get; set; }

    /// <summary>
    /// Gets or sets whether each layer also reads the sequence backwards. Default: <c>false</c>, as in
    /// <c>torch.nn.LSTM</c> and <c>torch.nn.GRU</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Reading in both directions helps when the whole sequence is known, for example when
    /// labelling words. Leave it off when predicting what comes next. Each direction has the full number of units, and
    /// their outputs are placed side by side.</para>
    /// </remarks>
    public bool Bidirectional { get; set; }

    /// <summary>
    /// Gets or sets the dropout rate between stacked recurrent layers. Default: <c>0</c>, as in <c>torch.nn.LSTM</c> and
    /// <c>torch.nn.GRU</c>. The last layer's output is not dropped, so a network with one recurrent layer has no dropout.
    /// </summary>
    public double DropoutRate { get; set; }

    /// <summary>
    /// Gets or sets whether the network gives one output per step (<c>true</c>) or one for the whole sequence
    /// (<c>false</c>). Default: <c>null</c>, which gives one per step when the architecture asks for full sequences or its
    /// task is sequence-to-sequence, text generation, translation, token classification or speech recognition.
    /// </summary>
    public bool? ReturnSequences { get; set; }

    /// <summary>
    /// Gets or sets the learning rate of the network's own optimizer. Default: <c>null</c>, which uses that optimizer's
    /// published rate. An optimizer passed to the network keeps its own rate.
    /// </summary>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public virtual void Validate()
    {
        if (HiddenSizes is { } sizes)
        {
            if (sizes.Length == 0)
                throw new ArgumentException($"{GetType().Name}.{nameof(HiddenSizes)} is empty. Give at least one layer, or null for the default.", OptionsParameterName);
            foreach (int size in sizes) Require(size, nameof(HiddenSizes));
        }

        RequireDecayCoefficient(DropoutRate, nameof(DropoutRate));
        RequireNonNegative(MaxGradNorm, nameof(MaxGradNorm));
        if (LearningRate is { } rate) Require(rate, nameof(LearningRate));
    }
}
