namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="LSTMNeuralNetwork{T}"/>.
/// </summary>
/// <remarks>The network's own optimizer is Adam, with a learning rate of 0.001 unless set here.</remarks>
public class LSTMOptions : RecurrentNetworkOptions
{
    /// <summary>Creates the settings with their defaults.</summary>
    public LSTMOptions()
    {
    }

    /// <summary>Copies another instance's settings.</summary>
    /// <param name="other">The settings to copy.</param>
    public LSTMOptions(LSTMOptions other) : base(other)
    {
    }
}
