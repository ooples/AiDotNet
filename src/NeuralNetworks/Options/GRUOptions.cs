using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="GRUNeuralNetwork{T}"/>.
/// </summary>
/// <remarks>
/// The network's own optimizer is Adadelta with the values of Cho et al. 2014, and its published learning rate is 1.
/// </remarks>
public class GRUOptions : RecurrentNetworkOptions
{
    /// <summary>Creates the settings with their defaults.</summary>
    public GRUOptions()
    {
        // The library's own value: the paper names no clipping norm.
        MaxGradNorm = 0.5;
    }

    /// <summary>Copies another instance's settings.</summary>
    /// <param name="other">The settings to copy.</param>
    public GRUOptions(GRUOptions other) : base(other)
    {
        Rho = other.Rho;
        Epsilon = other.Epsilon;
    }

    /// <summary>
    /// Gets or sets how much of its running averages the network's own Adadelta optimizer keeps per step.
    /// Default: <c>0.95</c>.
    /// </summary>
    [PaperDefault(0.95, Source = "Cho et al. 2014, Sec. 4: Adadelta with epsilon 1e-6 and rho 0.95")]
    public double Rho { get; set; } = 0.95;

    /// <summary>
    /// Gets or sets the constant inside the square roots of the network's own Adadelta optimizer. Default: <c>1e-6</c>.
    /// </summary>
    [PaperDefault(1e-6, Source = "Cho et al. 2014, Sec. 4: Adadelta with epsilon 1e-6 and rho 0.95")]
    public double Epsilon { get; set; } = 1e-6;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        RequireDecayCoefficient(Rho, nameof(Rho));
        Require(Epsilon, nameof(Epsilon));
    }
}
