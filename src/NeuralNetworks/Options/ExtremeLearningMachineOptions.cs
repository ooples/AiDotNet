using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the ExtremeLearningMachine.
/// </summary>
public class ExtremeLearningMachineOptions : NeuralNetworkOptions
{
    /// <summary>
    /// Gets or sets the ridge strength of the output layer's least-squares fit. Default: <c>0</c>.
    /// </summary>
    /// <remarks>
    /// <para>Zero solves with the Moore-Penrose pseudoinverse, as in Huang et al. 2006. A positive value is the regularized
    /// form of Huang et al. 2012. Releases up to 0.237.1 always used 0.01; models they saved keep it when trained again.</para>
    /// <para><b>For Beginners:</b> A larger value keeps the learned weights smaller, which helps with noisy data.</para>
    /// </remarks>
    public double Regularization { get; set; };

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        if (!(Regularization >= 0) || double.IsInfinity(Regularization))
            throw new ArgumentOutOfRangeException(nameof(Regularization), Regularization, "Regularization must be a finite number of at least 0.");
    }
}
