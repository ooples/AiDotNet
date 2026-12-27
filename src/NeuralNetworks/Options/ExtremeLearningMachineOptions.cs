using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the ExtremeLearningMachine.
/// </summary>
public class ExtremeLearningMachineOptions : NeuralNetworkOptions
{
    /// <summary>
    /// Gets or sets the ridge strength of the output layer's least-squares fit. Default: <c>0.01</c>.
    /// </summary>
    /// <remarks>
    /// <para>A positive value solves the regularized ELM normal equations <c>(H'H + λI)β = H'T</c> of Huang et al. (2012),
    /// which prevents ill-conditioned pseudoinverse blow-up on small tables where the row count is near or below the hidden
    /// layer width. Set to <c>0</c> for the unregularized Moore-Penrose pseudoinverse of Huang et al. (2006).</para>
    /// <para><b>For Beginners:</b> A larger value keeps the learned weights smaller, which helps with noisy or small tables.</para>
    /// </remarks>
    public double Regularization { get; set; } = 0.01;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        if (!(Regularization >= 0) || double.IsInfinity(Regularization))
            throw new ArgumentOutOfRangeException(nameof(Regularization), Regularization, "Regularization must be a finite number of at least 0.");
    }
}
