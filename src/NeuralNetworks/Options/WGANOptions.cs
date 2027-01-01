using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the WGAN neural network.
/// </summary>
[PaperDefault(nameof(CriticIterations), 5, Source = "Arjovsky et al. 2017, Algorithm 1: default n_critic = 5")]
[PaperDefault(nameof(InitialLearningRate), 0.00005, Source = "Arjovsky et al. 2017, Algorithm 1 uses the same RMSProp rate 0.00005 for both networks.")]
[PaperDefault(nameof(WeightClipValue), 0.01, Source = "Arjovsky et al. 2017, Algorithm 1 clips critic weights to [-c,c] with c = 0.01.")]
[PaperDefault(nameof(MaxGradNorm), 0.0, Source = "Arjovsky et al. 2017, Algorithm 1 applies RMSProp to the gradients and clips only critic weights. Zero disables the optional gradient norm cap here.")]
public class WGANOptions : GanOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="WGANOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    public WGANOptions()
    {
        InitialLearningRate = 0.00005;
        MaxGradNorm = 0.0;
        WeightClipValue = 0.01;
        CriticIterations = 5;
    }


    /// <summary>
    /// Bounds the absolute value of every critic parameter after each critic update.
    /// The generator weights are unrestricted. A positive <see cref="ModelHyperparameterOptions.MaxGradNorm"/>
    /// independently limits the gradient norm of each network before its own update.
    /// </summary>
    public double WeightClipValue { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        // These values come from the model's constructor arguments and architectures, not these options.
        ValidateCore(requireLatentSize: false, requireChannels: false);
        if (double.IsNaN(WeightClipValue) || double.IsInfinity(WeightClipValue) || WeightClipValue <= 0)
            throw new ArgumentOutOfRangeException(nameof(WeightClipValue), WeightClipValue, "Weight clip value must be finite and positive.");
        if (CriticIterations <= 0)
            throw new ArgumentOutOfRangeException(nameof(CriticIterations), CriticIterations, "Critic iterations must be positive.");
    }
}
