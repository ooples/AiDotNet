using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.PhysicsInformed.Options;

/// <summary>
/// Configuration options for the Multi-Scale PINN model.
/// </summary>
public class MultiScalePINNOptions : PhysicsInformedOptions
{

    /// <summary>
    /// Gets or sets num collocation points per scale. Default: <c>5000</c>.
    /// </summary>
    public int NumCollocationPointsPerScale { get; set; } = 5000;

    /// <summary>
    /// Gets or sets whether the scales' loss weights are rebalanced during training, so that no scale dominates.
    /// Default: <c>true</c>. Applies when all scales are trained together and no weights are given.
    /// </summary>
    [PaperDefault(true, Source = "Weng and Zhou 2022, Abstract: an adaptive weight is assigned to each loss term")]
    public bool UseAdaptiveScaleWeighting { get; set; } = true;

    /// <summary>
    /// Gets or sets whether the scales are added one after another, from coarse to fine. Default: <c>false</c>, which
    /// trains them together.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Learning the rough shape first and the details afterwards can be more stable. This is
    /// also called curriculum learning.</para>
    /// </remarks>
    public bool UseSequentialScaleTraining { get; set; } = false;

    /// <summary>
    /// Gets or sets how many epochs run before the next finer scale is added, with
    /// <see cref="UseSequentialScaleTraining"/>. Default: <c>100</c>. The remaining epochs train all scales together.
    /// </summary>
    /// <remarks>When there are too few epochs for that, every scale gets an equal share of them.</remarks>
    public int ScalePretrainingEpochs { get; set; } = 100;

    /// <summary>
    /// Gets or sets the weight of the loss that ties neighbouring scales together. Default: <c>1</c>; <c>0</c> turns it
    /// off.
    /// </summary>
    public double CouplingWeight { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets one loss weight per scale, from coarse to fine. Default: <c>null</c>, which uses the equation's own.
    /// Given weights stay as they are: <see cref="UseAdaptiveScaleWeighting"/> does not change them.
    /// </summary>
    public double[]? ManualScaleWeights { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    public void Validate()
    {
        Require(NumCollocationPointsPerScale, nameof(NumCollocationPointsPerScale));
        if (ScalePretrainingEpochs < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(ScalePretrainingEpochs), ScalePretrainingEpochs, "Must not be negative.");
        }

        if (!IsWeight(CouplingWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(CouplingWeight), CouplingWeight, "Must be finite and not negative.");
        }

        if (ManualScaleWeights is { } weights && !weights.All(IsWeight))
        {
            throw new ArgumentOutOfRangeException(nameof(ManualScaleWeights), "Every weight must be finite and not negative.");
        }
    }

    private static bool IsWeight(double value) => value >= 0.0 && !double.IsInfinity(value);
}
