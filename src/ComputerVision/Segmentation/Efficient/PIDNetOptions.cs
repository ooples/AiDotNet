using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Efficient;

/// <summary>
/// Configuration options for PIDNet real-time segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the PIDNet model. Default values follow the original paper settings.</para>
/// </remarks>
public class PIDNetOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public PIDNetOptions()
    {
        NumClasses = 19;
        DropRate = 0.1;
        ModelSize = PIDNetModelSize.Small;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public PIDNetOptions(PIDNetOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>PIDNetModelSize.Small</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most of these models were published in several sizes that
    /// trade accuracy against speed and memory. Picking a variant selects the widths and
    /// depths the paper reports for it; it is not a hint, it changes the network that gets
    /// built.
    /// </para>
    /// <para>
    /// Declared here rather than on <see cref="SegmentationModelOptions"/> because each
    /// model names its own variants with its own enum, so there is no shared type to
    /// declare.
    /// </para>
    /// </remarks>
    public PIDNetModelSize ModelSize { get; set; }

    /// <inheritdoc/>
    /// <remarks>PIDNet's objective is computed on class labels (Cityscapes ignores label 255).</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1).
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        RequireSoftmaxClasses();
    }
}
