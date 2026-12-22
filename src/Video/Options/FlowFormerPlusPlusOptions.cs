using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the FlowFormer++ model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the FlowFormer++ model for enhanced transformer optical flow estimation.
/// Default values follow the original paper recommendations.</para>
/// </remarks>
public class FlowFormerPlusPlusOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="FlowFormerPlusPlusOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The published FlowFormer++ values (FlyingThings configuration): decoder hidden width 128, cost
    /// encoder depth 3 (<c>NumLayers</c>) and 12 decoder refinements.
    /// </para>
    /// </remarks>
    public FlowFormerPlusPlusOptions()
    {
        NumFeatures = 128;
        NumLayers = 3;
        NumIterations = 12;
    }


    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
    }
}
