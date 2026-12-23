using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the SKFlow model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SKFlow model for selective kernel optical flow estimation.
/// Default values follow the original paper recommendations.</para>
/// </remarks>
public class SKFlowOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="SKFlowOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The published decoder's values: hidden and context width 128 and 12 refinements.
    /// <c>NumLayers</c> is not read by the architecture.
    /// </para>
    /// </remarks>
    public SKFlowOptions()
    {
        NumFeatures = 128;
        NumLayers = 8;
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
