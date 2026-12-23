using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the SEA-RAFT model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SEA-RAFT model for scale-equivariant optical flow estimation.
/// Default values follow the original paper recommendations.</para>
/// </remarks>
public class SEARAFTOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="SEARAFTOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The published SEA-RAFT (S) values: width 128, two ConvNeXt refinement blocks and four refinements.
    /// </para>
    /// </remarks>
    public SEARAFTOptions()
    {
        NumFeatures = 128;
        NumLayers = 2;
        NumIterations = 4;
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
