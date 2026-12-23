using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the NeuFlow V2 model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the NeuFlow V2 model for lightweight real-time optical flow estimation.
/// Default values follow the original paper recommendations.</para>
/// </remarks>
public class NeuFlowV2Options : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="NeuFlowV2Options"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The published model's values: feature width 128, five layers per refinement network and eight
    /// 1/8-scale refinements.
    /// </para>
    /// </remarks>
    public NeuFlowV2Options()
    {
        NumFeatures = 128;
        NumLayers = 5;
        NumIterations = 8;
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
