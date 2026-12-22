using AiDotNet.Models.Options;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the MemFlow model.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MemFlow model for memory-efficient optical flow estimation.
/// Default values follow the original paper recommendations.</para>
/// </remarks>
public class MemFlowOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MemFlowOptions"/> class carrying
    /// this model's shipped defaults.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> You do not need to set any of these. They are the values this
    /// model has always used, moved here from its constructor so they can be seen and
    /// changed in one place.
    /// </para>
    /// <para>
    /// The published MemFlow values: hidden and context width 128 and 15 decoder refinements at
    /// inference (<c>val_decoder_depth</c>). <c>NumLayers</c> is not read by the architecture.
    /// </para>
    /// </remarks>
    public MemFlowOptions()
    {
        NumFeatures = 128;
        NumLayers = 8;
        NumIterations = 15;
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
