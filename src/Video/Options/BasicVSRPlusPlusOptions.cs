using AiDotNet.Models.Options;

using AiDotNet.Video.Enhancement;

namespace AiDotNet.Video.Options;

/// <summary>
/// Configuration options for the BasicVSRPlusPlus video model.
/// </summary>
public class BasicVSRPlusPlusOptions : VideoHyperparameterOptions
{
    /// <summary>
    /// Initializes BasicVSR++ with the authors' REDS configuration.
    /// </summary>
    /// <remarks>
    /// Native RGB 4x models use the paper's grid. The 2x extension, other channel
    /// counts and existing checkpoints retain their own reconstruction graphs.
    /// </remarks>
    public BasicVSRPlusPlusOptions()
    {
        ScaleFactor = 4;
        NumFeatures = 64;
        NumPropagations = 2;
        LearningRate = 0.0001;
    }


    private int? _numResidualBlocks;

    /// <summary>
    /// Residual blocks per propagation trunk in the 4x graph (seven), or reconstruction
    /// blocks in the 2x extension (fifteen). An explicit value takes precedence.
    /// </summary>
    public int NumResidualBlocks
    {
        get => _numResidualBlocks ?? (ScaleFactor == 2 ? 15 : 7);
        set => _numResidualBlocks = value;
    }

    /// <summary>
    /// Gets or sets the num propagations.
    /// </summary>
    public int NumPropagations { get; set; }

    /// <summary>
    /// Gets or sets the learning rate.
    /// </summary>
    public double LearningRate { get; set; }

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
