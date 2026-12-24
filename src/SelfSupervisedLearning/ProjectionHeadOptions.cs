using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>The normalization after a linear layer of a projection head.</summary>
public enum ProjectionHeadNormalization
{
    /// <summary>No normalization.</summary>
    None,

    /// <summary>Batch normalization with a learned scale and offset.</summary>
    BatchNorm,

    /// <summary>Batch normalization with a learned scale and no offset (the last layer of SimCLR's head).</summary>
    BatchNormWithoutOffset,

    /// <summary>Batch normalization with neither scale nor offset (the last layer of the MoCo v3 and SimSiam heads).</summary>
    BatchNormWithoutParameters,
}

/// <summary>The activation between the layers of a projection head.</summary>
public enum ProjectionHeadActivation
{
    /// <summary>The rectified linear unit.</summary>
    ReLU,

    /// <summary>The Gaussian error linear unit (DINO and iBOT).</summary>
    GELU,
}

/// <summary>How the weights of a projection head start.</summary>
public enum ProjectionHeadInitialization
{
    /// <summary>Uniform in ±1/√inputs for weights and biases: the default of <c>torch.nn.Linear</c>.</summary>
    UniformByInputs,

    /// <summary>Truncated normal with standard deviation 1/√inputs, biases zero (BYOL's Haiku layers).</summary>
    TruncatedNormalByInputs,

    /// <summary>Normal with standard deviation 0.01, biases zero (SimCLR).</summary>
    SmallNormal,

    /// <summary>Truncated normal with standard deviation 0.02, biases zero (DINO and iBOT).</summary>
    TruncatedNormal,

    /// <summary>Normal with standard deviation √(2/inputs), biases zero (He initialization).</summary>
    HeNormal,
}

/// <summary>
/// The structure of a projection or prediction head: linear layers with an optional normalization and an activation
/// between them.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A self-supervised method compares images through a small network placed on top of the
/// encoder. Every published method uses its own version of it; these settings describe all of them. The methods
/// fill in the published values, so you only need this class for a head of your own.</para>
/// </remarks>
public sealed class ProjectionHeadOptions
{
    /// <summary>Gets or sets the number of linear layers. Default: 2.</summary>
    public int Layers { get; set; } = 2;

    /// <summary>Gets or sets the width of the layers before the last. Default: 2048.</summary>
    public int HiddenDimension { get; set; } = 2048;

    /// <summary>Gets or sets the width of the output. Default: 128.</summary>
    public int OutputDimension { get; set; } = 128;

    /// <summary>Gets or sets whether the layers before the last have a bias. Default: true.</summary>
    public bool HiddenBias { get; set; } = true;

    /// <summary>Gets or sets whether the last layer has a bias. Default: true.</summary>
    public bool OutputBias { get; set; } = true;

    /// <summary>Gets or sets the normalization after every layer before the last. Default: batch normalization.</summary>
    public ProjectionHeadNormalization HiddenNormalization { get; set; } = ProjectionHeadNormalization.BatchNorm;

    /// <summary>Gets or sets the normalization after the last layer. Default: none.</summary>
    public ProjectionHeadNormalization OutputNormalization { get; set; } = ProjectionHeadNormalization.None;

    /// <summary>Gets or sets the activation after every layer before the last. Default: ReLU.</summary>
    public ProjectionHeadActivation Activation { get; set; } = ProjectionHeadActivation.ReLU;

    /// <summary>Gets or sets how the weights start. Default: as in <c>torch.nn.Linear</c>.</summary>
    public ProjectionHeadInitialization Initialization { get; set; } = ProjectionHeadInitialization.UniformByInputs;

    /// <summary>Gets or sets the value added to the variance in batch normalization. Default: 1e-5.</summary>
    public double BatchNormEpsilon { get; set; } = 1e-5;

    /// <summary>Gets or sets the share of a new batch in the running statistics. Default: 0.1.</summary>
    public double BatchNormMomentum { get; set; } = 0.1;

    /// <summary>Gets or sets the seed of the starting weights. Default: null (random).</summary>
    public int? Seed { get; set; }

    /// <summary>Creates a copy of these settings.</summary>
    public ProjectionHeadOptions Clone() => (ProjectionHeadOptions)MemberwiseClone();

    /// <summary>Throws when a value is outside its range.</summary>
    public void Validate()
    {
        Guard.Positive(Layers);
        Guard.Positive(HiddenDimension);
        Guard.Positive(OutputDimension);
        Guard.Positive(BatchNormEpsilon);
        if (!(BatchNormMomentum >= 0 && BatchNormMomentum <= 1))
            throw new ArgumentOutOfRangeException(nameof(BatchNormMomentum), BatchNormMomentum, "The share must lie between 0 and 1.");
    }
}
