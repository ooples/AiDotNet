using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the UNet3D.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> UNet3D labels every cell in a 3D volume rather than the volume as a
/// whole — segmenting an organ in a medical scan, say. It shrinks the volume down and then
/// expands it back, keeping detail through skip connections.
/// </para>
/// </remarks>
[PaperDefault(nameof(BaseFilters), 32, Source = "Figure 2: 32 feature maps after the first convolution")]
public class UNet3DOptions : VoxelModelOptions
{
    /// <summary>Initializes a new instance carrying the model's published defaults.</summary>
    public UNet3DOptions()
    {
        VoxelResolution = 32;
        NumEncoderBlocks = 4;
        BaseFilters = 32;
        MaxGradNorm = 0;
    }

    /// <summary>Initializes a new instance by copying another instance.</summary>
    /// <param name="other">The instance to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public UNet3DOptions(UNet3DOptions other)
    {
        if (other is null)
        {
            throw new ArgumentNullException(nameof(other));
        }

        Seed = other.Seed;
        VoxelResolution = other.VoxelResolution;
        NumEncoderBlocks = other.NumEncoderBlocks;
        BaseFilters = other.BaseFilters;
        LearningRate = other.LearningRate;
        InputChannels = other.InputChannels;
        UsePadding = other.UsePadding;
        NormalizeWithCurrentStatistics = other.NormalizeWithCurrentStatistics;
        ClassWeights = (double[]?)other.ClassWeights?.Clone();
        IgnoredLabel = other.IgnoredLabel;
        MaxGradNorm = other.MaxGradNorm;
    }

    /// <summary>
    /// Gets or sets the number of resolution steps on each side of the network. Default: 4.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Between two steps the volume is halved on the way down and doubled on the way up, so
    /// four steps look at the volume at 1, 1/2, 1/4 and 1/8 of its size.</para>
    /// </remarks>
    [PaperDefault(4, Source = "Section 2: an analysis and a synthesis path with four resolution steps each")]
    public int NumEncoderBlocks { get; set; }

    /// <summary>
    /// Gets or sets the number of channels of the input volume. Default: 1, an occupancy grid or a scan with one value
    /// per voxel. The paper's microscope images have 3.
    /// </summary>
    public int InputChannels { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether the 3x3x3 convolutions pad the volume, so that the output has the size of the input.
    /// Default: true. The paper doesn't pad: each convolution removes a border of one voxel, and a volume of
    /// 132x132x116 gives an output of 44x44x28 that covers its center. Training then compares the output with the center
    /// of the target.
    /// </summary>
    public bool UsePadding { get; set; } = true;

    /// <summary>
    /// Gets or sets whether batch normalization also uses the statistics of the volume itself when predicting, instead
    /// of the averages collected in training. Default: true. Each volume of a batch is normalized on its own, so its
    /// prediction doesn't depend on the others.
    /// </summary>
    [PaperDefault(true, Source = "Section 2: \"using the current statistics also at test time works the best\"")]
    public bool NormalizeWithCurrentStatistics { get; set; } = true;

    /// <summary>
    /// Gets or sets the weight of each class in the default loss of a network with several classes; null, the default,
    /// counts all classes the same. The loss is divided by the sum of the weights of the voxels it scores.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Most of a volume is usually background. A smaller weight for the background keeps the
    /// network from ignoring the small structures.</para>
    /// </remarks>
    public double[]? ClassWeights { get; set; }

    /// <summary>
    /// Gets or sets the label of voxels that nobody annotated; the loss leaves them out. Null, the default, for none.
    /// This makes it possible to train on volumes of which only a few slices are labeled.
    /// </summary>
    public int? IgnoredLabel { get; set; }
    public int NumEncoderBlocks { get; set; }

    /// <summary>Throws if a value this model requires has been left unset or is not positive.</summary>
    /// <exception cref="ArgumentException">Thrown when a required dimension is zero or negative.</exception>
    public void Validate()
    {
        ValidateCore();
        Require(NumEncoderBlocks, nameof(NumEncoderBlocks));

        Require(InputChannels, nameof(InputChannels));
        if (ClassWeights is { } weights && (weights.Any(w => double.IsNaN(w) || double.IsInfinity(w) || w < 0) || weights.All(w => w == 0)))
            throw new ArgumentException("ClassWeights must be finite and not negative, with at least one above zero.", OptionsParameterName);

        // The volume must survive every halving. This is a relation between two values, not a missing one, so it
        // is an ArgumentOutOfRangeException.
        if (UsePadding && VoxelResolution < 1L << NumEncoderBlocks)
        {
            throw new ArgumentOutOfRangeException(
                nameof(VoxelResolution),
                $"VoxelResolution must be at least {1L << NumEncoderBlocks} for {NumEncoderBlocks} encoder blocks.");
        }

        if (OutputSide(VoxelResolution) is null)
            throw new ArgumentOutOfRangeException(nameof(VoxelResolution), UnfittingSide(VoxelResolution));
    }

    /// <summary>The side of the output for a side of the input, or null when the input can't be halved at every step.</summary>
    internal int? OutputSide(int side)
    {
        int border = UsePadding ? 0 : 4;   // two convolutions
        for (int step = 1; step < NumEncoderBlocks; step++)
        {
            side -= border;
            if (side <= 0 || side % 2 != 0) return null;
            side /= 2;
        }
        side -= border;
        for (int step = 1; step < NumEncoderBlocks && side > 0; step++) side = 2 * side - border;
        return side > 0 ? side : null;
    }

    /// <summary>Why a side doesn't fit, with the next one that does.</summary>
    internal string UnfittingSide(int side)
    {
        int next = Math.Max(side, 1);
        while (next < int.MaxValue && OutputSide(next) is null) next++;
        return $"A side of {side} voxels can't be halved {NumEncoderBlocks - 1} times"
            + (UsePadding ? "" : " between convolutions without padding") + $"; the next side that fits is {next}.";
    }
}
