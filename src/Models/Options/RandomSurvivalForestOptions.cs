using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.RandomSurvivalForest{T}"/>, the random survival forest.
/// </summary>
/// <remarks>
/// <para><b>Reference:</b> Ishwaran et al. (2008), <see href="https://doi.org/10.1214/08-AOAS169">Random Survival Forests</see>.</para>
/// <para>Each tree chooses splits using log-rank statistics. Its leaves store cumulative hazard estimates at the
/// training event times. The default forest has 100 trees with at most 10 splits on any path. The tree count,
/// depth limit, minimum leaf size and feature sampling rule come from the
/// <see href="https://github.com/ooples/AiDotNet/blob/f471433315fcab9586f586408af3c3b7c56fde15/src/SurvivalAnalysis/RandomSurvivalForest.cs">original AiDotNet settings</see>.</para>
/// <para>
/// <b>For Beginners:</b> More trees give steadier predictions and take longer. Smaller trees fit the training data less closely.
/// </para>
/// </remarks>
public class RandomSurvivalForestOptions : SurvivalModelOptions
{
    /// <summary>Creates the default settings.</summary>
    public RandomSurvivalForestOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public RandomSurvivalForestOptions(RandomSurvivalForestOptions other)
        : base(other)
    {
        NumTrees = other.NumTrees;
        MaxDepth = other.MaxDepth;
        MinSamplesLeaf = other.MinSamplesLeaf;
        MaxFeatures = other.MaxFeatures;
        Bootstrap = other.Bootstrap;
    }

    /// <summary>
    /// Gets or sets the number of trees.
    /// </summary>
    /// <value>100 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each tree contributes a hazard estimate. More trees reduce variation between fits.</para>
    /// </remarks>
    public int NumTrees { get; set; } = 100;

    /// <summary>
    /// Gets or sets how many splits deep a tree may grow.
    /// </summary>
    /// <value>10 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A depth of 10 allows up to 1,024 leaves per tree. A lower limit reduces memory use.</para>
    /// </remarks>
    public int MaxDepth { get; set; } = 10;

    /// <summary>
    /// Gets or sets the fewest training rows a leaf may hold.
    /// </summary>
    /// <value>6 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Larger leaves base each estimate on more subjects but can hide differences between small groups.</para>
    /// </remarks>
    public int MinSamplesLeaf { get; set; } = 6;

    /// <summary>
    /// Gets or sets how many randomly chosen features each split considers.
    /// </summary>
    /// <value>0 by default: the square root of the number of features, rounded up.</value>
    /// <remarks>
    /// A number above the number of features means all of them.
    /// <para><b>For Beginners:</b> With 25 features, the default lets each split consider five randomly selected features.</para>
    /// </remarks>
    public int MaxFeatures { get; set; }

    /// <summary>
    /// Gets or sets whether each tree is grown on rows drawn with replacement instead of on all rows.
    /// </summary>
    /// <value>True by default, as in Ishwaran et al. (2008).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Sampling with replacement lets the same subject appear several times in one tree and no times in another.</para>
    /// </remarks>
    [PaperDefault(true, Source = "Ishwaran et al. 2008, Sec. 2, step 1 of the algorithm: draw B bootstrap samples")]
    public bool Bootstrap { get; set; } = true;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();

        if (NumTrees < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(NumTrees), NumTrees, "Must have at least 1 tree.");
        }

        if (MaxDepth < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxDepth), MaxDepth, "Max depth must be at least 1.");
        }

        if (MinSamplesLeaf < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MinSamplesLeaf), MinSamplesLeaf, "Min samples per leaf must be at least 1.");
        }

        if (MaxFeatures < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxFeatures), MaxFeatures, "MaxFeatures must be 0 (the square root of the number of features) or a positive number.");
        }
    }
}
