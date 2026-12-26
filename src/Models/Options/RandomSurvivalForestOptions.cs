using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.RandomSurvivalForest{T}"/>, the random survival forest.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> More trees give steadier predictions and take longer. Smaller trees fit the training data less closely.
/// </para>
/// <para>Each tree has at most 2 to the power of MaxDepth leaves. Each leaf stores a cumulative hazard curve on the event-time grid.</para>
/// <para><b>Reference:</b> Ishwaran et al. (2008), <see href="https://doi.org/10.1214/08-AOAS169">Random Survival Forests</see>.</para>
/// <para>The numerical defaults preserve the
/// <see href="https://github.com/ooples/AiDotNet/blob/b86bb26aeef85cbf4ef7cb5db5642a2bb17a821c/src/SurvivalAnalysis/RandomSurvivalForest.cs">original AiDotNet constructor settings</see>.</para>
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
    /// <value>AiDotNet uses 100 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Averaging more trees usually gives steadier predictions and takes more time.</para>
    /// </remarks>
    public int NumTrees { get; set; } = 100;

    /// <summary>
    /// Gets or sets how many splits deep a tree may grow.
    /// </summary>
    /// <value>No limit by default (<see cref="int.MaxValue"/>), as in scikit-survival's RandomSurvivalForest (max_depth=None).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller limit lets a tree make fewer successive decisions before it returns a prediction.</para>
    /// </remarks>
    public int MaxDepth { get; set; } = int.MaxValue;

    /// <summary>
    /// Gets or sets the fewest training rows a leaf may hold.
    /// </summary>
    /// <value>3 by default, as in scikit-survival's RandomSurvivalForest (min_samples_leaf=3, min_samples_split=6).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Larger leaves estimate each curve from more subjects and can smooth out random fluctuations.</para>
    /// </remarks>
    public int MinSamplesLeaf { get; set; } = 3;

    /// <summary>
    /// Gets or sets how many randomly chosen features each split considers.
    /// </summary>
    /// <value>0 by default: the square root of the feature count, rounded down, as in scikit-survival (max_features="sqrt").</value>
    /// <remarks>
    /// A number above the number of features means all of them.
    /// <para><b>For Beginners:</b> Each split considers a random subset of features. Smaller subsets encourage trees to differ.</para>
    /// </remarks>
    public int MaxFeatures { get; set; }

    /// <summary>
    /// Gets or sets whether each tree is grown on rows drawn with replacement instead of on all rows.
    /// </summary>
    /// <value>True by default, as in Ishwaran et al. (2008).</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each tree draws its own training sample. Some subjects can appear more than once and others can be omitted.</para>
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
