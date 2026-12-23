using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// The settings of <see cref="AiDotNet.SurvivalAnalysis.RandomSurvivalForest{T}"/>, the random survival forest.
/// </summary>
/// <remarks>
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
        MinSamplesSplit = other.MinSamplesSplit;
        SampleFraction = other.SampleFraction;
        ComputeOutOfBagScore = other.ComputeOutOfBagScore;
    }

    /// <summary>
    /// Gets or sets the number of trees.
    /// </summary>
    /// <value>100 by default.</value>
    public int NumTrees { get; set; } = 100;

    /// <summary>
    /// Gets or sets how many splits deep a tree may grow.
    /// </summary>
    /// <value>10 by default.</value>
    public int MaxDepth { get; set; } = 10;

    /// <summary>
    /// Gets or sets the fewest training rows a leaf may hold.
    /// </summary>
    /// <value>6 by default.</value>
    public int MinSamplesLeaf { get; set; } = 6;

    /// <summary>
    /// Gets or sets how many randomly chosen features each split considers.
    /// </summary>
    /// <value>0 by default: the square root of the number of features, rounded up.</value>
    /// <remarks>
    /// A number above the number of features means all of them.
    /// </remarks>
    public int MaxFeatures { get; set; }

    /// <summary>
    /// Gets or sets whether each tree is grown on rows drawn with replacement instead of on all rows.
    /// </summary>
    /// <value>True by default, as in Ishwaran et al. (2008).</value>
    [PaperDefault(true, Source = "Ishwaran et al. 2008, Sec. 2, step 1 of the algorithm: draw B bootstrap samples")]
    public bool Bootstrap { get; set; } = true;

    /// <summary>
    /// Gets or sets the fewest training rows a node must hold to be split.
    /// </summary>
    /// <value>2 by default: only <see cref="MinSamplesLeaf"/> decides.</value>
    /// <remarks>
    /// A node with fewer than twice <see cref="MinSamplesLeaf"/> rows is never split, so only larger values than that make a
    /// difference. This is <c>min_samples_split</c> in scikit-survival, except that a row drawn twice counts twice here and once
    /// there.
    /// </remarks>
    public int MinSamplesSplit { get; set; } = 2;

    /// <summary>
    /// Gets or sets how many rows each tree is grown on, as a share of the training rows.
    /// </summary>
    /// <value>1 by default. Above 0 and at most 1.</value>
    /// <remarks>
    /// <para>
    /// The rows are drawn with replacement if <see cref="Bootstrap"/> is true, and without if it is false. The second is the
    /// default of the R package randomForestSRC, with a share of 0.632.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A smaller share makes training faster and the trees more different from each other, but each tree
    /// sees less of the data.
    /// </para>
    /// </remarks>
    public double SampleFraction { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets whether training also scores the forest on the rows that each tree did not see.
    /// </summary>
    /// <value>False by default, because it takes extra time.</value>
    /// <remarks>
    /// <para>
    /// The result is in <c>OutOfBagScore</c> and <c>OutOfBagRiskScores</c> of the model. It needs rows that a tree doesn't
    /// see: <see cref="Bootstrap"/>, or a <see cref="SampleFraction"/> below 1.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each tree is grown on a random part of the rows. Testing it on the others shows how well the
    /// forest does on new data, without setting data aside.
    /// </para>
    /// </remarks>
    public bool ComputeOutOfBagScore { get; set; }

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

        if (MinSamplesSplit < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(MinSamplesSplit), MinSamplesSplit, "A split needs at least 2 rows.");
        }

        if (!(SampleFraction > 0.0 && SampleFraction <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(SampleFraction), SampleFraction,
                "SampleFraction is a share of the training rows: above 0 and at most 1.");
        }

        if (ComputeOutOfBagScore && !Bootstrap && SampleFraction == 1.0)
        {
            throw new ArgumentException(
                "ComputeOutOfBagScore needs rows that a tree doesn't see, but every tree sees all of them. Set Bootstrap to " +
                "true or SampleFraction below 1.",
                nameof(ComputeOutOfBagScore));
        }

        if (MaxFeatures < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxFeatures), MaxFeatures, "MaxFeatures must be 0 (the square root of the number of features) or a positive number.");
        }
    }
}
