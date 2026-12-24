using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Models.Options;

/// <summary>Options for histogram gradient boosting regression, with scikit-learn's defaults.</summary>
/// <remarks>
/// <para>
/// The model groups each feature's values into bins and grows its trees on the bins, which is much faster than sorting
/// the values. It handles missing values (NaN) itself.
/// </para>
/// <para><b>For Beginners:</b> Start with the defaults. If the model fits the training data much better than new data,
/// lower <see cref="LearningRate"/> or <see cref="MaxLeafNodes"/>, or raise <see cref="MinSamplesLeaf"/>.</para>
/// <para><b>Reference</b> Ke et al., “LightGBM: A Highly Efficient Gradient Boosting Decision Tree” (NeurIPS 2017).
/// Each round grows one regression tree by splitting the leaf with the largest gain.</para>
/// <para>The training defaults follow scikit-learn's <c>HistGradientBoostingRegressor</c>.
/// L1 starts at zero as in LightGBM's <c>lambda_l1</c>. AiDotNet uses explicit category indices, all available
/// processors and hard predictions by default. Its optional soft splits start at unit temperature with column
/// scaling disabled and standard deviation selected as the spread measure.</para>
/// </remarks>
public class HistGradientBoostingOptions : ModelOptions
{
    /// <summary>Gets or sets the loss the trees reduce.</summary>
    /// <value>Defaults to squared error, which predicts the mean.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use squared error for the mean, absolute error for the median and quantile loss
    /// for a chosen percentile.</para>
    /// </remarks>
    public HistGradientBoostingLoss Loss { get; set; } = HistGradientBoostingLoss.SquaredError;

    /// <summary>
    /// Gets or sets the quantile to predict, between 0 and 1. Required for
    /// <see cref="HistGradientBoostingLoss.Quantile"/> and an error with any other loss.
    /// </summary>
    /// <value>Defaults to null.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With quantile loss, choose 0.9 to estimate a value that roughly nine out of ten
    /// outcomes fall below.</para>
    /// </remarks>
    public double? Quantile { get; set; }

    /// <summary>Gets or sets the most bins per feature for present values, from 2 to 65,535.</summary>
    /// <value>Defaults to 255, as in scikit-learn, which allows no more. Above 255 (254 with missing values) a
    /// feature takes two bytes per value instead of one.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Similar values are grouped into bins and the trees only split between bins. More bins
    /// are more precise and slower.</para>
    /// </remarks>
    public int MaxBins { get; set; } = 255;

    /// <summary>Gets or sets the number of boosting iterations; each adds one tree, or one per class.</summary>
    /// <value>Defaults to 100. Early stopping can end training sooner.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each round corrects mistakes from previous rounds. Extra rounds cost time and
    /// can fit noise.</para>
    /// </remarks>
    public int NumberOfIterations { get; set; } = 100;

    /// <summary>Gets or sets the factor on every tree's contribution.</summary>
    /// <value>Defaults to 0.1. A lower rate needs more iterations and often predicts new data better.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Lower this to take smaller steps. Increase the number of rounds if progress
    /// becomes too slow.</para>
    /// </remarks>
    [PaperDefault(0.1, Source = "Chen and Guestrin 2016, Sec. 6.2: shrinkage equals 0.1")]
    public double LearningRate { get; set; } = 0.1;

    /// <summary>Gets or sets the most splits on a path from the root to a leaf, or null for no limit.</summary>
    /// <value>Defaults to null; <see cref="MaxLeafNodes"/> limits the trees.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This limits how many questions a tree can ask in sequence. A smaller limit
    /// makes each prediction easier to follow.</para>
    /// </remarks>
    public int? MaxDepth { get; set; }

    /// <summary>Gets or sets the most leaves per tree, at least 2, or null for no limit.</summary>
    /// <value>Defaults to 31. The most useful split is made first, wherever it is in the tree.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each leaf gives a separate correction. More leaves can capture finer
    /// differences but may follow noise.</para>
    /// </remarks>
    public int? MaxLeafNodes { get; set; } = 31;

    /// <summary>Gets or sets the fewest training rows in a leaf.</summary>
    /// <value>Defaults to 20. Use less for datasets of a few hundred rows or fewer.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise this to keep a few unusual rows from determining a correction on their
    /// own.</para>
    /// </remarks>
    public int MinSamplesLeaf { get; set; } = 20;

    /// <summary>Gets or sets the L1 penalty on leaf values: weak leaves become 0 and the others smaller.</summary>
    /// <value>
    /// Defaults to 0. Gradient sums move this far towards 0 before they count, as with LightGBM's lambda_l1.
    /// With the absolute and quantile losses it affects the splits only, as <see cref="L2Regularization"/> does.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise L1 to suppress small corrections entirely. L2 instead reduces the size of
    /// corrections gradually.</para>
    /// </remarks>
    public double L1Regularization { get; set; }

    /// <summary>Gets or sets the L2 penalty on leaf values.</summary>
    /// <value>Defaults to 0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Raise L2 to reduce large corrections, especially in leaves with few rows. Too
    /// much can hide useful patterns.</para>
    /// </remarks>
    public double L2Regularization { get; set; }

    /// <summary>Gets or sets the share of the features drawn at random for each split, above 0 and at most 1.</summary>
    /// <value>Defaults to 1, every feature.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller fraction makes the trees consider different features and reduces the
    /// work per split.</para>
    /// </remarks>
    [PaperDefault(1.0, Source = "Chen and Guestrin 2016, Sec. 6.2: no column subsampling")]
    public double MaxFeatures { get; set; } = 1.0;

    /// <summary>Gets or sets the indices of the categorical features, or null for none.</summary>
    /// <value>
    /// Defaults to null. Any numbers can stand for the categories, up to <see cref="MaxBins"/> of them. A category that
    /// training did not see is treated as missing.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> List columns whose numbers stand for names, such as product codes, so the model
    /// can group them without assuming an order.</para>
    /// </remarks>
    public int[]? CategoricalFeatures { get; set; }

    /// <summary>
    /// Gets or sets one entry per feature: 1 where the prediction may only rise with the feature, -1 where it may only
    /// fall, 0 for no constraint.
    /// </summary>
    /// <value>Defaults to null, no constraints.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use 1 for a feature whose increase should never lower the prediction, -1 for
    /// the opposite rule and 0 for no rule.</para>
    /// </remarks>
    public int[]? MonotonicConstraints { get; set; }

    /// <summary>
    /// Gets or sets the groups of feature indices that may be used together on a path, or null for no limit. Features
    /// in no group form a group of their own.
    /// </summary>
    /// <value>Defaults to null.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Group features that may work together on one path. Smaller groups make the
    /// resulting rules simpler.</para>
    /// </remarks>
    public int[][]? InteractionConstraints { get; set; }

    /// <summary>
    /// Gets or sets whether training stops when the loss no longer improves; null turns this on above 10,000 rows.
    /// </summary>
    /// <value>Defaults to null.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this to stop adding trees when the monitored loss stops improving.
    /// Disable it to run all rounds.</para>
    /// </remarks>
    public bool? UseEarlyStopping { get; set; }

    /// <summary>Gets or sets the share of the rows held out to measure the loss for early stopping, below 1.</summary>
    /// <value>Defaults to 0.1. With 0 every row trains and early stopping watches the training loss.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Hold out a larger share for a more stable progress check, at the cost of fewer
    /// examples for fitting.</para>
    /// </remarks>
    public double ValidationFraction { get; set; } = 0.1;

    /// <summary>Gets or sets the number of iterations without improvement after which training stops.</summary>
    /// <value>Defaults to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Allow more rounds if progress is uneven. Fewer rounds stop training sooner when
    /// improvement stalls.</para>
    /// </remarks>
    public int EarlyStoppingRounds { get; set; } = 10;

    /// <summary>Gets or sets how much the loss must fall to count as an improvement.</summary>
    /// <value>Defaults to 1e-7.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Increasing this value makes tiny improvements count as a pause in
    /// progress.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-7;

    /// <summary>
    /// Gets or sets whether a trained model blends the two sides of every split near its threshold when it predicts.
    /// </summary>
    /// <value>Default is false: hard splits.</value>
    /// <remarks>
    /// Each split sends a row left with weight <c>sigma((threshold - x) / temperature)</c> and right with the rest.
    /// Training always uses hard splits, so this can be changed without training again.
    /// <para><b>For Beginners:</b> Enable this to blend the predictions on either side of a numeric cutoff,
    /// reducing abrupt jumps for similar inputs.</para>
    /// </remarks>
    public bool UseSoftTree { get; set; }

    /// <summary>
    /// Gets or sets how wide the blending around a threshold is when <see cref="UseSoftTree"/> is set. Values near 0 give
    /// the hard splits back. A categorical split always stays hard.
    /// </summary>
    /// <value>Default is 1.0.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With soft prediction enabled, larger values blend predictions farther from each
    /// cutoff. Small values keep decisions sharper.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is zero, negative, NaN or infinite.</exception>
    public double SoftTreeTemperature
    {
        get => _softTreeTemperature;
        set
        {
            SoftSplit.ValidateTemperature(value);
            _softTreeTemperature = value;
        }
    }

    private double _softTreeTemperature = 1.0;

    /// <summary>
    /// Gets or sets whether <see cref="SoftTreeTemperature"/> is relative to the spread of each column.
    /// </summary>
    /// <value>Default is false: the temperature is in the units of the column a split tests.</value>
    /// <remarks>
    /// <para>
    /// When true, the temperature at a split is <see cref="SoftTreeTemperature"/> times the spread of that split's column
    /// in the training data (see <see cref="SoftTreeSpread"/>), so one value suits columns on very different scales. The
    /// spreads are saved with the model, and the setting can be changed after training.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when some columns hold large numbers (such as income) and others small
    /// ones (such as age), and you want the same amount of smoothing for all of them.</para>
    /// </remarks>
    public bool ScaleSoftTreeTemperature { get; set; }

    /// <summary>
    /// Gets or sets how the spread of a column is measured for <see cref="ScaleSoftTreeTemperature"/>.
    /// </summary>
    /// <value>Default is the standard deviation. It has no effect while the temperature is not relative.</value>
    /// <remarks>
    /// Missing and infinite values do not count. A column with extreme outliers has a large standard deviation, and so
    /// very soft splits; the interquartile range avoids that.
    /// <para><b>For Beginners:</b> When scaling the temperature by each column, use standard deviation for typical
    /// data or the interquartile range to reduce the influence of outliers.</para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is not defined.</exception>
    public SoftTreeSpread SoftTreeSpread
    {
        get => _softTreeSpread;
        set
        {
            SoftSplit.ValidateSpread(value);
            _softTreeSpread = value;
        }
    }

    private SoftTreeSpread _softTreeSpread;

    /// <summary>Gets or sets the number of threads; a negative number counts back from the processor count.</summary>
    /// <value>Defaults to -1, every processor. The trained model does not depend on it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Reduce the worker count to leave processor time available for other
    /// tasks.</para>
    /// </remarks>
    public int NJobs { get; set; } = -1;

    /// <summary>Creates options with the default settings.</summary>
    public HistGradientBoostingOptions()
    {
    }

    /// <summary>Creates options that copy every setting of <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public HistGradientBoostingOptions(HistGradientBoostingOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        Loss = other.Loss;
        Quantile = other.Quantile;
        MaxBins = other.MaxBins;
        NumberOfIterations = other.NumberOfIterations;
        LearningRate = other.LearningRate;
        MaxDepth = other.MaxDepth;
        MaxLeafNodes = other.MaxLeafNodes;
        MinSamplesLeaf = other.MinSamplesLeaf;
        L1Regularization = other.L1Regularization;
        L2Regularization = other.L2Regularization;
        MaxFeatures = other.MaxFeatures;
        CategoricalFeatures = (int[]?)other.CategoricalFeatures?.Clone();
        MonotonicConstraints = (int[]?)other.MonotonicConstraints?.Clone();
        InteractionConstraints = other.InteractionConstraints?.Select(group => (int[])group.Clone()).ToArray();
        UseEarlyStopping = other.UseEarlyStopping;
        ValidationFraction = other.ValidationFraction;
        EarlyStoppingRounds = other.EarlyStoppingRounds;
        Tolerance = other.Tolerance;
        NJobs = other.NJobs;
        UseSoftTree = other.UseSoftTree;
        SoftTreeTemperature = other.SoftTreeTemperature;
        ScaleSoftTreeTemperature = other.ScaleSoftTreeTemperature;
        SoftTreeSpread = other.SoftTreeSpread;
    }

    /// <summary>Creates a copy of these options.</summary>
    /// <returns>The copy.</returns>
    public HistGradientBoostingOptions Clone() => new(this);
}
