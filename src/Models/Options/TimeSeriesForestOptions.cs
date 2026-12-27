namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Time Series Forest classifier.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Time Series Forest is an ensemble method that builds decision trees
/// on randomly selected intervals of the time series. Each tree looks at a different portion
/// of the sequence, and the ensemble combines their predictions for robust classification.</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class TimeSeriesForestOptions<T> : TimeSeriesClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the number of trees in the forest.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More trees generally improve accuracy but increase training time.
    /// The ensemble averages predictions from all trees.</para>
    /// <para>Default: 500, as in Deng et al. (2013), Section 5.1. sktime uses 200.</para>
    /// </remarks>
    public int NumTrees { get; set; } = 500;

    /// <summary>
    /// Gets or sets the minimum interval length as a fraction of sequence length.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Intervals shorter than this won't be considered.
    /// Too short intervals may capture noise rather than patterns.</para>
    /// <para>Default: 0, no limit besides <see cref="MinIntervalLength"/>, as in Deng et al. (2013) and sktime.</para>
    /// </remarks>
    public double MinIntervalFraction { get; set; }

    /// <summary>
    /// Gets or sets the minimum interval length in time steps.
    /// </summary>
    /// <remarks>
    /// <para>The shortest interval is the larger of this and <see cref="MinIntervalFraction"/> of the sequence length
    /// (never longer than the sequence). Deng et al. (2013) and sktime's <c>TimeSeriesForestClassifier</c> use 3, the
    /// fewest points with a meaningful standard deviation and slope.</para>
    /// <para>Default: 3</para>
    /// </remarks>
    public int MinIntervalLength { get; set; } = 3;

    /// <summary>
    /// Gets or sets the maximum interval length as a fraction of sequence length.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Intervals longer than this won't be considered.
    /// This limits how much of the sequence each tree can see.</para>
    /// <para>Default: 1. An interval may cover the whole sequence, as in Deng et al. (2013) and sktime.</para>
    /// </remarks>
    public double MaxIntervalFraction { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the maximum depth of each tree.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Deeper trees can learn more complex patterns but may overfit.
    /// Set to 0 for unlimited depth.</para>
    /// <para>Default: 0 (unlimited)</para>
    /// </remarks>
    public int MaxDepth { get; set; } = 0;

    /// <summary>
    /// Gets or sets the minimum number of samples required to split a node.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Higher values prevent the tree from learning overly specific patterns.</para>
    /// <para>Default: 2</para>
    /// </remarks>
    public int MinSamplesSplit { get; set; } = 2;

}
