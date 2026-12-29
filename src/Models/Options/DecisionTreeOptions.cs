using AiDotNet.Attributes;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for decision tree algorithms.
/// </summary>
/// <remarks>
/// <para>
/// Decision trees are machine learning models that make predictions by following a tree-like structure of decisions.
/// These options control how the decision tree is built and how it makes predictions.
/// </para>
/// <para><b>For Beginners:</b> A decision tree works like a flowchart that asks a series of questions about your data
/// to arrive at a prediction. Imagine playing a game of "20 Questions" where each question narrows down the possible answers.
/// These settings control how detailed the questions can get, how many questions to ask, and how to decide which
/// questions are most important.</para>
/// </remarks>
public class DecisionTreeOptions : ModelOptions
{
    /// <summary>
    /// Gets or sets the maximum depth (number of levels) of the decision tree.
    /// </summary>
    /// <value>
    /// The maximum depth of the tree, defaulting to int.MaxValue (no limit).
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how many questions the tree can ask in sequence before making a prediction.
    /// A higher value allows the tree to learn more complex patterns but might cause "overfitting" (memorizing the training data
    /// instead of learning general patterns). By default the tree grows until every leaf is pure or too small to split, as
    /// scikit-learn's <c>max_depth=None</c> does for its decision tree and random forest. Set a limit such as 10 for a smaller, faster model.</para>
    /// </remarks>
    [PaperDefault(int.MaxValue, Source = "scikit-learn DecisionTreeRegressor default (max_depth=None / unlimited)")]
    public int MaxDepth { get; set; } = int.MaxValue;

    /// <summary>
    /// Gets or sets the minimum number of samples required to split an internal node.
    /// </summary>
    /// <value>
    /// The minimum number of samples needed to split a node, defaulting to 2.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This determines how many data points must be present before the tree can create a new branch.
    /// Higher values prevent the tree from creating branches based on very few examples, which helps avoid overfitting.
    /// The default value of 2 means at least two data points are needed to create a split.</para>
    /// </remarks>
    [PaperDefault(2, Source = "scikit-learn DecisionTreeRegressor default (min_samples_split=2)")]
    public int MinSamplesSplit { get; set; } = 2;

    /// <summary>
    /// Gets or sets the minimum number of samples required in each leaf node after a split.
    /// </summary>
    /// <value>
    /// The minimum number of samples per leaf, defaulting to 1.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This prevents the tree from creating splits that isolate very few samples
    /// into a leaf. Without this, a tree can degenerate into single-sample splits that always pick the
    /// same feature (the one with the largest range) instead of exploring weaker features.</para>
    /// <para><b>Industry Standard:</b> scikit-learn defaults to 1 for regression trees, but conditional
    /// inference trees (Hothorn 2006) recommend higher values (5-20) to ensure statistical validity
    /// of the permutation test in each node.</para>
    /// </remarks>
    [PaperDefault(1, Source = "scikit-learn DecisionTreeRegressor default (min_samples_leaf=1)")]
    public int MinSamplesLeaf { get; set; } = 1;

    /// <summary>
    /// Gets or sets the fraction of features to consider when looking for the best split.
    /// </summary>
    /// <value>
    /// The fraction of features to consider (between 0.0 and 1.0), defaulting to 1.0 (all features).
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If your data has many characteristics (features), this setting controls what percentage
    /// of those features the tree considers when deciding how to split the data. A value of 1.0 means use all features,
    /// while 0.5 would mean randomly use only half of them for each split. Using fewer features can help create more diverse
    /// trees, which is especially useful when combining multiple trees together.</para>
    /// </remarks>
    [PaperDefault(1.0, Source = "scikit-learn DecisionTreeRegressor default (max_features=1.0, all features)")]
    public double MaxFeatures { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the smallest weighted impurity decrease a split must achieve to be made.
    /// </summary>
    /// <value>The minimum impurity decrease, defaulting to 0.0 (every improving split is allowed).</value>
    /// <remarks>
    /// <para>
    /// A node is split only when <c>N_t / N * (impurity - N_left / N_t * left_impurity - N_right / N_t *
    /// right_impurity)</c> is at least this value, where <c>N</c> is the number of training rows and <c>N_t</c> the
    /// number at the node: the definition scikit-learn uses for <c>min_impurity_decrease</c>.
    /// </para>
    /// <para><b>For Beginners:</b> This stops the tree from asking questions that barely help. Raising it gives a
    /// smaller tree that ignores tiny improvements, which are often just noise.</para>
    /// </remarks>
    [PaperDefault(0.0, Source = "scikit-learn DecisionTreeRegressor default (min_impurity_decrease=0.0)")]
    public double MinImpurityDecrease { get; set; } = 0.0;

    /// <summary>
    /// Gets or sets the criterion used to evaluate the quality of a split.
    /// </summary>
    /// <value>
    /// The split criterion to use, defaulting to VarianceReduction.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This determines how the tree decides which question (split) is best at each step.
    /// For regression problems (predicting numbers), "VarianceReduction" is typically used - it tries to group similar values together.
    /// Think of it as trying to create groups where the numbers within each group are as close as possible to each other.</para>
    /// <para>Different criteria can be better for different types of problems. VarianceReduction works well for most
    /// regression tasks, which is why it's the default.</para>
    /// </remarks>
    [PaperDefault(SplitCriterion.VarianceReduction, Source = "Breiman et al. 1984 (CART): variance/MSE reduction for regression")]
    public SplitCriterion SplitCriterion { get; set; } = SplitCriterion.VarianceReduction;

    /// <summary>
    /// Gets or sets whether to use soft (differentiable) tree mode for JIT compilation support.
    /// </summary>
    /// <value><c>true</c> to enable soft tree mode; <c>false</c> (default) for traditional hard decision trees.</value>
    /// <remarks>
    /// <para>
    /// When enabled, the decision tree uses sigmoid-based soft gating instead of hard if-then splits.
    /// This makes the tree differentiable and enables JIT compilation support.
    /// </para>
    /// <para>
    /// Formula at each split: output = σ((threshold - x[feature]) / temperature) * left + (1 - σ) * right
    /// where σ is the sigmoid function.
    /// </para>
    /// <para><b>For Beginners:</b> Soft tree mode allows the decision tree to be JIT compiled for faster inference.
    ///
    /// Traditional decision trees make hard yes/no decisions at each split:
    /// - "If feature &gt; 5, go LEFT, otherwise go RIGHT"
    /// - This creates sharp boundaries that can't be compiled into a computation graph
    ///
    /// Soft trees use smooth transitions instead:
    /// - Near the boundary, the output blends both left and right paths
    /// - This creates a smooth, differentiable function
    /// - The temperature parameter controls how sharp the transitions are
    ///
    /// Soft trees give similar results to hard trees but can be JIT compiled.
    /// Lower temperature = closer to hard tree behavior.
    /// </para>
    /// </remarks>
    [PaperDefault(false, Source = "Breiman et al. 1984 (CART): standard hard threshold splits")]
    public bool UseSoftTree { get; set; } = false;

    /// <summary>
    /// Gets or sets the temperature parameter for soft decision tree mode.
    /// </summary>
    /// <value>
    /// The temperature for sigmoid gating. Default is 1.0.
    /// Lower values produce sharper decisions (closer to hard tree behavior).
    /// </value>
    /// <remarks>
    /// <para>
    /// Only used when <see cref="UseSoftTree"/> is enabled. Controls the smoothness of
    /// the soft split operations:
    /// </para>
    /// <list type="bullet">
    /// <item><description>Lower temperature (e.g., 0.1) = sharper, more discrete decisions</description></item>
    /// <item><description>Higher temperature (e.g., 10.0) = softer, more blended decisions</description></item>
    /// </list>
    /// <para><b>For Beginners:</b> Temperature controls how "crisp" the decisions are.
    ///
    /// Imagine a dial that goes from "very crisp" to "very smooth":
    /// - Low temperature (0.1): Almost like a regular decision tree, sharp boundaries
    /// - High temperature (10.0): Very smooth transitions, more averaging between branches
    /// - Default (1.0): Balanced behavior
    ///
    /// Start with 1.0 and adjust if needed. Lower values give predictions closer to traditional
    /// decision trees.
    /// </para>
    /// <para>
    /// The temperature is in the units of the feature a split tests, so features on very different scales blend by
    /// different amounts unless <see cref="ScaleSoftTreeTemperature"/> is set. Only prediction is blended, training is not, and a missing
    /// value goes whole to the side the split learned for it.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is zero, negative, NaN or infinite.</exception>
    [PaperDefault(1.0, Source = "Library soft-tree default: unit sigmoid temperature (inactive when UseSoftTree=false)")]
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
    [PaperDefault(false, Source = "Library soft-tree default: unscaled feature-unit temperature")]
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
    [PaperDefault(SoftTreeSpread.StandardDeviation, Source = "Library soft-tree default: standard deviation column spread")]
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

    /// <summary>
    /// The options of one member tree of an ensemble built from these options: every decision-tree setting
    /// (depth, split and leaf sizes, feature fraction, minimum impurity decrease, split criterion, soft-tree mode and
    /// temperature) copied, and the given seed.
    /// </summary>
    /// <remarks>
    /// Ensembles whose options inherit from <see cref="DecisionTreeOptions"/> build their trees through this one copy,
    /// so an inherited setting cannot be silently dropped (AdaBoost.R2 lost MinSamplesLeaf, MinImpurityDecrease and
    /// UseSoftTree; quantile forests MinImpurityDecrease; extra trees the split criterion).
    /// </remarks>
    /// <param name="seed">The member tree's seed.</param>
    internal DecisionTreeOptions CreateMemberTreeOptions(int? seed)
    {
        return new DecisionTreeOptions
        {
            MaxDepth = MaxDepth,
            MinSamplesSplit = MinSamplesSplit,
            MinSamplesLeaf = MinSamplesLeaf,
            MaxFeatures = MaxFeatures,
            MinImpurityDecrease = MinImpurityDecrease,
            SplitCriterion = SplitCriterion,
            UseSoftTree = UseSoftTree,
            SoftTreeTemperature = SoftTreeTemperature,
            ScaleSoftTreeTemperature = ScaleSoftTreeTemperature,
            SoftTreeSpread = SoftTreeSpread,
            Seed = seed
        };
    }
}
