using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Conditional Inference Trees, a statistically-driven approach to decision tree learning.
/// </summary>
/// <remarks>
/// <para>
/// Conditional Inference Trees use statistical tests to select variables and determine split points,
/// which helps reduce selection bias toward variables with many possible split points.
/// This approach often produces more reliable and statistically sound trees compared to traditional methods.
/// </para>
/// <para><b>For Beginners:</b> Conditional Inference Trees are a special type of decision tree that uses 
/// statistics to make better decisions about how to split data. Regular decision trees sometimes favor 
/// certain types of data unfairly (like preferring variables with more possible values). This approach is 
/// like having a referee that makes sure the tree-building process is fair and statistically sound. 
/// The result is often a more reliable model, especially for data where some variables have many possible 
/// values and others have few.</para>
/// </remarks>
[PaperDefault(nameof(MinSamplesSplit), 20, Source = "Hothorn et al. 2006 (party::ctree_control): minsplit=20")]
[PaperDefault(nameof(MinSamplesLeaf), 7, Source = "Hothorn et al. 2006 (party::ctree_control): minbucket=7")]
public class ConditionalInferenceTreeOptions : DecisionTreeOptions
{
    /// <summary>Creates options with the default values.</summary>
    public ConditionalInferenceTreeOptions()
    {
        // The authors' partykit: ctree_control(minsplit = 20, minbucket = 7, maxdepth = Inf, alpha = 0.05).
        MinSamplesSplit = 20;
        MinSamplesLeaf = 7;
    }

    /// <summary>Creates a copy of another options instance.</summary>
    /// <param name="other">The options to copy.</param>
    public ConditionalInferenceTreeOptions(ConditionalInferenceTreeOptions other) : base()
    {
        Guard.NotNull(other);

        // ModelOptions
        Seed = other.Seed;

        // DecisionTreeOptions
        MaxDepth = other.MaxDepth;
        MinSamplesSplit = other.MinSamplesSplit;
        MinSamplesLeaf = other.MinSamplesLeaf;
        MaxFeatures = other.MaxFeatures;
        MinImpurityDecrease = other.MinImpurityDecrease;
        SplitCriterion = other.SplitCriterion;
        UseSoftTree = other.UseSoftTree;
        SoftTreeTemperature = other.SoftTreeTemperature;
        ScaleSoftTreeTemperature = other.ScaleSoftTreeTemperature;
        SoftTreeSpread = other.SoftTreeSpread;

        // ConditionalInferenceTreeOptions
        SignificanceLevel = other.SignificanceLevel;
        StatisticalTest = other.StatisticalTest;
        MaxDegreeOfParallelism = other.MaxDegreeOfParallelism;
    }

    /// <summary>
    /// Gets or sets the statistical significance level used for hypothesis testing when selecting split variables.
    /// </summary>
    /// <value>The significance level as a decimal between 0 and 1, defaulting to 0.05 (5%).</value>
    /// <remarks>
    /// <para>
    /// The significance level determines how strong the evidence must be before the algorithm will split on a variable.
    /// Lower values (e.g., 0.01) require stronger evidence and typically result in simpler trees.
    /// Higher values (e.g., 0.1) accept weaker evidence and may produce more complex trees.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how "picky" the algorithm is when deciding whether to split 
    /// the data. The default value (0.05 or 5%) is a standard threshold in statistics. Think of it like a judge in a 
    /// courtroom - a strict judge (lower value like 0.01) needs very strong evidence before making a decision, resulting 
    /// in fewer splits and a simpler tree. A more lenient judge (higher value like 0.1) will accept weaker evidence, 
    /// potentially creating more splits and a more complex tree. If your tree seems too simple, you might increase this 
    /// value slightly; if it's too complex, you might decrease it.</para>
    /// </remarks>
    public double SignificanceLevel { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the influence function of the response in the conditional inference test.
    /// </summary>
    /// <value>The statistical test type, defaulting to TTest.</value>
    /// <remarks>
    /// <para>
    /// The tree tests independence with the permutation test of the linear statistic <c>sum g(x) h(y)</c>
    /// (Hothorn et al. 2006). <see cref="TestStatisticType.MannWhitneyU"/> uses the ranks of the response as
    /// <c>h</c>, which makes the split tests Wilcoxon-Mann-Whitney tests and the covariate tests Spearman-type rank
    /// tests, robust to outlying responses. Every other value uses the response itself (the paper's default for a
    /// numeric response), whose two-sample statistic is the permutation analogue of the t-test.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this at the default for ordinary numeric targets. Choose MannWhitneyU when the
    /// target has extreme values you do not want a few rows to dominate: the tests then only look at the target's order.</para>
    /// </remarks>
    public TestStatisticType StatisticalTest { get; set; } = TestStatisticType.TTest;

    /// <summary>
    /// Gets or sets the maximum number of parallel operations when building the tree.
    /// </summary>
    /// <value>The maximum degree of parallelism, defaulting to the number of processor cores available.</value>
    /// <remarks>
    /// <para>
    /// This setting controls how many CPU cores the algorithm will use when building the tree.
    /// Higher values can speed up training on multi-core systems but may increase memory usage.
    /// The default uses all available processor cores for maximum performance.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many parts of the tree-building process can happen at the 
    /// same time. By default, it uses all the processing power your computer has available (all CPU cores). Think of it 
    /// like having multiple workers building different branches of the tree simultaneously. This makes the process faster, 
    /// but sometimes uses more memory. If your computer is struggling with memory issues when building large trees, you 
    /// might want to reduce this number (e.g., to half the number of cores). For most users, the default setting works 
    /// well and provides the best performance.</para>
    /// </remarks>
    public int MaxDegreeOfParallelism { get; set; } = Environment.ProcessorCount;
}
