using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Bernoulli Naive Bayes classifier for binary/boolean features.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Bernoulli Naive Bayes is suitable for classification with binary features
/// (features that are either 0 or 1, present or absent). It models each feature
/// as a Bernoulli distribution.
/// </para>
/// <para>
/// Unlike Multinomial Naive Bayes, Bernoulli NB explicitly models the absence of
/// features, making it suitable for problems where "not having" a feature is
/// informative.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works best with yes/no, true/false, or present/absent data:
/// - Does the document contain this word? (yes/no)
/// - Is this feature present? (0 or 1)
/// - Does the user have this attribute?
///
/// The key difference from Multinomial NB is that Bernoulli NB cares about
/// absence - it penalizes when a feature that's usually present for a class
/// is absent in the sample.
///
/// Example use cases:
/// - Document classification with binary word presence (not counts)
/// - Spam detection with binary features
/// - Any classification with boolean attributes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Bernoulli Naive Bayes for binary feature classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare binary feature data (0 = absent, 1 = present)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 1; features[0, 1] = 1; features[0, 2] = 0; // Class 0
/// features[1, 0] = 1; features[1, 1] = 0; features[1, 2] = 0; // Class 0
/// features[2, 0] = 0; features[2, 1] = 1; features[2, 2] = 1; // Class 1
/// features[3, 0] = 0; features[3, 1] = 0; features[3, 2] = 1; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train by learning feature presence/absence probabilities per class
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BernoulliNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using Bernoulli likelihood with absence penalty
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 1; newSample[0, 1] = 1; newSample[0, 2] = 0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Comparison of Event Models for Naive Bayes Text Classification", "https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf")]
public partial class BernoulliNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// The log probability that each feature (column) is present in each class (row).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _logFeatureProbsPresent;

    /// <summary>
    /// The log probability that each feature (column) is absent in each class (row).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _logFeatureProbsAbsent;

    private T _binarizeThreshold;

    /// <summary>
    /// Initializes a new instance of the BernoulliNaiveBayes class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    /// <param name="binarizeThreshold">A feature is present when its value is above this. The default is 0.</param>
    public BernoulliNaiveBayes(NaiveBayesOptions<T>? options = null, double binarizeThreshold = 0.0)
        : base(options)
    {
        if (double.IsNaN(binarizeThreshold)) throw new ArgumentException("The threshold must be a number.", nameof(binarizeThreshold));
        _binarizeThreshold = NumOps.FromDouble(binarizeThreshold);
    }

    private protected override bool LearnsFromRowWeights => true;

    /// <summary>
    /// Computes how likely each feature is present in every class: (rows that have it + alpha) / (rows + 2 alpha).
    /// </summary>
    /// <param name="x">The training features matrix.</param>
    /// <param name="y">The training labels vector.</param>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        RefuseUnused(nameof(Options.MinCategories), Options.MinCategories is not null);
        double[] present = FeatureSums(x, (values, _) => Binarized(values)), absent = new double[present.Length];
        for (int k = 0; k < present.Length; k++)
        {
            double alpha = Options.AlphaOf(k % NumFeatures), rows = ClassWeights[k / NumFeatures], have = present[k];
            present[k] = LogRatio(have + alpha, rows + 2.0 * alpha);
            absent[k] = LogRatio(Math.Max(rows - have, 0.0) + alpha, rows + 2.0 * alpha);
        }

        _logFeatureProbsPresent = DoubleArrays.ToMatrix<T>(present, NumClasses, NumFeatures);
        _logFeatureProbsAbsent = DoubleArrays.ToMatrix<T>(absent, NumClasses, NumFeatures);
    }

    // Turns every value into 1 for present or 0 for absent, in place.
    private double[] Binarized(double[] values)
    {
        double threshold = NumOps.ToDouble(_binarizeThreshold);
        for (int k = 0; k < values.Length; k++) values[k] = values[k] > threshold ? 1.0 : 0.0;
        return values;
    }

    /// <inheritdoc/>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex) => SingleSampleLogLikelihood(sample, classIndex);

    private protected override double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        if (_logFeatureProbsPresent is null || _logFeatureProbsAbsent is null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        double[] present = DoubleArrays.From(_logFeatureProbsPresent), absent = DoubleArrays.From(_logFeatureProbsAbsent);
        // The sum over all features when absent, plus the difference for every present one.
        var none = new double[NumClasses];
        bool finite = true;
        for (int k = 0; k < present.Length; k++)
        {
            finite &= !double.IsInfinity(present[k]) && !double.IsInfinity(absent[k]);
            none[k / NumFeatures] += absent[k];
        }

        values = Binarized(values);
        if (finite)
        {
            double[] sums = Products(values, rows, Array.ConvertAll(Enumerable.Range(0, present.Length).ToArray(), k => present[k] - absent[k]));
            for (int k = 0; k < sums.Length; k++) sums[k] += none[k % NumClasses];
            return sums;
        }

        return PerRowAndClass(rows, (row, c) =>
        {
            double sum = 0.0;
            for (int j = 0, a = row * NumFeatures, b = c * NumFeatures; j < NumFeatures; j++, a++, b++)
            {
                sum += values[a] == 0.0 ? absent[b] : present[b];
            }

            return sum;
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["DistributionType"] = "Bernoulli";
        metadata.AdditionalInfo["BinarizeThreshold"] = NumOps.ToDouble(_binarizeThreshold);
        return metadata;
    }
}
