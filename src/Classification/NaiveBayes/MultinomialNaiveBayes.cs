using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Multinomial Naive Bayes classifier for discrete count data.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Multinomial Naive Bayes is suitable for classification with discrete features
/// representing counts or frequencies (e.g., word counts in text classification).
/// It models each feature as a multinomial distribution.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works best with count data - things you can count, like:
/// - Number of times each word appears in a document (text classification)
/// - Number of each type of event
/// - Frequency of features in categorical data
///
/// It's the go-to algorithm for spam detection and sentiment analysis!
///
/// During training, it learns how often each feature occurs in each class.
/// During prediction, it calculates which class is most likely given the
/// observed feature counts.
///
/// Example use cases:
/// - Spam detection (word counts in emails)
/// - Topic classification of documents
/// - Sentiment analysis (positive/negative word counts)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Multinomial Naive Bayes for text classification with word counts
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare word count features (bag-of-words representation)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 5; features[0, 1] = 1; features[0, 2] = 0; // Class 0: high word1
/// features[1, 0] = 3; features[1, 1] = 2; features[1, 2] = 0; // Class 0
/// features[2, 0] = 0; features[2, 1] = 1; features[2, 2] = 4; // Class 1: high word3
/// features[3, 0] = 0; features[3, 1] = 2; features[3, 2] = 3; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train by learning word frequency distributions per class
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new MultinomialNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class based on word count likelihoods
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 4; newSample[0, 1] = 1; newSample[0, 2] = 0;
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
public partial class MultinomialNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// The log probability of each feature (column) given each class (row).
    /// </summary>
    [Buffer]
    private Matrix<T>? _logFeatureProbs;

    // Files of older versions can hold a shift that made negative features positive. It is zero in new models.
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMinShift;

    /// <summary>
    /// Initializes a new instance of the MultinomialNaiveBayes class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    public MultinomialNaiveBayes(NaiveBayesOptions<T>? options = null)
        : base(options)
    {
    }

    private protected override bool LearnsFromRowWeights => true;

    /// <summary>
    /// Computes how likely each feature is in every class: (sum of its values + alpha) / (sum over all features).
    /// </summary>
    /// <param name="x">The training features matrix, with values of zero or more.</param>
    /// <param name="y">The training labels vector.</param>
    /// <exception cref="ArgumentException">A value is negative.</exception>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        RefuseUnused(nameof(Options.MinCategories), Options.MinCategories is not null);
        double[] sums = FeatureSums(x, (values, row) => NonNegative(values, nameof(x), row));
        for (int c = 0; c < NumClasses; c++)
        {
            double total = 0.0;
            for (int j = 0; j < NumFeatures; j++) total += sums[c * NumFeatures + j] += Options.AlphaOf(j);
            for (int j = 0; j < NumFeatures; j++) sums[c * NumFeatures + j] = LogRatio(sums[c * NumFeatures + j], total);
        }

        _logFeatureProbs = DoubleArrays.ToMatrix<T>(sums, NumClasses, NumFeatures);
        _featureMinShift = new Vector<T>(NumFeatures);
    }

    /// <inheritdoc/>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex) => SingleSampleLogLikelihood(sample, classIndex);

    private protected override double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        if (_logFeatureProbs is null) throw new InvalidOperationException("Model must be trained before prediction.");
        return Products(Shifted(values, _featureMinShift), rows, DoubleArrays.From(_logFeatureProbs));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["DistributionType"] = "Multinomial";
        return metadata;
    }
}
