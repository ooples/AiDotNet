using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Complement Naive Bayes classifier designed for imbalanced datasets.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Complement Naive Bayes (CNB) addresses some of the drawbacks of the standard
/// Multinomial Naive Bayes, particularly on imbalanced datasets. Instead of
/// computing P(feature|class), it computes P(feature|NOT class).
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Think of it this way: instead of asking "how likely is this word in spam?",
/// CNB asks "how unlikely is this word in NOT-spam?"
///
/// This helps when:
/// - One class has many more examples than others
/// - Features are not uniformly distributed across classes
/// - Standard Multinomial NB is biased toward the majority class
///
/// Example: In text classification with 95% non-spam and 5% spam,
/// standard NB might always predict non-spam. CNB corrects this.
///
/// CNB is particularly effective for:
/// - Text classification with imbalanced classes
/// - Sentiment analysis
/// - Topic categorization
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Complement NB for imbalanced text classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare word count features (term-frequency vectors)
/// var features = new Matrix&lt;double&gt;(4, 3);
/// features[0, 0] = 3; features[0, 1] = 0; features[0, 2] = 1; // Class 0
/// features[1, 0] = 2; features[1, 1] = 0; features[1, 2] = 2; // Class 0
/// features[2, 0] = 0; features[2, 1] = 3; features[2, 2] = 1; // Class 1
/// features[3, 0] = 0; features[3, 1] = 2; features[3, 2] = 2; // Class 1
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 1, 1 });
///
/// // Train using complement class statistics to handle imbalance
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ComplementNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class using complement likelihood ratio
/// var newSample = new Matrix&lt;double&gt;(1, 3);
/// newSample[0, 0] = 3; newSample[0, 1] = 0; newSample[0, 2] = 1;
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
[ResearchPaper("Tackling the Poor Assumptions of Naive Bayes Text Classifiers", "https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf", Year = 2003, Authors = "Jason D. Rennie, Lawrence Shih, Jaime Teevan, David R. Karger")]
public partial class ComplementNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// The log probability of each feature (column) in the rows outside each class (row).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _complementLogProbs;

    // Files of older versions can hold a shift that made negative features positive. It is zero in new models.
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _featureMinShift;

    private bool _normalize;

    /// <summary>
    /// Initializes a new instance of the ComplementNaiveBayes class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    /// <param name="normalize">
    /// Whether to divide the weights of each class by their sum, equation 8 of Rennie et al. (2003). The default is false, as
    /// in scikit-learn; the paper's complete method (WCNB) does divide.
    /// </param>
    /// <remarks>
    /// The paper divides because words that always occur together, such as "San Francisco", count double and favour their
    /// class: it helps when the features of some classes depend on each other much more than those of others, as in text
    /// with a large vocabulary. With a few measurements per row it can do harm: on the Iris data set a third of the rows is
    /// classified correctly instead of two thirds, in scikit-learn too. Compare both settings on held-out rows.
    /// </remarks>
    public ComplementNaiveBayes(NaiveBayesOptions<T>? options = null, bool normalize = false)
        : base(options)
    {
        _normalize = normalize;
    }

    private protected override bool LearnsFromRowWeights => true;

    /// <summary>
    /// Computes how likely each feature is outside every class.
    /// </summary>
    /// <param name="x">The training features matrix, with values of zero or more.</param>
    /// <param name="y">The training labels vector.</param>
    /// <exception cref="ArgumentException">A value is negative.</exception>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        RefuseUnused(nameof(Options.MinCategories), Options.MinCategories is not null);
        double[] sums = FeatureSums(x, (values, row) => NonNegative(values, nameof(x), row));
        var logs = new double[sums.Length];
        // With one class there is nothing outside it, and nothing to compare.
        for (int c = 0; c < NumClasses && NumClasses > 1; c++)
        {
            // Added up over the other classes: the total minus this class would cancel when it holds nearly all of it.
            double total = 0.0;
            for (int j = 0; j < NumFeatures; j++)
            {
                double sum = Options.AlphaOf(j);
                for (int other = 0; other < NumClasses; other++) sum += other == c ? 0.0 : sums[other * NumFeatures + j];
                if (!(sum > 0.0))
                {
                    throw new InvalidOperationException($"Feature {j} occurs in one class only, which needs an Alpha above 0.");
                }

                total += logs[c * NumFeatures + j] = sum;
            }

            double size = 0.0;
            for (int j = 0; j < NumFeatures; j++) size -= logs[c * NumFeatures + j] = Math.Log(logs[c * NumFeatures + j] / total);
            if (!_normalize || size == 0.0) continue;
            for (int j = 0; j < NumFeatures; j++) logs[c * NumFeatures + j] /= size;
        }

        _complementLogProbs = DoubleArrays.ToMatrix<T>(logs, NumClasses, NumFeatures);
        _featureMinShift = new Vector<T>(NumFeatures);
    }

    /// <summary>
    /// Sets equal priors unless the options name some. scikit-learn ignores priors here; the paper's decision rule has them.
    /// </summary>
    /// <param name="totalSamples">The number of training rows.</param>
    protected override void ComputeLogPriors(int totalSamples)
    {
        if (Options.ClassPriors is null) LogPriors = FilledVector(NumClasses, NumOps.FromDouble(-Math.Log(NumClasses)));
        else base.ComputeLogPriors(totalSamples);
    }

    /// <inheritdoc/>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex) => SingleSampleLogLikelihood(sample, classIndex);

    private protected override double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        if (_complementLogProbs is null) throw new InvalidOperationException("Model must be trained before prediction.");
        // A row fits a class well when it fits the rest badly, hence the minus sign.
        return Products(Shifted(values, _featureMinShift), rows, Array.ConvertAll(DoubleArrays.From(_complementLogProbs), v => -v));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Normalize"] = _normalize;
        return metadata;
    }
}
