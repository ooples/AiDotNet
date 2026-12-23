using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Gaussian Naive Bayes classifier for continuous features.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Gaussian Naive Bayes assumes that the continuous features follow a Gaussian (normal)
/// distribution within each class. It estimates the mean and variance of each feature
/// for each class during training, then uses these to compute the probability density
/// during prediction.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// This classifier works well with continuous data (like measurements: height, weight, temperature).
/// It assumes each feature follows a bell-shaped curve (normal distribution) for each class.
///
/// During training, it learns:
/// - The average value of each feature for each class
/// - How spread out (variance) each feature is for each class
///
/// During prediction, it calculates how likely a new data point is under each class's
/// distribution and picks the most likely class.
///
/// Example use cases:
/// - Classifying iris flowers based on petal/sepal measurements
/// - Medical diagnosis based on patient vitals
/// - Weather prediction based on sensor readings
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create Gaussian Naive Bayes for continuous feature classification
/// var options = new NaiveBayesOptions&lt;double&gt;();
///
/// // Prepare continuous measurement data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by estimating per-class Gaussian parameters (mean, variance)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GaussianNaiveBayes&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using Gaussian probability density function
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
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
public partial class GaussianNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// The mean per class (row) and feature (column).
    /// </summary>
    [Buffer]
    private Matrix<T>? _means;

    /// <summary>
    /// The variance per class (row) and feature (column), smoothing included.
    /// </summary>
    [Buffer]
    private Matrix<T>? _variances;

    /// <summary>
    /// Initializes a new instance of the GaussianNaiveBayes class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults. Alpha has no effect here.</param>
    public GaussianNaiveBayes(NaiveBayesOptions<T>? options = null)
        : base(options)
    {
    }

    private protected override bool LearnsFromRowWeights => true;

    /// <summary>
    /// Computes the mean and variance of every feature in every class.
    /// </summary>
    /// <param name="x">The training features matrix.</param>
    /// <param name="y">The training labels vector.</param>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        RefuseUnused(nameof(Options.FeatureAlphas), Options.FeatureAlphas is not null);
        RefuseUnused(nameof(Options.MinCategories), Options.MinCategories is not null);
        if (Options.ClassPriors is { } priors && Math.Abs(priors.Sum() - 1.0) > 1e-8)
        {
            throw new InvalidOperationException($"ClassPriors must sum to 1, but sum to {priors.Sum()}.");
        }

        double[] values = SVM.SvmTrainingRows.Finite(x, nameof(x));
        double largest = LargestVariance(values, x.Rows), smoothing = Options.VarianceSmoothing * largest;
        // Every feature is constant, so any width will do: the classes differ only in their priors.
        if (largest == 0.0) smoothing = Options.VarianceSmoothing;
        var means = new double[NumClasses * NumFeatures];
        var variances = new double[means.Length];
        for (int i = 0; i < x.Rows; i++)
        {
            double weight = RowWeights[i];
            if (weight == 0.0) continue;
            int at = RowClasses[i] * NumFeatures;
            weight /= ClassWeights[RowClasses[i]];
            for (int j = 0; j < NumFeatures; j++) means[at + j] += weight * values[i * NumFeatures + j];
        }

        for (int i = 0; i < x.Rows; i++)
        {
            double weight = RowWeights[i];
            if (weight == 0.0) continue;
            int at = RowClasses[i] * NumFeatures;
            weight /= ClassWeights[RowClasses[i]];
            for (int j = 0; j < NumFeatures; j++)
            {
                double deviation = values[i * NumFeatures + j] - means[at + j];
                variances[at + j] += weight * deviation * deviation;
            }
        }

        _means = DoubleArrays.ToMatrix<T>(means, NumClasses, NumFeatures);
        double[] logPriors = DoubleArrays.From(LogPriors ?? new Vector<T>(NumClasses));
        for (int k = 0; k < variances.Length; k++)
        {
            int c = k / NumFeatures;
            if (ClassWeights[c] == 0.0)
            {
                if (!double.IsNegativeInfinity(logPriors[c]))
                    throw new ArgumentException("Every row of a class weighs 0, so its mean and variance are unknown.", nameof(y));
                variances[k] = 1.0;
                continue;
            }

            variances[k] += smoothing;
            if (variances[k] > 0.0) continue;
            throw new InvalidOperationException(
                $"Feature {k % NumFeatures} is constant within a class, which needs a VarianceSmoothing above 0.");
        }

        // A narrow type can round a tiny variance to zero; keep the smallest it can hold.
        _variances = DoubleArrays.ToMatrix<T>(variances, NumClasses, NumFeatures);
        for (double[] kept = DoubleArrays.From(_variances); kept.Any(v => v <= 0.0); kept = DoubleArrays.From(_variances))
        {
            for (int k = 0; k < kept.Length; k++) variances[k] *= kept[k] <= 0.0 ? 2.0 : 1.0;
            _variances = DoubleArrays.ToMatrix<T>(variances, NumClasses, NumFeatures);
        }
    }

    // The largest variance of a feature over all rows, unweighted as in scikit-learn.
    private double LargestVariance(double[] values, int rows)
    {
        var means = new double[NumFeatures];
        var sums = new double[NumFeatures];
        for (int i = 0; i < rows; i++)
        {
            // The running mean and squared deviations of Welford, exact for a constant feature.
            for (int j = 0; j < NumFeatures; j++)
            {
                double value = values[i * NumFeatures + j], deviation = value - means[j];
                means[j] += deviation / (i + 1);
                sums[j] += deviation * (value - means[j]);
            }
        }

        return sums.Max() / rows;
    }

    /// <inheritdoc/>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex) => SingleSampleLogLikelihood(sample, classIndex);

    private protected override double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        if (_means is null || _variances is null) throw new InvalidOperationException("Model must be trained before prediction.");
        double[] means = DoubleArrays.From(_means), variances = DoubleArrays.From(_variances);
        var constants = new double[NumClasses];
        for (int k = 0; k < variances.Length; k++) constants[k / NumFeatures] -= 0.5 * Math.Log(2.0 * Math.PI * variances[k]);
        return PerRowAndClass(rows, (row, c) =>
        {
            double sum = 0.0;
            for (int j = 0, a = row * NumFeatures, b = c * NumFeatures; j < NumFeatures; j++, a++, b++)
            {
                double deviation = values[a] - means[b];
                sum += deviation * deviation / variances[b];
            }

            return constants[c] - 0.5 * sum;
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["VarianceSmoothing"] = Options.VarianceSmoothing;
        return metadata;
    }
}
