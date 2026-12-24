using AiDotNet.Attributes;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.NaiveBayes;

/// <summary>
/// Categorical Naive Bayes classifier for categorical/discrete features.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Categorical Naive Bayes handles features that take on discrete categorical values.
/// Unlike Multinomial NB (which works with counts) or Bernoulli NB (which works with
/// binary features), Categorical NB handles multi-valued categorical features directly.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Use this when your features are categories, like:
/// - Color: Red, Blue, Green
/// - Size: Small, Medium, Large
/// - Weather: Sunny, Rainy, Cloudy
///
/// The classifier computes: P(category_value | class) for each feature.
///
/// For example, predicting if someone will buy an umbrella:
/// - P(Rainy | Will Buy) might be high
/// - P(Sunny | Will Buy) might be low
///
/// Features should be encoded as integers (0, 1, 2, ...) representing categories.
///
/// Use Categorical NB when:
/// - Features are truly categorical (not ordinal)
/// - Features can have more than 2 values (otherwise use Bernoulli)
/// - Features are not counts (otherwise use Multinomial)
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for categoricalnaivebayes classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CategoricalNaiveBayes&lt;double&gt;(
///         new NaiveBayesOptions&lt;double&gt; { MinCategories = new[] { 9 } }));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Comparison of Event Models for Naive Bayes Text Classification", "https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf")]
public partial class CategoricalNaiveBayes<T> : NaiveBayesBase<T>
{
    /// <summary>
    /// The number of categories of each feature.
    /// </summary>
    private int[]? _numCategories;

    /// <summary>
    /// The log probability of each category (column) of each feature (row), per class.
    /// </summary>
    private Matrix<T>[]? _categoryLogProbs;

    /// <summary>
    /// Initializes a new instance of the CategoricalNaiveBayes class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    public CategoricalNaiveBayes(NaiveBayesOptions<T>? options = null)
        : base(options)
    {
    }

    private protected override bool LearnsFromRowWeights => true;

    /// <summary>
    /// Computes how likely each category is in every class: (rows that have it + alpha) / (rows + alpha * categories).
    /// </summary>
    /// <param name="x">The training features matrix: category numbers 0, 1, 2 and so on.</param>
    /// <param name="y">The training labels vector.</param>
    /// <exception cref="ArgumentException">A category number is negative.</exception>
    protected override void ComputeClassParameters(Matrix<T> x, Vector<T> y)
    {
        double[] values = NonNegative(SVM.SvmTrainingRows.Finite(x, nameof(x)), nameof(x));
        int[] atLeast = Options.MinCategories ?? new[] { 1 };
        if (atLeast.Length != 1 && atLeast.Length != NumFeatures)
        {
            throw new InvalidOperationException($"MinCategories has {atLeast.Length} entries for {NumFeatures} features.");
        }

        var categories = new int[NumFeatures];
        for (int j = 0; j < NumFeatures; j++) categories[j] = atLeast[atLeast.Length == 1 ? 0 : j];
        for (int at = 0; at < values.Length; at += NumFeatures)
        {
            for (int j = 0; j < NumFeatures; j++)
            {
                double category = values[at + j];
                if (category < categories[j]) continue;
                if (category >= int.MaxValue) throw new ArgumentException($"The category number {category} is too large.", nameof(x));
                categories[j] = (int)category + 1;
            }
        }

        int widest = categories.Max();
        var tables = new double[NumClasses][];
        for (int c = 0; c < NumClasses; c++) tables[c] = new double[NumFeatures * widest];
        for (int row = 0; row < x.Rows; row++)
        {
            double[] table = tables[RowClasses[row]];
            for (int j = 0; j < NumFeatures; j++) table[j * widest + (int)values[row * NumFeatures + j]] += RowWeights[row];
        }

        for (int c = 0; c < NumClasses; c++)
        {
            for (int j = 0; j < NumFeatures; j++)
            {
                double alpha = Options.AlphaOf(j), total = ClassWeights[c] + alpha * categories[j];
                for (int k = 0; k < categories[j]; k++)
                {
                    tables[c][j * widest + k] = LogRatio(tables[c][j * widest + k] + alpha, total);
                }
            }
        }

        _numCategories = categories;
        _categoryLogProbs = Array.ConvertAll(tables, table => DoubleArrays.ToMatrix<T>(table, NumFeatures, widest));
    }

    /// <inheritdoc/>
    protected override T ComputeLogLikelihood(Vector<T> sample, int classIndex) => SingleSampleLogLikelihood(sample, classIndex);

    private protected override double[] ComputeLogLikelihoods(double[] values, int rows)
    {
        if (_numCategories is not { } categories || _categoryLogProbs is null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        NonNegative(values, "input");
        for (int k = 0, feature = 0; k < values.Length; k++, feature = feature + 1 == NumFeatures ? 0 : feature + 1)
        {
            if (values[k] < categories[feature]) continue;
            throw new ArgumentException(
                $"Feature {feature} has category {values[k]}, but training saw only 0 to {categories[feature] - 1}. " +
                "Set MinCategories to reserve room for categories that training may not contain.");
        }

        double[][] tables = Array.ConvertAll(_categoryLogProbs, DoubleArrays.From);
        int widest = _categoryLogProbs[0].Columns;
        return PerRowAndClass(rows, (row, c) =>
        {
            double sum = 0.0;
            for (int j = 0; j < NumFeatures; j++) sum += tables[c][j * widest + (int)values[row * NumFeatures + j]];
            return sum;
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        if (_numCategories is not null)
        {
            metadata.AdditionalInfo["TotalCategories"] = _numCategories.Sum();
            metadata.AdditionalInfo["MaxCategoriesPerFeature"] = _numCategories.Max();
        }

        return metadata;
    }
}
