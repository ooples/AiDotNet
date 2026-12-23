using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Neighbors;

/// <summary>
/// K-Nearest Neighbors classifier that predicts based on the majority class of nearest neighbors.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// K-Nearest Neighbors (KNN) is a non-parametric, instance-based learning algorithm.
/// It stores all training data and classifies new samples by finding the k closest
/// training samples and voting on their class labels.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// KNN is one of the simplest machine learning algorithms. Think of it as "you are the
/// company you keep." To classify something new:
///
/// 1. Find the k most similar training examples
/// 2. Look at their classes
/// 3. Return the most common class
///
/// Example: Classifying a fruit by its weight and color:
/// - New fruit: 150g, red
/// - 3 nearest neighbors: Apple (160g, red), Apple (145g, red), Cherry (10g, red)
/// - Wait! Cherry is much smaller, so it's not really "near"
/// - Actual 3 nearest: Apple, Apple, Orange -> Predicted: Apple
///
/// This is why feature scaling is important for KNN!
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a KNN classifier with k=1, as there are only four rows
/// // Use AiModelBuilder facade for K-nearest-neighbors classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new KNeighborsClassifier&lt;double&gt;(new KNeighborsOptions&lt;double&gt; { NNeighbors = 1 }));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Nearest Neighbor Pattern Classification", "https://doi.org/10.1109/TIT.1967.1053964")]
public partial class KNeighborsClassifier<T> : ProbabilisticClassifierBase<T>
{

    /// <summary>
    /// Gets the KNN specific options.
    /// </summary>
    protected new KNeighborsOptions<T> Options => (KNeighborsOptions<T>)base.Options;

    /// <summary>
    /// Stored training features.
    /// </summary>
    [Buffer]
    private Matrix<T>? _xTrain;

    /// <summary>
    /// Stored training labels.
    /// </summary>
    [Buffer]
    private Vector<T>? _yTrain;

    // Built from the training data at the first prediction, so it is not saved.
    [Scratch]
    private Prepared? _prepared;

    private sealed class Prepared
    {
        internal Prepared(Matrix<T> source, NeighborIndex index, int[] classOfRow)
        {
            Source = source;
            Index = index;
            ClassOfRow = classOfRow;
        }

        internal Matrix<T> Source { get; }

        internal NeighborIndex Index { get; }

        internal int[] ClassOfRow { get; }
    }

    /// <summary>
    /// Initializes a new instance of the KNeighborsClassifier class.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults: the five nearest rows by Euclidean distance.</param>
    public KNeighborsClassifier(KNeighborsOptions<T>? options = null)
        : base(options ?? new KNeighborsOptions<T>(), null, new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Options that are arrays are not saved with the other options.
        state.DeclareExact("KNeighborsClassifier.FeatureWeights", () => Options.FeatureWeights, value => Options.FeatureWeights = value);
        state.ResetWhenAbsent("KNeighborsClassifier.FeatureWeights", () => Options.FeatureWeights = null);
    }

    /// <summary>
    /// Stores the training data.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The class labels.</param>
    /// <exception cref="ArgumentException">A value is not finite, or there are fewer rows than neighbors.</exception>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        if (Options.NNeighbors > x.Rows) throw new ArgumentException($"NNeighbors is {Options.NNeighbors}, but there are only {x.Rows} training rows.", nameof(x));
        Options.Settings().Validate(nameof(Options.NNeighbors), x.Rows, x.Columns);
        SVM.SvmTrainingRows.RequireFinite(x, nameof(x));
        _ = Finite(y.AsTensor().Reshape(y.Length, 1).ToMatrix(), nameof(y));
        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);
        _xTrain = x.Clone();
        _yTrain = y.Clone();
        _prepared = null;
    }

    private static double[] Finite(Matrix<T> matrix, string name) => SVM.SvmTrainingRows.Finite(matrix, name);

    private Prepared Prepare(Matrix<T> xTrain, NeighborSettings settings)
    {
        if (_prepared is { } ready && ReferenceEquals(ready.Source, xTrain) && ready.Index.Fits(settings)) return ready;
        double[] labels = DoubleArrays.From(ClassLabels ?? new Vector<T>(0)), targets = DoubleArrays.From(_yTrain ?? new Vector<T>(0));
        var place = new Dictionary<double, int>();
        for (int c = 0; c < labels.Length; c++) place[labels[c]] = c;
        var prepared = new Prepared(
            xTrain,
            new NeighborIndex(DoubleArrays.From(xTrain), xTrain.Rows, xTrain.Columns, settings),
            Array.ConvertAll(targets, label => place[label]));
        _prepared = prepared;
        return prepared;
    }

    /// <summary>
    /// Predicts the probability of every class: the share of the neighbors' weights that belongs to it.
    /// </summary>
    /// <param name="input">The rows to classify.</param>
    /// <returns>One row per input row and one column per class, in the order of <c>ClassLabels</c>.</returns>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_xTrain is not { } xTrain || _yTrain is null) throw new InvalidOperationException("Model must be trained before prediction.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException($"The input has {input.Columns} columns but the model was trained on {NumFeatures}.", nameof(input));
        }

        double[] queries = Finite(input, nameof(input));
        var settings = Options.Settings();
        settings.Validate(nameof(Options.NNeighbors), xTrain.Rows, xTrain.Columns);
        var prepared = Prepare(xTrain, settings);
        var (indices, weights) = prepared.Index.Find(queries, input.Rows, settings);
        int neighbors = settings.Count, classes = NumClasses;
        var shares = new double[input.Rows * classes];
        for (int i = 0; i < input.Rows; i++)
        {
            double total = 0.0;
            for (int k = i * neighbors; k < (i + 1) * neighbors; k++)
            {
                shares[i * classes + prepared.ClassOfRow[indices[k]]] += weights[k];
                total += weights[k];
            }

            for (int c = i * classes; c < (i + 1) * classes; c++) shares[c] /= total;
        }

        return DoubleArrays.ToMatrix<T>(shares, input.Rows, classes);
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (KNeighborsClassifier<T>)Clone();
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    public Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        // KNN doesn't use gradient-based optimization
        // Return zero gradients for compatibility
        return new Vector<T>(NumFeatures);
    }

    /// <inheritdoc/>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // KNN doesn't use gradient-based optimization
        // This is a no-op for compatibility
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NNeighbors"] = Options.NNeighbors;
        metadata.AdditionalInfo["Metric"] = Options.Metric.ToString();
        metadata.AdditionalInfo["Weights"] = Options.Weights.ToString();
        metadata.AdditionalInfo["TrainingSamples"] = _xTrain?.Rows ?? 0;
        return metadata;
    }
}
