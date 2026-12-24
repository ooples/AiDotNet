using AiDotNet.Attributes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;

namespace AiDotNet.Regression;

/// <summary>
/// Implements K-Nearest Neighbors algorithm for regression, which predicts target values
/// by averaging the values of the K closest training examples.
/// </summary>
/// <remarks>
/// <para>
/// K-Nearest Neighbors (KNN) is a non-parametric and instance-based learning algorithm that makes
/// predictions based on the similarity between the input and training samples. For regression, it computes
/// the average of the target values of the K nearest neighbors to the query point. The algorithm doesn't
/// build an explicit model but instead stores all training examples and performs computations at prediction time.
/// </para>
/// <para><b>For Beginners:</b> K-Nearest Neighbors is like asking your neighbors for advice.
/// 
/// Imagine you want to guess the price of a house:
/// - You look at the K most similar houses to yours (the "nearest neighbors") 
/// - You take the average of their prices as your prediction
/// 
/// The "K" is just how many neighbors you consider. If K=3, you look at the 3 most similar houses.
/// 
/// This approach is:
/// - Simple to understand: similar inputs should have similar outputs
/// - Makes no assumptions about the data's structure
/// - Works well when similar examples in your data actually have similar target values
/// 
/// Unlike most machine learning algorithms, KNN doesn't "learn" patterns during training - it simply
/// remembers all examples and does the real work at prediction time by finding similar examples.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a KNN regression model with K=3 nearest neighbors
/// var options = new KNearestNeighborsOptions { K = 3 };
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Store all training examples (lazy learner)
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new KNearestNeighborsRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict by averaging the K nearest neighbors' values
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 6, 7 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
    [ResearchPaper("Nearest Neighbor Pattern Classification", "https://doi.org/10.1109/TIT.1967.1053964")]
public partial class KNearestNeighborsRegression<T> : NonLinearRegressionBase<T>
{
    private readonly KNearestNeighborsOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    [Buffer]
    private Matrix<T> _xTrain;

    [Buffer]
    private Vector<T> _yTrain;

    // Built from the training data at the first prediction, so it is not saved.
    [Scratch]
    private Prepared? _prepared;

    private sealed class Prepared
    {
        internal Prepared(Matrix<T> source, NeighborIndex index, double[] targets)
        {
            Source = source;
            Index = index;
            Targets = targets;
        }

        internal Matrix<T> Source { get; }

        internal NeighborIndex Index { get; }

        internal double[] Targets { get; }
    }

    /// <summary>
    /// Creates a nearest-neighbor regression.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults: the plain mean of the five nearest rows by Euclidean distance.</param>
    public KNearestNeighborsRegression(KNearestNeighborsOptions? options = null)
    {
        _options = options ?? new KNearestNeighborsOptions();
        _xTrain = new Matrix<T>(0, 0);
        _yTrain = new Vector<T>(0);
    }

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Options that are arrays are not saved with the other options.
        state.DeclareExact("KNearestNeighborsRegression.FeatureWeights", () => _options.FeatureWeights, value => _options.FeatureWeights = value);
        state.ResetWhenAbsent("KNearestNeighborsRegression.FeatureWeights", () =>
        {
            _options.FeatureWeights = null;
            System.Diagnostics.Trace.TraceWarning(
                "This KNearestNeighborsRegression comes from an older version of the library. Up to 0.236.1 it fitted a line through "
                + "the K nearest rows, or weighted them by one over the distance when K was at most one more than the number of "
                + "features. It now predicts their mean, weighted as the Weights option says, so predictions of such a file change.");
        });
    }

    /// <inheritdoc/>
    /// <remarks>False: the model keeps its training rows and has no parameters to start from.</remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override IEnumerable<int> GetActiveFeatureIndices()
        => Enumerable.Range(0, _xTrain.Columns).Where(j => _options.FeatureWeights is not { } weights || j >= weights.Length || weights[j] > 0.0);

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= _xTrain.Columns)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex), $"Feature index must be between 0 and {_xTrain.Columns - 1}.");
        }

        return GetActiveFeatureIndices().Contains(featureIndex);
    }

    /// <inheritdoc/>
    public override int[] GetInputShape() => new[] { _xTrain.Columns };

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => OptimizeModel(x, y);

    /// <summary>
    /// Stores a copy of the training data.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The targets.</param>
    /// <exception cref="ArgumentException">A value is not finite, or there are fewer rows than neighbors.</exception>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        if (_options.K > x.Rows) throw new ArgumentException($"K is {_options.K}, but there are only {x.Rows} training rows.", nameof(x));
        _options.Settings().Validate(nameof(_options.K), x.Rows, x.Columns);
        SvmTrainingRows.RequireFinite(x, nameof(x));
        _ = SvmTrainingRows.Finite(y.AsTensor().Reshape(y.Length, 1).ToMatrix(), nameof(y));
        _xTrain = x.Clone();
        _yTrain = y.Clone();
        _prepared = null;
    }

    /// <summary>
    /// Predicts every row as the weighted mean of its neighbors' targets.
    /// </summary>
    /// <param name="input">The rows.</param>
    /// <returns>One prediction per row.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_xTrain.Rows == 0) throw new InvalidOperationException("The model must be trained before making predictions. Call Train() first.");
        if (input.Columns != _xTrain.Columns)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} columns but the model was trained on {_xTrain.Columns}.", nameof(input));
        }

        double[] queries = SvmTrainingRows.Finite(input, nameof(input));
        var settings = _options.Settings();
        settings.Validate(nameof(_options.K), _xTrain.Rows, _xTrain.Columns);
        if (_prepared is not { } prepared || !ReferenceEquals(prepared.Source, _xTrain) || !prepared.Index.Fits(settings))
        {
            prepared = new Prepared(
                _xTrain,
                new NeighborIndex(DoubleArrays.From(_xTrain), _xTrain.Rows, _xTrain.Columns, settings),
                DoubleArrays.From(_yTrain));
            _prepared = prepared;
        }

        var (indices, weights) = prepared.Index.Find(queries, input.Rows, settings);
        int neighbors = settings.Count;
        var predictions = new double[input.Rows];
        for (int i = 0; i < predictions.Length; i++)
        {
            double sum = 0.0, total = 0.0;
            for (int k = i * neighbors; k < (i + 1) * neighbors; k++)
            {
                sum += weights[k] * prepared.Targets[indices[k]];
                total += weights[k];
            }

            predictions[i] = sum / total;
        }

        return DoubleArrays.ToVector<T>(predictions);
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input) => Predict(RegressionEngineOps2.AsRowMatrix(input))[0];

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance() => new KNearestNeighborsRegression<T>(_options);
}
