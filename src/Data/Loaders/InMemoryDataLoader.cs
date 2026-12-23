using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Data.Loaders;

/// <summary>
/// A simple in-memory data loader for supervised learning data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The input data type (e.g., Matrix&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <typeparam name="TOutput">The output data type (e.g., Vector&lt;T&gt;, Tensor&lt;T&gt;).</typeparam>
/// <remarks>
/// <para>
/// InMemoryDataLoader is the simplest way to create a data loader from existing data.
/// It's ideal for:
/// - Small to medium datasets that fit in memory
/// - Quick prototyping and testing
/// - Converting raw arrays or matrices to the IDataLoader interface
/// </para>
/// <para><b>For Beginners:</b> This is the easiest data loader to use. Simply pass your
/// feature data (X) and label data (Y) to the constructor, and you're ready to train!
///
/// **Example:**
/// ```csharp
/// // Create feature matrix and label vector
/// var features = new Matrix&lt;double&gt;(100, 5);  // 100 samples, 5 features
/// var labels = new Vector&lt;double&gt;(100);       // 100 labels
///
/// // Create the loader
/// var loader = new InMemoryDataLoader&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;(features, labels);
///
/// // Use with AiModelBuilder
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
/// var model = new SimpleRegression&lt;double&gt;();
///
/// var result = await builder
///     .ConfigureDataLoader(loader)
///     .ConfigureModel(model)
///     .BuildAsync();
/// ```
/// </para>
/// </remarks>
public class InMemoryDataLoader<T, TInput, TOutput> : InputOutputDataLoaderBase<T, TInput, TOutput>
{
    private readonly TInput _features;
    private readonly TOutput _labels;
    private readonly int _sampleCount;
    private readonly int _featureCount;
    private readonly int _outputDimension;

    /// <inheritdoc/>
    public override AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput>? RowData { get; }

    /// <inheritdoc/>
    public override string Name => "InMemoryDataLoader";

    /// <inheritdoc/>
    public override string Description => "In-memory data loader for supervised learning";

    /// <inheritdoc/>
    public override int TotalCount => _sampleCount;

    /// <inheritdoc/>
    public override int FeatureCount => _featureCount;

    /// <inheritdoc/>
    public override int OutputDimension => _outputDimension;

    /// <summary>
    /// Creates a new in-memory data loader with the specified features and labels.
    /// </summary>
    /// <param name="features">The input features (X data).</param>
    /// <param name="labels">The output labels (Y data).</param>
    /// <exception cref="ArgumentNullException">Thrown when features or labels is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the sample counts don't match.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The features are your input data - the information you use to make predictions.
    /// The labels are the correct answers you're trying to predict.
    ///
    /// For example, if you're predicting house prices:
    /// - Features: Square footage, number of bedrooms, location (as numbers)
    /// - Labels: The actual house prices
    ///
    /// Both must have the same number of samples (rows).
    /// </para>
    /// </remarks>
    public InMemoryDataLoader(TInput features, TOutput labels)
    {
        if (features is null)
        {
            throw new ArgumentNullException(nameof(features), "Features cannot be null.");
        }

        if (labels is null)
        {
            throw new ArgumentNullException(nameof(labels), "Labels cannot be null.");
        }

        _features = features;
        _labels = labels;

        // Determine sample count and dimensions based on input types
        (_sampleCount, _featureCount) = GetInputDimensions(features);
        var (labelCount, outputDim) = GetOutputDimensions(labels);
        _outputDimension = outputDim;

        if (_sampleCount != labelCount)
        {
            throw new ArgumentException(
                $"Feature sample count ({_sampleCount}) must match label sample count ({labelCount}).",
                nameof(labels));
        }
    }

    /// <summary>
    /// Creates a new in-memory data loader with sample weights or other per-row training data.
    /// </summary>
    /// <param name="features">The input features (X data).</param>
    /// <param name="labels">The output labels (Y data).</param>
    /// <param name="rowData">The per-row data, in the row order of <paramref name="features"/>.</param>
    /// <exception cref="ArgumentNullException">An argument is null.</exception>
    /// <exception cref="ArgumentException">A setting does not have one entry per row.</exception>
    public InMemoryDataLoader(TInput features, TOutput labels, AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput> rowData)
        : this(features, labels)
    {
        RowData = rowData ?? throw new ArgumentNullException(nameof(rowData));
        AiDotNet.Helpers.TrainingRows.Validate(rowData, _sampleCount);
    }

    /// <inheritdoc/>
    protected override Task LoadDataCoreAsync(CancellationToken cancellationToken)
    {
        // Data is already in memory - just initialize indices
        LoadedFeatures = _features;
        LoadedLabels = _labels;
        InitializeIndices(_sampleCount);
        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    protected override void UnloadDataCore()
    {
        LoadedFeatures = default;
        LoadedLabels = default;
        Indices = null;
    }

    /// <inheritdoc/>
    protected override (TInput Features, TOutput Labels) ExtractBatch(int[] indices)
    {
        // Extract features and labels at the given indices
        return (ExtractFeatures(indices), ExtractLabels(indices));
    }

    /// <inheritdoc/>
    public override (IInputOutputDataLoader<T, TInput, TOutput> Train,
        IInputOutputDataLoader<T, TInput, TOutput> Validation,
        IInputOutputDataLoader<T, TInput, TOutput> Test) Split(
        double trainRatio = 0.7,
        double validationRatio = 0.15,
        int? seed = null)
    {
        EnsureLoaded();
        ValidateSplitRatios(trainRatio, validationRatio);

        var (trainSize, valSize, testSize) = ComputeSplitSizes(_sampleCount, trainRatio, validationRatio);

        var random = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();

        int[] trainIndices;
        int[] valIndices;
        int[] testIndices;
        if (RowData?.QueryGroups is { } queryGroups)
        {
            // Whole groups are shuffled: a ranking group has no meaning when its rows are in different parts.
            (trainIndices, valIndices, testIndices) = AiDotNet.Helpers.TrainingRows.ShuffleGroups(
                queryGroups, trainSize, valSize, testSize, random);
        }
        else
        {
            var shuffledIndices = Enumerable.Range(0, _sampleCount).OrderBy(_ => random.Next()).ToArray();
            trainIndices = shuffledIndices.Take(trainSize).ToArray();
            valIndices = shuffledIndices.Skip(trainSize).Take(valSize).ToArray();
            testIndices = shuffledIndices.Skip(trainSize + valSize).ToArray();
        }

        // Create split loaders
        var trainLoader = CreateSubsetLoader(trainIndices);
        var valLoader = CreateSubsetLoader(valIndices);
        var testLoader = CreateSubsetLoader(testIndices);

        return (trainLoader, valLoader, testLoader);
    }

    /// <summary>
    /// Creates a new loader containing only the data at the specified indices.
    /// </summary>
    private InMemoryDataLoader<T, TInput, TOutput> CreateSubsetLoader(int[] indices)
    {
        var subsetFeatures = ExtractFeatures(indices);
        var subsetLabels = ExtractLabels(indices);
        return AiDotNet.Helpers.TrainingRows.Select(RowData, indices) is { } subsetRowData
            ? new InMemoryDataLoader<T, TInput, TOutput>(subsetFeatures, subsetLabels, subsetRowData)
            : new InMemoryDataLoader<T, TInput, TOutput>(subsetFeatures, subsetLabels);
    }

    /// <summary>
    /// Extracts features at the specified indices.
    /// </summary>
    private TInput ExtractFeatures(int[] indices)
    {
        if (_features is Matrix<T> matrix)
        {
            var result = new Matrix<T>(indices.Length, matrix.Columns);
            for (int i = 0; i < indices.Length; i++)
            {
                result.SetRow(i, matrix.GetRow(indices[i]));
            }
            return CastToDataType<Matrix<T>, TInput>(result);
        }

        if (_features is Tensor<T> tensor)
        {
            // Clone shape but change first dimension (_shape is the tensor's own array: never write to it)
            var newShape = (int[])tensor._shape.Clone();
            newShape[0] = indices.Length;
            var result = new Tensor<T>(newShape);

            for (int i = 0; i < indices.Length; i++)
            {
                TensorCopyHelper.CopySample(tensor, result, indices[i], i);
            }
            return CastToDataType<Tensor<T>, TInput>(result);
        }

        throw new NotSupportedException($"Unsupported input type: {typeof(TInput).Name}");
    }

    /// <summary>
    /// Extracts labels at the specified indices.
    /// </summary>
    private TOutput ExtractLabels(int[] indices)
    {
        if (_labels is Vector<T> vector)
        {
            var result = BatchGather.Elements(vector, indices);
            return CastToDataType<Vector<T>, TOutput>(result);
        }

        if (_labels is Tensor<T> tensor)
        {
            // Clone shape but change first dimension (_shape is the tensor's own array: never write to it)
            var newShape = (int[])tensor._shape.Clone();
            newShape[0] = indices.Length;
            var result = new Tensor<T>(newShape);

            for (int i = 0; i < indices.Length; i++)
            {
                TensorCopyHelper.CopySample(tensor, result, indices[i], i);
            }
            return CastToDataType<Tensor<T>, TOutput>(result);
        }

        if (_labels is Matrix<T> matrix)
        {
            // Multi-output (n×H) target: gather the requested ROWS, preserving all output columns (horizons).
            var result = BatchGather.Rows(matrix, indices);

            return CastToDataType<Matrix<T>, TOutput>(result);
        }

        throw new NotSupportedException($"Unsupported output type: {typeof(TOutput).Name}");
    }

    /// <summary>
    /// Casts a source type to a target type using implicit boxing.
    /// </summary>
    /// <remarks>
    /// This helper method avoids the explicit upcast to object that code analyzers
    /// flag as unnecessary. The boxing happens implicitly when assigning to object.
    /// </remarks>
    private static TTarget CastToDataType<TSource, TTarget>(TSource source) where TSource : class
    {
        // Boxing happens implicitly here, avoiding the explicit upcast warning
        object boxed = source;
        // Cast from boxed object to target type
        if (boxed is TTarget result)
        {
            return result;
        }
        throw new InvalidCastException($"Cannot cast {typeof(TSource).Name} to {typeof(TTarget).Name}");
    }

    /// <summary>
    /// Gets dimensions from the input features.
    /// </summary>
    private static (int SampleCount, int FeatureCount) GetInputDimensions(TInput input)
    {
        if (input is Matrix<T> matrix)
        {
            return (matrix.Rows, matrix.Columns);
        }

        if (input is Tensor<T> tensor)
        {
            int features = tensor.Shape.Length > 1 ? tensor.Shape[1] : 1;
            return (tensor.Shape[0], features);
        }

        throw new NotSupportedException($"Unsupported input type: {typeof(TInput).Name}");
    }

    /// <summary>
    /// Gets dimensions from the output labels.
    /// </summary>
    private static (int SampleCount, int OutputDimension) GetOutputDimensions(TOutput output)
    {
        if (output is Vector<T> vector)
        {
            return (vector.Length, 1);
        }

        if (output is Tensor<T> tensor)
        {
            int outputDim = tensor.Shape.Length > 1 ? tensor.Shape[1] : 1;
            return (tensor.Shape[0], outputDim);
        }

        if (output is Matrix<T> matrix)
        {
            // Multi-output (n×H) target: n samples, H output dimensions (horizons).
            return (matrix.Rows, matrix.Columns);
        }

        throw new NotSupportedException($"Unsupported output type: {typeof(TOutput).Name}");
    }
}
