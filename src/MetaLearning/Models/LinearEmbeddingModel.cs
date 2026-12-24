using AiDotNet.Attributes;
using System.Globalization;
using System.Text;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.MetaLearning.Models;

/// <summary>
/// A linear embedding model mapping each row of a Matrix input to one embedding row: <c>h_r = W x_r + b</c>.
/// </summary>
/// <remarks>
/// <para>
/// The per-example counterpart of <see cref="LinearVectorModel"/>. Classifier and metric meta-learners -
/// prototypical, matching and relation networks, ANIL's body under its head - consume one embedding per
/// example, which a model emitting one scalar per row cannot supply. The output is <c>[rows, embeddingDim]</c>.
/// </para>
/// <para>
/// Its gradient is exact for any loss. <c>dL/dh</c> comes from differentiating the loss's
/// <see cref="ILossFunction{T}.ComputeTapeLoss"/> on the autodiff tape, so a meta-learner can pass a loss
/// that closes over its own head or metric and train the embedding through it, rather than regressing the
/// embedding onto the labels.
/// </para>
/// <para><b>For Beginners:</b> Where <see cref="LinearVectorModel"/> turns each example into one number, this
/// model turns each example into a short list of numbers (an embedding). Few-shot classifiers compare
/// examples by their embeddings, so they need this richer output.</para>
/// </remarks>
/// <example>
/// <code>
/// var trainX = new Matrix&lt;double&gt;(10, 3);           // 10 examples, 3 features
/// var trainY = new Tensor&lt;double&gt;(new[] { 10, 4 }); // their 4-dimensional embeddings
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Tensor&lt;double&gt;&gt;()
///     .ConfigureModel(new LinearEmbeddingModel(inputDim: 3, embeddingDim: 4))
///     .Build(trainX, trainY);
/// Tensor&lt;double&gt; embeddings = result.Predict(trainX);  // shape [10, 4]
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Tensor<>))]
[ResearchPaper("Pattern Recognition and Machine Learning", "https://www.springer.com/gp/book/9780387310732")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class LinearEmbeddingModel : ModelBase<double, Matrix<double>, Tensor<double>>, ICloneable
{
    /// <summary>W (embeddingDim x inputDim, row-major) followed by b (embeddingDim).</summary>
    [FittedParameter]
    private Vector<double> _parameters;
    // Not readonly: the width and step size are configuration a saved model carries. Generated declared state
    // restores them, so a model loads into an instance constructed with a different width and takes the saved one;
    // as readonly fields the constructed width survived the load beside the saved weights.
    private int _inputDim;
    // The columns in use, in the order given, or null for all of them.
    private int[]? _activeFeatures;
    private int _embeddingDim;
    private double _learningRate;

    /// <summary>
    /// Creates a linear embedding model.
    /// </summary>
    /// <param name="inputDim">Number of input features.</param>
    /// <param name="embeddingDim">Width of each example's embedding.</param>
    /// <param name="learningRate">Learning rate for gradient descent in <see cref="Train"/>. Default is 0.01.</param>
    public LinearEmbeddingModel(int inputDim, int embeddingDim, double learningRate = 0.01)
    {
        Guard.Positive(inputDim);
        Guard.Positive(embeddingDim);
        if (learningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Learning rate must be positive.");
        _inputDim = inputDim;
        _embeddingDim = embeddingDim;
        _learningRate = learningRate;
        int parameterCount = CheckedParameterCount(inputDim, embeddingDim);
        // Distinct values, so every embedding coordinate responds differently to the input from the start.
        _parameters = AiDotNetEngine.Current.TensorMultiplyScalar(
            AiDotNetEngine.Current.TensorArange<double>(1.0, parameterCount + 1.0, 1.0), 0.01).ToVector();
    }

    /// <summary>
    /// Number of parameters (W then b), computed in 64-bit so a shape whose count cannot fit in one vector is
    /// rejected instead of wrapping to a smaller int.
    /// </summary>
    private static int CheckedParameterCount(int inputDim, int embeddingDim)
    {
        long count = (long)embeddingDim * inputDim + embeddingDim;
        if (count > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(embeddingDim),
                $"embeddingDim * inputDim + embeddingDim = {count} exceeds the largest parameter vector ({int.MaxValue}).");
        }

        return (int)count;
    }

    /// <summary>W as an [embeddingDim, inputDim] tensor (row e holds embedding coordinate e's weights).</summary>
    private Tensor<double> Weights()
        => Tensor<double>.FromVector(_parameters.GetSubVector(0, _embeddingDim * _inputDim)).Reshape(_embeddingDim, _inputDim);

    /// <summary>The columns of W for the features in use.</summary>
    private Tensor<double> ActiveWeights()
        => _activeFeatures is { } active ? InputFeatureSelection.Columns(Weights(), active) : Weights();

    /// <summary>The feature columns in use of <paramref name="input"/>.</summary>
    private Tensor<double> Features(Matrix<double> input)
    {
        var samples = Tensor<double>.FromMatrix(input);
        if (_activeFeatures is not { } active) return AiDotNetEngine.Current.TensorNarrow(samples, 1, 0, _inputDim);
        return input.Columns == active.Length ? samples : InputFeatureSelection.Columns(samples, active);
    }

    /// <summary>Gets the width of each example's embedding.</summary>
    public int EmbeddingDimension => _embeddingDim;

    /// <inheritdoc/>
    public override Tensor<double> Predict(Matrix<double> input)
    {
        Guard.NotNull(input);
        if (input.Columns < _inputDim && input.Columns != _activeFeatures?.Length)
            throw new ArgumentException(
                $"Input has {input.Columns} columns but model expects at least {_inputDim}.", nameof(input));

        if (input.Rows == 0) return new Tensor<double>(new[] { 0, _embeddingDim });

        // Y = X W^T + b
        var engine = AiDotNetEngine.Current;
        var bias = Tensor<double>.FromVector(_parameters.GetSubVector(_embeddingDim * _inputDim, _embeddingDim))
            .Reshape(1, _embeddingDim);
        var linear = engine.TensorMatMul(Features(input), engine.TensorTranspose(ActiveWeights()));
        return engine.TensorAdd(linear, engine.TensorBroadcastTo(bias, new[] { input.Rows, _embeddingDim }));
    }

    /// <inheritdoc/>
    public override void Train(Matrix<double> input, Tensor<double> expectedOutput)
    {
        var gradients = ComputeGradients(input, expectedOutput, DefaultLossFunction);
        ApplyGradients(gradients, _learningRate);
    }

    /// <inheritdoc/>
    public override ModelMetadata<double> GetModelMetadata() => new()
    {
        Name = "LinearEmbeddingModel",
        FeatureCount = _inputDim,
        Complexity = _parameters.Length
    };

    /// <inheritdoc/>
    public override IFullModel<double, Matrix<double>, Tensor<double>> WithParameters(Vector<double> parameters)
    {
        var model = new LinearEmbeddingModel(_inputDim, _embeddingDim, _learningRate);
        model.SetParameters(parameters);
        model._activeFeatures = (int[]?)_activeFeatures?.Clone();
        return model;
    }

    object ICloneable.Clone() => DeepCopy();

    /// <inheritdoc/>
    public override ILossFunction<double> DefaultLossFunction => new MeanSquaredErrorLoss<double>();

    /// <inheritdoc/>
    /// <remarks>
    /// <c>dL/dh</c> is the loss's own tape derivative with respect to the whole <c>[rows, embeddingDim]</c>
    /// output, so the target can be anything the loss understands - class labels for a loss that closes over
    /// a metric, or embeddings for a regression loss. The chain rule through <c>h = W x + b</c> is exact.
    /// </remarks>
    public override Vector<double> ComputeGradients(
        Matrix<double> input, Tensor<double> target, ILossFunction<double>? lossFunction = null)
    {
        Guard.NotNull(input);
        Guard.NotNull(target);

        var gradients = new Vector<double>(_parameters.Length);
        if (input.Rows == 0)
        {
            return gradients;
        }

        var predictions = Predict(input);
        var loss = lossFunction ?? DefaultLossFunction;
        var outputGradient = loss.ComputeGradient(predictions, target);

        // dL/dW = G^T X and dL/db = the column sums of G
        var engine = AiDotNetEngine.Current;
        var g = outputGradient.Reshape(input.Rows, _embeddingDim);
        var weightGradient = engine.TensorMatMul(engine.TensorTranspose(g), Features(input));
        if (_activeFeatures is { } active)
        {
            weightGradient = new Tensor<double>(
                InputFeatureSelection.Spread(weightGradient.ToArray(), active, _inputDim), new[] { _embeddingDim, _inputDim });
        }

        var biasGradient = engine.ReduceSum(g, new[] { 0 }, false);
        return engine.Concat(new[]
        {
            weightGradient.Reshape(_embeddingDim * _inputDim),
            biasGradient.Reshape(_embeddingDim),
        }, 0).ToVector();
    }

    /// <inheritdoc/>
    public override void ApplyGradients(Vector<double> gradients, double learningRate)
    {
        Guard.NotNull(gradients);
        if (gradients.Length != _parameters.Length)
            throw new ArgumentException(
                $"Gradient length mismatch: expected {_parameters.Length}, got {gradients.Length}.",
                nameof(gradients));
        if (learningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Learning rate must be positive.");

        // In place, so a caller holding the parameter vector sees the step.
        AiDotNetEngine.Current.Subtract(_parameters, AiDotNetEngine.Current.Multiply(gradients, learningRate))
            .AsSpan().CopyTo(_parameters.AsWritableSpan());
    }

    /// <inheritdoc/>
    public override void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path is required.", nameof(filePath));
        }

        File.WriteAllText(filePath, SerializeParameters());
    }

    /// <inheritdoc/>
    public override void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path is required.", nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException("Model file not found.", filePath);
        }

        DeserializeParameters(File.ReadAllText(filePath));
    }

    /// <inheritdoc/>
    public override void SaveState(Stream stream)
    {
        Guard.NotNull(stream);
        using var writer = new StreamWriter(stream, Encoding.UTF8, 1024, leaveOpen: true);
        writer.Write(SerializeParameters());
        writer.Flush();
    }

    /// <inheritdoc/>
    public override void LoadState(Stream stream)
    {
        Guard.NotNull(stream);
        using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true,
            bufferSize: 1024, leaveOpen: true);
        DeserializeParameters(reader.ReadToEnd());
    }

    /// <summary>
    /// Gets the input columns that the model uses, in the order of the selection.
    /// </summary>
    public override IEnumerable<int> GetActiveFeatureIndices() => InputFeatureSelection.Active(_activeFeatures, _inputDim);

    /// <summary>
    /// Restricts the model to some of its features: training and prediction then ignore the other columns.
    /// </summary>
    /// <param name="featureIndices">Column numbers, starting at 0: at least one, and none twice.</param>
    /// <remarks>
    /// A different selection discards the fit: the parameters go back to the values of a new model, so train again after
    /// changing it. Their number stays the same; those of the features left out have no effect and a gradient of zero.
    /// Full-width selections require the original order. Methods accept all columns or just the selected ones in order.
    /// The selection is saved and
    /// copied with the model.
    /// </remarks>
    public override void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        int[] selection = InputFeatureSelection.Validate(featureIndices, _inputDim);
        if (InputFeatureSelection.IsCurrent(selection, _activeFeatures, _inputDim)) return;
        _activeFeatures = selection.Length == _inputDim ? null : selection;

        // The parameters were fitted together, so the rest would predict wrongly without those of the dropped features.
        _parameters = new LinearEmbeddingModel(_inputDim, _embeddingDim, _learningRate)._parameters;
    }

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <inheritdoc/>
    public override Dictionary<string, double> GetFeatureImportance()
    {
        // A feature's importance is the size of its column of W: how strongly it moves the embedding.
        var importance = new Dictionary<string, double>();
        var engine = AiDotNetEngine.Current;
        var weights = Weights();
        var columnNorms = engine.TensorSqrt(engine.ReduceSum(engine.TensorMultiply(weights, weights), new[] { 0 }, false))
            .ToVector().ToArray();
        for (int c = 0; c < columnNorms.Length; c++)
        {
            importance[$"feature_{c}"] = IsFeatureUsed(c) ? columnNorms[c] : 0.0;
        }

        return importance;
    }

    // The text form: a format tag, the input and embedding widths, then the embeddingDim x inputDim weights and the
    // embeddingDim biases. The widths travel with the values because the value count alone does not determine them:
    // twelve values are (inputDim 5, embeddingDim 2) as readily as (inputDim 2, embeddingDim 4). A model restricted to some
    // features adds a last section with their numbers.
    private const string TextFormatTag = "LinearEmbeddingModel/1";

    private string SerializeParameters()
    {
        string text = string.Join(";",
            TextFormatTag,
            _inputDim.ToString(CultureInfo.InvariantCulture),
            _embeddingDim.ToString(CultureInfo.InvariantCulture),
            string.Join(",", _parameters.Select(p => p.ToString("R", CultureInfo.InvariantCulture))));
        return _activeFeatures is null ? text : text + ";" + string.Join(",", _activeFeatures);
    }

    // The selected columns as text. A model that uses every column writes none, so its text is what it always was.
    private static int[] ParseSelection(string text, int inputDim)
    {
        try
        {
            return InputFeatureSelection.Validate(
                text.Split(',').Select(part => int.Parse(part, NumberStyles.None, CultureInfo.InvariantCulture)), inputDim);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or OverflowException)
        {
            throw new InvalidDataException($"The saved selection of features '{text}' does not fit {inputDim} features.", ex);
        }
    }

    private void DeserializeParameters(string content)
    {
        if (string.IsNullOrWhiteSpace(content))
        {
            _parameters = new Vector<double>(_parameters.Length);
            _activeFeatures = null;
            return;
        }

        var sections = content.Trim().Split(';');
        if (sections.Length is not (4 or 5) || !string.Equals(sections[0], TextFormatTag, StringComparison.Ordinal))
            throw new InvalidDataException(
                $"The parameter text is not in the {TextFormatTag} format (tag;inputDim;embeddingDim;values, then the selected features if any).");
        if (!int.TryParse(sections[1], NumberStyles.None, CultureInfo.InvariantCulture, out int savedInputDim)
            || !int.TryParse(sections[2], NumberStyles.None, CultureInfo.InvariantCulture, out int savedEmbeddingDim)
            || savedInputDim <= 0 || savedEmbeddingDim <= 0)
            throw new InvalidDataException($"The parameter text declares invalid widths '{sections[1]}' x '{sections[2]}'.");

        int expected;
        try
        {
            expected = CheckedParameterCount(savedInputDim, savedEmbeddingDim);
        }
        catch (Exception ex) when (ex is ArgumentException or OverflowException)
        {
            throw new InvalidDataException(
                $"The parameter text declares widths {savedInputDim} x {savedEmbeddingDim}, which no model can hold.", ex);
        }

        var parts = sections[3].Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length != expected)
            throw new InvalidDataException(
                $"The parameter text holds {parts.Length} values but inputDim {savedInputDim} and embeddingDim " +
                $"{savedEmbeddingDim} need {expected}.");

        var values = new double[expected];
        for (int k = 0; k < parts.Length; k++)
        {
            if (!double.TryParse(parts[k], NumberStyles.Float, CultureInfo.InvariantCulture, out values[k]))
                throw new InvalidDataException($"Parameter value {k} ('{parts[k]}') is not a number.");
        }

        _activeFeatures = sections.Length == 5 ? ParseSelection(sections[4], savedInputDim) : null;
        _parameters = new Vector<double>(values);
        _inputDim = savedInputDim;
        _embeddingDim = savedEmbeddingDim;
    }
}
