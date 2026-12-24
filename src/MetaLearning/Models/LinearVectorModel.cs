using AiDotNet.Attributes;
using System.Globalization;
using System.Text;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Validation;

namespace AiDotNet.MetaLearning.Models;

/// <summary>
/// A simple linear model mapping Matrix input to Vector output, useful for meta-learning examples and testing.
/// </summary>
/// <remarks>
/// <para>Computes y = X * w + b where w is a weight vector and b is a bias scalar.
/// Provides gradient computation via MSE loss for use with gradient-based meta-learners.</para>
/// <para><b>For Beginners:</b> This is a simple linear model used mainly for testing and
/// demonstrating meta-learning algorithms. It takes a matrix of inputs and produces predictions
/// using a straightforward linear formula (y = inputs * weights + bias). Its simplicity makes
/// it ideal for verifying that meta-learning algorithms like MAML work correctly before
/// scaling up to more complex models.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a simple linear model for meta-learning testing
/// var input = new Matrix&lt;double&gt;(10, 5);  // 10 samples, 5 features
/// var labels = new Vector&lt;double&gt;(10);
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LinearVectorModel(inputDim: 5, learningRate: 0.01))
///     .Build(input, labels);
/// Vector&lt;double&gt; predictions = result.Predict(input);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.MetaLearning)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Pattern Recognition and Machine Learning", "https://www.springer.com/gp/book/9780387310732")]
[ComponentType(ComponentType.MetaLearner)]
[PipelineStage(PipelineStage.Training)]
public partial class LinearVectorModel : ModelBase<double, Matrix<double>, Vector<double>>, ICloneable
{
    [FittedParameter]
    private Vector<double> _parameters;
    // Not readonly: the width and step size are configuration a saved model carries. Generated declared state
    // restores them, so a model loads into an instance constructed with a different width and takes the saved one;
    // as readonly fields the constructed width survived the load beside the saved weights.
    private int _inputDim;
    // The columns in use, in the order given, or null for all of them.
    private int[]? _activeFeatures;
    private double _learningRate;

    /// <summary>
    /// Creates a new linear model with the given input dimension.
    /// </summary>
    /// <param name="inputDim">Number of input features.</param>
    /// <param name="learningRate">Learning rate for gradient descent in <see cref="Train"/>. Default is 0.01.</param>
    public LinearVectorModel(int inputDim, double learningRate = 0.01)
    {
        Guard.Positive(inputDim);
        if (learningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate), "Learning rate must be positive.");
        _inputDim = inputDim;
        _learningRate = learningRate;
        // w_i = 0.01 (i + 1), bias included
        _parameters = AiDotNetEngine.Current.TensorMultiplyScalar(
            AiDotNetEngine.Current.TensorArange<double>(1, inputDim + 2, 1), 0.01).ToVector();
    }

    /// <inheritdoc/>
    public override Vector<double> Predict(Matrix<double> input)
    {
        Guard.NotNull(input);
        var output = new Vector<double>(input.Rows);
        if (input.Columns < _inputDim && input.Columns != _activeFeatures?.Length)
            throw new ArgumentException(
                $"Input has {input.Columns} columns but model expects at least {_inputDim}.", nameof(input));

        if (input.Rows == 0) return output;

        // y = X[:, :d] w + b, over the columns in use
        var engine = AiDotNetEngine.Current;
        var weights = _activeFeatures is { } active ? _parameters.GetElements(active) : _parameters.GetSubVector(0, _inputDim);
        var linear = engine.TensorMatMul(
            Features(input, input.Rows), Tensor<double>.FromVector(weights).Reshape(weights.Length, 1)).Reshape(input.Rows);
        return engine.TensorAddScalar(linear, _parameters[_inputDim]).ToVector();
    }

    /// <summary>The first <paramref name="rows"/> rows of the feature columns in use.</summary>
    private Tensor<double> Features(Matrix<double> input, int rows)
    {
        var engine = AiDotNetEngine.Current;
        var samples = engine.TensorNarrow(Tensor<double>.FromMatrix(input), 0, 0, rows);
        if (_activeFeatures is not { } active) return engine.TensorNarrow(samples, 1, 0, _inputDim);
        return input.Columns == active.Length ? samples : InputFeatureSelection.Columns(samples, active);
    }

    /// <inheritdoc/>
    public override void Train(Matrix<double> input, Vector<double> expectedOutput)
    {
        var gradients = ComputeGradients(input, expectedOutput, DefaultLossFunction);
        ApplyGradients(gradients, _learningRate);
    }

    /// <inheritdoc/>
    public override ModelMetadata<double> GetModelMetadata() => new()
    {
        Name = "LinearVectorModel",
        FeatureCount = _inputDim,
        Complexity = _parameters.Length
    };

    // GetParameters restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
    // SetParameters restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
    // ParameterCount restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
    /// <inheritdoc/>
    public override IFullModel<double, Matrix<double>, Vector<double>> WithParameters(Vector<double> parameters)
    {
        var model = new LinearVectorModel(_inputDim, _learningRate);
        model.SetParameters(parameters);
        model._activeFeatures = (int[]?)_activeFeatures?.Clone();
        return model;
    }

    object ICloneable.Clone() => DeepCopy();

    /// <inheritdoc/>
    public override ILossFunction<double> DefaultLossFunction => new MeanSquaredErrorLoss<double>();

    /// <inheritdoc/>
    public override Vector<double> ComputeGradients(
        Matrix<double> input, Vector<double> target, ILossFunction<double>? lossFunction = null)
    {
        Guard.NotNull(input);
        Guard.NotNull(target);

        var gradients = new Vector<double>(_parameters.Length);
        int count = Math.Min(input.Rows, target.Length);
        if (count == 0)
        {
            return gradients;
        }

        var predictions = Predict(input);

        // Use the provided loss function if available, otherwise fall back to MSE
        var loss = lossFunction ?? DefaultLossFunction;

        // dL/dprediction already carries the loss's own reduction (MSE's 1/n). The chain rule through
        // y = X w + b adds nothing more: it used to divide by the row count a second time, so the model
        // reported 1/n of its loss's gradient and every learner stepping on it moved n times too slowly.
        var lossGradient = loss.ComputeGradient(predictions, target);

        // dL/dw = X^T e and dL/db = sum(e) over the first count rows
        var engine = AiDotNetEngine.Current;
        var errors = lossGradient.GetSubVector(0, count);
        var weightGradient = engine.TensorMatMul(
            engine.TensorTranspose(Features(input, count)), Tensor<double>.FromVector(errors).Reshape(count, 1));
        if (_activeFeatures is { } active)
        {
            weightGradient = new Tensor<double>(
                InputFeatureSelection.Spread(weightGradient.ToArray(), active, _inputDim), new[] { _inputDim, 1 });
        }

        using var biasGradient = new Tensor<double>(new[] { engine.Sum(errors) }, new[] { 1 });
        return engine.Concat(new[] { weightGradient.Reshape(_inputDim), biasGradient }, 0).ToVector();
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
        _parameters = new LinearVectorModel(_inputDim, _learningRate)._parameters;
    }

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <inheritdoc/>
    public override Dictionary<string, double> GetFeatureImportance()
    {
        var importance = new Dictionary<string, double>();
        if (_inputDim == 0)
        {
            return importance;
        }

        // Use absolute weight magnitude as feature importance
        var magnitudes = AiDotNetEngine.Current.Abs(_parameters.GetSubVector(0, _inputDim)).ToArray();
        for (int i = 0; i < magnitudes.Length; i++)
        {
            importance[$"feature_{i}"] = IsFeatureUsed(i) ? magnitudes[i] : 0.0;
        }

        return importance;
    }

    private string SerializeParameters()
    {
        string values = string.Join(",", _parameters.Select(p => p.ToString("R", CultureInfo.InvariantCulture)));
        return _activeFeatures is null ? values : values + ";" + string.Join(",", _activeFeatures);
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

        // The values, then the selected features if there are any.
        var sections = content.Trim().Split(';');
        if (sections.Length > 2)
        {
            throw new InvalidDataException("A saved linear model has its values and at most one selection of features.");
        }

        var parts = sections[0].Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        if (parts.Length < 2)
        {
            throw new InvalidDataException(
                $"A saved linear model needs at least one weight and a bias, got {parts.Length} values.");
        }

        // The saved values are one weight per input feature followed by the bias, so they define the width.
        var parameters = new Vector<double>(parts.Select(part => double.Parse(part, CultureInfo.InvariantCulture)));
        _activeFeatures = sections.Length == 2 ? ParseSelection(sections[1], parts.Length - 1) : null;
        _parameters = parameters;
        _inputDim = parts.Length - 1;
    }
}
