using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors;

namespace AiDotNet.Tests.IntegrationTests.MetaLearning;

// Implements IParameterizable explicitly — the meta-learning algorithms call
// InterfaceGuard.Parameterizable on options.MetaModel and require the
// runtime type to advertise IParameterizable<double, Matrix<double>, Vector<double>>.
// Without this, every meta-learning algorithm test fails at ctor time with
// "LinearVectorModel does not implement IParameterizable..." even though the
// class already exposes GetParameters / SetParameters / ParameterCount.
internal class LinearVectorModel : IFullModel<double, Matrix<double>, Vector<double>>,
    IParameterizable<double, Matrix<double>, Vector<double>>,
    IGradientComputable<double, Matrix<double>, Vector<double>>,
    ICloneable
{
    private Vector<double> _parameters;
    private readonly int _inputFeatures;

    public LinearVectorModel(int inputFeatures)
    {
        _inputFeatures = inputFeatures;
        _parameters = new Vector<double>(inputFeatures + 1);
        for (int i = 0; i < _parameters.Length; i++)
        {
            _parameters[i] = 0.01 * (i + 1);
        }
    }

    public virtual Vector<double> Predict(Matrix<double> input)
    {
        var output = new Vector<double>(input.Rows);
        for (int r = 0; r < input.Rows; r++)
        {
            double sum = _parameters[_inputFeatures];
            for (int c = 0; c < _inputFeatures && c < input.Columns; c++)
            {
                sum += input[r, c] * _parameters[c];
            }
            output[r] = sum;
        }
        return output;
    }

    public void Train(Matrix<double> input, Vector<double> expectedOutput)
    {
        var gradients = ComputeGradients(input, expectedOutput, DefaultLossFunction);
        ApplyGradients(gradients, 0.01);
    }

    public ModelMetadata<double> GetModelMetadata()
    {
        return new ModelMetadata<double>
        {
            Name = "LinearVectorModel",
            FeatureCount = _inputFeatures,
            Complexity = _parameters.Length
        };
    }

    public Vector<double> GetParameters() => _parameters.Clone();

    public void SetParameters(Vector<double> parameters)
    {
        if (parameters == null)
            throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != _parameters.Length)
            throw new ArgumentException($"Parameter count mismatch: expected {_parameters.Length}, got {parameters.Length}");
        _parameters = parameters.Clone();
    }

    public long ParameterCount => _parameters.Length;
    public bool SupportsParameterInitialization => ParameterCount > 0;

    /// <summary>Returns a model of THIS type carrying <paramref name="parameters"/>.</summary>
    /// <remarks>
    /// Virtual for the same reason <see cref="Predict"/> and <see cref="DeepCopy"/> are: a
    /// non-virtual implementation that hard-codes `new LinearVectorModel(...)` slices any derived
    /// type. IdentityEmbeddingModel came back as a plain LinearVectorModel and silently lost its
    /// identity embedding, which is exactly the scalar collapse its remarks warn about -- and
    /// meta-learning algorithms build an adapted model from a parameter vector routinely, so this
    /// is on the path MbPA actually takes.
    /// </remarks>
    public virtual IFullModel<double, Matrix<double>, Vector<double>> WithParameters(Vector<double> parameters)
    {
        var model = new LinearVectorModel(_inputFeatures);
        model.SetParameters(parameters);
        return model;
    }

    public virtual IFullModel<double, Matrix<double>, Vector<double>> DeepCopy()
    {
        var copy = new LinearVectorModel(_inputFeatures);
        copy.SetParameters(_parameters);
        return copy;
    }

    public virtual IFullModel<double, Matrix<double>, Vector<double>> Clone()
    {
        return DeepCopy();
    }

    object ICloneable.Clone()
    {
        return DeepCopy();
    }

    public ILossFunction<double> DefaultLossFunction => new MeanSquaredErrorLoss<double>();

    public Vector<double> ComputeGradients(Matrix<double> input, Vector<double> target, ILossFunction<double>? lossFunction = null)
    {
        var gradients = new Vector<double>(_parameters.Length);
        int count = Math.Min(input.Rows, target.Length);
        if (count == 0)
        {
            return gradients;
        }

        var predictions = Predict(input);
        double scale = 2.0 / count;
        for (int r = 0; r < count; r++)
        {
            double error = predictions[r] - target[r];
            for (int c = 0; c < _inputFeatures && c < input.Columns; c++)
            {
                gradients[c] += scale * error * input[r, c];
            }
            gradients[_inputFeatures] += scale * error;
        }

        return gradients;
    }

    public void ApplyGradients(Vector<double> gradients, double learningRate)
    {
        int length = Math.Min(gradients.Length, _parameters.Length);
        for (int i = 0; i < length; i++)
        {
            _parameters[i] -= learningRate * gradients[i];
        }
    }

    public byte[] Serialize()
    {
        return Encoding.UTF8.GetBytes(SerializeParameters());
    }

    public void Deserialize(byte[] data)
    {
        if (data == null)
            throw new ArgumentNullException(nameof(data));
        DeserializeParameters(Encoding.UTF8.GetString(data));
    }

    public void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path is required.", nameof(filePath));
        File.WriteAllText(filePath, SerializeParameters());
    }

    public void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path is required.", nameof(filePath));
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Model file not found.", filePath);
        DeserializeParameters(File.ReadAllText(filePath));
    }

    public void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        using var writer = new StreamWriter(stream, Encoding.UTF8, 1024, leaveOpen: true);
        writer.Write(SerializeParameters());
        writer.Flush();
    }

    public void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 1024, leaveOpen: true);
        DeserializeParameters(reader.ReadToEnd());
    }

    public IEnumerable<int> GetActiveFeatureIndices() => Enumerable.Range(0, _inputFeatures);

    public void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
    }

    public bool IsFeatureUsed(int featureIndex) => featureIndex >= 0 && featureIndex < _inputFeatures;

    public Dictionary<string, double> GetFeatureImportance()
    {
        var importance = new Dictionary<string, double>();
        if (_inputFeatures == 0)
        {
            return importance;
        }

        double score = 1.0 / _inputFeatures;
        for (int i = 0; i < _inputFeatures; i++)
        {
            importance[$"feature_{i}"] = score;
        }

        return importance;
    }

    private string SerializeParameters()
    {
        return string.Join(",", _parameters.Select(p => p.ToString("R", CultureInfo.InvariantCulture)));
    }

    private void DeserializeParameters(string content)
    {
        if (string.IsNullOrWhiteSpace(content))
        {
            _parameters = new Vector<double>(_parameters.Length);
            return;
        }

        var parts = content.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        int expectedCount = _inputFeatures + 1;
        if (parts.Length != expectedCount)
        {
            throw new InvalidDataException($"Parameter count mismatch: expected {expectedCount}, got {parts.Length}");
        }

        var vector = new Vector<double>(parts.Length);
        for (int i = 0; i < parts.Length; i++)
        {
            vector[i] = double.Parse(parts[i], CultureInfo.InvariantCulture);
        }

        _parameters = vector;
    }

    public Vector<double> SanitizeParameters(Vector<double> parameters) => parameters;

    public void Dispose() { /* test mock holds no resources */ }
}

internal class SecondOrderMatrixModel : LinearVectorModel, ISecondOrderGradientComputable<double, Matrix<double>, Vector<double>>
{
    public SecondOrderMatrixModel(int inputFeatures) : base(inputFeatures)
    {
    }

    public Vector<double> ComputeSecondOrderGradients(
        List<(Matrix<double> input, Vector<double> target)> adaptationSteps,
        Matrix<double> queryInput,
        Vector<double> queryTarget,
        ILossFunction<double> lossFunction,
        double innerLearningRate)
    {
        var gradients = new Vector<double>((int)ParameterCount);
        for (int i = 0; i < gradients.Length; i++)
        {
            gradients[i] = 0.05 * (i + 1);
        }
        return gradients;
    }

    // Clone is NOT overridden: the base already defines Clone() => DeepCopy(), so repeating it here
    // adds nothing and becomes a cycle the moment DeepCopy is the one that goes.
}

internal class TensorEmbeddingModel : IFullModel<double, Matrix<double>, Tensor<double>>,
    IParameterizable<double, Matrix<double>, Tensor<double>>,
    IGradientComputable<double, Matrix<double>, Tensor<double>>,
    ICloneable
{
    private Vector<double> _parameters;
    private readonly int _inputFeatures;
    private readonly int _embeddingDim;
    private readonly bool _tapeGradients;
    private readonly int _tokens;

    /// <param name="inputFeatures">The input width.</param>
    /// <param name="embeddingDim">The embedding width.</param>
    /// <param name="tapeGradients">
    /// True: <see cref="ComputeGradients"/> differentiates the given loss of the embeddings on a gradient tape, as a
    /// real network does. False: it returns a fixed vector and ignores the loss, like a model that does not honor
    /// the loss override.
    /// </param>
    /// <param name="tokens">
    /// 1: each example embeds to an <c>[embeddingDim]</c> vector. More: the same values reshaped to
    /// <c>[tokens, embeddingDim / tokens]</c>, a sequence of tokens per example, for token-level heads.
    /// </param>
    public TensorEmbeddingModel(int inputFeatures, int embeddingDim, bool tapeGradients = false, int tokens = 1)
    {
        if (tokens < 1 || embeddingDim % tokens != 0)
            throw new ArgumentOutOfRangeException(nameof(tokens), "The embedding width must split evenly into the tokens.");
        _inputFeatures = inputFeatures;
        _embeddingDim = embeddingDim;
        _tapeGradients = tapeGradients;
        _tokens = tokens;
        _parameters = new Vector<double>(inputFeatures * embeddingDim + embeddingDim);
        for (int i = 0; i < _parameters.Length; i++)
        {
            _parameters[i] = 0.01 * (i + 1);
        }
    }

    public Tensor<double> Predict(Matrix<double> input)
    {
        var output = new Tensor<double>(new[] { input.Rows, _embeddingDim });
        for (int r = 0; r < input.Rows; r++)
        {
            for (int e = 0; e < _embeddingDim; e++)
            {
                double sum = _parameters[_inputFeatures * _embeddingDim + e];
                int weightOffset = e * _inputFeatures;
                for (int c = 0; c < _inputFeatures && c < input.Columns; c++)
                {
                    sum += input[r, c] * _parameters[weightOffset + c];
                }
                output[new[] { r, e }] = sum;
            }
        }
        return Tokenize(output, input.Rows);
    }

    private Tensor<double> Tokenize(Tensor<double> embeddings, int rows) => _tokens == 1
        ? embeddings
        : AiDotNet.Tensors.Engines.AiDotNetEngine.Current.Reshape(embeddings, new[] { rows, _tokens, _embeddingDim / _tokens });

    public void Train(Matrix<double> input, Tensor<double> expectedOutput)
    {
        var gradients = ComputeGradients(input, expectedOutput, DefaultLossFunction);
        ApplyGradients(gradients, 0.01);
    }

    public ModelMetadata<double> GetModelMetadata()
    {
        return new ModelMetadata<double>
        {
            Name = "TensorEmbeddingModel",
            FeatureCount = _inputFeatures,
            Complexity = _parameters.Length
        };
    }

    public Vector<double> GetParameters() => _parameters.Clone();

    public void SetParameters(Vector<double> parameters)
    {
        if (parameters == null)
            throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length != _parameters.Length)
            throw new ArgumentException($"Parameter count mismatch: expected {_parameters.Length}, got {parameters.Length}");
        _parameters = parameters.Clone();
    }

    public long ParameterCount => _parameters.Length;
    public bool SupportsParameterInitialization => ParameterCount > 0;

    public IFullModel<double, Matrix<double>, Tensor<double>> WithParameters(Vector<double> parameters)
    {
        var model = new TensorEmbeddingModel(_inputFeatures, _embeddingDim, _tapeGradients, _tokens);
        model.SetParameters(parameters);
        return model;
    }

    public IFullModel<double, Matrix<double>, Tensor<double>> DeepCopy()
    {
        var copy = new TensorEmbeddingModel(_inputFeatures, _embeddingDim, _tapeGradients, _tokens);
        copy.SetParameters(_parameters);
        return copy;
    }

    public IFullModel<double, Matrix<double>, Tensor<double>> Clone()
    {
        return DeepCopy();
    }

    object ICloneable.Clone()
    {
        return DeepCopy();
    }

    public ILossFunction<double> DefaultLossFunction => new MeanSquaredErrorLoss<double>();

    public Vector<double> ComputeGradients(Matrix<double> input, Tensor<double> target, ILossFunction<double>? lossFunction = null)
    {
        if (_tapeGradients)
        {
            // embeddings = X W^T + b, the same function Predict computes, recorded on a tape.
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            var parameters = Tensor<double>.FromVector(_parameters.Clone());
            using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
            int weights = _inputFeatures * _embeddingDim;
            var w = engine.Reshape(engine.TensorSlice(parameters, new[] { 0 }, new[] { weights }), new[] { _embeddingDim, _inputFeatures });
            var b = engine.Reshape(engine.TensorSlice(parameters, new[] { weights }, new[] { _embeddingDim }), new[] { 1, _embeddingDim });
            var x = Tensor<double>.FromMatrix(input);
            var embeddings = engine.TensorAdd(engine.TensorMatMul(x, engine.TensorTranspose(w)),
                engine.TensorBroadcastTo(b, new[] { input.Rows, _embeddingDim }));
            var loss = (lossFunction ?? DefaultLossFunction).ComputeTapeLoss(Tokenize(embeddings, input.Rows), target);
            var tapeGradients = tape.ComputeGradients(loss, new[] { parameters });
            return tapeGradients.TryGetValue(parameters, out var g) ? g.ToVector() : new Vector<double>(_parameters.Length);
        }

        var gradients = new Vector<double>(_parameters.Length);
        for (int i = 0; i < gradients.Length; i++)
        {
            gradients[i] = 0.001 * (i + 1);
        }
        return gradients;
    }

    public void ApplyGradients(Vector<double> gradients, double learningRate)
    {
        int length = Math.Min(gradients.Length, _parameters.Length);
        for (int i = 0; i < length; i++)
        {
            _parameters[i] -= learningRate * gradients[i];
        }
    }

    public byte[] Serialize()
    {
        return Encoding.UTF8.GetBytes(SerializeParameters());
    }

    public void Deserialize(byte[] data)
    {
        if (data == null)
            throw new ArgumentNullException(nameof(data));
        DeserializeParameters(Encoding.UTF8.GetString(data));
    }

    public void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path is required.", nameof(filePath));
        File.WriteAllText(filePath, SerializeParameters());
    }

    public void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path is required.", nameof(filePath));
        if (!File.Exists(filePath))
            throw new FileNotFoundException("Model file not found.", filePath);
        DeserializeParameters(File.ReadAllText(filePath));
    }

    public void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        using var writer = new StreamWriter(stream, Encoding.UTF8, 1024, leaveOpen: true);
        writer.Write(SerializeParameters());
        writer.Flush();
    }

    public void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        using var reader = new StreamReader(stream, Encoding.UTF8, detectEncodingFromByteOrderMarks: true, bufferSize: 1024, leaveOpen: true);
        DeserializeParameters(reader.ReadToEnd());
    }

    public IEnumerable<int> GetActiveFeatureIndices() => Enumerable.Range(0, _inputFeatures);

    public void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
    }

    public bool IsFeatureUsed(int featureIndex) => featureIndex >= 0 && featureIndex < _inputFeatures;

    public Dictionary<string, double> GetFeatureImportance()
    {
        var importance = new Dictionary<string, double>();
        if (_inputFeatures == 0)
        {
            return importance;
        }

        double score = 1.0 / _inputFeatures;
        for (int i = 0; i < _inputFeatures; i++)
        {
            importance[$"feature_{i}"] = score;
        }

        return importance;
    }

    private string SerializeParameters()
    {
        return string.Join(",", _parameters.Select(p => p.ToString("R", CultureInfo.InvariantCulture)));
    }

    private void DeserializeParameters(string content)
    {
        if (string.IsNullOrWhiteSpace(content))
        {
            _parameters = new Vector<double>(_parameters.Length);
            return;
        }

        var parts = content.Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries);
        int expectedCount = _inputFeatures * _embeddingDim + _embeddingDim;
        if (parts.Length != expectedCount)
        {
            throw new InvalidDataException($"Parameter count mismatch: expected {expectedCount}, got {parts.Length}");
        }

        var vector = new Vector<double>(parts.Length);
        for (int i = 0; i < parts.Length; i++)
        {
            vector[i] = double.Parse(parts[i], CultureInfo.InvariantCulture);
        }

        _parameters = vector;
    }

    public Vector<double> SanitizeParameters(Vector<double> parameters) => parameters;

    public void Dispose() { /* test mock holds no resources */ }
}

/// <summary>
/// A <see cref="LinearVectorModel"/> that returns a SINGLE example's raw features instead of a
/// scalar, so it can stand in for MbPA's embedding network f_gamma.
/// </summary>
/// <remarks>
/// MbPA keys its episodic memory on embeddings and retrieves by Euclidean distance between them.
/// Collapsing each example to one scalar, as the base model does, would flatten that geometry to a
/// line and make a nearest-neighbour test unable to distinguish a correct implementation from
/// several incorrect ones. Returning the features verbatim keeps the retrieval geometry something
/// the test can reason about exactly.
///
/// Multi-row inputs keep the base behaviour (one value per row), because that is what the loss and
/// gradient paths inherited from the base class expect. The algorithm embeds one example at a time,
/// so the single-row branch is the one MbPA actually exercises.
/// </remarks>
internal sealed class IdentityEmbeddingModel : LinearVectorModel
{
    private readonly int _featureCount;

    public IdentityEmbeddingModel(int inputFeatures) : base(inputFeatures)
    {
        _featureCount = inputFeatures;
    }

    public override Vector<double> Predict(Matrix<double> input)
    {
        if (input.Rows != 1) return base.Predict(input);

        var embedding = new Vector<double>(_featureCount);
        for (int j = 0; j < _featureCount && j < input.Columns; j++) embedding[j] = input[0, j];
        return embedding;
    }

    /// <inheritdoc />
    /// <remarks>
    /// Overridden alongside <see cref="DeepCopy"/>: without it the base built a plain
    /// LinearVectorModel and the identity embedding vanished mid-test, leaving the retrieval
    /// geometry a line and the nearest-neighbour assertions unable to tell a correct MbPA from
    /// several incorrect ones. `Clone` delegates to DeepCopy, so this was the one remaining path
    /// that sliced the type.
    /// </remarks>
    public override IFullModel<double, Matrix<double>, Vector<double>> WithParameters(Vector<double> parameters)
    {
        var model = new IdentityEmbeddingModel(_featureCount);
        model.SetParameters(parameters);
        return model;
    }
}
