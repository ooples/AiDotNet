using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.Tabular;

/// <summary>
/// The pre-training of TabNet (Arik and Pfister 2021, section 3): some cells of each row are hidden, and a decoder has to recover
/// them from what the encoder makes of the rest.
/// </summary>
/// <remarks>
/// As in the pytorch-tabnet package: one output layer after the sum of the decoder's steps, and a loss that is averaged over the
/// hidden values of a row and divides squared errors by the feature's variance in the batch.
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class TabNetPretrainingTask<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly TabNetAttentiveEncoderLayer<T> _encoder;
    private readonly TabNetOptions<T> _options;
    private readonly Random _random;
    private readonly Tensor<T>? _membership;
    private readonly Tensor<T>[] _sharedWeights;
    private readonly Tensor<T>[] _stepWeights;
    private readonly Tensor<T> _outputWeights;
    private readonly GhostBatchNormalization<T>[] _norms;

    internal TabNetPretrainingTask(IEngine engine, TabNetAttentiveEncoderLayer<T> encoder, TabNetOptions<T> options, Random random)
    {
        _engine = engine;
        _encoder = encoder;
        _options = options;
        _random = random;
        _membership = encoder.GroupMembership();
        int width = options.OutputDimension, shared = options.PretrainingNumSharedLayers, own = options.PretrainingNumStepSpecificLayers;
        _sharedWeights = Linear(shared);
        _stepWeights = Linear(encoder.StepCount * own);
        _outputWeights = TabNetAttentiveEncoderLayer<T>.GlorotUniform(engine, random, width, encoder.FeatureCount);
        _norms = Enumerable.Range(0, encoder.StepCount * (shared + own))
            .Select(_ => new GhostBatchNormalization<T>(2 * width, options.VirtualBatchSize, options.BatchNormalizationMomentum)).ToArray();
        DecoderParameters = _sharedWeights.Concat(_stepWeights).Append(_outputWeights)
            .Concat(Training.TapeTrainingStep<T>.CollectParameters(_norms, -1)).ToArray();
        Parameters = encoder.EncoderParameters().Concat(DecoderParameters).ToArray();

        Tensor<T>[] Linear(int count) => Enumerable.Range(0, count)
            .Select(_ => TabNetAttentiveEncoderLayer<T>.GlorotUniform(engine, random, width, 2 * width)).ToArray();
    }

    /// <summary>
    /// The decoder's weights: the shared layers, each step's own ones and the output layer, then the scale and shift of each norm.
    /// </summary>
    internal IReadOnlyList<Tensor<T>> DecoderParameters { get; }

    /// <summary>The weights the task trains.</summary>
    internal IReadOnlyList<Tensor<T>> Parameters { get; }

    /// <summary>One epoch in random order, as the data of <see cref="Loss"/>.</summary>
    internal IEnumerable<IReadOnlyList<Tensor<T>>> Batches(Tensor<T> rows)
    {
        int count = rows.Shape[0], width = rows.Shape[1], groups = _encoder.GroupCount;
        var table = rows.Contiguous().Cast<double>().ToArray();
        var order = Enumerable.Range(0, count).ToArray();
        for (int i = count - 1; i > 0; i--)
        {
            int other = _random.Next(i + 1);
            (order[i], order[other]) = (order[other], order[i]);
        }
        for (int start = 0; start < count; start += _options.PretrainingBatchSize)
        {
            int size = Math.Min(_options.PretrainingBatchSize, count - start);
            var batch = new double[size * width];
            for (int row = 0; row < size; row++) Array.Copy(table, order[start + row] * width, batch, row * width, width);
            var hidden = new double[size * groups];
            for (int i = 0; i < hidden.Length; i++) hidden[i] = _random.NextDouble() < _options.PretrainingMaskingRate ? 1.0 : 0.0;
            yield return new[]
            {
                new Tensor<double>(batch, new[] { size, width }).Cast<T>(), new Tensor<double>(hidden, new[] { size, groups }).Cast<T>(),
            };
        }
    }

    /// <summary>The loss of recovering the hidden cells.</summary>
    /// <param name="data">The rows, and a 1 for each hidden mask group of each row, <c>[rows, groups]</c>.</param>
    internal Tensor<T> Loss(IReadOnlyList<Tensor<T>> data)
    {
        var features = _encoder.Embed(data[0]);
        var hidden = _membership is null ? data[1] : _engine.TensorMatMul(data[1], _membership);
        var visible = _engine.TensorMultiply(features, OneMinus(hidden));
        var decisions = _encoder.Decide(visible, OneMinus(data[1]), null, out _);
        var recovered = _engine.TensorMatMul(decisions.Select((decision, step) => TabNetAttentiveEncoderLayer<T>.Transform(
            _engine, decision, step, _options.PretrainingNumStepSpecificLayers, _sharedWeights, _stepWeights, _norms))
            .Aggregate(_engine.TensorAdd), _outputWeights);

        int rows = features.Shape[0];
        var error = _engine.TensorMultiply(_engine.TensorSubtract(recovered, features), hidden);
        var mean = _engine.ReduceMean(features, new[] { 0 }, keepDims: true);
        var centered = _engine.TensorSubtract(features, mean);
        var variance = _engine.TensorDivideScalar(_engine.ReduceSum(_engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: true),
            Ops.FromDouble(Math.Max(1, rows - 1)));
        // A feature with one value in the whole batch is measured by that value, and by 1 if the value is 0.
        var scale = ReplaceZeros(variance, ReplaceZeros(mean, Tensor<T>.CreateDefault(mean._shape, Ops.One)));
        var relative = _engine.TensorDivide(_engine.TensorMultiply(error, error), scale);
        var count = _engine.TensorAddScalar(_engine.ReduceSum(hidden, new[] { 1 }, keepDims: true), Ops.FromDouble(1e-9));
        return _engine.TensorDivideScalar(_engine.ReduceSum(
            _engine.TensorDivide(_engine.ReduceSum(relative, new[] { 1 }, keepDims: true), count), new[] { 0, 1 }, keepDims: false),
            Ops.FromDouble(rows));
    }

    private Tensor<T> OneMinus(Tensor<T> x) => _engine.ScalarMinusTensor(Ops.One, x);

    private Tensor<T> ReplaceZeros(Tensor<T> x, Tensor<T> replacement)
        => _engine.TensorAdd(x, _engine.TensorMultiply(_engine.TensorEquals(x, new Tensor<T>(x._shape)), replacement));
}
