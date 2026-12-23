using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Factories;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>How the weights of a linear layer start.</summary>
internal enum WeightStart
{
    /// <summary>PyTorch's: weights and biases uniform within sqrt(1 / inputs).</summary>
    PyTorch,

    /// <summary>That of PyOD's blocks: weights uniform within sqrt(6 / inputs), biases as in PyTorch.</summary>
    Wide,
}

/// <summary>
/// One block of a <see cref="DenseNetwork{T}"/>: a linear layer, then optionally batch normalization, an activation and
/// dropout, in that order (PyOD's <c>LinearBlock</c>).
/// </summary>
internal sealed class DenseBlock
{
    internal DenseBlock(int inputs, int outputs, ActivationFunction activation = ActivationFunction.Identity,
        bool batchNormalization = false, double dropoutRate = 0.0, WeightStart start = WeightStart.PyTorch, bool bias = true,
        double leakySlope = 0.01)
    {
        Inputs = inputs;
        Outputs = outputs;
        Activation = activation;
        BatchNormalization = batchNormalization;
        DropoutRate = dropoutRate;
        Start = start;
        Bias = bias;
        LeakySlope = leakySlope;
    }

    internal int Inputs { get; }

    internal int Outputs { get; }

    internal ActivationFunction Activation { get; }

    internal bool BatchNormalization { get; }

    internal double DropoutRate { get; }

    internal WeightStart Start { get; }

    /// <summary>
    /// Whether the layer can shift its output: a trained bias, and trained scales and shifts after batch normalization.
    /// </summary>
    internal bool Bias { get; }

    /// <summary>The slope of a leaky ReLU for negative values.</summary>
    internal double LeakySlope { get; }

    internal int ParameterCount => Inputs * Outputs + (!Bias ? 0 : BatchNormalization ? 3 * Outputs : Outputs);
}

/// <summary>
/// A fully connected network with PyTorch's layers and Adam, shared by the neural detectors.
/// </summary>
/// <remarks>
/// All weights are kept in one vector and all running statistics of batch normalization in another, which is what a detector
/// saves. In the vector, each block holds its weights by input and then output, its biases if it has any, and with batch normalization the
/// scales and shifts.
/// </remarks>
internal sealed class DenseNetwork<T>
{
    private const double NormalizationEpsilon = 1e-5;
    private const double NormalizationMomentum = 0.1;

    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly DenseBlock[] _blocks;
    private readonly IActivationFunction<T>?[] _activations;
    // Per block: weights, biases, and with batch normalization scales and shifts
    private readonly Tensor<T>[][] _parameters;
    // Per block with batch normalization: running mean and variance
    private readonly Tensor<T>[][] _statistics;
    private readonly Tensor<T>[][] _gradients;
    private Tensor<T>[][]? _firstMoments;
    private Tensor<T>[][]? _secondMoments;
    private int _steps;

    private DenseNetwork(IReadOnlyList<DenseBlock> blocks, Tensor<T>[][] parameters, Tensor<T>[][] statistics)
    {
        _blocks = blocks.ToArray();
        _activations = blocks.Select(b => b.Activation switch
        {
            ActivationFunction.Identity or ActivationFunction.Linear => null,
            ActivationFunction.LeakyReLU => new LeakyReLUActivation<T>(b.LeakySlope),
            _ => ActivationFunctionFactory<T>.CreateActivationFunction(b.Activation),
        }).ToArray();
        _parameters = parameters;
        _statistics = statistics;
        _gradients = parameters.Select(p => new Tensor<T>[p.Length]).ToArray();
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>A network with PyTorch's random starting weights.</summary>
    internal static DenseNetwork<T> Create(IReadOnlyList<DenseBlock> blocks, Random random)
    {
        var parameters = new double[blocks.Sum(b => b.ParameterCount)];
        var statistics = new double[blocks.Sum(b => b.BatchNormalization ? 2 * b.Outputs : 0)];
        int next = 0;
        int nextStatistic = 0;
        foreach (var block in blocks)
        {
            double biasBound = 1.0 / Math.Sqrt(block.Inputs);
            double bound = block.Start == WeightStart.Wide ? Math.Sqrt(6.0 / block.Inputs) : biasBound;
            for (int i = 0; i < block.Inputs * block.Outputs; i++) parameters[next++] = bound * (2.0 * random.NextDouble() - 1.0);
            for (int i = 0; block.Bias && i < block.Outputs; i++) parameters[next++] = biasBound * (2.0 * random.NextDouble() - 1.0);
            if (!block.BatchNormalization) continue;
            for (int i = 0; block.Bias && i < block.Outputs; i++) parameters[next++] = 1.0;
            if (block.Bias) next += block.Outputs;
            nextStatistic += block.Outputs;
            for (int i = 0; i < block.Outputs; i++) statistics[nextStatistic++] = 1.0;
        }

        return Restore(blocks, AnomalyTensorOps.FromDoubles<T>(parameters, Math.Max(1, parameters.Length)).ToVector(),
            statistics.Length == 0 ? new Vector<T>(0) : AnomalyTensorOps.FromDoubles<T>(statistics, statistics.Length).ToVector());
    }

    /// <summary>The network whose <see cref="Parameters"/> and <see cref="Statistics"/> were saved.</summary>
    internal static DenseNetwork<T> Restore(IReadOnlyList<DenseBlock> blocks, Vector<T> parameters, Vector<T> statistics)
    {
        if (parameters.Length != blocks.Sum(b => b.ParameterCount)
            || statistics.Length != blocks.Sum(b => b.BatchNormalization ? 2 * b.Outputs : 0))
        {
            throw new InvalidOperationException("The saved weights do not fit the layer sizes of this detector.");
        }

        int next = 0;
        int nextStatistic = 0;
        Tensor<T> Take(Vector<T> source, ref int position, params int[] shape)
        {
            int length = shape.Aggregate(1, (a, b) => a * b);
            var piece = Engine.Reshape(source.GetSubVector(position, length).AsTensor(), shape);
            position += length;
            return piece;
        }

        var blockParameters = new Tensor<T>[blocks.Count][];
        var blockStatistics = new Tensor<T>[blocks.Count][];
        for (int i = 0; i < blocks.Count; i++)
        {
            var block = blocks[i];
            var pieces = new List<Tensor<T>>
            {
                Take(parameters, ref next, block.Inputs, block.Outputs),
                // Without a bias these zeros, and the ones and zeros below, never get a gradient
                block.Bias ? Take(parameters, ref next, block.Outputs) : Tensor<T>.CreateZeros(new[] { block.Outputs }),
            };
            blockStatistics[i] = Array.Empty<Tensor<T>>();
            if (block.BatchNormalization)
            {
                pieces.Add(block.Bias ? Take(parameters, ref next, block.Outputs) : Tensor<T>.CreateDefault(new[] { block.Outputs }, Ops.One));
                pieces.Add(block.Bias ? Take(parameters, ref next, block.Outputs) : Tensor<T>.CreateZeros(new[] { block.Outputs }));
                blockStatistics[i] = new[]
                {
                    Take(statistics, ref nextStatistic, block.Outputs), Take(statistics, ref nextStatistic, block.Outputs),
                };
            }

            blockParameters[i] = pieces.ToArray();
        }

        return new DenseNetwork<T>(blocks, blockParameters, blockStatistics);
    }

    /// <summary>All weights, in the order the class describes.</summary>
    internal Vector<T> Parameters => Join(_parameters.Select((p, i) => _blocks[i].Bias ? p : new[] { p[0] }));

    /// <summary>The running means and variances of batch normalization, block by block.</summary>
    internal Vector<T> Statistics => Join(_statistics);

    private static Vector<T> Join(IEnumerable<Tensor<T>[]> pieces)
    {
        var flat = pieces.SelectMany(p => p).Select(p => Engine.Reshape(p, new[] { p.Length })).ToArray();
        return flat.Length == 0 ? new Vector<T>(0) : Engine.TensorConcatenate(flat, 0).ToVector();
    }

    /// <summary>What one training pass keeps for <see cref="Backward"/>.</summary>
    internal sealed class Pass
    {
        internal Pass(int blocks)
        {
            Inputs = new Tensor<T>[blocks];
            BeforeActivation = new Tensor<T>[blocks];
            Normalized = new Tensor<T>?[blocks];
            Deviations = new Tensor<T>?[blocks];
            Masks = new Tensor<T>?[blocks];
        }

        internal Tensor<T>[] Inputs { get; }

        internal Tensor<T>[] BeforeActivation { get; }

        internal Tensor<T>?[] Normalized { get; }

        internal Tensor<T>?[] Deviations { get; }

        internal Tensor<T>?[] Masks { get; }
    }

    /// <summary>The output for new rows: running statistics and no dropout.</summary>
    internal Tensor<T> Forward(Tensor<T> rows, int blocks = int.MaxValue)
    {
        for (int i = 0; i < Math.Min(blocks, _blocks.Length); i++)
        {
            rows = Linear(rows, _parameters[i]);
            if (_blocks[i].BatchNormalization)
            {
                var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(_statistics[i][1], Ops.FromDouble(NormalizationEpsilon)));
                rows = Rescale(AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(rows, _statistics[i][0]), deviation), _parameters[i]);
            }

            rows = _activations[i]?.Activate(rows) ?? rows;
        }

        return rows;
    }

    /// <summary>The output for a training batch: the batch's own statistics, which also move the running ones, and dropout.</summary>
    internal Tensor<T> Forward(Tensor<T> batch, Random random, out Pass pass)
    {
        pass = new Pass(_blocks.Length);
        for (int i = 0; i < _blocks.Length; i++)
        {
            var block = _blocks[i];
            pass.Inputs[i] = batch;
            batch = Linear(batch, _parameters[i]);
            if (block.BatchNormalization)
            {
                var (normalized, deviation) = Normalize(batch, _statistics[i]);
                pass.Normalized[i] = normalized;
                pass.Deviations[i] = deviation;
                batch = Rescale(normalized, _parameters[i]);
            }

            pass.BeforeActivation[i] = batch;
            batch = _activations[i]?.Activate(batch) ?? batch;
            if (block.DropoutRate > 0.0)
            {
                var mask = DropoutMask(batch.Shape[0], batch.Shape[1], block.DropoutRate, random);
                pass.Masks[i] = mask;
                batch = Engine.TensorMultiply(batch, mask);
            }
        }

        return batch;
    }

    /// <summary>
    /// The output for new rows, without dropout, and what <see cref="Backward"/> needs to give the gradient of these rows. For
    /// networks without batch normalization.
    /// </summary>
    internal Tensor<T> Forward(Tensor<T> rows, out Pass pass, int blocks = int.MaxValue)
    {
        pass = new Pass(_blocks.Length);
        for (int i = 0; i < Math.Min(blocks, _blocks.Length); i++)
        {
            if (_blocks[i].BatchNormalization) throw new NotSupportedException("This pass does not support batch normalization.");
            pass.Inputs[i] = rows;
            rows = Linear(rows, _parameters[i]);
            pass.BeforeActivation[i] = rows;
            rows = _activations[i]?.Activate(rows) ?? rows;
        }

        return rows;
    }

    /// <summary>What a dropout layer multiplies its rows by: 0 for a dropped entry, and 1 / (1 - rate) for the others.</summary>
    internal static Tensor<T> DropoutMask(int rows, int columns, double rate, Random random)
    {
        var mask = new double[rows * columns];
        double kept = 1.0 / (1.0 - rate);
        for (int i = 0; i < mask.Length; i++) mask[i] = random.NextDouble() < rate ? 0.0 : kept;
        return AnomalyTensorOps.FromDoubles<T>(mask, rows, columns);
    }

    /// <summary>
    /// Adds the gradients of the weights to those collected since the last <see cref="Step"/>, and returns the gradient of
    /// the pass's input.
    /// </summary>
    /// <param name="pass">The pass.</param>
    /// <param name="gradient">The gradient of its output.</param>
    /// <param name="collect">Whether to keep the gradients of the weights; if not, only the input's is computed.</param>
    /// <param name="blocks">The number of blocks the pass went through.</param>
    internal Tensor<T> Backward(Pass pass, Tensor<T> gradient, bool collect = true, int blocks = int.MaxValue)
    {
        var axis = new[] { 0 };
        for (int i = Math.Min(blocks, _blocks.Length) - 1; i >= 0; i--)
        {
            if (pass.Masks[i] is { } mask) gradient = Engine.TensorMultiply(gradient, mask);
            if (_activations[i] is { } activation)
            {
                gradient = Engine.TensorMultiply(gradient, activation.Derivative(pass.BeforeActivation[i]));
            }

            if (pass.Normalized[i] is { } normalized && pass.Deviations[i] is { } deviation)
            {
                if (collect && _blocks[i].Bias)
                {
                    Collect(i, 2, Engine.ReduceSum(Engine.TensorMultiply(gradient, normalized), axis, false));
                    Collect(i, 3, Engine.ReduceSum(gradient, axis, false));
                }

                gradient = AnomalyTensorOps.MultiplyRow(gradient, _parameters[i][2]);
                var mean = Engine.ReduceMean(gradient, axis, false);
                var slope = Engine.ReduceMean(Engine.TensorMultiply(gradient, normalized), axis, false);
                gradient = AnomalyTensorOps.DivideRow(
                    Engine.TensorSubtract(AnomalyTensorOps.SubtractRow(gradient, mean), AnomalyTensorOps.MultiplyRow(normalized, slope)),
                    deviation);
            }

            if (collect) Collect(i, 0, Engine.TensorMatMul(Engine.TensorTranspose(pass.Inputs[i]), gradient));
            if (collect && _blocks[i].Bias) Collect(i, 1, Engine.ReduceSum(gradient, axis, false));
            gradient = Engine.TensorMatMul(gradient, Engine.TensorTranspose(_parameters[i][0]));
        }

        return gradient;
    }

    /// <summary>One step of Adam (PyTorch's, with the weight decay added to the gradient), after which no gradient is left.</summary>
    /// <param name="normPenalty">Weight of a penalty on the length of every weight matrix, whose gradient is added first.</param>
    internal void Step(double learningRate, double weightDecay, double firstDecay = 0.9, double secondDecay = 0.999,
        double normPenalty = 0.0)
    {
        _firstMoments ??= Zeros();
        _secondMoments ??= Zeros();
        _steps++;
        double rate = learningRate / (1.0 - Math.Pow(firstDecay, _steps));
        double secondCorrection = Math.Sqrt(1.0 - Math.Pow(secondDecay, _steps));
        for (int i = 0; i < _parameters.Length; i++)
        {
            for (int p = 0; p < _parameters[i].Length; p++)
            {
                var gradient = _gradients[i][p];
                if (gradient is null) continue;
                if (normPenalty > 0.0)
                {
                    double length = Math.Sqrt(Ops.ToDouble(Engine.TensorSum(Engine.TensorSquare(_parameters[i][p]))));
                    if (length > 0.0) gradient = AddScaled(gradient, _parameters[i][p], normPenalty / length);
                }

                if (weightDecay > 0.0) gradient = AddScaled(gradient, _parameters[i][p], weightDecay);
                var first = AddScaled(Scale(_firstMoments[i][p], firstDecay), gradient, 1.0 - firstDecay);
                var second = AddScaled(Scale(_secondMoments[i][p], secondDecay), Engine.TensorSquare(gradient), 1.0 - secondDecay);
                var size = Engine.TensorAddScalar(Scale(Engine.TensorSqrt(second), 1.0 / secondCorrection), Ops.FromDouble(1e-8));
                _parameters[i][p] = AddScaled(_parameters[i][p], Engine.TensorDivide(first, size), -rate);
                _firstMoments[i][p] = first;
                _secondMoments[i][p] = second;
            }

            Array.Clear(_gradients[i], 0, _gradients[i].Length);
        }
    }

    /// <summary>
    /// The gradients in the order of <see cref="Parameters"/>, with zeros where there are none. After it no gradient is left.
    /// </summary>
    internal Vector<T> TakeGradients()
    {
        var gradients = Join(_parameters.Select((block, i) => block.Take(_blocks[i].Bias ? block.Length : 1)
            .Select((p, j) => _gradients[i][j] ?? Scale(p, 0.0)).ToArray()));
        foreach (var block in _gradients) Array.Clear(block, 0, block.Length);
        return gradients;
    }

    /// <summary>Gives the network new random starting weights. Adam and the running statistics go on as they are.</summary>
    internal void Restart(Random random) => Create(_blocks, random)._parameters.CopyTo(_parameters, 0);

    private Tensor<T>[][] Zeros() => _parameters.Select(b => b.Select(p => Scale(p, 0.0)).ToArray()).ToArray();

    private void Collect(int block, int parameter, Tensor<T> gradient)
        => _gradients[block][parameter] = _gradients[block][parameter] is { } earlier ? Engine.TensorAdd(earlier, gradient) : gradient;

    private static Tensor<T> Linear(Tensor<T> rows, Tensor<T>[] parameters)
        => Engine.TensorAdd(Engine.TensorMatMul(rows, parameters[0]), AnomalyTensorOps.BroadcastRow(parameters[1], rows.Shape[0]));

    private static Tensor<T> Rescale(Tensor<T> normalized, Tensor<T>[] parameters)
        => Engine.TensorAdd(AnomalyTensorOps.MultiplyRow(normalized, parameters[2]),
            AnomalyTensorOps.BroadcastRow(parameters[3], normalized.Shape[0]));

    private static (Tensor<T> Normalized, Tensor<T> Deviation) Normalize(Tensor<T> batch, Tensor<T>[] statistics)
    {
        int rows = batch.Shape[0];
        if (rows < 2) throw new ArgumentException("Batch normalization needs at least 2 rows. Turn it off to train on one row.");
        var axis = new[] { 0 };
        var mean = Engine.ReduceMean(batch, axis, false);
        var centered = AnomalyTensorOps.SubtractRow(batch, mean);
        var variance = Engine.ReduceMean(Engine.TensorSquare(centered), axis, false);
        statistics[0] = AddScaled(Scale(statistics[0], 1.0 - NormalizationMomentum), mean, NormalizationMomentum);
        // The running variance is the unbiased one
        statistics[1] = AddScaled(Scale(statistics[1], 1.0 - NormalizationMomentum), variance, NormalizationMomentum * rows / (rows - 1.0));
        var deviation = Engine.TensorSqrt(Engine.TensorAddScalar(variance, Ops.FromDouble(NormalizationEpsilon)));
        return (AnomalyTensorOps.DivideRow(centered, deviation), deviation);
    }

    private static Tensor<T> Scale(Tensor<T> values, double factor) => Engine.TensorMultiplyScalar(values, Ops.FromDouble(factor));

    private static Tensor<T> AddScaled(Tensor<T> values, Tensor<T> other, double factor)
        => Engine.TensorAdd(values, Scale(other, factor));
}
