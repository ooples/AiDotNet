using AiDotNet.Enums;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// A variational autoencoder of dense layers with PyOD's structure: an encoder, one linear layer each for the mean and the
/// log variance of the code, and a decoder.
/// </summary>
internal sealed class VariationalNetwork<T>
{
    // PyOD keeps the log variance in this range
    private const double SmallestLogVariance = -30.0;
    private const double LargestLogVariance = 20.0;

    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    // Encoder, mean, log variance, decoder
    private readonly DenseNetwork<T>[] _parts;

    private VariationalNetwork(DenseNetwork<T>[] parts) => _parts = parts;

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>The blocks of the four parts.</summary>
    internal static DenseBlock[][] Blocks(int columns, int[] encoderSizes, int latentDim, int[] decoderSizes,
        ActivationFunction activation, ActivationFunction outputActivation, bool batchNormalization, double dropoutRate)
    {
        DenseBlock[] Chain(int inputs, int[] sizes)
        {
            var chain = new DenseBlock[sizes.Length];
            for (int i = 0; i < sizes.Length; i++)
            {
                chain[i] = new DenseBlock(inputs, sizes[i], activation, batchNormalization, dropoutRate, start: WeightStart.Wide);
                inputs = sizes[i];
            }

            return chain;
        }

        int last = encoderSizes[encoderSizes.Length - 1];
        return new[]
        {
            Chain(columns, encoderSizes),
            new[] { new DenseBlock(last, latentDim) },
            new[] { new DenseBlock(last, latentDim) },
            Chain(latentDim, decoderSizes)
                .Append(new DenseBlock(decoderSizes[decoderSizes.Length - 1], columns, outputActivation, start: WeightStart.Wide)).ToArray(),
        };
    }

    internal static VariationalNetwork<T> Create(DenseBlock[][] blocks, Random random)
        => new(blocks.Select(b => DenseNetwork<T>.Create(b, random)).ToArray());

    internal static VariationalNetwork<T> Restore(DenseBlock[][] blocks, Vector<T> parameters, Vector<T> statistics)
    {
        int next = 0;
        int nextStatistic = 0;
        var parts = new DenseNetwork<T>[blocks.Length];
        for (int i = 0; i < blocks.Length; i++)
        {
            int count = blocks[i].Sum(b => b.ParameterCount);
            int statisticCount = blocks[i].Sum(b => b.BatchNormalization ? 2 * b.Outputs : 0);
            parts[i] = DenseNetwork<T>.Restore(blocks[i], parameters.GetSubVector(next, count),
                statisticCount == 0 ? new Vector<T>(0) : statistics.GetSubVector(nextStatistic, statisticCount));
            next += count;
            nextStatistic += statisticCount;
        }

        return new VariationalNetwork<T>(parts);
    }

    internal Vector<T> Parameters => Vector<T>.Concatenate(_parts.Select(p => p.Parameters).ToArray());

    internal Vector<T> Statistics => Vector<T>.Concatenate(_parts.Select(p => p.Statistics).Where(s => s.Length > 0).ToArray());

    /// <summary>
    /// One Adam step on a batch, with the given standard normal draws for the code. The loss is the mean squared error over
    /// all entries plus beta times the mean KL divergence of the rows, the latter kept at or below the capacity.
    /// </summary>
    /// <returns>The loss before the step.</returns>
    internal double Train(Tensor<T> batch, Tensor<T> noise, Random random, double beta, double capacity, double learningRate,
        double weightDecay)
    {
        int rows = batch.Shape[0];
        var hidden = _parts[0].Forward(batch, random, out var encoderPass);
        var mean = _parts[1].Forward(hidden, random, out var meanPass);
        var rawLogVariance = _parts[2].Forward(hidden, random, out var logVariancePass);
        var logVariance = Clamp(rawLogVariance);
        var deviation = Engine.TensorExp(Scale(logVariance, 0.5));
        var spread = Engine.TensorMultiply(noise, deviation);
        var output = _parts[3].Forward(Engine.TensorAdd(mean, spread), random, out var decoderPass);

        var difference = Engine.TensorSubtract(output, batch);
        var excess = Engine.TensorAddScalar(Engine.TensorExp(logVariance), Ops.FromDouble(-1.0)); // variance - 1
        double divergence = 0.5 / rows * Ops.ToDouble(Engine.TensorSum(
            Engine.TensorAdd(Engine.TensorSubtract(excess, logVariance), Engine.TensorSquare(mean))));
        double loss = Ops.ToDouble(Engine.TensorSum(Engine.TensorSquare(difference))) / batch.Length
            + beta * Math.Min(Math.Max(divergence, 0.0), capacity);

        var codeGradient = _parts[3].Backward(decoderPass, Scale(difference, 2.0 / batch.Length));
        var meanGradient = codeGradient;
        var logVarianceGradient = Scale(Engine.TensorMultiply(codeGradient, spread), 0.5);
        // Outside the capacity the divergence is constant
        if (divergence >= 0.0 && divergence <= capacity)
        {
            meanGradient = Engine.TensorAdd(meanGradient, Scale(mean, beta / rows));
            logVarianceGradient = Engine.TensorAdd(logVarianceGradient, Scale(excess, 0.5 * beta / rows));
        }

        // Nothing moves a log variance that is cut off
        logVarianceGradient = Engine.TensorMultiply(logVarianceGradient, Inside(rawLogVariance));
        _parts[0].Backward(encoderPass, Engine.TensorAdd(
            _parts[1].Backward(meanPass, meanGradient), _parts[2].Backward(logVariancePass, logVarianceGradient)));
        foreach (var part in _parts) part.Step(learningRate, weightDecay);
        return loss;
    }

    /// <summary>
    /// The reconstruction from the mean code, or, given standard normal draws, from the mean plus the draws times the
    /// standard deviation.
    /// </summary>
    internal Tensor<T> Reconstruct(Tensor<T> rows, Tensor<T>? noise)
    {
        var hidden = _parts[0].Forward(rows);
        var code = _parts[1].Forward(hidden);
        if (noise is not null)
        {
            var deviation = Engine.TensorExp(Scale(Clamp(_parts[2].Forward(hidden)), 0.5));
            code = Engine.TensorAdd(code, Engine.TensorMultiply(noise, deviation));
        }

        return _parts[3].Forward(code);
    }

    /// <summary>Standard normal draws.</summary>
    internal static Tensor<T> Noise(Random random, int rows, int columns)
    {
        var values = new double[rows * columns];
        for (int i = 0; i < values.Length; i++) values[i] = Normal(random.NextDouble(), random.NextDouble());
        return AnomalyTensorOps.FromDoubles<T>(values, rows, columns);
    }

    /// <summary>
    /// Standard normal draws that follow from the seed, the number of the sample and the values of the row, so that a row gets
    /// the same draws wherever it stands and different rows get independent ones.
    /// </summary>
    internal static Tensor<T> RowNoise(Tensor<T> rows, int seed, int sample, int columns)
    {
        double[] source = AnomalyTensorOps.ToDoubles(rows);
        int width = rows.Shape[1];
        var values = new double[rows.Shape[0] * columns];
        for (int i = 0; i < rows.Shape[0]; i++)
        {
            ulong state = Mix(Mix((uint)seed) ^ (uint)sample);
            // Adding 0 turns -0 into 0
            for (int j = 0; j < width; j++) state = Mix(state ^ (ulong)BitConverter.DoubleToInt64Bits(source[i * width + j] + 0.0));
            for (int j = 0; j < columns; j++)
            {
                values[i * columns + j] = Normal(Uniform(ref state), Uniform(ref state));
            }
        }

        return AnomalyTensorOps.FromDoubles<T>(values, rows.Shape[0], columns);
    }

    // SplitMix64
    private static ulong Mix(ulong value)
    {
        unchecked
        {
            value += 0x9E3779B97F4A7C15UL;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }

    private static double Uniform(ref ulong state)
    {
        state = Mix(state);
        return (state >> 11) * (1.0 / (1UL << 53));
    }

    private static double Normal(double first, double second)
        => Math.Sqrt(-2.0 * Math.Log(1.0 - first)) * Math.Cos(2.0 * Math.PI * second);

    private static Tensor<T> Clamp(Tensor<T> logVariance)
        => Engine.TensorClamp(logVariance, Ops.FromDouble(SmallestLogVariance), Ops.FromDouble(LargestLogVariance));

    private static Tensor<T> Inside(Tensor<T> logVariance)
        => Engine.TensorMultiply(Engine.TensorGreaterThan(logVariance, Ops.FromDouble(SmallestLogVariance)),
            Engine.TensorLessThan(logVariance, Ops.FromDouble(LargestLogVariance)));

    private static Tensor<T> Scale(Tensor<T> values, double factor) => Engine.TensorMultiplyScalar(values, Ops.FromDouble(factor));
}
