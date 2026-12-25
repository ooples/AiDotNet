using Lanes = System.Numerics.Vector<double>;

namespace AiDotNet.Regression;

/// <summary>
/// The squared-error gradients of a small fully connected network with one output, on flat arrays that are used again for every batch.
/// </summary>
/// <remarks>
/// A batch of a small network takes a few microseconds of arithmetic; building tensors and a tape for each one took hundreds.
/// </remarks>
internal sealed class PerceptronGradients
{
    private readonly double[] _inputs, _targets;
    private readonly int _columns;
    private readonly bool _rectifiedHidden, _rectifiedOutput;
    private readonly double _errorScale;
    private double[][] _values = Array.Empty<double[]>(), _sums = Array.Empty<double[]>(), _errors = Array.Empty<double[]>();

    /// <summary>Prepares the gradients for one training set.</summary>
    /// <param name="inputs">The training rows, row after row.</param>
    /// <param name="targets">One target per row.</param>
    /// <param name="rectifiedHidden">Whether the hidden layers end in a rectifier; otherwise they are linear.</param>
    /// <param name="rectifiedOutput">The same for the output.</param>
    /// <param name="errorScale">The derivative of a row's loss is this times (output - target).</param>
    internal PerceptronGradients(double[] inputs, double[] targets, bool rectifiedHidden, bool rectifiedOutput, double errorScale)
    {
        _inputs = inputs;
        _targets = targets;
        _columns = inputs.Length / targets.Length;
        _rectifiedHidden = rectifiedHidden;
        _rectifiedOutput = rectifiedOutput;
        _errorScale = errorScale;
    }

    /// <summary>Fills in the gradients of the rows from <paramref name="start"/>, summed over them; returns their mean squared error.</summary>
    /// <param name="start">The first row.</param>
    /// <param name="rows">The number of rows.</param>
    /// <param name="weights">The weights of every layer, <c>[outputs, inputs]</c>.</param>
    /// <param name="biases">The biases of every layer.</param>
    /// <param name="weightGradients">Receives the gradients of the weights.</param>
    /// <param name="biasGradients">Receives the gradients of the biases.</param>
    internal double Compute(int start, int rows, IReadOnlyList<Matrix<double>> weights, IReadOnlyList<Vector<double>> biases,
        IReadOnlyList<Matrix<double>> weightGradients, IReadOnlyList<Vector<double>> biasGradients)
    {
        int layers = weights.Count;
        Reserve(rows, weights);
        for (int layer = 0; layer < layers; layer++)
        {
            var (from, offset) = Source(layer, start);
            ReadOnlySpan<double> weight = weights[layer].AsSpan(), bias = biases[layer].AsSpan();
            int outputs = weights[layer].Rows, width = weights[layer].Columns;
            bool rectified = layer == layers - 1 ? _rectifiedOutput : _rectifiedHidden;
            double[] sums = _sums[layer], values = _values[layer];
            for (int row = 0; row < rows; row++)
            {
                var input = from.AsSpan(offset + (row * width), width);
                for (int o = 0; o < outputs; o++)
                {
                    double sum = Dot(input, weight.Slice(o * width, width)) + bias[o];
                    int at = (row * outputs) + o;
                    sums[at] = sum;
                    values[at] = rectified && !(sum > 0) ? 0 : sum;
                }
            }
        }

        double loss = 0;
        double[] output = _values[layers - 1], outputSums = _sums[layers - 1], errors = _errors[layers - 1];
        for (int row = 0; row < rows; row++)
        {
            double error = output[row] - _targets[start + row];
            loss += error * error;
            errors[row] = _rectifiedOutput && !(outputSums[row] > 0) ? 0 : _errorScale * error;
        }

        for (int layer = layers - 1; layer >= 0; layer--)
        {
            var (from, offset) = Source(layer, start);
            ReadOnlySpan<double> weight = weights[layer].AsSpan();
            Span<double> weightGradient = weightGradients[layer].AsWritableSpan(), biasGradient = biasGradients[layer].AsWritableSpan();
            int outputs = weights[layer].Rows, width = weights[layer].Columns;
            double[] own = _errors[layer];
            weightGradient.Clear();
            biasGradient.Clear();
            for (int row = 0; row < rows; row++)
            {
                var input = from.AsSpan(offset + (row * width), width);
                var below = layer > 0 ? _errors[layer - 1].AsSpan(row * width, width) : default;
                below.Clear();
                for (int o = 0; o < outputs; o++)
                {
                    double error = own[(row * outputs) + o];
                    if (error == 0) continue;
                    biasGradient[o] += error;
                    Add(weightGradient.Slice(o * width, width), input, error);
                    if (layer > 0) Add(below, weight.Slice(o * width, width), error);
                }

                if (layer == 0 || !_rectifiedHidden) continue;
                var sums = _sums[layer - 1].AsSpan(row * width, width);
                for (int i = 0; i < width; i++)
                    if (!(sums[i] > 0)) below[i] = 0;
            }
        }

        return loss / rows;
    }

    // What a layer reads: the training rows or the values of the layer before it.
    private (double[] Values, int Offset) Source(int layer, int start)
        => layer == 0 ? (_inputs, start * _columns) : (_values[layer - 1], 0);

    private void Reserve(int rows, IReadOnlyList<Matrix<double>> weights)
    {
        if (_values.Length == weights.Count && _values[0].Length >= rows * weights[0].Rows) return;
        _values = Buffers(rows, weights);
        _sums = Buffers(rows, weights);
        _errors = Buffers(rows, weights);
    }

    private static double[][] Buffers(int rows, IReadOnlyList<Matrix<double>> weights)
    {
        var buffers = new double[weights.Count][];
        for (int layer = 0; layer < buffers.Length; layer++) buffers[layer] = new double[rows * weights[layer].Rows];
        return buffers;
    }

    private static double Dot(ReadOnlySpan<double> first, ReadOnlySpan<double> second)
    {
        var a = System.Runtime.InteropServices.MemoryMarshal.Cast<double, Lanes>(first);
        var b = System.Runtime.InteropServices.MemoryMarshal.Cast<double, Lanes>(second);
        var sums = Lanes.Zero;
        for (int i = 0; i < a.Length; i++) sums += a[i] * b[i];
        double sum = System.Numerics.Vector.Dot(sums, Lanes.One);
        for (int i = a.Length * Lanes.Count; i < first.Length; i++) sum += first[i] * second[i];
        return sum;
    }

    // target += factor * source
    private static void Add(Span<double> target, ReadOnlySpan<double> source, double factor)
    {
        var to = System.Runtime.InteropServices.MemoryMarshal.Cast<double, Lanes>(target);
        var from = System.Runtime.InteropServices.MemoryMarshal.Cast<double, Lanes>(source);
        var factors = new Lanes(factor);
        for (int i = 0; i < to.Length; i++) to[i] += factors * from[i];
        for (int i = to.Length * Lanes.Count; i < target.Length; i++) target[i] += factor * source[i];
    }
}
