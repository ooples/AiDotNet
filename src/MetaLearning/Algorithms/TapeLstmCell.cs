using System;
using System.Collections.Generic;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>
/// An LSTM cell (Hochreiter &amp; Schmidhuber 1997) written in engine tensor ops, so a live gradient tape
/// differentiates it, over weights unpacked from one flat parameter vector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Gates in the order input, forget, cell, output. With input <c>x</c> and recurrent inputs <c>r_j</c>:
/// <c>z_k = x W_k' + sum_j r_j U_kj' + b_k</c>; <c>i = sigmoid(z_0)</c>, <c>f = sigmoid(z_1)</c>,
/// <c>g = tanh(z_2)</c>, <c>o = sigmoid(z_3)</c>; <c>c' = f * c + i * g</c> and <c>h' = o * tanh(c')</c>.
/// Separate weights per recurrent input are the same map as one weight matrix over their concatenation - the
/// attention LSTM of Matching Networks feeds <c>[h, r]</c>.
/// </para>
/// <para>
/// The flat layout, for each gate in that order: the input weights <c>[hidden, input]</c>, then each recurrent
/// input's weights <c>[hidden, hidden]</c>, then the bias <c>[hidden]</c>. Each block is its own tape leaf, so
/// the gradient of the flat vector is the leaves' gradients in the same order.
/// </para>
/// </remarks>
internal sealed class TapeLstmCell<T>
{
    private const int Gates = 4;
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    private readonly Tensor<T>[] _inputWeights = new Tensor<T>[Gates];
    private readonly Tensor<T>[][] _recurrentWeights = new Tensor<T>[Gates][];
    private readonly Tensor<T>[] _biases = new Tensor<T>[Gates];
    private readonly List<Tensor<T>> _leaves = new List<Tensor<T>>();

    /// <summary>Unpacks a cell's weights from <paramref name="packed"/>, starting at <paramref name="offset"/>.</summary>
    /// <exception cref="ArgumentException">The vector is too short for a cell of this size.</exception>
    internal TapeLstmCell(Vector<T> packed, int offset, int input, int hidden, int recurrentInputs)
    {
        if (packed is null) throw new ArgumentNullException(nameof(packed));
        int count = ParameterCount(input, hidden, recurrentInputs);
        if (offset < 0 || offset + count > packed.Length)
        {
            throw new ArgumentException(
                $"An LSTM cell with input {input}, hidden {hidden} and {recurrentInputs} recurrent inputs needs "
                + $"{count} weights from offset {offset}, but the vector holds {packed.Length}.", nameof(packed));
        }

        Input = input;
        Hidden = hidden;
        RecurrentInputs = recurrentInputs;
        int position = offset;
        for (int gate = 0; gate < Gates; gate++)
        {
            _inputWeights[gate] = Take(packed, ref position, hidden, input);
            _recurrentWeights[gate] = new Tensor<T>[recurrentInputs];
            for (int j = 0; j < recurrentInputs; j++)
            {
                _recurrentWeights[gate][j] = Take(packed, ref position, hidden, hidden);
            }

            _biases[gate] = Take(packed, ref position, hidden);
        }
    }

    /// <summary>Width of the input.</summary>
    internal int Input { get; }

    /// <summary>Width of the output and the cell.</summary>
    internal int Hidden { get; }

    /// <summary>Number of recurrent inputs, each <see cref="Hidden"/> wide.</summary>
    internal int RecurrentInputs { get; }

    /// <summary>The weight blocks, in the flat layout's order: the tensors a tape differentiates against.</summary>
    internal IReadOnlyList<Tensor<T>> Leaves => _leaves;

    /// <summary>Number of weights one cell reads from the flat vector.</summary>
    internal static int ParameterCount(int input, int hidden, int recurrentInputs)
        => Gates * (hidden * input + recurrentInputs * hidden * hidden + hidden);

    /// <summary>
    /// Fills <paramref name="count"/> weights with U(-1/sqrt(hidden), 1/sqrt(hidden)), the default initialisation of
    /// PyTorch's <c>nn.LSTM</c>.
    /// </summary>
    internal static void InitializeUniform(Vector<T> packed, int offset, int count, int hidden, Random random)
    {
        if (count <= 0) return;
        double bound = 1.0 / Math.Sqrt(hidden);
        var drawn = AiDotNetEngine.Current.TensorRandomUniformRange<T>(
            new[] { count }, Ops.FromDouble(-bound), Ops.FromDouble(bound), random.Next()).ToVector();
        drawn.AsSpan().CopyTo(packed.AsWritableSpan().Slice(offset, count));
    }

    /// <summary>Runs an ordinary single-recurrent-input cell over [batch, time, input] from zero state.</summary>
    internal Tensor<T> Sequence(Tensor<T> input)
    {
        if (RecurrentInputs != 1)
            throw new InvalidOperationException("A sequence requires one recurrent input; attention feedback must use Step.");
        if (input.Rank != 3 || input.Shape[2] != Input)
            throw new ArgumentException("Expected [batch, time, input] with the cell's input width.", nameof(input));
        if (input.Shape[1] == 0) return new Tensor<T>(new[] { input.Shape[0], 0, Hidden });
        var engine = AiDotNetEngine.Current;
        // Other numeric types retain the differentiable per-step path: the fused tape kernel
        // supports float/double only. Their recurrence and parameter layout remain identical.
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            var hidden = new Tensor<T>(new[] { input.Shape[0], Hidden });
            var state = new Tensor<T>(new[] { input.Shape[0], Hidden });
            var steps = new Tensor<T>[input.Shape[1]];
            for (int t = 0; t < steps.Length; t++)
            {
                var x = engine.Reshape(engine.TensorNarrow(input, 1, t, 1), new[] { input.Shape[0], Input });
                (hidden, state) = Step(x, new[] { hidden }, state);
                steps[t] = hidden;
            }
            return engine.TensorStack(steps, 1);
        }
        // Tape-connected packing preserves gradients to every original gate leaf.
        return engine.LstmSequenceForward(input, null, null,
            engine.Concat(_inputWeights, 0),
            engine.Concat(_recurrentWeights.Select(w => w[0]).ToArray(), 0),
            engine.Concat(_biases, 0), null, returnSequences: true);
    }

    /// <summary>One step: the new output and cell from the input, the recurrent inputs and the previous cell.</summary>
    /// <param name="input"><c>[rows, Input]</c>.</param>
    /// <param name="recurrent"><see cref="RecurrentInputs"/> tensors, each <c>[rows, Hidden]</c>.</param>
    /// <param name="cell">The previous cell, <c>[rows, Hidden]</c>.</param>
    internal (Tensor<T> Output, Tensor<T> Cell) Step(Tensor<T> input, IReadOnlyList<Tensor<T>> recurrent, Tensor<T> cell)
    {
        if (recurrent.Count != RecurrentInputs)
        {
            throw new ArgumentException(
                $"This cell takes {RecurrentInputs} recurrent inputs, not {recurrent.Count}.", nameof(recurrent));
        }

        var engine = AiDotNetEngine.Current;
        // Attention feedback is an additional input for this step; only the first recurrent
        // tensor is the carried hidden state. Packing stays on the tape for all gate leaves.
        var x = RecurrentInputs == 1 ? input
            : engine.Concat(new[] { input }.Concat(recurrent.Skip(1)).ToArray(), 1);
        var inputBlocks = Enumerable.Range(0, Gates).Select(g => RecurrentInputs == 1 ? _inputWeights[g]
            : engine.Concat(new[] { _inputWeights[g] }.Concat(_recurrentWeights[g].Skip(1)).ToArray(), 1)).ToArray();
        return engine.TensorLstmCell(x, recurrent[0], cell,
            engine.Concat(inputBlocks, 0),
            engine.Concat(_recurrentWeights.Select(w => w[0]).ToArray(), 0), engine.Concat(_biases, 0));
    }

    /// <summary>
    /// Writes the leaves' gradients into <paramref name="into"/> at <paramref name="offset"/>, in the flat layout;
    /// a leaf the tape never reached contributes zeros.
    /// </summary>
    internal void CopyGradients(Dictionary<Tensor<T>, Tensor<T>> gradients, Vector<T> into, int offset)
    {
        int position = offset;
        foreach (var leaf in _leaves)
        {
            if (gradients.TryGetValue(leaf, out var gradient))
            {
                gradient.AsSpan().Slice(0, leaf.Length).CopyTo(into.AsWritableSpan().Slice(position, leaf.Length));
            }

            position += leaf.Length;
        }
    }

    private Tensor<T> Take(Vector<T> packed, ref int position, params int[] shape)
    {
        var block = new Tensor<T>(shape);
        packed.AsSpan().Slice(position, block.Length).CopyTo(block.AsWritableSpan());
        position += block.Length;
        _leaves.Add(block);
        return block;
    }
}
