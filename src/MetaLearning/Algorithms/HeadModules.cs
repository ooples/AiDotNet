using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.MetaLearning.Algorithms;

/// <summary>How one block of a learned head's flat parameter vector is initialized.</summary>
internal enum HeadInit
{
    /// <summary>Glorot (Xavier) uniform, <c>U(-sqrt(6 / (rows + cols)), +sqrt(6 / (rows + cols)))</c>.</summary>
    Glorot,

    /// <summary>All zeros (biases, layer-norm shifts).</summary>
    Zeros,

    /// <summary>All ones (layer-norm gains).</summary>
    Ones,

    /// <summary>Standard normal draws (learned latent vectors).</summary>
    Normal,
}

/// <summary>
/// The layout of a learned head's flat parameter vector: an ordered list of matrix blocks. The same layout sizes
/// and initializes the vector the learner stores and cuts the vector back into its blocks on the tape, so the two
/// can never disagree about where a weight lives.
/// </summary>
internal sealed class HeadLayout
{
    private readonly List<(int Rows, int Cols, HeadInit Init)> _blocks = new List<(int Rows, int Cols, HeadInit Init)>();

    /// <summary>Appends a <c>[rows, cols]</c> block and returns its index.</summary>
    internal int Add(int rows, int cols, HeadInit init = HeadInit.Glorot)
    {
        if (rows <= 0 || cols <= 0)
            throw new ArgumentOutOfRangeException(nameof(rows), $"A head block needs positive sizes, not [{rows}, {cols}].");
        _blocks.Add((rows, cols, init));
        return _blocks.Count - 1;
    }

    /// <summary>Appends an affine map's weight <c>[fanIn, fanOut]</c> (Glorot) and bias <c>[1, fanOut]</c> (zeros); returns the weight's index.</summary>
    internal int Linear(int fanIn, int fanOut)
    {
        int weight = Add(fanIn, fanOut, HeadInit.Glorot);
        Add(1, fanOut, HeadInit.Zeros);
        return weight;
    }

    /// <summary>Appends a layer norm's gain <c>[1, width]</c> (ones) and shift (zeros); returns the gain's index.</summary>
    internal int LayerNorm(int width)
    {
        int gain = Add(1, width, HeadInit.Ones);
        Add(1, width, HeadInit.Zeros);
        return gain;
    }

    /// <summary>The number of blocks.</summary>
    internal int Count => _blocks.Count;

    /// <summary>The total number of parameters.</summary>
    internal int Length => _blocks.Sum(b => b.Rows * b.Cols);

    /// <summary>Where block <paramref name="block"/> starts in the flat vector, and how many values it has.</summary>
    internal (int Offset, int Length) Range(int block)
    {
        if (block < 0 || block >= _blocks.Count) throw new ArgumentOutOfRangeException(nameof(block));
        int offset = _blocks.Take(block).Sum(b => b.Rows * b.Cols);
        return (offset, _blocks[block].Rows * _blocks[block].Cols);
    }

    /// <summary>A freshly initialized parameter vector for this layout, drawn from <paramref name="random"/>.</summary>
    internal Vector<T> Initialize<T>(Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        var values = new double[Length];
        int offset = 0;
        foreach (var (rows, cols, init) in _blocks)
        {
            int size = rows * cols;
            switch (init)
            {
                case HeadInit.Glorot:
                    double limit = Math.Sqrt(6.0 / (rows + cols));
                    for (int i = 0; i < size; i++) values[offset + i] = (2.0 * random.NextDouble() - 1.0) * limit;
                    break;
                case HeadInit.Normal:
                    for (int i = 0; i < size; i++)
                        values[offset + i] = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
                    break;
                case HeadInit.Ones:
                    for (int i = 0; i < size; i++) values[offset + i] = 1.0;
                    break;
            }

            offset += size;
        }

        return new Tensor<double>(values, new[] { values.Length }).Cast<T>().ToVector();
    }

    /// <summary>
    /// The blocks of <paramref name="flat"/> as <c>[rows, cols]</c> tensors, cut with tape-recorded slices so a
    /// gradient with respect to <paramref name="flat"/> reaches every block.
    /// </summary>
    internal Tensor<T>[] Split<T>(Tensor<T> flat)
    {
        if (flat is null) throw new ArgumentNullException(nameof(flat));
        if (flat.Length != Length)
            throw new ArgumentException($"The head expects {Length} parameters but was given {flat.Length}.", nameof(flat));

        var engine = AiDotNetEngine.Current;
        var flatView = flat.Shape.Length == 1 ? flat : engine.Reshape(flat, new[] { flat.Length });
        var blocks = new Tensor<T>[_blocks.Count];
        int offset = 0;
        for (int b = 0; b < _blocks.Count; b++)
        {
            var (rows, cols, _) = _blocks[b];
            blocks[b] = engine.Reshape(engine.TensorSlice(flatView, new[] { offset }, new[] { rows * cols }), new[] { rows, cols });
            offset += rows * cols;
        }

        return blocks;
    }
}

/// <summary>
/// Differentiable building blocks for learned few-shot heads: affine maps, layer norm, multi-head attention and
/// small MLPs, all expressed with engine tensor ops so a live gradient tape records them.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class HeadOps<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary><c>x W + b</c> for <c>x [n, in]</c>, <c>W [in, out]</c>, <c>b [1, out]</c>.</summary>
    internal static Tensor<T> Linear(Tensor<T> x, Tensor<T> weight, Tensor<T> bias)
    {
        var engine = Engine;
        var product = engine.TensorMatMul(x, weight);
        return engine.TensorAdd(product, engine.TensorBroadcastTo(bias, product._shape));
    }

    /// <summary>Rectified linear unit.</summary>
    internal static Tensor<T> Relu(Tensor<T> x) => Engine.ReLU(x);

    /// <summary>The logistic sigmoid, as <c>(tanh(x / 2) + 1) / 2</c>.</summary>
    internal static Tensor<T> Sigmoid(Tensor<T> x)
    {
        var engine = Engine;
        var half = Ops.FromDouble(0.5);
        return engine.TensorAddScalar(engine.TensorMultiplyScalar(engine.TensorTanh(engine.TensorMultiplyScalar(x, half)), half), half);
    }

    /// <summary><c>log(1 + exp(x))</c>, with the argument clamped to <c>[-20, 20]</c> so it cannot overflow.</summary>
    internal static Tensor<T> Softplus(Tensor<T> x)
    {
        var engine = Engine;
        var clamped = engine.TensorClamp(x, Ops.FromDouble(-20), Ops.FromDouble(20));
        return engine.TensorLog(engine.TensorAddScalar(engine.TensorExp(clamped), Ops.One));
    }

    /// <summary>Layer normalization over the last axis of <c>x [n, d]</c> with gain and shift <c>[1, d]</c> (Ba et al. 2016).</summary>
    internal static Tensor<T> LayerNorm(Tensor<T> x, Tensor<T> gain, Tensor<T> shift, double epsilon = 1e-5)
    {
        var engine = Engine;
        var mean = engine.ReduceMean(x, new[] { 1 }, keepDims: true);
        var centered = engine.TensorSubtract(x, engine.TensorBroadcastTo(mean, x._shape));
        var variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 1 }, keepDims: true);
        var scale = engine.TensorSqrt(engine.TensorAddScalar(variance, Ops.FromDouble(epsilon)));
        var normalized = engine.TensorDivide(centered, engine.TensorBroadcastTo(scale, x._shape));
        return engine.TensorAdd(
            engine.TensorMultiply(normalized, engine.TensorBroadcastTo(gain, x._shape)),
            engine.TensorBroadcastTo(shift, x._shape));
    }

    /// <summary>
    /// Scaled dot-product attention <c>softmax(Q K^T / sqrt(d_k) + bias) V</c> (Vaswani et al. 2017) for
    /// <c>Q [n, d_k]</c>, <c>K [m, d_k]</c>, <c>V [m, d_v]</c>. <paramref name="scoreBias"/>, when given, is added to the
    /// <c>[n, m]</c> scores before the softmax (a mask or a relative-position term).
    /// </summary>
    internal static Tensor<T> Attention(Tensor<T> query, Tensor<T> key, Tensor<T> value, Tensor<T>? scoreBias = null)
    {
        var engine = Engine;
        int dk = query.Shape[1];
        var scores = engine.TensorMultiplyScalar(
            engine.TensorMatMul(query, engine.TensorTranspose(key)), Ops.FromDouble(1.0 / Math.Sqrt(Math.Max(dk, 1))));
        if (scoreBias is not null) scores = engine.TensorAdd(scores, scoreBias);
        return engine.TensorMatMul(engine.Softmax(scores, axis: 1), value);
    }

    /// <summary>
    /// Multi-head attention: <c>concat_h(Attention(xq Wq_h, xk Wk_h, xv Wv_h)) Wo + bo</c>, the heads cut from the
    /// columns of <c>Wq, Wk [d_in, heads * d_k]</c> and <c>Wv [d_in, heads * d_v]</c>.
    /// </summary>
    internal static Tensor<T> MultiHeadAttention(
        Tensor<T> queries, Tensor<T> keys, Tensor<T> values,
        Tensor<T> wq, Tensor<T> wk, Tensor<T> wv, Tensor<T> wo, Tensor<T> bo, int heads, Tensor<T>? scoreBias = null)
    {
        var engine = Engine;
        var q = engine.TensorMatMul(queries, wq);
        var k = engine.TensorMatMul(keys, wk);
        var v = engine.TensorMatMul(values, wv);
        int dk = q.Shape[1] / heads;
        int dv = v.Shape[1] / heads;
        Tensor<T> attended;
        if (heads == 1)
        {
            attended = Attention(q, k, v, scoreBias);
        }
        else
        {
            var parts = new Tensor<T>[heads];
            for (int h = 0; h < heads; h++)
            {
                parts[h] = Attention(
                    engine.TensorSlice(q, new[] { 0, h * dk }, new[] { q.Shape[0], dk }),
                    engine.TensorSlice(k, new[] { 0, h * dk }, new[] { k.Shape[0], dk }),
                    engine.TensorSlice(v, new[] { 0, h * dv }, new[] { v.Shape[0], dv }),
                    scoreBias);
            }

            attended = engine.TensorConcatenate(parts, 1);
        }

        return Linear(attended, wo, bo);
    }

    /// <summary>
    /// Adds a multi-head self-attention block to <paramref name="layout"/>: <c>Wq, Wk, Wv [width, heads * keyDim]</c>,
    /// <c>Wo [heads * keyDim, width]</c>, <c>bo</c>, and a layer norm. Returns the index of <c>Wq</c>.
    /// </summary>
    internal static int AddAttentionBlock(HeadLayout layout, int width, int heads, int keyDim)
    {
        int first = layout.Add(width, heads * keyDim);
        layout.Add(width, heads * keyDim);
        layout.Add(width, heads * keyDim);
        layout.Linear(heads * keyDim, width);
        layout.LayerNorm(width);
        return first;
    }

    /// <summary>
    /// A post-norm residual attention block, <c>LayerNorm(x + MultiHead(x, context, context))</c>, reading the seven
    /// blocks <see cref="AddAttentionBlock"/> appended at <paramref name="first"/>. With <paramref name="context"/>
    /// null it is self-attention over <paramref name="x"/>.
    /// </summary>
    internal static Tensor<T> AttentionBlock(
        Tensor<T> x, Tensor<T>? context, Tensor<T>[] p, int first, int heads, Tensor<T>? scoreBias = null)
    {
        var source = context ?? x;
        var attended = MultiHeadAttention(
            x, source, source, p[first], p[first + 1], p[first + 2], p[first + 3], p[first + 4], heads, scoreBias);
        return LayerNorm(Engine.TensorAdd(x, attended), p[first + 5], p[first + 6]);
    }

    /// <summary>
    /// Adds an MLP <c>in -> hidden (x layers) -> out</c> to <paramref name="layout"/>; returns the index of its first weight.
    /// </summary>
    internal static int AddMlp(HeadLayout layout, int input, int hidden, int output, int hiddenLayers)
    {
        int first = -1;
        int width = input;
        for (int l = 0; l < hiddenLayers; l++)
        {
            int w = layout.Linear(width, hidden);
            if (first < 0) first = w;
            width = hidden;
        }

        int last = layout.Linear(width, output);
        return first < 0 ? last : first;
    }

    /// <summary>
    /// The MLP <see cref="AddMlp"/> appended at <paramref name="first"/>: ReLU after every hidden layer, linear output.
    /// </summary>
    internal static Tensor<T> Mlp(Tensor<T> x, Tensor<T>[] p, int first, int hiddenLayers)
    {
        var h = x;
        int index = first;
        for (int l = 0; l < hiddenLayers; l++)
        {
            h = Relu(Linear(h, p[index], p[index + 1]));
            index += 2;
        }

        return Linear(h, p[index], p[index + 1]);
    }

    /// <summary>
    /// Adds a transformer layer to <paramref name="layout"/>: an attention block, then a feed-forward network of twice
    /// the width and its layer norm. With <paramref name="contextNorm"/> it also has the layer norm
    /// <see cref="PreNormTransformerLayer"/> applies to a context. Returns the index of its first weight.
    /// </summary>
    internal static int AddTransformerLayer(HeadLayout layout, int width, int heads, bool contextNorm = false)
    {
        int first = AddAttentionBlock(layout, width, heads, Math.Max(1, width / heads));
        AddMlp(layout, width, 2 * width, width, hiddenLayers: 1);
        layout.LayerNorm(width);
        if (contextNorm) layout.LayerNorm(width);
        return first;
    }

    /// <summary>
    /// The post-norm transformer layer <see cref="AddTransformerLayer"/> appended at <paramref name="first"/> (Vaswani
    /// et al. 2017): <c>h = AttentionBlock(x, context)</c>, then <c>LayerNorm(h + FF(h))</c>. With
    /// <paramref name="context"/> null the rows of <paramref name="x"/> attend to each other, otherwise only to the context.
    /// </summary>
    internal static Tensor<T> TransformerLayer(Tensor<T> x, Tensor<T>? context, Tensor<T>[] p, int first, int heads)
    {
        var attended = AttentionBlock(x, context, p, first, heads);
        return LayerNorm(Engine.TensorAdd(attended, Mlp(attended, p, first + 7, hiddenLayers: 1)), p[first + 11], p[first + 12]);
    }

    /// <summary>
    /// The same layer with its norms in front: <c>h = x + MultiHead(LN(x), LN(context))</c>, then <c>h + FF(LN(h))</c>. A
    /// layer that reads a <paramref name="context"/> needs the context norm of <see cref="AddTransformerLayer"/>.
    /// </summary>
    internal static Tensor<T> PreNormTransformerLayer(Tensor<T> x, Tensor<T>? context, Tensor<T>[] p, int first, int heads)
    {
        var rows = LayerNorm(x, p[first + 5], p[first + 6]);
        var source = context is null ? rows : LayerNorm(context, p[first + 13], p[first + 14]);
        var attended = Engine.TensorAdd(x, MultiHeadAttention(
            rows, source, source, p[first], p[first + 1], p[first + 2], p[first + 3], p[first + 4], heads));
        return Engine.TensorAdd(attended, Mlp(LayerNorm(attended, p[first + 11], p[first + 12]), p, first + 7, hiddenLayers: 1));
    }

    /// <summary>The mean of each class's rows, <c>[classes, width]</c>, from a <c>[classes, n]</c> 0/1 membership.</summary>
    internal static Tensor<T> ClassMeans(Tensor<T> rows, Tensor<T> membership)
        => PrototypeMetric<T>.Prototypes(rows, membership, null);

    /// <summary>
    /// The rows <paramref name="start"/> to <paramref name="start"/> + <paramref name="count"/> of <c>x [n, d]</c>, as a
    /// tape-recorded slice.
    /// </summary>
    internal static Tensor<T> Rows(Tensor<T> x, int start, int count)
        => Engine.TensorSlice(x, new[] { start, 0 }, new[] { count, x.Shape[1] });
}

/// <summary>
/// An episode's objective over the embedding network's output: the support rows followed by the query rows go to a
/// scalar loss built from them. It is the loss the network's own training forward differentiates, so the loss and
/// every gradient come from one set of embeddings.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// When asked to, the objective keeps a value copy of the next network output it is handed, so the caller can take the
/// head's gradients over exactly the embeddings of the network's training forward, and can tell whether the network
/// evaluated this objective at all.
/// </remarks>
internal sealed class EmbeddingEpisodeObjective<T> : ILossFunction<T>
{
    private readonly int _rows;
    private readonly Func<Tensor<T>, Tensor<T>> _loss;
    private bool _capture;
    private Tensor<T>? _captured;

    /// <summary>Creates the objective for <paramref name="rows"/> stacked examples.</summary>
    /// <param name="rows">The number of examples (support then query) in the stacked network output.</param>
    /// <param name="loss">The scalar loss of the <c>[rows, width]</c> embeddings.</param>
    internal EmbeddingEpisodeObjective(int rows, Func<Tensor<T>, Tensor<T>> loss)
    {
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows), "An episode needs at least one example.");
        _rows = rows;
        _loss = loss ?? throw new ArgumentNullException(nameof(loss));
    }

    /// <summary>Keeps a copy of the next network output this objective is evaluated on.</summary>
    internal void CaptureNextEmbeddings()
    {
        _capture = true;
        _captured = null;
    }

    /// <summary>The output kept by <see cref="CaptureNextEmbeddings"/>, or null when the objective was not evaluated.</summary>
    internal Tensor<T>? TakeCapturedEmbeddings()
    {
        var captured = _captured;
        _captured = null;
        _capture = false;
        return captured;
    }

    /// <inheritdoc/>
    /// <remarks>The target is ignored: the loss is a function of the embeddings alone.</remarks>
    public Tensor<T> ComputeTapeLoss(Tensor<T> predicted, Tensor<T> target)
    {
        if (predicted is null) throw new ArgumentNullException(nameof(predicted));
        if (_capture && _captured is null)
        {
            using (new NoGradScope<T>())
            {
                _captured = FewShotEpisodeObjective<T>.Snapshot(predicted);
            }
        }

        var engine = AiDotNetEngine.Current;
        if (predicted.Length % _rows != 0)
            throw new ArgumentException($"{predicted.Length} embedding values do not divide into {_rows} examples.", nameof(predicted));
        var rows = predicted.Shape.Length == 2 && predicted.Shape[0] == _rows
            ? predicted
            : engine.Reshape(predicted, new[] { _rows, predicted.Length / _rows });
        var loss = _loss(rows);
        return engine.Reshape(loss, new[] { 1 });
    }

    /// <inheritdoc/>
    public T CalculateLoss(Vector<T> predicted, Vector<T> actual)
    {
        using var noGrad = new NoGradScope<T>();
        return ComputeTapeLoss(Tensor<T>.FromVector(predicted), Tensor<T>.FromVector(actual))[0];
    }

    /// <inheritdoc/>
    public (T Loss, Tensor<T> Gradient) CalculateLossAndGradientGpu(Tensor<T> predicted, Tensor<T> actual)
    {
        var (loss, gradient) = LossFunctionExtensions.ComputeLossAndGradient(this, predicted, actual);
        return (loss, gradient);
    }
}
