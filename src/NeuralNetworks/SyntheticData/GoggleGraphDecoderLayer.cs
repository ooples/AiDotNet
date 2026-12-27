using System.Globalization;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// GOGGLE's learned graph over the columns of a table and the graph network that decodes a latent row through it.
/// </summary>
/// <remarks>
/// <para>
/// The release's <c>LearnedGraph</c>, <c>GraphInputProcessorHomo</c> and <c>GraphDecoderHomo</c> with the "gcn"
/// architecture (github.com/vanderschaarlab/GOGGLE, src/goggle/model). The graph is the sigmoid of a trained matrix, with
/// ones on its diagonal. Each column is a node whose input is its latent values and a one-hot code of the column, mapped by
/// a linear layer and a tanh of its own. The graph convolutions are DGL's <c>GraphConv</c> with <c>norm="both"</c>: a
/// message goes from row i to column j weighted by the edge (i, j) and divided by the root of both unweighted degrees.
/// </para>
/// <para>
/// A one-hot code selects one row of a linear layer's weights, so that row is all that is kept of the code's weights here.
/// The release holds the nodes' linear layers in a plain Python list, so its optimizer never sees them and they keep their
/// first draw; the paper describes them as learned, and they are trained here.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
internal sealed partial class GoggleGraphDecoderLayer<T> : LayerBase<T>, IShapeContract
{
    /// <summary>Edges at or below this weight are cut once the graph is thresholded (the release's <c>threshold</c>).</summary>
    internal const double EdgeThreshold = 0.1;

    private readonly int _columns;
    private readonly int _latentPerColumn;
    private readonly int _hidden;
    private readonly int _depth;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _graph;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _nodeWeights;

    [TrainableParameter(Role = PersistentTensorRole.Weights)]
    private Tensor<T> _nodeCodes;

    [TrainableParameter(Role = PersistentTensorRole.Biases)]
    private Tensor<T> _nodeBiases;

    private readonly Tensor<T>[] _weights;
    private readonly Tensor<T>[] _biases;

    /// <summary>Creates the decoder.</summary>
    /// <param name="columns">The number of columns of the table, which are the graph's nodes.</param>
    /// <param name="latentPerColumn">The number of latent values of each column.</param>
    /// <param name="hidden">The width of the node inputs; each graph convolution but the last halves it.</param>
    /// <param name="depth">The number of graph convolutions.</param>
    public GoggleGraphDecoderLayer([LayerState] int columns, [LayerState] int latentPerColumn, [LayerState] int hidden, [LayerState] int depth)
        : base([columns * latentPerColumn], [columns])
    {
        if (columns <= 0) throw new ArgumentOutOfRangeException(nameof(columns));
        if (latentPerColumn <= 0) throw new ArgumentOutOfRangeException(nameof(latentPerColumn));
        if (hidden <= 0) throw new ArgumentOutOfRangeException(nameof(hidden));
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth));
        _columns = columns;
        _latentPerColumn = latentPerColumn;
        _hidden = hidden;
        _depth = depth;

        var random = RandomSeed.HasValue ? RandomHelper.CreateSeededRandom(RandomSeed.Value) : RandomHelper.CreateSecureRandom();
        // torch's default for a linear layer with the latent values and the column code as inputs.
        double bound = 1.0 / Math.Sqrt(latentPerColumn + columns);
        _graph = new Tensor<T>([columns, columns]);
        _nodeWeights = Uniform([columns, latentPerColumn, hidden], bound, random);
        _nodeCodes = Uniform([columns, hidden], bound, random);
        _nodeBiases = Uniform([columns, hidden], bound, random);
        RegisterTrainableParameter(_graph, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_nodeWeights, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_nodeCodes, PersistentTensorRole.Weights);
        RegisterTrainableParameter(_nodeBiases, PersistentTensorRole.Biases);

        _weights = new Tensor<T>[depth];
        _biases = new Tensor<T>[depth];
        int width = hidden;
        for (int i = 0; i < depth; i++)
        {
            int next = i == depth - 1 ? 1 : Math.Max(1, width / 2);
            _weights[i] = Uniform([width, next], Math.Sqrt(6.0 / (width + next)), random);
            _biases[i] = new Tensor<T>([next]);
            RegisterTrainableParameter(_weights[i], PersistentTensorRole.Weights);
            RegisterTrainableParameter(_biases[i], PersistentTensorRole.Biases);
            width = next;
        }
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => true;

    /// <summary>The trained matrix behind the graph; an edge's weight is the sigmoid of its entry.</summary>
    internal Tensor<T> Graph => _graph;

    /// <inheritdoc/>
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        => inputRank == 2
            ? [new(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), new(TensorAxis.Features, AxisRelation.Fixed(_columns))]
            : null;

    /// <summary>
    /// Which edges the present graph has, [columns, columns] of ones and zeros, and each edge's factor
    /// 1 / sqrt(out-degree · in-degree).
    /// </summary>
    /// <param name="threshold">Whether edges at or below <see cref="EdgeThreshold"/> are cut.</param>
    /// <remarks>
    /// Both follow from the graph without a gradient, so a training step takes them as data: they change from step to
    /// step, which a compiled plan could not follow if it computed them.
    /// </remarks>
    internal (Tensor<T> Kept, Tensor<T> Factor) Edges(bool threshold)
    {
        int n = _columns;
        var logits = ConversionsHelper.ToDoubles<T>(_graph.ToVector().ToArray());
        var kept = new double[n * n];
        var outgoing = new int[n];
        var incoming = new int[n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (i != j && threshold && !(1.0 / (1.0 + Math.Exp(-logits[i * n + j])) > EdgeThreshold)) continue;
                kept[i * n + j] = 1.0;
                outgoing[i]++;
                incoming[j]++;
            }
        }

        var factor = new double[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                factor[i * n + j] = kept[i * n + j] / Math.Sqrt((double)outgoing[i] * incoming[j]);
        return (Table(kept), Table(factor));

        Tensor<T> Table(double[] values)
        {
            var table = new Tensor<T>([n, n]);
            int next = 0;
            ConversionsHelper.FillFromSamples(table.AsWritableSpan(), () => values[next++]);
            return table;
        }
    }

    /// <summary>The graph's edge weights: ones on the diagonal, zero where <paramref name="kept"/> is zero.</summary>
    internal Tensor<T> Adjacency(Tensor<T> kept)
    {
        int n = _columns;
        var identity = new T[n * n];
        var others = new T[n * n];
        for (int i = 0; i < identity.Length; i++)
        {
            bool diagonal = i % (n + 1) == 0;
            identity[i] = diagonal ? NumOps.One : NumOps.Zero;
            others[i] = diagonal ? NumOps.Zero : NumOps.One;
        }

        var edges = Engine.TensorMultiply(Engine.Sigmoid(_graph), new Tensor<T>([n, n], new Vector<T>(others)));
        return Engine.TensorAdd(Engine.TensorMultiply(edges, kept), new Tensor<T>([n, n], new Vector<T>(identity)));
    }

    /// <summary>Decodes latent rows, [batch, columns · latent values], into table rows, [batch, columns].</summary>
    /// <param name="latent">The latent rows.</param>
    /// <param name="adjacency">The edge weights, from <see cref="Adjacency"/>.</param>
    /// <param name="factor">The edges' factors, from <see cref="Edges"/>.</param>
    internal Tensor<T> Decode(Tensor<T> latent, Tensor<T> adjacency, Tensor<T> factor)
    {
        int batch = latent.Shape[0];
        int[] terms = [batch, _columns, _latentPerColumn, _hidden];
        var values = Engine.TensorBroadcastTo(Engine.Reshape(latent, [batch, _columns, _latentPerColumn, 1]), terms);
        var weights = Engine.TensorBroadcastTo(Engine.Reshape(_nodeWeights, [1, _columns, _latentPerColumn, _hidden]), terms);
        var offsets = Engine.Reshape(Engine.TensorAdd(_nodeCodes, _nodeBiases), [1, _columns, _hidden]);
        var nodes = Engine.Tanh(Engine.TensorAdd(
            Engine.ReduceSum(Engine.TensorMultiply(values, weights), [2], keepDims: false),
            Engine.TensorBroadcastTo(offsets, [batch, _columns, _hidden])));

        var messages = Engine.TensorMultiply(adjacency, factor);
        int width = _hidden;
        for (int i = 0; i < _depth; i++)
        {
            int next = _weights[i].Shape[1];
            var mapped = Engine.Reshape(
                Engine.TensorMatMul(Engine.Reshape(nodes, [batch * _columns, width]), _weights[i]), [batch, _columns, next]);
            var byColumn = Engine.Reshape(Engine.TensorPermute(mapped, [0, 2, 1]), [batch * next, _columns]);
            var received = Engine.Reshape(Engine.TensorMatMul(byColumn, messages), [batch, next, _columns]);
            nodes = Engine.TensorAdd(
                Engine.TensorPermute(received, [0, 2, 1]),
                Engine.TensorBroadcastTo(Engine.Reshape(_biases[i], [1, 1, next]), [batch, _columns, next]));
            if (i < _depth - 1) nodes = Engine.Tanh(nodes);
            width = next;
        }

        return Engine.Reshape(nodes, [batch, _columns]);
    }

    /// <summary>Decodes latent rows through the thresholded graph, as the release samples.</summary>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] != _columns * _latentPerColumn)
            throw new ArgumentException(
                $"Expected [batch, {_columns * _latentPerColumn}], got [{string.Join(",", input.Shape.ToArray())}].", nameof(input));
        var (kept, factor) = Edges(threshold: true);
        return Decode(input, Adjacency(kept), factor);
    }

    /// <inheritdoc/>
    public override void ResetState()
    {
        // Stateless between calls.
    }

    internal override Dictionary<string, string> GetMetadata()
    {
        var metadata = base.GetMetadata();
        metadata["Columns"] = _columns.ToString(CultureInfo.InvariantCulture);
        metadata["LatentPerColumn"] = _latentPerColumn.ToString(CultureInfo.InvariantCulture);
        metadata["Hidden"] = _hidden.ToString(CultureInfo.InvariantCulture);
        metadata["Depth"] = _depth.ToString(CultureInfo.InvariantCulture);
        return metadata;
    }

    private static Tensor<T> Uniform(int[] shape, double bound, Random random)
    {
        var tensor = new Tensor<T>(shape);
        ConversionsHelper.FillFromSamples(tensor.AsWritableSpan(), () => (random.NextDouble() * 2.0 - 1.0) * bound);
        return tensor;
    }
}
