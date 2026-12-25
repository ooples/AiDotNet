using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>
/// SAM's two-way transformer (Kirillov et al. 2023, <c>segment_anything/modeling/transformer.py</c>,
/// <c>TwoWayTransformer</c>): prompt tokens and image tokens attend to each other in <c>depth</c> blocks, then a final
/// token-to-image attention.
/// </summary>
/// <remarks>
/// <para>
/// Each block: token self-attention (without positions in the first block), token-to-image cross-attention, a ReLU MLP
/// on the tokens and image-to-token cross-attention, each followed by a residual and a LayerNorm. The cross-attentions
/// project to <c>dim / downsample</c>. Positions are added to the queries and keys but not the values.
/// </para>
/// <para>
/// Mask decoders built on SAM's (PixelLM's multi-scale decoder) create one per scale.
/// </para>
/// </remarks>
internal sealed class TwoWayTransformer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;

    internal sealed record Attention(DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output, int Heads);

    internal sealed record Block(Attention SelfAttention, LayerNormalizationLayer<T> Norm1, Attention TokenToImage,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Mlp1, DenseLayer<T> Mlp2, LayerNormalizationLayer<T> Norm3,
        LayerNormalizationLayer<T> Norm4, Attention ImageToToken, bool SkipFirstPositional);

    internal TwoWayTransformer(IEngine engine, List<LayerBase<T>> layers, int dim, int depth, int heads, int mlpDim, int downsample = 2)
    {
        if (layers is null) throw new ArgumentNullException(nameof(layers));
        if (dim < 1 || depth < 1 || heads < 1 || mlpDim < 1 || downsample < 1)
            throw new ArgumentException("The two-way transformer's sizes must be positive.");
        if (dim % downsample != 0 || (dim / downsample) % heads != 0 || dim % heads != 0)
            throw new ArgumentException($"The width {dim} (and {dim} / {downsample}) must divide by the {heads} heads.");
        _constructionEngine = engine;
        Dim = dim;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int inputs, int outputs)
        {
            var layer = Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
            _linears.Add((layer, inputs, outputs));
            return layer;
        }
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(dim, 1e-5));
        Attention Attend(int reduce) => new(Linear(dim, dim / reduce), Linear(dim, dim / reduce), Linear(dim, dim / reduce), Linear(dim / reduce, dim), heads);
        for (int i = 0; i < depth; i++)
            Blocks.Add(new Block(Attend(1), Norm(), Attend(downsample), Norm(), Linear(dim, mlpDim), Linear(mlpDim, dim), Norm(), Norm(),
                Attend(downsample), SkipFirstPositional: i == 0));
        FinalAttention = Attend(downsample);
        FinalNorm = Norm();
    }

    internal int Dim { get; }

    private readonly List<(DenseLayer<T> Layer, int Inputs, int Outputs)> _linears = new();

    /// <summary>PyTorch's default <c>nn.Linear</c> initialization (uniform in ±1/sqrt(fan in)) for every projection.</summary>
    internal void Initialize(Random random)
    {
        foreach (var (layer, inputs, outputs) in _linears) InitializeLinear(_engine, layer, inputs, outputs, random);
    }

    /// <summary>Fixes every projection's sizes and gives it PyTorch's default initialization, drawn when its weights are
    /// first used.</summary>
    internal void DeferInitialization()
    {
        foreach (var (layer, inputs, _) in _linears)
        {
            layer.InitializationStrategy = new TorchDefaultInitializationStrategy<T>();
            LayerBase<T>.RunShapeInference(() => layer.Forward(new Tensor<T>(new[] { 1, inputs })));
        }
    }

    /// <summary>Loads a state dict with the names of SAM's <c>TwoWayTransformer</c>.</summary>
    internal void Load(ModelLoading.TorchTensorSource source)
    {
        var sizes = _linears.ToDictionary(entry => entry.Layer, entry => (entry.Inputs, entry.Outputs));
        void Projection(DenseLayer<T> layer, string name) => AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(
            _engine, layer, sizes[layer].Inputs, sizes[layer].Outputs, source, name + ".weight", name + ".bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) => AiDotNet.TextToSpeech.CodecBased.TorchParameters.LayerNorm(
            _engine, layer, source, name + ".weight", name + ".bias");
        void Projections(Attention attention, string name)
        {
            Projection(attention.Query, name + ".q_proj");
            Projection(attention.Key, name + ".k_proj");
            Projection(attention.Value, name + ".v_proj");
            Projection(attention.Output, name + ".out_proj");
        }
        for (int i = 0; i < Blocks.Count; i++)
        {
            var block = Blocks[i];
            string name = $"layers.{i}.";
            Projections(block.SelfAttention, name + "self_attn");
            Norm(block.Norm1, name + "norm1");
            Projections(block.TokenToImage, name + "cross_attn_token_to_image");
            Norm(block.Norm2, name + "norm2");
            Projection(block.Mlp1, name + "mlp.lin1");
            Projection(block.Mlp2, name + "mlp.lin2");
            Norm(block.Norm3, name + "norm3");
            Norm(block.Norm4, name + "norm4");
            Projections(block.ImageToToken, name + "cross_attn_image_to_token");
        }
        Projections(FinalAttention, "final_attn_token_to_image");
        Norm(FinalNorm, "norm_final_attn");
    }

    /// <summary>PyTorch's default <c>nn.Linear</c> initialization of <paramref name="layer"/>, materializing it.</summary>
    internal static void InitializeLinear(IEngine engine, DenseLayer<T> layer, int inputs, int outputs, Random random)
    {
        double bound = 1.0 / Math.Sqrt(inputs);
        double Uniform() => (2 * random.NextDouble() - 1) * bound;
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(engine, layer, inputs, outputs, Uniform, Uniform);
    }

    internal List<Block> Blocks { get; } = new();

    internal Attention FinalAttention { get; }

    internal LayerNormalizationLayer<T> FinalNorm { get; }

    /// <summary>Parameters of a two-way transformer of the given sizes.</summary>
    internal static long ParameterCount(int dim, int depth, int mlpDim, int downsample = 2)
    {
        static long Attention(long dim, long inner) => 3 * (dim * inner + inner) + inner * dim + dim;
        long cross = Attention(dim, dim / downsample);
        long block = Attention(dim, dim) + 2 * cross + (long)dim * mlpDim + mlpDim + (long)mlpDim * dim + dim + 4L * 2 * dim;
        return depth * block + cross + 2L * dim;
    }

    /// <summary>
    /// Runs the transformer on the image <paramref name="image"/> <c>[N, D, h, w]</c> with its positions
    /// <paramref name="positional"/> <c>[N, D, h, w]</c> and the tokens <paramref name="tokens"/> <c>[N, T, D]</c>.
    /// </summary>
    /// <returns>The tokens <c>[N, T, D]</c> and the image tokens <c>[N, h * w, D]</c>.</returns>
    internal (Tensor<T> Tokens, Tensor<T> Image) Forward(Tensor<T> image, Tensor<T> positional, Tensor<T> tokens)
    {
        int d = image.Shape[1], hw = image.Shape[2] * image.Shape[3];
        Tensor<T> Sequence(Tensor<T> x) => _engine.TensorPermute(_engine.Reshape(x, new[] { x.Shape[0], d, hw }), new[] { 0, 2, 1 });
        var keys = Sequence(image);
        var keyPositional = Sequence(positional);
        var queries = tokens;
        var queryPositional = tokens;
        foreach (var block in Blocks)
        {
            if (block.SkipFirstPositional)
            {
                queries = Attend(block.SelfAttention, queries, queries, queries);
            }
            else
            {
                var qp = _engine.TensorAdd(queries, queryPositional);
                queries = _engine.TensorAdd(queries, Attend(block.SelfAttention, qp, qp, queries));
            }
            queries = Rows(block.Norm1, queries);
            queries = Rows(block.Norm2, _engine.TensorAdd(queries,
                Attend(block.TokenToImage, _engine.TensorAdd(queries, queryPositional), _engine.TensorAdd(keys, keyPositional), keys)));
            queries = Rows(block.Norm3, _engine.TensorAdd(queries, Rows(block.Mlp2, _engine.ReLU(Rows(block.Mlp1, queries)))));
            keys = Rows(block.Norm4, _engine.TensorAdd(keys,
                Attend(block.ImageToToken, _engine.TensorAdd(keys, keyPositional), _engine.TensorAdd(queries, queryPositional), queries)));
        }
        queries = Rows(FinalNorm, _engine.TensorAdd(queries,
            Attend(FinalAttention, _engine.TensorAdd(queries, queryPositional), _engine.TensorAdd(keys, keyPositional), keys)));
        return (queries, keys);
    }

    private Tensor<T> Attend(Attention attention, Tensor<T> q, Tensor<T> k, Tensor<T> v)
    {
        var query = Rows(attention.Query, q);
        var key = Rows(attention.Key, k);
        var value = Rows(attention.Value, v);
        int b = query.Shape[0], lq = query.Shape[1], lk = key.Shape[1], inner = query.Shape[2], hd = inner / attention.Heads;
        Tensor<T> Heads(Tensor<T> x, int length) => _engine.Reshape(
            _engine.TensorPermute(_engine.Reshape(x, new[] { b, length, attention.Heads, hd }), new[] { 0, 2, 1, 3 }),
            new[] { b * attention.Heads, length, hd });
        var scores = _engine.TensorMultiplyScalar(
            _engine.BatchMatMul(Heads(query, lq), _engine.TensorPermute(Heads(key, lk), new[] { 0, 2, 1 })), NumOps.FromDouble(1.0 / Math.Sqrt(hd)));
        var context = _engine.BatchMatMul(_engine.Softmax(scores, axis: 2), Heads(value, lk));
        var merged = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(context, new[] { b, attention.Heads, lq, hd }), new[] { 0, 2, 1, 3 }),
            new[] { b, lq, inner });
        return Rows(attention.Output, merged);
    }

    private Tensor<T> Rows(LayerBase<T> layer, Tensor<T> x)
    {
        var shape = x.Shape.ToArray();
        int last = shape[^1], rows = x.Length / last;
        var y = layer.Forward(_engine.Reshape(x, new[] { rows, last }));
        shape[^1] = y.Shape[1];
        return _engine.Reshape(y, shape);
    }
}
