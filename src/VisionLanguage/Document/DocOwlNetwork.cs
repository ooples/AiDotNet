using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// The single-resolution mPLUG-DocOwl bridge (Ye et al., 2023, section 3): a CLIP ViT, the
/// mPLUG-Owl visual abstractor and a causal LLaMA. The later UReader crop grid is not used.
/// See X-PLUG/mPLUG-Owl, revision 0f3068f, modeling_mplug_owl.py and processing_mplug_owl.py.
/// </summary>
internal sealed class DocOwlNetwork<T> : ILayerAliasOwner<T>
{
    // One media placeholder expands to 64 learned queries and one learned visual end token.
    internal const int QueryCount = 64;
    internal const int PatchSize = 14;
    private readonly IEngine _engine;
    private readonly MPLUGDocOwlOptions _options;
    private readonly ClipVisionNetwork<T> _vision;
    private readonly DenseLayer<T>? _visionProjection;
    private readonly BiasFreeLinearLayer<T> _queries;
    private readonly BiasFreeLinearLayer<T> _visualEnd;
    private readonly DenseLayer<T> _projection;
    private readonly List<Block> _blocks = new();
    private readonly int _heads;

    private sealed record Block(LayerNormalizationLayer<T> QueryNorm, LayerNormalizationLayer<T> ImageNorm,
        DenseLayer<T> Query, DenseLayer<T> Key, DenseLayer<T> Value, DenseLayer<T> Output,
        LayerNormalizationLayer<T> Norm, DenseLayer<T> Gate, DenseLayer<T> Up,
        LayerNormalizationLayer<T> FfnNorm, DenseLayer<T> Down);

    internal DocOwlNetwork(IEngine engine, List<LayerBase<T>> layers, MPLUGDocOwlOptions options)
    {
        _options = options;
        _engine = engine;
        int h = options.AbstractorDim;
        // The published visual paths use 16 heads, the language path uses 32.
        _heads = options.VisualHeads;
        if (h % _heads != 0 || options.VisionDim % _heads != 0)
            throw new ArgumentException($"AbstractorDim and VisionDim must be divisible by {_heads} visual heads.", nameof(options));
        _vision = new ClipVisionNetwork<T>(engine, layers, new ClipVisionConfiguration
        {
            ImageSize = options.ImageSize, PatchSize = PatchSize, Hidden = options.VisionDim,
            Layers = options.NumVisionLayers, Intermediate = 4 * options.VisionDim, Heads = _heads, LayerNormEpsilon = 1e-6,
        });
        L Add<L>(L layer) where L : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Linear(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(h, 1e-5));
        // The published image and abstractor widths are equal. An explicitly narrower
        // abstractor needs a projection before it can attend to the image and itself.
        if (options.VisionDim != h) _visionProjection = Linear(h);
        int ffn = options.AbstractorIntermediate ?? checked(4 * h);
        _queries = Add(new BiasFreeLinearLayer<T>(1, QueryCount * h));
        for (int i = 0; i < options.NumAbstractorLayers; i++)
            _blocks.Add(new Block(Norm(), Norm(), Linear(h), Linear(h), Linear(h), Linear(h), Norm(),
                Linear(ffn), Linear(ffn), Add(new LayerNormalizationLayer<T>(ffn, 1e-6)), Linear(h)));
        _projection = Linear(options.DecoderDim);
        _visualEnd = Add(new BiasFreeLinearLayer<T>(1, options.DecoderDim));
        int width = options.DecoderDim;
        Decoder = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = width, Layers = options.NumDecoderLayers, Heads = options.NumHeads,
            KeyValueHeads = options.NumHeads, Intermediate = options.DecoderIntermediate,
            AttentionDropout = options.DropoutRate, RmsEpsilon = 1e-6,
        });
    }

    internal LlamaNetwork<T> Decoder { get; }

    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "mPLUG-DocOwl");

    // The vision model applies its post norm to the entire sequence, including the CLS token.
    internal Tensor<T> Encode(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (image.Rank != 3 || image.Shape[0] != 3 || image.Length == 0)
            throw new ArgumentException("Expected a nonempty RGB page [3, height, width].", nameof(image));
        int size = _options.ImageSize;
        var batch = _engine.Reshape(image, new[] { 1, 3, image.Shape[1], image.Shape[2] });
        var bytes = VisualPixels<T>.Resize(VisualPixels<T>.Bytes(_engine, batch), size, size);
        var pixels = VisualPixels<T>.Normalize(_engine, bytes, _options.ImageMean, _options.ImageStd);
        var encoded = _vision.Forward(pixels)[^1];
        var rows = _vision.PostNorm.Forward(_engine.Reshape(encoded, new[] { _vision.Patches + 1, _options.VisionDim }));
        if (_visionProjection is not null) rows = _visionProjection.Forward(rows);
        var queries = _engine.Reshape(LlamaNetwork<T>.Paged(_queries.Weights), new[] { QueryCount, _options.AbstractorDim });
        foreach (var block in _blocks) queries = Attend(block, queries, rows);
        return _engine.TensorConcatenate(new[] { _projection.Forward(queries), LlamaNetwork<T>.Paged(_visualEnd.Weights) }, 0);
    }

    private Tensor<T> Attend(Block b, Tensor<T> states, Tensor<T> image)
    {
        int dim = _options.AbstractorDim / _heads;
        Tensor<T> Heads(Tensor<T> x) => _engine.TensorPermute(
            _engine.Reshape(x, new[] { x.Shape[0], _heads, dim }), new[] { 1, 0, 2 });
        // mPLUG-Owl normalizes the two streams independently. Its residual is the
        // normalized query, and its keys and values include the queries themselves.
        var queries = b.QueryNorm.Forward(states);
        var joined = _engine.TensorConcatenate(new[] { queries, b.ImageNorm.Forward(image) }, 0);
        var scores = _engine.BatchMatMul(Heads(b.Query.Forward(queries)),
            _engine.TensorPermute(Heads(b.Key.Forward(joined)), new[] { 0, 2, 1 }));
        var scale = MathHelper.GetNumericOperations<T>().FromDouble(1.0 / Math.Sqrt(dim));
        var weights = _engine.Softmax(_engine.TensorMultiplyScalar(scores, scale), axis: 2);
        var attended = _engine.BatchMatMul(weights, Heads(b.Value.Forward(joined)));
        var flat = _engine.Reshape(_engine.TensorPermute(attended, new[] { 1, 0, 2 }), new[] { QueryCount, _options.AbstractorDim });
        var residual = _engine.TensorAdd(queries, b.Output.Forward(flat));
        var normed = b.Norm.Forward(residual);
        var gate = b.Gate.Forward(normed);
        var gated = _engine.TensorMultiply(_engine.TensorMultiply(gate, _engine.Sigmoid(gate)), b.Up.Forward(normed));
        return _engine.TensorAdd(residual, b.Down.Forward(b.FfnNorm.Forward(gated)));
    }

    internal void Initialize(Random random) =>
        LoadWeights(TorchTensorSource.Generated((name, shape, offset, values) =>
        {
            if (name.EndsWith(".bias", StringComparison.Ordinal)) values.Clear();
            else if (name.Contains("norm")) values.Fill(1);
            else
            {
                for (int i = 0; i < values.Length; i++)
                    values[i] = 0.02 * Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            }
        }));

    // CLIP and LLaMA use their canonical split projection names here. The abstractor
    // uses the original mPLUG-Owl names, including separate query and image norms.
    internal void LoadWeights(TorchTensorSource source)
    {
        _vision.LoadTorchWeights(source);
        int h = _options.AbstractorDim;
        int ffn = _options.AbstractorIntermediate ?? checked(4 * h);
        void Dense(DenseLayer<T> layer, int inputs, int outputs, string name) =>
            TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) =>
            TorchParameters.LayerNorm(_engine, layer, source, name + ".weight", name + ".bias");
        if (_visionProjection is not null) Dense(_visionProjection, _options.VisionDim, h, "vision_projection");
        TorchParameters.Linear(_queries, 1, QueryCount * h, source, "query_tokens", new[] { 1, QueryCount, h });
        for (int i = 0; i < _blocks.Count; i++)
        {
            var b = _blocks[i];
            string prefix = $"abstractor.encoder.layers.{i}.crossattention.";
            Norm(b.QueryNorm, prefix + "norm1");
            Norm(b.ImageNorm, prefix + "normk");
            Dense(b.Query, h, h, prefix + "attention.query");
            Dense(b.Key, h, h, prefix + "attention.key");
            Dense(b.Value, h, h, prefix + "attention.value");
            Dense(b.Output, h, h, prefix + "output.out_proj");
            Norm(b.Norm, prefix + "output.norm2");
            Dense(b.Gate, h, ffn, prefix + "output.mlp.w1");
            Dense(b.Up, h, ffn, prefix + "output.mlp.w3");
            Norm(b.FfnNorm, prefix + "output.mlp.ffn_ln");
            Dense(b.Down, ffn, h, prefix + "output.mlp.w2");
        }
        Dense(_projection, h, _options.DecoderDim, "abstractor.visual_fc");
        TorchParameters.Linear(_visualEnd, 1, _options.DecoderDim, source, "abstractor.vit_eos", new[] { 1, 1, _options.DecoderDim });
        Decoder.LoadTorchWeights(source, "language_model.model.", "language_model.lm_head.weight");
    }
}
