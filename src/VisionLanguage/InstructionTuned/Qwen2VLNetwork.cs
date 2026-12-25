using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// Qwen2-VL as Hugging Face's <c>Qwen2VLForConditionalGeneration</c> computes it: a vision transformer that reads images of
/// any size with rotary positions in two directions, a merger that joins neighbouring patches into one token, and a Qwen2
/// decoder whose rotary positions have three axes.
/// </summary>
internal sealed class Qwen2VLNetwork<T> : ILayerAliasOwner<T>
{
    // The most attention scores computed at once; more patches are read in several blocks of queries.
    private const long ScoresAtOnce = 1L << 26;

    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly Qwen2VLOptions _options;

    private sealed record Block(LayerNormalizationLayer<T> Norm1, DenseLayer<T> QueryKeyValue, DenseLayer<T> Output,
        LayerNormalizationLayer<T> Norm2, DenseLayer<T> Fc1, DenseLayer<T> Fc2);

    private readonly BiasFreeLinearLayer<T> _patches;
    private readonly List<Block> _blocks = new();
    private readonly LayerNormalizationLayer<T> _mergerNorm;
    private readonly DenseLayer<T> _merger1;
    private readonly DenseLayer<T> _merger2;

    public Qwen2VLNetwork(IEngine engine, List<LayerBase<T>> layers, Qwen2VLOptions options)
    {
        _constructionEngine = engine;
        _options = options;
        int width = options.VisionDim;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        DenseLayer<T> Dense(int outputs) => Add(new DenseLayer<T>(outputs, (IActivationFunction<T>)new IdentityActivation<T>()));
        LayerNormalizationLayer<T> Norm() => Add(new LayerNormalizationLayer<T>(width, 1e-6));
        _patches = Add(new BiasFreeLinearLayer<T>(PatchValues, width));
        for (int i = 0; i < options.NumVisionLayers; i++)
            _blocks.Add(new Block(Norm(), Dense(3 * width), Dense(width), Norm(), Dense(options.VisionFfnDim), Dense(width)));
        _mergerNorm = Norm();
        _merger1 = Dense(options.ProjectionDim);
        _merger2 = Dense(options.DecoderDim);
        Llm = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.NumHeads,
            KeyValueHeads = options.DecoderNumKeyValueHeads, Intermediate = options.DecoderFfnDim, RopeTheta = options.RoPETheta,
            RmsEpsilon = 1e-6, AttentionBias = true, AttentionDropout = options.DropoutRate, RotarySections = options.RotarySections,
            TieWordEmbeddings = options.TieWordEmbeddings,
        });
    }

    public LlamaNetwork<T> Llm { get; }

    private int PatchValues => 3 * _options.TemporalPatchSize * _options.PatchSize * _options.PatchSize;

    /// <inheritdoc/>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "Qwen2-VL");

    /// <summary>
    /// The size an image is read at (<c>smart_resize</c>): close to its own, with sides that are multiples of a merged patch
    /// and between <see cref="Qwen2VLOptions.MinPixels"/> and the smaller of <see cref="Qwen2VLOptions.MaxPixels"/> and
    /// <see cref="InstructionTunedVLMOptions.MaxVisualTokens"/> tokens. A positive <c>ImageSize</c>
    /// takes the place of both sides of the image.
    /// </summary>
    public (int Height, int Width) Resolution(int height, int width)
    {
        if ((double)Math.Max(height, width) / Math.Min(height, width) > 200)
            throw new ArgumentException($"An image of {height} x {width} is too narrow: one side may be at most 200 times the other.");
        if (_options.ImageSize > 0) height = width = _options.ImageSize;
        int factor = _options.PatchSize * _options.SpatialMergeSize;
        double most = Math.Min(_options.MaxPixels, (double)_options.MaxVisualTokens * factor * factor);
        // Python's round, to even on a tie.
        double h = Math.Round((double)height / factor) * factor, w = Math.Round((double)width / factor) * factor;
        if (h * w > most)
        {
            double shrink = Math.Sqrt((double)height * width / most);
            h = Math.Max(factor, Math.Floor(height / shrink / factor) * factor);
            w = Math.Max(factor, Math.Floor(width / shrink / factor) * factor);
        }
        else if (h * w < _options.MinPixels)
        {
            double grow = Math.Sqrt(_options.MinPixels / ((double)height * width));
            h = Math.Ceiling(height * grow / factor) * factor;
            w = Math.Ceiling(width * grow / factor) * factor;
        }
        return ((int)h, (int)w);
    }

    /// <summary>The tokens <c>[tokens, hidden]</c> of an RGB image <c>[3, height, width]</c> with values from 0 to 1, and their
    /// height and width as a picture.</summary>
    public (Tensor<T> Rows, (int Height, int Width) Grid) Encode(Tensor<T> image)
    {
        var (patches, rows, columns) = Patches(image);
        int merge = _options.SpatialMergeSize;
        return (Tokens(patches, rows, columns), (rows / merge, columns / merge));
    }

    /// <summary>The normalized patches <c>[rows · columns, values]</c>, those of one merged token next to each other; a still
    /// image fills every frame of its patches.</summary>
    public (Tensor<T> Patches, int Rows, int Columns) Patches(Tensor<T> image)
    {
        int p = _options.PatchSize, m = _options.SpatialMergeSize, frames = _options.TemporalPatchSize;
        var (height, width) = Resolution(image.Shape[1], image.Shape[2]);
        var bytes = VisualPixels<T>.Bytes(_engine, _engine.Reshape(image, new[] { 1, 3, image.Shape[1], image.Shape[2] }));
        var pixels = VisualPixels<T>.Normalize(_engine, VisualPixels<T>.Resize(bytes, height, width), _options.ImageMean, _options.ImageStd);
        int rows = height / p, columns = width / p, count = rows * columns;
        var split = _engine.TensorPermute(_engine.Reshape(pixels, new[] { 3, rows / m, m, p, columns / m, m, p }), new[] { 1, 4, 2, 5, 0, 3, 6 });
        var repeated = _engine.TensorBroadcastTo(_engine.Reshape(split, new[] { count, 3, 1, p * p }), new[] { count, 3, frames, p * p });
        return (_engine.Reshape(repeated, new[] { count, PatchValues }), rows, columns);
    }

    /// <summary>The vision transformer and the merger on one image's patches.</summary>
    public Tensor<T> Tokens(Tensor<T> patches, int rows, int columns)
    {
        int merged = _options.VisionDim * _options.SpatialMergeSize * _options.SpatialMergeSize;
        var (cos, sin) = Rotary(rows, columns);
        var x = _patches.Forward(patches);
        foreach (var block in _blocks)
        {
            x = _engine.TensorAdd(x, Attention(block, block.Norm1.Forward(x), cos, sin));
            var inner = block.Fc1.Forward(block.Norm2.Forward(x));
            // quick_gelu: x · sigmoid(1.702 x).
            inner = _engine.TensorMultiply(inner, _engine.Sigmoid(_engine.TensorMultiplyScalar(inner, Number(1.702))));
            x = _engine.TensorAdd(x, block.Fc2.Forward(inner));
        }
        var joined = _engine.Reshape(_mergerNorm.Forward(x), new[] { x.Length / merged, merged });
        return _merger2.Forward(ActivationHelper.ExactGelu(_merger1.Forward(joined), _engine));
    }

    private Tensor<T> Attention(Block block, Tensor<T> x, Tensor<T> cos, Tensor<T> sin)
    {
        int n = x.Shape[0], heads = _options.VisionNumHeads, size = _options.VisionDim / heads;
        var split = _engine.TensorPermute(_engine.Reshape(block.QueryKeyValue.Forward(x), new[] { n, 3, heads, size }), new[] { 1, 2, 0, 3 });
        Tensor<T> Part(int index) => _engine.Reshape(_engine.TensorNarrow(split, 0, index, 1), new[] { heads, n, size });
        Tensor<T> Turn(Tensor<T> t)
        {
            var first = _engine.TensorNarrow(t, 2, 0, size / 2);
            var second = _engine.TensorNarrow(t, 2, size / 2, size / 2);
            var turned = _engine.TensorConcatenate(new[] { _engine.TensorNegate(second), first }, 2);
            return _engine.TensorAdd(_engine.TensorMultiply(t, _engine.TensorBroadcastTo(cos, t.Shape.ToArray())),
                _engine.TensorMultiply(turned, _engine.TensorBroadcastTo(sin, t.Shape.ToArray())));
        }
        var query = _engine.TensorMultiplyScalar(Turn(Part(0)), Number(1.0 / Math.Sqrt(size)));
        var key = _engine.TensorPermute(Turn(Part(1)), new[] { 0, 2, 1 });
        var value = Part(2);
        int step = (int)Math.Max(1, Math.Min(n, ScoresAtOnce / ((long)heads * n)));
        var parts = new List<Tensor<T>>();
        for (int at = 0; at < n; at += step)
        {
            var asked = step >= n ? query : _engine.TensorNarrow(query, 1, at, Math.Min(step, n - at));
            parts.Add(_engine.BatchMatMul(_engine.Softmax(_engine.BatchMatMul(asked, key), axis: 2), value));
        }
        var context = parts.Count == 1 ? parts[0] : _engine.TensorConcatenate(parts.ToArray(), 1);
        return block.Output.Forward(_engine.Reshape(_engine.TensorPermute(context, new[] { 1, 0, 2 }), new[] { n, _options.VisionDim }));
    }

    // Cosines and sines [1, patches, head width] of each patch: a quarter of the angles from its row, a quarter from its
    // column, and both again; patches in the order Patches gives them.
    private (Tensor<T> Cos, Tensor<T> Sin) Rotary(int rows, int columns)
    {
        int size = _options.VisionDim / _options.VisionNumHeads, quarter = size / 4, m = _options.SpatialMergeSize;
        var cos = new double[rows * columns * size];
        var sin = new double[rows * columns * size];
        int at = 0;
        for (int blockRow = 0; blockRow < rows; blockRow += m)
            for (int blockColumn = 0; blockColumn < columns; blockColumn += m)
                for (int row = blockRow; row < blockRow + m; row++)
                    for (int column = blockColumn; column < blockColumn + m; column++, at += size)
                        for (int i = 0; i < size; i++)
                        {
                            int k = i % (2 * quarter);
                            double angle = (k < quarter ? row : column) * Math.Pow(10000, -(double)(k % quarter) / quarter);
                            cos[at + i] = Math.Cos(angle);
                            sin[at + i] = Math.Sin(angle);
                        }
        var shape = new[] { 1, rows * columns, size };
        return (new Tensor<double>(cos, shape).Cast<T>(), new Tensor<double>(sin, shape).Cast<T>());
    }

    /// <summary>Loads a published state dict, in the layout of the published files or of the current classes.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        bool current = source.Contains("model.visual.patch_embed.proj.weight");
        LoadVision(source.WithPrefix(current ? "model.visual." : "visual."));
        Llm.LoadTorchWeights(source, current ? "model.language_model." : "model.");
    }

    private void LoadVision(TorchTensorSource source)
    {
        int width = _options.VisionDim, merged = width * _options.SpatialMergeSize * _options.SpatialMergeSize;
        void Dense(DenseLayer<T> layer, string name, int inputs, int outputs) =>
            TorchParameters.Linear(_engine, layer, inputs, outputs, source, name + ".weight", name + ".bias");
        void Norm(LayerNormalizationLayer<T> layer, string name) =>
            TorchParameters.LayerNorm(_engine, layer, source, name + ".weight", name + ".bias");
        TorchParameters.Linear(_patches, PatchValues, width, source, "patch_embed.proj.weight",
            new[] { width, 3, _options.TemporalPatchSize, _options.PatchSize, _options.PatchSize });
        for (int i = 0; i < _blocks.Count; i++)
        {
            var block = _blocks[i];
            string name = $"blocks.{i}.";
            Norm(block.Norm1, name + "norm1");
            Dense(block.QueryKeyValue, name + "attn.qkv", width, 3 * width);
            Dense(block.Output, name + "attn.proj", width, width);
            Norm(block.Norm2, name + "norm2");
            Dense(block.Fc1, name + "mlp.fc1", width, _options.VisionFfnDim);
            Dense(block.Fc2, name + "mlp.fc2", _options.VisionFfnDim, width);
        }
        Norm(_mergerNorm, "merger.ln_q");
        Dense(_merger1, "merger.mlp.0", merged, _options.ProjectionDim);
        Dense(_merger2, "merger.mlp.2", _options.ProjectionDim, _options.DecoderDim);
    }

    /// <summary>Draws the weights as the official classes do: normal with deviation 0.02, zero biases, unit norms.</summary>
    public void Initialize(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        LoadVision(TorchTensorSource.Generated((name, _, _, values) =>
        {
            bool norm = name.Contains("norm") || name.Contains("ln_q"), bias = name.EndsWith("bias", StringComparison.Ordinal);
            for (int i = 0; i < values.Length; i++) values[i] = bias ? 0 : norm ? 1 : 0.02 * Normal();
        }));
        Llm.InitializeLikeReference(random);
    }

    private static T Number(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}
