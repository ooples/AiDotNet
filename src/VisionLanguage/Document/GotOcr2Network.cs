using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// GOT-OCR2 as Hugging Face's <c>GotOcr2ForConditionalGeneration</c> computes it: the SAM ViTDet encoder on a square page, two
/// convolutions and a linear layer that make 256 tokens of it, and a Qwen2 decoder whose token table also scores the tokens.
/// </summary>
internal sealed class GotOcr2Network<T> : ILayerAliasOwner<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly GOTOCR2Options _options;

    public GotOcr2Network(IEngine engine, List<LayerBase<T>> layers, GOTOCR2Options options)
    {
        _constructionEngine = engine;
        _options = options;
        Vision = new SamViTDetEncoderLayer<T>(options.ImageSize, options.PatchSize, options.VisionDim, options.NumVisionLayers,
            options.NumHeads, options.VisionMlpDim, options.WindowSize, options.GlobalAttentionEvery, options.NeckChannels);
        Projector = new GotOcr2ProjectorLayer<T>(options.NeckChannels, options.DecoderDim, Vision.Grid);
        layers.Add(Vision);
        layers.Add(Projector);
        Llm = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.DecoderHeads,
            KeyValueHeads = options.DecoderKeyValueHeads, Intermediate = options.DecoderFeedForwardDim, RopeTheta = options.RopeTheta,
            RmsEpsilon = options.RmsNormEpsilon, AttentionBias = true, AttentionDropout = options.DropoutRate, TieWordEmbeddings = true,
        });
    }

    public SamViTDetEncoderLayer<T> Vision { get; }

    public GotOcr2ProjectorLayer<T> Projector { get; }

    public LlamaNetwork<T> Llm { get; }

    /// <inheritdoc/>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "GOT-OCR2");

    /// <summary>The tokens <c>[tokens, hidden]</c> of an RGB image <c>[3, height, width]</c> with values from 0 to 1.</summary>
    public Tensor<T> Encode(Tensor<T> image)
    {
        var pixels = Pixels(image);
        return Projector.Forward(Vision.Forward(_engine.Reshape(pixels, new[] { 3, _options.ImageSize, _options.ImageSize })));
    }

    /// <summary>The image at the encoder's size, normalized: <c>[1, 3, size, size]</c>. Its sides are stretched to fit.</summary>
    public Tensor<T> Pixels(Tensor<T> image) => VisualPixels<T>.Normalize(
        _engine, VisualPixels<T>.Resize(Bytes(image), _options.ImageSize, _options.ImageSize), _options.ImageMean, _options.ImageStd);

    /// <summary>
    /// The image cut into squares of the encoder's size, followed by the whole image when there are several: the grid of
    /// <paramref name="least"/> to <paramref name="most"/> squares whose shape is closest to the image's. Values from 0 to 1.
    /// </summary>
    public List<Tensor<T>> Cut(Tensor<T> image, int least, int most)
    {
        int height = image.Shape[1], width = image.Shape[2], size = _options.ImageSize;
        double shape = (double)width / height, closest = double.PositiveInfinity;
        (int Columns, int Rows) grid = (1, 1);
        var grids = Enumerable.Range(1, most).SelectMany(columns => Enumerable.Range(1, most).Select(rows => (Columns: columns, Rows: rows)))
            .Where(g => g.Columns * g.Rows >= least && g.Columns * g.Rows <= most).OrderBy(g => g.Columns * g.Rows);
        foreach (var candidate in grids)
        {
            double difference = Math.Abs(shape - ((double)candidate.Columns / candidate.Rows));
            // Of equally close grids, the larger one, as long as the image covers more than half of it.
            if (difference < closest
                || (difference == closest && (double)width * height > 0.5 * size * size * candidate.Columns * candidate.Rows))
                grid = candidate;
            closest = Math.Min(closest, difference);
        }

        var bytes = Bytes(image);
        var picture = VisualPixels<T>.Resize(bytes, grid.Rows * size, grid.Columns * size);
        var parts = new List<Tensor<T>>();
        for (int y = 0; y < grid.Rows; y++)
            for (int x = 0; x < grid.Columns; x++)
                parts.Add(_engine.TensorNarrow(_engine.TensorNarrow(picture, 2, y * size, size), 3, x * size, size));
        if (parts.Count > 1) parts.Add(VisualPixels<T>.Resize(bytes, size, size));
        var scale = MathHelper.GetNumericOperations<T>().FromDouble(1.0 / 255);
        return parts.Select(part => _engine.TensorMultiplyScalar(_engine.Reshape(part, new[] { 3, size, size }), scale)).ToList();
    }

    private Tensor<T> Bytes(Tensor<T> image) =>
        VisualPixels<T>.Bytes(_engine, _engine.Reshape(image, new[] { 1, 3, image.Shape[1], image.Shape[2] }));

    /// <summary>Loads a published state dict: Hugging Face's files, the current classes' names, or the authors' own.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        if (source.Contains("model.vision_tower_high.pos_embed"))
        {
            Vision.LoadTorchWeights(source.WithNames(name => "model.vision_tower_high." + AuthorsName(name)));
            Projector.LoadTorchWeights(source.WithNames(name => name switch
            {
                "conv_upsampler1.weight" => "model.vision_tower_high.net_2.weight",
                "conv_upsampler2.weight" => "model.vision_tower_high.net_3.weight",
                _ => name.Replace("multimodal_projector", "model.mm_projector_vary"),
            }));
            Llm.LoadTorchWeights(source, "model.");
            return;
        }
        string root = source.Contains("model.vision_tower.pos_embed") ? "model." : string.Empty;
        Vision.LoadTorchWeights(source.WithPrefix(root + "vision_tower."));
        Projector.LoadTorchWeights(source.WithPrefix(root + "multi_modal_projector."));
        Llm.LoadTorchWeights(source, root.Length > 0 ? "model.language_model." : "language_model.model.");
    }

    // The names of the SAM encoder in the authors' files.
    private static string AuthorsName(string name)
    {
        name = name.Replace("patch_embed.projection", "patch_embed.proj");
        return name.StartsWith("neck.", StringComparison.Ordinal)
            ? name.Replace("conv1", "0").Replace("layer_norm1", "1").Replace("conv2", "2").Replace("layer_norm2", "3")
            : name.Replace("layers.", "blocks.").Replace("layer_norm", "norm");
    }

    /// <summary>
    /// Draws the weights as the authors' classes do: PyTorch's defaults in the encoder and the projector, with zero position
    /// tables, and Qwen2's normal draw in the decoder.
    /// </summary>
    public void Initialize(Random random)
    {
        // A layer's bias comes right after its weight and is drawn within the weight's bound, 1/sqrt(inputs).
        double bound = 0;
        var draws = TorchTensorSource.Generated((name, shape, offset, values) =>
        {
            bool norm = name.Contains("norm"), bias = name.EndsWith("bias", StringComparison.Ordinal);
            if (!bias && !norm && offset == 0) bound = 1 / Math.Sqrt(shape.Skip(1).Aggregate(1.0, (a, b) => a * b));
            for (int i = 0; i < values.Length; i++)
                values[i] = norm ? (bias ? 0 : 1) : name.Contains("pos") ? 0 : bound * ((2 * random.NextDouble()) - 1);
        });
        Vision.LoadTorchWeights(draws);
        Projector.LoadTorchWeights(draws);
        Llm.InitializeLikeReference(random);
    }
}
