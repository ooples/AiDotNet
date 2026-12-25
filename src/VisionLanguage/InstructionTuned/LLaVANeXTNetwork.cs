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
/// LLaVA-NeXT as Hugging Face's <c>LlavaNextForConditionalGeneration</c> computes it: CLIP's vision tower on an overview of
/// the image and on its tiles, a two-layer projector, and a Mistral decoder. The tiles' features are put back into the
/// image's shape, padding is cut off, and a learned vector ends each row.
/// </summary>
internal sealed class LLaVANeXTNetwork<T> : ILayerAliasOwner<T>
{
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly LLaVANeXTOptions _options;

    public LLaVANeXTNetwork(IEngine engine, List<LayerBase<T>> layers, LLaVANeXTOptions options)
    {
        _constructionEngine = engine;
        _options = options;
        Clip = new ClipVisionNetwork<T>(engine, layers, new ClipVisionConfiguration
        {
            ImageSize = options.ImageSize, PatchSize = options.PatchSize, Hidden = options.VisionDim, Layers = options.NumVisionLayers,
            Heads = options.VisionNumHeads, Intermediate = options.VisionFfnDim,
        });
        DenseLayer<T> Dense(int width)
        {
            var layer = new DenseLayer<T>(width, (IActivationFunction<T>)new IdentityActivation<T>());
            layers.Add(layer);
            return layer;
        }
        Projector1 = Dense(options.ProjectionDim);
        Projector2 = Dense(options.DecoderDim);
        RowEnd = new BiasFreeLinearLayer<T>(1, options.DecoderDim);
        layers.Add(RowEnd);
        Llm = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.DecoderNumHeads,
            KeyValueHeads = options.DecoderNumKeyValueHeads, Intermediate = options.DecoderFfnDim, RopeTheta = options.RoPETheta,
            RmsEpsilon = 1e-5, AttentionDropout = options.DropoutRate,
        });
    }

    public ClipVisionNetwork<T> Clip { get; }

    public DenseLayer<T> Projector1 { get; }

    public DenseLayer<T> Projector2 { get; }

    /// <summary>The vector that ends each row of the image (<c>image_newline</c>).</summary>
    public BiasFreeLinearLayer<T> RowEnd { get; }

    public LlamaNetwork<T> Llm { get; }

    /// <inheritdoc/>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "LLaVA-NeXT");

    /// <summary>The features <c>[tokens, hidden]</c> of an RGB image <c>[3, height, width]</c> with values from 0 to 1.</summary>
    public Tensor<T> Encode(Tensor<T> image)
    {
        int height = image.Shape[1], width = image.Shape[2];
        var (gridHeight, gridWidth) = Resolution(height, width);
        return Pack(Features(Tiles(image, gridHeight, gridWidth)), height, width, gridHeight / _options.ImageSize, gridWidth / _options.ImageSize);
    }

    /// <summary>
    /// The resolution the image is tiled at (<c>select_best_resolution</c>): the listed one that keeps the most of the image's
    /// pixels, and among equals the one with the least padding. Resolutions that need more than
    /// <see cref="InstructionTunedVLMOptions.MaxVisualTokens"/> are left out.
    /// </summary>
    public (int Height, int Width) Resolution(int height, int width)
    {
        (int, int)? best = null;
        long most = 0, leastWaste = long.MaxValue;
        foreach (var candidate in _options.ImageGridPinpoints)
        {
            int h = candidate[0], w = candidate[1];
            var (rows, columns) = UnpaddedGrid(height, width, h / _options.PatchSize, w / _options.PatchSize);
            if (Clip.Patches + (long)rows * (columns + 1L) > _options.MaxVisualTokens) continue;
            double scale = Math.Min((double)w / width, (double)h / height);
            long kept = Math.Min((long)(int)(width * scale) * (int)(height * scale), (long)width * height);
            long waste = (long)w * h - kept;
            if (kept > most || (kept == most && waste < leastWaste))
            {
                most = kept;
                leastWaste = waste;
                best = (h, w);
            }
        }
        return best ?? throw new InvalidOperationException(
            $"No resolution in {nameof(LLaVANeXTOptions.ImageGridPinpoints)} fits an image of {height} x {width} within "
            + $"{_options.MaxVisualTokens} visual tokens.");
    }

    // Match unpad_image in both the token budget and packing. Each retained row gets one newline token.
    private static (int Rows, int Columns) UnpaddedGrid(int height, int width, int gridHeight, int gridWidth)
    {
        if ((double)width / height > (double)gridWidth / gridHeight)
        {
            int cut = (gridHeight - (int)Math.Round(height * ((double)gridWidth / width), 7)) / 2;
            return (gridHeight - 2 * cut, gridWidth);
        }
        int side = (gridWidth - (int)Math.Round(width * ((double)gridHeight / height), 7)) / 2;
        return (gridHeight, gridWidth - 2 * side);
    }

    /// <summary>The normalized overview and tiles <c>[1 + tiles, 3, size, size]</c>.</summary>
    public Tensor<T> Tiles(Tensor<T> image, int gridHeight, int gridWidth)
    {
        int height = image.Shape[1], width = image.Shape[2], size = _options.ImageSize;
        var source = VisualPixels<T>.Bytes(_engine, _engine.Reshape(image, new[] { 1, 3, height, width }));
        Tensor<T> Resize(int h, int w) => VisualPixels<T>.Resize(source, h, w);

        double scaleWidth = (double)gridWidth / width, scaleHeight = (double)gridHeight / height;
        int fittedWidth = scaleWidth < scaleHeight ? gridWidth : Math.Min((int)Math.Ceiling(width * scaleHeight), gridWidth);
        int fittedHeight = scaleWidth < scaleHeight ? Math.Min((int)Math.Ceiling(height * scaleWidth), gridHeight) : gridHeight;
        var canvas = Pad(Resize(fittedHeight, fittedWidth), gridHeight, gridWidth);

        var parts = new List<Tensor<T>> { Resize(size, size) };
        for (int y = 0; y < gridHeight; y += size)
            for (int x = 0; x < gridWidth; x += size)
                parts.Add(_engine.TensorNarrow(_engine.TensorNarrow(canvas, 2, y, size), 3, x, size));
        return VisualPixels<T>.Normalize(_engine, _engine.TensorConcatenate(parts.ToArray(), 0), _options.ImageMean, _options.ImageStd);
    }

    // Black borders; an odd rest goes to the bottom and the right.
    private Tensor<T> Pad(Tensor<T> image, int height, int width)
    {
        Tensor<T> Along(Tensor<T> x, int axis, int size)
        {
            int missing = size - x.Shape[axis], before = missing / 2;
            Tensor<T> Black(int count)
            {
                var shape = x.Shape.ToArray();
                shape[axis] = count;
                return new Tensor<T>(shape);
            }
            var parts = new List<Tensor<T>>();
            if (before > 0) parts.Add(Black(before));
            parts.Add(x);
            if (missing - before > 0) parts.Add(Black(missing - before));
            return parts.Count == 1 ? x : _engine.TensorConcatenate(parts.ToArray(), axis);
        }
        return Along(Along(image, 2, height), 3, width);
    }

    /// <summary>The projected patch features <c>[images, patches, hidden]</c> of the tower's second-to-last layer.</summary>
    public Tensor<T> Features(Tensor<T> images)
    {
        int count = images.Shape[0], width = _options.VisionDim;
        var patches = _engine.TensorNarrow(Clip.Forward(images)[^2], 1, 1, Clip.Patches);
        var inner = Projector1.Forward(_engine.Reshape(patches, new[] { count * Clip.Patches, width }));
        return _engine.Reshape(Projector2.Forward(ActivationHelper.ExactGelu(inner, _engine)), new[] { count, Clip.Patches, _options.DecoderDim });
    }

    /// <summary>The overview's features, then the tiles' as one picture without its padding, row by row with the row end
    /// after each (<c>pack_image_features</c>).</summary>
    public Tensor<T> Pack(Tensor<T> features, int height, int width, int rows, int columns)
    {
        int side = _options.ImageSize / _options.PatchSize, d = _options.DecoderDim;
        int gridHeight = rows * side, gridWidth = columns * side;
        var overview = _engine.Reshape(_engine.TensorNarrow(features, 0, 0, 1), new[] { Clip.Patches, d });
        var tiles = _engine.Reshape(_engine.TensorNarrow(features, 0, 1, rows * columns), new[] { rows, columns, side, side, d });
        var picture = _engine.Reshape(_engine.TensorPermute(tiles, new[] { 0, 2, 1, 3, 4 }), new[] { gridHeight, gridWidth, d });

        var (h, w) = UnpaddedGrid(height, width, gridHeight, gridWidth);
        if (h != gridHeight) picture = _engine.TensorNarrow(picture, 0, (gridHeight - h) / 2, h);
        if (w != gridWidth) picture = _engine.TensorNarrow(picture, 1, (gridWidth - w) / 2, w);
        var end = _engine.Reshape(RowEnd.Forward(new Tensor<T>(new[] { Number(1) }, new[] { 1, 1 })), new[] { 1, 1, d });
        var ended = _engine.TensorConcatenate(new[] { picture, _engine.TensorBroadcastTo(end, new[] { h, 1, d }) }, 1);
        return _engine.TensorConcatenate(new[] { overview, _engine.Reshape(ended, new[] { h * (w + 1), d }) }, 0);
    }

    /// <summary>Loads a published state dict, in the layout of Hugging Face's files or of the current classes.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        bool current = source.Contains("model.image_newline");
        string root = current ? "model." : string.Empty;
        string tower = root + "vision_tower.";
        Clip.LoadTorchWeights(source, source.Contains(tower + "vision_model.embeddings.class_embedding") ? tower + "vision_model." : tower);
        LoadProjector(source.WithPrefix(root));
        if (current) Llm.LoadTorchWeights(source, "model.language_model.");
        else Llm.LoadTorchWeights(source, "language_model.model.", "language_model.lm_head.weight");
    }

    private void LoadProjector(TorchTensorSource source)
    {
        TorchParameters.Linear(_engine, Projector1, _options.VisionDim, _options.ProjectionDim, source,
            "multi_modal_projector.linear_1.weight", "multi_modal_projector.linear_1.bias");
        TorchParameters.Linear(_engine, Projector2, _options.ProjectionDim, _options.DecoderDim, source,
            "multi_modal_projector.linear_2.weight", "multi_modal_projector.linear_2.bias");
        TorchParameters.Linear(RowEnd, 1, _options.DecoderDim, source, "image_newline", new[] { _options.DecoderDim });
    }

    /// <summary>Draws the weights as the official classes do: normal with deviation 0.02 and zero biases in the projector,
    /// deviation 1/√hidden for the row end.</summary>
    public void Initialize(Random random)
    {
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        Clip.InitializeLikeReference(random);
        LoadProjector(TorchTensorSource.Generated((name, _, _, values) =>
        {
            double deviation = name == "image_newline" ? 1 / Math.Sqrt(_options.DecoderDim) : 0.02;
            for (int i = 0; i < values.Length; i++)
                values[i] = name.EndsWith("bias", StringComparison.Ordinal) ? 0 : deviation * Normal();
        }));
        Llm.InitializeLikeReference(random);
    }

    private static T Number(double value) => MathHelper.GetNumericOperations<T>().FromDouble(value);
}
