using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>The shape of an <see cref="InternVLNetwork{T}"/>.</summary>
internal sealed record InternVLConfiguration
{
    /// <summary>The vision transformer, InternViT: without a final norm and without pooling.</summary>
    public VisionTowerConfiguration Vision { get; init; } = new();

    /// <summary>The language model.</summary>
    public LlamaConfiguration Decoder { get; init; } = new();

    /// <summary>The side of a tile in pixels (<c>force_image_size</c>).</summary>
    public int ImageSize { get; init; } = 448;

    /// <summary>The factor on each side of a tile's grid of tokens (<c>downsample_ratio</c>): one over a whole number.</summary>
    public double DownsampleRatio { get; init; } = 0.5;

    /// <summary>The vision transformer's layer that is read (<c>select_layer</c>); -1 is the last one, -2 the one before.</summary>
    public int SelectLayer { get; init; } = -1;

    /// <summary>The fewest tiles an image is cut into (<c>min_dynamic_patch</c>).</summary>
    public int MinTiles { get; init; } = 1;

    /// <summary>The most tiles an image is cut into, without the thumbnail (<c>max_dynamic_patch</c>).</summary>
    public int MaxTiles { get; init; } = 12;

    /// <summary>Whether an image of several tiles is followed by a small copy of all of it (<c>use_thumbnail</c>).</summary>
    public bool UseThumbnail { get; init; } = true;

    public double[] ImageMean { get; init; } = { 0.485, 0.456, 0.406 };

    public double[] ImageStd { get; init; } = { 0.229, 0.224, 0.225 };

    /// <summary>How many patches in each direction are joined into one token.</summary>
    public int Joined => (int)Math.Round(1 / DownsampleRatio);

    /// <summary>The tokens of one tile.</summary>
    public int TileTokens => ImageSize / Vision.PatchSize / Joined * (ImageSize / Vision.PatchSize / Joined);

    /// <summary>Throws when the values do not describe a network.</summary>
    public void Validate()
    {
        if (!(DownsampleRatio > 0 && DownsampleRatio <= 1) || Math.Abs(Joined * DownsampleRatio - 1) > 1e-9)
            throw new ArgumentException($"The downsampling ratio must be one over a whole number, not {DownsampleRatio}.");
        if (ImageSize <= 0 || ImageSize % (Vision.PatchSize * Joined) != 0)
            throw new ArgumentException($"The tile size {ImageSize} must be a multiple of {Vision.PatchSize * Joined}, the pixels one token covers.");
        if (MinTiles < 1 || MaxTiles < MinTiles)
            throw new ArgumentException($"The tiles must go from at least 1 to no fewer; got {MinTiles} to {MaxTiles}.");
        if (SelectLayer >= Vision.Layers + 1 || SelectLayer < -(Vision.Layers + 1))
            throw new ArgumentException($"The vision transformer has {Vision.Layers} layers, so it has no layer {SelectLayer}.");
        if (!Vision.ClassToken || Vision.FinalNorm)
            throw new ArgumentException("InternViT has a class token and no final norm.");
        if (ImageMean is not { Length: 3 } || ImageStd is not { Length: 3 } || ImageStd.Any(v => !(v > 0)))
            throw new ArgumentException("The mean and deviation need three values, and the deviation positive ones.");
    }
}

/// <summary>
/// The network of InternVL 2, 2.5 and 3 and of the models built on them, as their published <c>InternVLChatModel</c> computes
/// it: the image cut into tiles of the best fitting shape, InternViT on each tile, neighbouring patches joined into one token, a
/// two-layer projector, and a language model.
/// </summary>
internal sealed class InternVLNetwork<T> : ILayerAliasOwner<T>
{
    private readonly IEngine _engine;
    private readonly Random _dropPath;

    /// <param name="engine">The engine.</param>
    /// <param name="layers">Receives the network's layers.</param>
    /// <param name="configuration">The network's shape.</param>
    /// <param name="seed">The seed of the branches that training drops at random.</param>
    public InternVLNetwork(IEngine engine, List<LayerBase<T>> layers, InternVLConfiguration configuration, int seed = 42)
    {
        configuration.Validate();
        _engine = engine;
        _dropPath = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        Configuration = configuration;
        int first = layers.Count;
        Vision = new VisionTower<T>(engine, layers, configuration.Vision);
        VisionLayers = layers.Count - first;
        TLayer Add<TLayer>(TLayer layer) where TLayer : LayerBase<T>
        {
            layers.Add(layer);
            return layer;
        }
        ProjectorNorm = Add(new LayerNormalizationLayer<T>(ProjectorInputs, 1e-5));
        Projector1 = Add(new DenseLayer<T>(configuration.Decoder.Hidden, (IActivationFunction<T>)new IdentityActivation<T>()));
        Projector2 = Add(new DenseLayer<T>(configuration.Decoder.Hidden, (IActivationFunction<T>)new IdentityActivation<T>()));
        Llm = new LlamaNetwork<T>(engine, layers, configuration.Decoder);
    }

    public InternVLConfiguration Configuration { get; }

    public VisionTower<T> Vision { get; }

    /// <summary>How many of the network's layers are the vision transformer's; they come first.</summary>
    public int VisionLayers { get; }

    /// <summary>How many layers follow for the projector; the language model's are the rest.</summary>
    public const int ProjectorLayers = 3;

    public LayerNormalizationLayer<T> ProjectorNorm { get; }

    public DenseLayer<T> Projector1 { get; }

    public DenseLayer<T> Projector2 { get; }

    public LlamaNetwork<T> Llm { get; }

    private int ProjectorInputs => Configuration.Vision.Hidden * Configuration.Joined * Configuration.Joined;

    /// <inheritdoc/>
    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "InternVL");

    /// <summary>The tokens <c>[tokens, hidden]</c> of an RGB image <c>[3, height, width]</c> with values from 0 to 1: its tiles row by
    /// row, then the thumbnail.</summary>
    public Tensor<T> Encode(Tensor<T> image)
    {
        var tokens = Features(Tiles(image));
        return _engine.Reshape(tokens, new[] { tokens.Shape[0] * tokens.Shape[1], tokens.Shape[2] });
    }

    /// <summary>
    /// The columns and rows an image is cut into (<c>find_closest_aspect_ratio</c>): among all grids with an allowed number of
    /// tiles the one whose shape is nearest to the image's. Of grids of the same shape the larger one is used when the image has more
    /// than half its pixels.
    /// </summary>
    public (int Columns, int Rows) Grid(int height, int width)
    {
        double shape = (double)width / height, nearest = double.PositiveInfinity;
        var best = (Columns: 1, Rows: 1);
        for (int tiles = Configuration.MinTiles; tiles <= Configuration.MaxTiles; tiles++)
            for (int columns = 1; columns <= tiles; columns++)
            {
                if (tiles % columns != 0) continue;
                int rows = tiles / columns;
                double difference = Math.Abs(shape - (double)columns / rows);
                if (difference < nearest || (difference == nearest
                        && (double)width * height > 0.5 * Configuration.ImageSize * Configuration.ImageSize * tiles))
                {
                    nearest = difference;
                    best = (columns, rows);
                }
            }
        return best;
    }

    /// <summary>The normalized tiles <c>[tiles, 3, size, size]</c> (<c>dynamic_preprocess</c>): the image stretched over the grid and cut
    /// up, then the thumbnail if there is more than one tile.</summary>
    public Tensor<T> Tiles(Tensor<T> image)
    {
        int height = image.Shape[1], width = image.Shape[2], size = Configuration.ImageSize;
        var source = VisualPixels<T>.Bytes(_engine, _engine.Reshape(image, new[] { 1, 3, height, width }));
        var (columns, rows) = Grid(height, width);
        var stretched = VisualPixels<T>.Resize(source, rows * size, columns * size);
        // [1, 3, rows · size, columns · size] to [rows · columns, 3, size, size].
        var tiles = _engine.Reshape(_engine.TensorPermute(_engine.Reshape(stretched, new[] { 3, rows, size, columns, size }), new[] { 1, 3, 0, 2, 4 }),
            new[] { rows * columns, 3, size, size });
        if (Configuration.UseThumbnail && rows * columns > 1)
            tiles = _engine.TensorConcatenate(new[] { tiles, VisualPixels<T>.Resize(source, size, size) }, 0);
        return VisualPixels<T>.Normalize(_engine, tiles, Configuration.ImageMean, Configuration.ImageStd);
    }

    /// <summary>The projected tokens <c>[tiles, tokens, hidden]</c> of normalized tiles (<c>extract_feature</c>).</summary>
    public Tensor<T> Features(Tensor<T> tiles)
    {
        var c = Configuration;
        bool last = c.SelectLayer == -1;
        var output = Vision.Forward(tiles, new VisionTowerCall<T> { HiddenStates = !last, DropPath = Llm.Training ? _dropPath : null });
        var states = output.HiddenStates;
        var selected = last ? output.Tokens : states[c.SelectLayer < 0 ? states.Count + c.SelectLayer : c.SelectLayer];

        // Each token takes a square of patches (pixel_shuffle, version 2), row by row within the square.
        int count = tiles.Shape[0], side = output.GridHeight / c.Joined, width = c.Vision.Hidden, prefix = c.Vision.PrefixTokens;
        var patches = _engine.TensorNarrow(selected, 1, prefix, output.GridHeight * output.GridWidth);
        var squares = _engine.TensorPermute(_engine.Reshape(patches, new[] { count, side, c.Joined, side, c.Joined, width }), new[] { 0, 1, 3, 2, 4, 5 });
        var inner = Projector1.Forward(ProjectorNorm.Forward(_engine.Reshape(squares, new[] { count * side * side, ProjectorInputs })));
        return _engine.Reshape(Projector2.Forward(ActivationHelper.ExactGelu(inner, _engine)), new[] { count, side * side, c.Decoder.Hidden });
    }

    /// <summary>Loads a published state dict.</summary>
    /// <param name="source">The tensors, with the names of the published files.</param>
    /// <param name="checkpoint">The published language model, whose tensors can be named and stored differently; null for Llama's and
    /// Qwen's names.</param>
    public void LoadTorchWeights(TorchTensorSource source, LlamaCheckpoint? checkpoint = null)
    {
        Vision.LoadTorchWeights(source.WithPrefix("vision_model."), VisionTowerNames.InternVit);
        LoadProjector(source);
        var decoder = source.WithPrefix("language_model.");
        Llm.LoadTorchWeights(checkpoint?.Weights(decoder) ?? decoder);
    }

    private void LoadProjector(TorchTensorSource source)
    {
        int hidden = Configuration.Decoder.Hidden;
        TorchParameters.LayerNorm(_engine, ProjectorNorm, source, "mlp1.0.weight", "mlp1.0.bias");
        TorchParameters.Linear(_engine, Projector1, ProjectorInputs, hidden, source, "mlp1.1.weight", "mlp1.1.bias");
        TorchParameters.Linear(_engine, Projector2, hidden, hidden, source, "mlp1.3.weight", "mlp1.3.bias");
    }

    /// <summary>
    /// Draws the weights as the published classes do. The vision transformer and the projector keep PyTorch's own starting values:
    /// uniform within 1/√inputs for projections and their biases, a standard normal class token and positions. The language model has
    /// Hugging Face's: normal with deviation 0.02.
    /// </summary>
    public void Initialize(Random random)
    {
        var vision = Configuration.Vision;
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        // The inputs of each projection by name; a bias has its projection's bound.
        double Inputs(string name) => name.Contains("patch_embedding") ? vision.Channels * vision.PatchSize * vision.PatchSize
            : name.Contains(".mlp.fc2.") ? vision.Intermediate
            : name.StartsWith("mlp1.1.", StringComparison.Ordinal) ? ProjectorInputs
            : name.StartsWith("mlp1.3.", StringComparison.Ordinal) ? Configuration.Decoder.Hidden
            : vision.Hidden;
        var drawn = TorchTensorSource.Generated((name, _, _, values) =>
        {
            bool bias = name.EndsWith("bias", StringComparison.Ordinal);
            if (name.Contains("norm") || name.StartsWith("mlp1.0.", StringComparison.Ordinal)) values.Fill(bias ? 0 : 1);
            else if (name.EndsWith(".ls1", StringComparison.Ordinal) || name.EndsWith(".ls2", StringComparison.Ordinal)) values.Fill(vision.LayerScale ?? 1);
            else if (name.EndsWith("class_embedding", StringComparison.Ordinal) || name.EndsWith("position_embedding", StringComparison.Ordinal))
                for (int i = 0; i < values.Length; i++) values[i] = Normal();
            else
            {
                double bound = 1 / Math.Sqrt(Inputs(name));
                for (int i = 0; i < values.Length; i++) values[i] = bound * (2 * random.NextDouble() - 1);
            }
        });
        Vision.LoadTorchWeights(drawn, VisionTowerNames.InternVit);
        LoadProjector(drawn);
        Llm.InitializeLikeReference(random);
    }
}
