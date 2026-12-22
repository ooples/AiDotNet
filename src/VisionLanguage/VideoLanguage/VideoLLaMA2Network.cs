using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.VideoLanguage;

/// <summary>
/// VideoLLaMA 2 (Cheng et al. 2024) as the authors' code (DAMO-NLP-SG/VideoLLaMA2) builds it: a CLIP vision tower read at
/// its second-to-last layer without the class token, the STC connector, and Mistral with its language-model head.
/// </summary>
/// <remarks>
/// Without spatial-temporal convolution the connector is the authors' <c>mlp2x_gelu</c>: the frames' features are averaged
/// and projected by linear layers with GELU between them.
/// </remarks>
internal sealed class VideoLLaMA2Network<T> : ILayerAliasOwner<T>
{
    /// <summary>The label of a position that is not scored.</summary>
    internal const int Ignored = -100;

    private const string TowerPrefix = "model.vision_tower.vision_tower.vision_model.";
    private const string ConnectorPrefix = "model.mm_projector.";

    private readonly IEngine _engine;

    public VideoLLaMA2Network(IEngine engine, List<LayerBase<T>> layers, VideoLLaMA2Options options)
    {
        _engine = engine;
        Clip = new ClipVisionNetwork<T>(engine, layers, new ClipVisionConfiguration
        {
            ImageSize = options.ImageSize, PatchSize = options.PatchSize, Hidden = options.VisionDim, Layers = options.NumVisionLayers,
            Heads = options.VisionNumHeads, Intermediate = options.VisionFfnDim,
        });
        TowerLayerCount = layers.Count;
        if (options.EnableSpatialTemporalConv)
        {
            int side = options.ImageSize / options.PatchSize;
            Connector = new STCConnectorLayer<T>(options.VisionDim, options.DecoderDim, side, side, options.STCKernelSize, options.STCStride,
                options.STCPadding, options.STCStageDepth, options.STCMlpDepth);
            layers.Add(Connector);
        }
        else
        {
            for (int i = 0; i < options.STCMlpDepth; i++)
            {
                var layer = new DenseLayer<T>(options.DecoderDim, (IActivationFunction<T>)new IdentityActivation<T>());
                Projector.Add(layer);
                layers.Add(layer);
            }
        }
        Llm = new LlamaNetwork<T>(engine, layers, new LlamaConfiguration
        {
            VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.DecoderNumHeads,
            KeyValueHeads = options.DecoderNumKeyValueHeads, Intermediate = options.DecoderFfnDim, RopeTheta = options.RoPETheta,
            RmsEpsilon = 1e-5, AttentionDropout = options.DropoutRate,
        });
    }

    public ClipVisionNetwork<T> Clip { get; }

    public STCConnectorLayer<T>? Connector { get; }

    public List<DenseLayer<T>> Projector { get; } = new();

    public LlamaNetwork<T> Llm { get; }

    /// <summary>How many of the model's layers, from the first, are the vision tower's.</summary>
    public int TowerLayerCount { get; }

    /// <summary>The layers the authors' first training stage updates (<c>tune_mm_mlp_adapter</c>): the connector.</summary>
    public IEnumerable<LayerBase<T>> TrainableLayers() => Connector is null ? Projector : new LayerBase<T>[] { Connector };

    public void RebindLayerAliases(IReadOnlyList<ILayer<T>> previousLayers, IReadOnlyList<ILayer<T>> replacementLayers) =>
        LayerAliasGraph.RebindFixedGraph(this, previousLayers, replacementLayers, "VideoLLaMA2");

    /// <summary>
    /// The visual tokens <c>[videos, tokens, DecoderDim]</c> of normalized frames <c>[videos, frames, 3, side, side]</c>.
    /// </summary>
    public Tensor<T> Encode(Tensor<T> frames)
    {
        int videos = frames.Shape[0], count = frames.Shape[1], side = frames.Shape[3], width = Clip.Configuration.Hidden;
        Tensor<T> features;
        // The authors' tower runs under no_grad.
        using (new Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var states = Clip.Forward(_engine.Reshape(frames, new[] { videos * count, frames.Shape[2], side, side }));
            var patches = _engine.TensorSlice(states[^2], new[] { 0, 1, 0 }, new[] { videos * count, Clip.Patches, width });
            features = _engine.Reshape(patches, new[] { videos, count, Clip.Patches, width });
        }
        if (Connector is not null) return Connector.Forward(features);

        var tokens = _engine.Reshape(_engine.ReduceMean(features, new[] { 1 }, keepDims: false), new[] { videos * Clip.Patches, width });
        for (int i = 0; i < Projector.Count; i++)
            tokens = Projector[i].Forward(i == 0 ? tokens : ActivationHelper.ExactGelu(tokens, _engine));
        return _engine.Reshape(tokens, new[] { videos, Clip.Patches, Llm.Configuration.Hidden });
    }

    /// <summary>
    /// The decoder's input <c>[1, positions, DecoderDim]</c>: the prompt with the visual tokens <c>[1, tokens, DecoderDim]</c>
    /// between <paramref name="before"/> and <paramref name="after"/>.
    /// </summary>
    public Tensor<T> Prompt(IReadOnlyList<int> before, Tensor<T> visual, IReadOnlyList<int> after)
    {
        var parts = new List<Tensor<T>>();
        if (before.Count > 0) parts.Add(Llm.Embed(Row(before)));
        parts.Add(visual);
        if (after.Count > 0) parts.Add(Llm.Embed(Row(after)));
        return parts.Count == 1 ? visual : _engine.TensorConcatenate(parts.ToArray(), 1);
    }

    internal static int[,] Row(IReadOnlyList<int> ids)
    {
        var row = new int[1, ids.Count];
        for (int i = 0; i < ids.Count; i++) row[0, i] = ids[i];
        return row;
    }

    /// <summary>
    /// The authors' caption objective (<c>preprocess_plain</c>): each video's visual tokens followed by its caption, scored on the
    /// caption. A label of <see cref="Ignored"/> pads a shorter caption.
    /// </summary>
    public Tensor<T> CaptionLoss(Tensor<T> visual, int[,] captions)
    {
        int videos = visual.Shape[0], tokens = visual.Shape[1], length = captions.GetLength(1);
        var ids = new int[videos, length];
        var labels = new int[videos, tokens + length];
        var mask = new bool[videos, tokens + length];
        for (int v = 0; v < videos; v++)
        {
            for (int t = 0; t < tokens; t++)
            {
                labels[v, t] = Ignored;
                mask[v, t] = true;
            }
            for (int t = 0; t < length; t++)
            {
                bool scored = captions[v, t] != Ignored;
                ids[v, t] = scored ? captions[v, t] : 0;
                labels[v, tokens + t] = captions[v, t];
                mask[v, tokens + t] = scored;
            }
        }
        var input = _engine.TensorConcatenate(new[] { visual, Llm.Embed(ids) }, 1);
        var (_, logits) = Llm.ForwardWithLogits(input, mask);
        return Llm.CausalLmLoss(logits, labels, Ignored);
    }

    /// <summary>Loads the names of the published checkpoint, such as DAMO-NLP-SG/VideoLLaMA2-7B.</summary>
    public void LoadTorchWeights(TorchTensorSource source)
    {
        Clip.LoadTorchWeights(source, TowerPrefix);
        LoadConnector(source.WithPrefix(ConnectorPrefix));
        Llm.LoadTorchWeights(source);
    }

    private void LoadConnector(TorchTensorSource source)
    {
        Connector?.LoadTorchWeights(source);
        for (int i = 0; i < Projector.Count; i++)
            TorchParameters.Linear(_engine, Projector[i], i == 0 ? Clip.Configuration.Hidden : Llm.Configuration.Hidden, Llm.Configuration.Hidden,
                source, $"{2 * i}.weight", $"{2 * i}.bias");
    }

    /// <summary>Random weights: the reference initialization of the tower and of Mistral, PyTorch's for the connector.</summary>
    public void Initialize(Random random)
    {
        Clip.InitializeLikeReference(random);
        double bound = 0;
        LoadConnector(TorchTensorSource.Generated((name, shape, offset, values) =>
        {
            // Every norm of the connector is called bn: weight one, bias zero. PyTorch draws the other weights, and the bias that
            // follows each, uniformly from +-1/sqrt(the weight's fan-in).
            if (name.Contains(".bn."))
            {
                values.Fill(name.EndsWith("weight", StringComparison.Ordinal) ? 1.0 : 0.0);
                return;
            }
            if (shape.Length > 1) bound = 1.0 / Math.Sqrt(shape.Skip(1).Aggregate(1.0, (a, s) => a * s));
            for (int i = 0; i < values.Length; i++) values[i] = bound * (2 * random.NextDouble() - 1);
        }));
        Llm.InitializeLikeReference(random);
    }
}
