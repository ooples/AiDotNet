using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Helpers;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech.CodecBased;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>The sizes of SmartEdit's language path; the defaults are the published 7B model.</summary>
internal sealed record SmartEditConfiguration
{
    /// <summary>LLaVA-1.1's frozen image encoder: CLIP ViT-L/14 at 224 pixels.</summary>
    public ClipVisionConfiguration Clip { get; init; } = new() { ImageSize = 224 };

    /// <summary>The language model without its token tables (<c>VocabSize</c> 0), which <see cref="SmartEditNetwork{T}"/> holds.</summary>
    public LlamaConfiguration Llm { get; init; } = new()
    {
        VocabSize = 0, RmsEpsilon = 1e-6, LoraRank = 16, LoraAlpha = 27, LoraDropout = 0.05, DeferAllocation = true,
    };

    /// <summary>The tokens the language model knew before SmartEdit's own were added.</summary>
    public int Vocabulary { get; init; } = 32000;

    /// <summary>The learned image tokens (r in the paper).</summary>
    public int ImageTokens { get; init; } = 32;

    /// <summary>The states handed to the denoiser, as many as Stable Diffusion's text encoder gives.</summary>
    public int Queries { get; init; } = 77;

    /// <summary>The denoiser's cross-attention width.</summary>
    public int QueryWidth { get; init; } = 768;

    public int QueryLayers { get; init; } = 6;

    public int QueryHeads { get; init; } = 12;

    public double QueryDropout { get; init; } = 0.1;

    /// <summary>The blocks of the bidirectional interaction module.</summary>
    public int InteractionLayers { get; init; } = 2;

    public int InteractionHeads { get; init; } = 8;

    /// <summary>The width of the denoiser's first features, which the image features are added to.</summary>
    public int DenoiserWidth { get; init; } = 320;
}

/// <summary>
/// SmartEdit's path from an image and a conversation to what the denoiser reads (Huang et al. 2024, section 3; the official
/// <c>DS_SmartEdit_model.py</c>): LLaVA reads both and writes 32 image tokens, a QFormer turns their states into
/// text-encoder-like states f, and the Bidirectional Interaction Module lets f and the CLIP image features v inform each
/// other. The denoiser attends to f + 0.5 f' and adds v' to its first features.
/// </summary>
/// <remarks>
/// <para>
/// CLIP, LLaVA's projector and the language model's own weights stay frozen. The LoRA branches, the 35 new tokens, the
/// QFormer and the interaction module train. The tokens added for SmartEdit have tables of their own, so training cannot
/// change the language model's words; the official code restores those before every step instead.
/// </para>
/// </remarks>
internal sealed class SmartEditNetwork<T>
{
    /// <summary>The tokens <c>&lt;img&gt;</c>, <c>&lt;im_start&gt;</c> and <c>&lt;im_end&gt;</c>, which precede the image tokens.</summary>
    private const int MarkerTokens = 3;

    // The official weight of the interaction module's text states.
    private const double InteractionScale = 0.5;

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ClipVisionNetwork<T> _clip;
    private readonly LlamaNetwork<T> _llm;
    private readonly DenseLayer<T> _projector, _interactionInput, _imageOutput, _textOutput;
    private readonly BiasFreeLinearLayer<T> _tokens, _newTokens, _head, _newHead, _positionMatrix, _nullText;
    private readonly SmartEditQueryTransformer<T> _queryTransformer;
    private readonly TwoWayTransformer<T> _interaction;
    private bool _training;

    public SmartEditNetwork(IEngine engine, SmartEditConfiguration configuration)
    {
        var c = configuration ?? throw new ArgumentNullException(nameof(configuration));
        if (c.Clip.Hidden % 2 != 0) throw new ArgumentException("The vision width must be even.", nameof(configuration));
        _constructionEngine = engine;
        Configuration = c;
        int vision = c.Clip.Hidden, hidden = c.Llm.Hidden, added = MarkerTokens + c.ImageTokens;

        _clip = new ClipVisionNetwork<T>(engine, FrozenLayers, c.Clip);
        foreach (var layer in _clip.Layers)
        {
            foreach (var projection in new[] { layer.Query, layer.Key, layer.Value, layer.Output, layer.Fc1 })
                SmartEditLayers.Declare(projection, vision);
            SmartEditLayers.Declare(layer.Fc2, c.Clip.Intermediate);
        }
        _projector = Add(FrozenLayers, SmartEditLayers.Linear(vision, hidden, TorchDefault()));
        _tokens = Add(FrozenLayers, Table(c.Vocabulary, hidden));
        _head = Add(FrozenLayers, Table(hidden, c.Vocabulary));

        var languageLayers = new List<LayerBase<T>>();
        _llm = new LlamaNetwork<T>(engine, languageLayers, c.Llm);
        var adapters = new HashSet<LayerBase<T>>(_llm.LoraLayers);
        FrozenLayers.AddRange(languageLayers.Where(layer => !adapters.Contains(layer)));
        // Random spatial frequencies (Tancik et al. 2020) and the cached CLIP states for a dropped instruction.
        _positionMatrix = Add(FrozenLayers, new BiasFreeLinearLayer<T>(2, vision / 2, deferAllocation: true, new NormalInitializationStrategy<T>(0.0, 1.0)));
        _nullText = Add(FrozenLayers, new BiasFreeLinearLayer<T>(c.Queries, c.QueryWidth, deferAllocation: true, new EmptyPromptInitialization(c.QueryHeads)));

        TrainableLayers.AddRange(languageLayers.Where(adapters.Contains));
        _newTokens = Add(TrainableLayers, Table(added, hidden));
        _newHead = Add(TrainableLayers, Table(hidden, added));
        _queryTransformer = new SmartEditQueryTransformer<T>(engine, TrainableLayers, c.Queries, c.QueryWidth, c.QueryLayers,
            c.QueryHeads, hidden, c.QueryDropout);
        _interactionInput = Add(TrainableLayers, SmartEditLayers.Linear(c.QueryWidth, vision, TorchDefault()));
        _interaction = new TwoWayTransformer<T>(engine, TrainableLayers, vision, c.InteractionLayers, c.InteractionHeads, 2 * vision);
        _interaction.DeferInitialization();
        // Both outputs start at zero, so a new interaction module leaves the denoiser's inputs as they were.
        _imageOutput = Add(TrainableLayers, SmartEditLayers.Linear(vision, c.DenoiserWidth, new ConstantInitializationStrategy<T>(0.0)));
        _textOutput = Add(TrainableLayers, SmartEditLayers.Linear(vision, c.QueryWidth, new ConstantInitializationStrategy<T>(0.0)));
    }

    public SmartEditConfiguration Configuration { get; }

    /// <summary>The layers training leaves alone.</summary>
    public List<LayerBase<T>> FrozenLayers { get; } = new();

    /// <summary>The layers the second training stage updates.</summary>
    public List<LayerBase<T>> TrainableLayers { get; } = new();

    /// <summary>The id of the first new token, <c>&lt;img&gt;</c>.</summary>
    public int ImageWord => Configuration.Vocabulary;

    /// <summary>The id of <c>&lt;im_start&gt;</c>.</summary>
    public int ImageStart => Configuration.Vocabulary + 1;

    /// <summary>The id of <c>&lt;im_end&gt;</c>.</summary>
    public int ImageEnd => Configuration.Vocabulary + 2;

    /// <summary>The id of <c>&lt;img_0&gt;</c>.</summary>
    public int FirstImageToken => Configuration.Vocabulary + MarkerTokens;

    /// <summary>The language model's positions one image takes.</summary>
    public int ImagePositions => _clip.Patches;

    /// <summary>The text of a dropped instruction, <c>[1, Queries, QueryWidth]</c>.</summary>
    public Tensor<T> NullText => _engine.Reshape(_nullText.Weights, new[] { 1, Configuration.Queries, Configuration.QueryWidth });

    /// <summary>
    /// The states an untrained CLIP text encoder gives for the empty prompt. They are drawn like any other weight, with the
    /// layer's own seed and when the layer is allocated, so saved models and clones carry them.
    /// </summary>
    private sealed class EmptyPromptInitialization : InitializationStrategyBase<T>
    {
        private readonly int _heads;

        public EmptyPromptInitialization(int heads) => _heads = heads;

        public override bool IsLazy => false;

        public override bool LoadFromExternal => false;

        public override void InitializeWeights(Tensor<T> weights, int inputSize, int outputSize)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var scope = LayerInitializationSeedScope.CaptureScope();
            LayerInitializationSeedScope.ResumeSequence(RandomHelper.CreateSeededRandom(Random.Next()));
            try
            {
                // The empty prompt is the start token and then end tokens, with which CLIP also pads: two tokens suffice.
                var states = new Tensor<T>(new[] { 1, inputSize });
                states.AsWritableSpan().Slice(1).Fill(NumOps.One);
                // CLIP ViT-L/14's causal text stack, sized to the query width (also for compact fixtures).
                using var encoder = new ClipTextEncoderLayer<T>(2, inputSize, outputSize, 4 * outputSize,
                    12, _heads, quickGelu: true, siglip: false, epsilon: 1e-5, attentionDropout: 0.0);
                encoder.SetTrainingMode(false);
                states = encoder.Forward(states);
                states.Contiguous().AsSpan().CopyTo(weights.AsWritableSpan());
            }
            finally
            {
                LayerInitializationSeedScope.RestoreScope(scope);
            }
        }

        public override void InitializeBiases(Tensor<T> biases) => ZeroInitializeBiases(biases);
    }

    private void StoreEmptyPrompt(Tensor<T> states)
    {
        if (states.Rank != 3 || states.Shape[0] != 1 || states.Shape[1] != Configuration.Queries
            || states.Shape[2] != Configuration.QueryWidth)
            throw new ArgumentException("Expected CLIP empty-prompt states of shape [1, Queries, QueryWidth].", nameof(states));
        states.Contiguous().AsSpan().CopyTo(_nullText.Weights.AsWritableSpan());
        _nullText.Weights.IncrementVersion();
        _engine.InvalidatePersistentTensor(_nullText.Weights);
    }

    /// <summary>Whether dropout is active. A new network starts in inference mode.</summary>
    public bool Training
    {
        get => _training;
        set
        {
            _training = value;
            _llm.Training = value;
            _queryTransformer.Training = value;
        }
    }

    private static TLayer Add<TLayer>(List<LayerBase<T>> group, TLayer layer) where TLayer : LayerBase<T>
    {
        group.Add(layer);
        return layer;
    }

    private static BiasFreeLinearLayer<T> Table(int rows, int columns) =>
        new(rows, columns, deferAllocation: true, new NormalInitializationStrategy<T>(0.0, 0.02));

    private static IInitializationStrategy<T> TorchDefault() => new TorchDefaultInitializationStrategy<T>();

    /// <summary>LLaVA's image features: the patches of CLIP's second-to-last layer, <c>[1, ImagePositions, vision width]</c>.</summary>
    /// <param name="image">One normalized image <c>[1, 3, side, side]</c>.</param>
    public Tensor<T> ImageFeatures(Tensor<T> image)
    {
        var states = _clip.Forward(image);
        return _engine.TensorNarrow(states[states.Count - 2], 1, 1, ImagePositions);
    }

    /// <summary>The input embeddings of a conversation whose image stands between two runs of tokens.</summary>
    private Tensor<T> Embed(IReadOnlyList<int> before, Tensor<T> imageFeatures, IReadOnlyList<int> after)
    {
        var visual = _projector.Forward(_engine.Reshape(imageFeatures, new[] { ImagePositions, Configuration.Clip.Hidden }));
        var parts = new List<Tensor<T>>();
        if (before.Count > 0) parts.Add(Lookup(before));
        parts.Add(visual);
        if (after.Count > 0) parts.Add(Lookup(after));
        return Sequence(_engine.TensorConcatenate(parts.ToArray(), 0));
    }

    private Tensor<T> Sequence(Tensor<T> rows) => _engine.Reshape(rows, new[] { 1, rows.Shape[0], rows.Shape[1] });

    // The rows of the two token tables, run by run: words from the language model's own, SmartEdit's tokens from the new one.
    private Tensor<T> Lookup(IReadOnlyList<int> ids)
    {
        int vocabulary = Configuration.Vocabulary, all = vocabulary + MarkerTokens + Configuration.ImageTokens;
        var runs = new List<Tensor<T>>();
        for (int start = 0; start < ids.Count;)
        {
            bool isNew = ids[start] >= vocabulary;
            var run = new List<int>();
            for (; start < ids.Count && ids[start] >= vocabulary == isNew; start++)
            {
                if (ids[start] < 0 || ids[start] >= all)
                    throw new ArgumentOutOfRangeException(nameof(ids), $"Token {ids[start]} is outside [0, {all}).");
                run.Add(isNew ? ids[start] - vocabulary : ids[start]);
            }
            runs.Add(_engine.TensorIndexSelect((isNew ? _newTokens : _tokens).Weights,
                new Tensor<int>(run.ToArray(), new[] { run.Count }), 0));
        }
        return runs.Count == 1 ? runs[0] : _engine.TensorConcatenate(runs.ToArray(), 0);
    }

    private Tensor<T> Logits(Tensor<T> rows) =>
        _engine.TensorConcatenate(new[] { _head.Forward(rows), _newHead.Forward(rows) }, 1);

    /// <summary>
    /// The states <c>[1, ImageTokens, hidden]</c> of the image tokens the language model writes after a conversation.
    /// </summary>
    /// <param name="before">The tokens before the image.</param>
    /// <param name="imageFeatures">What <see cref="ImageFeatures"/> gave.</param>
    /// <param name="after">The tokens after the image, up to where the model answers.</param>
    /// <param name="endToken">The token that ends an answer.</param>
    /// <param name="maxNewTokens">The longest answer; 0 lets the model write no words before the image tokens.</param>
    /// <param name="temperature">The sampling temperature; below 1e-4 the likeliest token is taken.</param>
    /// <param name="random">The source of the sampled tokens.</param>
    /// <remarks>
    /// The official code stops with an error when the answer ends before it holds every image token. Here the missing ones are
    /// appended in their order, so a model that has not learned the format yet still edits.
    /// </remarks>
    public Tensor<T> GenerateImageStates(IReadOnlyList<int> before, Tensor<T> imageFeatures, IReadOnlyList<int> after,
        int endToken, int maxNewTokens, double temperature, Random random)
    {
        int wanted = Configuration.ImageTokens;
        var cache = new LlamaCache<T>();
        var states = new List<Tensor<T>>();
        var (hidden, _) = _llm.Forward(Embed(before, imageFeatures, after), null, null, cache, lastLogitsOnly: false);
        for (int i = 0; i < maxNewTokens && states.Count < wanted; i++)
        {
            int token = Sample(Logits(LastRow(hidden)), temperature, random);
            if (token == endToken) break;
            (hidden, _) = _llm.Forward(Sequence(Lookup(new[] { token })), null, null, cache, lastLogitsOnly: false);
            if (token >= FirstImageToken) states.Add(hidden);
        }
        if (states.Count < wanted)
        {
            var missing = Enumerable.Range(FirstImageToken + states.Count, wanted - states.Count).ToArray();
            (hidden, _) = _llm.Forward(Sequence(Lookup(missing)), null, null, cache, lastLogitsOnly: false);
            states.Add(hidden);
        }
        return states.Count == 1 ? states[0] : _engine.TensorConcatenate(states.ToArray(), 1);
    }

    private Tensor<T> LastRow(Tensor<T> hidden) => _engine.Reshape(
        _engine.TensorNarrow(hidden, 1, hidden.Shape[1] - 1, 1), new[] { 1, Configuration.Llm.Hidden });

    private int Sample(Tensor<T> logits, double temperature, Random random)
    {
        const double greedyBelow = 1e-4;
        if (temperature < greedyBelow) return _engine.TensorArgMax(logits, 1).AsSpan()[0];
        var probabilities = _engine.Softmax(_engine.TensorMultiplyScalar(logits, NumOps.FromDouble(1.0 / temperature)), axis: 1)
            .Cast<double>().Contiguous().AsSpan();
        double remaining = random.NextDouble();
        for (int i = 0; i < probabilities.Length; i++)
        {
            remaining -= probabilities[i];
            if (remaining < 0) return i;
        }
        return probabilities.Length - 1;
    }

    /// <summary>
    /// The image-token states of a finished conversation, and the summed cross-entropy of the answer: every token of
    /// <paramref name="answer"/> is predicted from the position before it.
    /// </summary>
    public (Tensor<T> ImageStates, Tensor<T> AnswerLoss) ReadAnswer(IReadOnlyList<int> before, Tensor<T> imageFeatures,
        IReadOnlyList<int> after, IReadOnlyList<int> answer)
    {
        int first = -1;
        for (int i = 0; i < answer.Count && first < 0; i++) if (answer[i] == FirstImageToken) first = i;
        if (first < 0) throw new ArgumentException("The answer has no image tokens.", nameof(answer));
        var (hidden, _) = _llm.Forward(Embed(before, imageFeatures, after.Concat(answer).ToArray()));
        int start = before.Count + ImagePositions + after.Count;
        var rows = _engine.Reshape(_engine.TensorNarrow(hidden, 1, start - 1, answer.Count), new[] { answer.Count, Configuration.Llm.Hidden });
        var logits = Logits(rows);
        int vocabulary = logits.Shape[1];
        var picks = new int[answer.Count];
        for (int i = 0; i < picks.Length; i++) picks[i] = (i * vocabulary) + answer[i];
        var picked = _engine.TensorIndexSelect(_engine.Reshape(_engine.TensorLogSoftmax(logits, 1), new[] { picks.Length * vocabulary, 1 }),
            new Tensor<int>(picks, new[] { picks.Length }), 0);
        return (_engine.TensorNarrow(hidden, 1, start + first, Configuration.ImageTokens), _engine.TensorNegate(_engine.ReduceSum(picked, null)));
    }

    /// <summary>
    /// What the denoiser reads: the states it attends to, <c>[1, Queries, QueryWidth]</c>, and the features it adds to its
    /// first convolution's output, <c>[1, DenoiserWidth, height, width]</c>.
    /// </summary>
    public (Tensor<T> Text, Tensor<T> Image) Guide(Tensor<T> imageStates, Tensor<T> imageFeatures, int height, int width)
    {
        var c = Configuration;
        int vision = c.Clip.Hidden, side = c.Clip.ImageSize / c.Clip.PatchSize;
        var text = _queryTransformer.Forward(imageStates);
        var tokens = _interactionInput.Forward(_engine.Reshape(text, new[] { c.Queries, c.QueryWidth }));
        Tensor<T> Grid(Tensor<T> rows, int channels) => _engine.Reshape(
            _engine.TensorPermute(_engine.Reshape(rows, new[] { side * side, channels }), new[] { 1, 0 }), new[] { 1, channels, side, side });
        var (interactedText, interactedImage) = _interaction.Forward(Grid(imageFeatures, vision), Grid(Positions(side), vision), Sequence(tokens));
        var change = _textOutput.Forward(_engine.Reshape(interactedText, new[] { c.Queries, vision }));
        text = _engine.TensorAdd(text, _engine.TensorMultiplyScalar(Sequence(change), NumOps.FromDouble(InteractionScale)));
        // The official code resizes first and projects each place afterwards. Both are linear and the resizing weights sum to
        // one, so projecting first gives the same features for less work.
        var image = Grid(_imageOutput.Forward(_engine.Reshape(interactedImage, new[] { side * side, vision })), c.DenoiserWidth);
        return (text, height == side && width == side
            ? image
            : _engine.Interpolate(image, new[] { height, width }, InterpolateMode.Bilinear, alignCorners: false));
    }

    // SAM's PositionEmbeddingRandom at the patches' centres, one row per patch.
    private Tensor<T> Positions(int side)
    {
        var centres = new double[2 * side * side];
        for (int row = 0; row < side; row++)
            for (int column = 0; column < side; column++)
            {
                int at = 2 * ((row * side) + column);
                centres[at] = 2 * Math.PI * ((2 * (column + 0.5) / side) - 1);
                centres[at + 1] = 2 * Math.PI * ((2 * (row + 0.5) / side) - 1);
            }
        var angles = _positionMatrix.Forward(new Tensor<double>(centres, new[] { side * side, 2 }).Cast<T>());
        return _engine.TensorConcatenate(new[] { _engine.TensorSin(angles), _engine.TensorCos(angles) }, 1);
    }

    /// <summary>
    /// CLIP's input of one image <c>[1, 3, h, w]</c> in [-1, 1]: resized to the encoder's square (bicubic, as the official
    /// data loader does) and normalized per channel.
    /// </summary>
    public Tensor<T> ClipInput(Tensor<T> image, double[] mean, double[] deviation)
    {
        int side = Configuration.Clip.ImageSize;
        var resized = image.Shape[2] == side && image.Shape[3] == side ? image : SpatialResampling.ResizeBicubicAntialias(_engine, image, side, side);
        var shape = new[] { 1, 3, side, side };
        Tensor<T> Channels(Func<int, double> value) => _engine.TensorBroadcastTo(
            new Tensor<double>(new[] { value(0), value(1), value(2) }, new[] { 1, 3, 1, 1 }).Cast<T>(), shape);
        // ((x + 1) / 2 - mean) / deviation
        return _engine.TensorAdd(_engine.TensorMultiply(resized, Channels(i => 0.5 / deviation[i])),
            Channels(i => (0.5 - mean[i]) / deviation[i]));
    }

    /// <summary>
    /// Loads a state dict with the official model's names. Tensors for the denoiser and the VAE are not read here.
    /// </summary>
    /// <remarks>
    /// <c>null_text_embeddings</c>, CLIP's states of the empty prompt, may be missing: the official model computes it when it is
    /// built and does not store it. Then <paramref name="clipText"/>, Stable Diffusion's text encoder, has to compute it.
    /// </remarks>
    /// <exception cref="ArgumentException">Neither the states nor the encoder that computes them were given.</exception>
    public void Load(TorchTensorSource source, AiDotNet.Interfaces.IConditioningModule<T>? clipText = null)
    {
        var c = Configuration;
        if (source.Contains("null_text_embeddings"))
        {
            Copy(source, "null_text_embeddings", new[] { 1, c.Queries, c.QueryWidth }, _nullText);
        }
        else
        {
            if (clipText is null)
                throw new ArgumentException("This checkpoint omits null_text_embeddings. Supply its frozen CLIP text encoder.", nameof(clipText));
            using var scope = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            StoreEmptyPrompt(clipText.GetUnconditionalEmbedding(1));
        }
        int vision = c.Clip.Hidden, hidden = c.Llm.Hidden;
        _clip.LoadTorchWeights(source, "vision_tower.vision_tower.vision_model.");
        TorchParameters.Linear(_engine, _projector, vision, hidden, source, "mm_projector.weight", "mm_projector.bias");
        _llm.LoadTorchWeights(source);
        LoadTokens(source.Read("model.embed_tokens.weight", new[] { c.Vocabulary + MarkerTokens + c.ImageTokens, hidden }), _tokens, _newTokens, byColumn: false);
        LoadTokens(source.Read("lm_head.weight", new[] { c.Vocabulary + MarkerTokens + c.ImageTokens, hidden }), _head, _newHead, byColumn: true);
        _queryTransformer.Load(source);
        TorchParameters.Linear(_engine, _interactionInput, c.QueryWidth, vision, source, "modulate_head.weight", "modulate_head.bias");
        _interaction.Load(source.WithPrefix("modulate_transformer."));
        Copy(source, "pe_layer.positional_encoding_gaussian_matrix", new[] { 2, vision / 2 }, _positionMatrix);
        TorchParameters.Linear(_engine, _imageOutput, vision, c.DenoiserWidth, source, "dimension_reduction_head_zeroconv.weight",
            "dimension_reduction_head_zeroconv.bias", new[] { c.DenoiserWidth, vision, 1, 1 });
        TorchParameters.Linear(_engine, _textOutput, vision, c.QueryWidth, source, "dimension_reduction_head_qformer_out.weight",
            "dimension_reduction_head_qformer_out.bias");
    }

    private void Copy(TorchTensorSource source, string name, int[] shape, BiasFreeLinearLayer<T> layer)
    {
        source.CopyTo(name, shape, layer.Weights);
        _engine.InvalidatePersistentTensor(layer.Weights);
    }

    // The published tables hold the language model's words first and the added tokens after them.
    private void LoadTokens(double[] stored, BiasFreeLinearLayer<T> words, BiasFreeLinearLayer<T> added, bool byColumn)
    {
        int hidden = Configuration.Llm.Hidden, first = 0;
        foreach (var layer in new[] { words, added })
        {
            int rows = layer.Weights.Length / hidden;
            var part = new Tensor<double>(stored.AsSpan(first * hidden, rows * hidden).ToArray(), new[] { rows, hidden }).Cast<T>();
            (byColumn ? _engine.TensorPermute(part, new[] { 1, 0 }).Contiguous() : part).AsSpan().CopyTo(layer.Weights.AsWritableSpan());
            layer.Weights.IncrementVersion();
            _engine.InvalidatePersistentTensor(layer.Weights);
            first += rows;
        }
    }
}
