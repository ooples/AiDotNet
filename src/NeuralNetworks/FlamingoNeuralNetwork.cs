using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Onnx;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using Microsoft.ML.OnnxRuntime;
using AiDotNet.Validation;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using System.Collections.Generic;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Flamingo neural network for in-context visual learning and few-shot tasks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Flamingo is a visual language model that excels at few-shot learning. It uses a Perceiver
/// Resampler to compress visual features and gated cross-attention layers to integrate
/// visual information into a frozen language model.
/// </para>
/// <para><b>For Beginners:</b> Flamingo is a visual AI that can answer questions about images
/// with just a few examples. Show it 2-3 examples of image-answer pairs, and it can handle
/// similar questions about new images. It works by feeding image features into a language
/// model through special cross-attention layers, letting the language model "see" the image
/// while generating text responses.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
/// var image = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 3, 224, 224 });
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new FlamingoNeuralNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
/// var output = result.Predict(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Flamingo: a Visual Language Model for Few-Shot Learning", "https://arxiv.org/abs/2204.14198", Year = 2022, Authors = "Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, Roman Ring, Eliza Rutherford, Serkan Cabi, Tengda Han, Zhitao Gong, Sina Samangooei, Marianne Monteiro, Jacob Menick, Sebastian Borgeaud, Andrew Brock, Aida Nematzadeh, Sahand Sharifzadeh, Mikolaj Binkowski, Ricardo Barreira, Oriol Vinyals, Andrew Zisserman, Karen Simonyan")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.1,
                WarmupSteps = 5000, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.LinearWarmup,
                PostWarmupDecay = LinearWarmupScheduler.DecayMode.Constant,
                Source = "Alayrac et al. 2022, appendix B.1.2 (Loss and optimisation): AdamW with global norm clipping of 1 and a "
                        + "weight decay of 0.1 on the trainable parameters other than the Perceiver "
                        + "Resampler, which uses none. The learning rate rises linearly from 0 to 1e-4 "
                        + "over the first 5000 steps and is then held constant -- the paper states it "
                        + "observed no improvement from decaying it, so the constant tail is the stated "
                        + "choice rather than an omission.")]
public partial class FlamingoNeuralNetwork<T> : MultimodalModelLayoutBase<T>, IFlamingoModel<T>, IRecognitionTrainingModel<T>
{
    private readonly FlamingoOptions _options;

    #region Native Mode Fields

    private readonly List<ILayer<T>> _visionEncoderLayers = [];
    private readonly List<ILayer<T>> _perceiverLayers = [];
    private readonly List<ILayer<T>> _gatedCrossAttentionLayers = [];
    private readonly List<ILayer<T>> _gatedCrossAttentionGates = [];
    private readonly List<ILayer<T>> _gatedFeedForwardExpand = [];
    private readonly List<ILayer<T>> _gatedFeedForwardContract = [];
    private readonly List<ILayer<T>> _gatedFeedForwardGates = [];
    private readonly List<ILayer<T>> _languageModelLayers = [];

    /// <summary>The learned latent queries of the Perceiver Resampler (Alayrac et al. 2022, Sec. 3.1.1).</summary>
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _perceiverQueries;

    private Tensor<T>? _visionPositionalEmbeddings;
    private ILayer<T>? _patchEmbedding;
    private ILayer<T>? _textTokenEmbedding;
    private Tensor<T>? _textPositionalEmbeddings;
    private ILayer<T>? _outputProjection;

    #endregion

    #region Shared Fields

    private readonly ITokenizer _tokenizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly int _embeddingDimension;
    private readonly int _maxSequenceLength;
    private readonly int _imageSize;

    /// <summary>
    /// The input channel count the native layers were built for.
    /// </summary>
    /// <remarks>
    /// The constructor took this and forwarded it to InitializeNativeLayers without keeping it, so
    /// two places in the clone path assumed 3. The shape probe built a 3-channel tensor, which
    /// makes ResolveShapes throw for a 1- or 4-channel model and drops the copy into the fallback
    /// -- copying from unresolved lazy projections, the exact failure that probe was added to
    /// prevent -- and CreateNewInstance passed the literal 3, silently rebuilding the clone with an
    /// RGB patch embedding whatever the original used.
    /// </remarks>
    private readonly int _channels;
    private readonly int _visionHiddenDim;
    private readonly int _lmHiddenDim;
    private readonly int _numVisionLayers;
    private readonly int _numLmLayers;
    private readonly int _numHeads;
    private readonly int _patchSize;
    private readonly int _vocabularySize;
    private readonly LanguageModelBackbone _languageModelBackbone;
    private readonly int _numPerceiverTokens;
    private readonly int _maxImagesInContext;
    private readonly int _numPerceiverLayers;
    private readonly double _learningRate;

    #endregion

    #region IMultimodalEmbedding Properties

    /// <inheritdoc/>
    public int EmbeddingDimension => _embeddingDimension;

    /// <inheritdoc/>
    public int MaxSequenceLength => _maxSequenceLength;

    /// <inheritdoc/>
    public int ImageSize => _imageSize;

    #endregion

    #region IFlamingoModel Properties

    /// <inheritdoc/>
    public int NumPerceiverTokens => _numPerceiverTokens;

    /// <inheritdoc/>
    public int MaxImagesInContext => _maxImagesInContext;

    /// <inheritdoc/>
    public LanguageModelBackbone LanguageModelBackbone => _languageModelBackbone;

    #endregion

    #region Constructors

    /// <summary>
    /// ONNX construction is not supported: a vision encoder and a language model alone cannot run Flamingo.
    /// </summary>
    /// <remarks>
    /// Flamingo (Alayrac et al. 2022) conditions a frozen language model on images through a Perceiver Resampler
    /// and gated cross-attention layers interleaved between the LM blocks. This two-file overload received only a
    /// vision encoder and a plain language model, so it validated the graphs, reported success, and then failed on
    /// every image-embedding, prediction and generation call because neither the resampler nor the cross-attention
    /// path existed. It now fails at construction, before any session is opened. Use the native constructor.
    /// </remarks>
    /// <exception cref="NotSupportedException">Always.</exception>
    public FlamingoNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        string visionEncoderPath,
        string languageModelPath,
        ITokenizer tokenizer,
        FlamingoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        throw new NotSupportedException(
            "FlamingoNeuralNetwork cannot run from a vision encoder and a language model alone. ONNX inference would " +
            "also need the exported Perceiver Resampler and a language model with gated cross-attention layers " +
            "(inputs for the resampled visual tokens), which this constructor does not accept. " +
            "Use the native FlamingoNeuralNetwork(architecture, options, ...) constructor instead.");
    }

    /// <summary>
    /// Initializes a new instance using native layers.
    /// </summary>
    public FlamingoNeuralNetwork(
        NeuralNetworkArchitecture<T> architecture,
        FlamingoOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new FlamingoOptions();
        _options.Validate();

        Options = _options;
        _embeddingDimension = _options.EmbeddingDimension;
        _maxSequenceLength = _options.MaxSequenceLength;
        _imageSize = _options.ImageSize;
        _numPerceiverTokens = _options.NumPerceiverTokens;
        _maxImagesInContext = _options.MaxImagesInContext;
        _visionHiddenDim = _options.VisionDim;
        _lmHiddenDim = _options.LmHiddenDim;
        _numVisionLayers = _options.VisionLayers;
        _numLmLayers = _options.NumLmLayers;
        _numHeads = _options.NumHeads;
        _patchSize = _options.PatchSize;
        _vocabularySize = _options.VocabSize;
        _languageModelBackbone = _options.LanguageModelBackbone;
        _numPerceiverLayers = _options.NumPerceiverLayers;
        _learningRate = _options.LearningRate;

        // Use factory to create appropriate tokenizer for the backbone, or use provided tokenizer
        _tokenizer = tokenizer ?? Tokenization.LanguageModelTokenizerFactory.CreateForBackbone(_options.LanguageModelBackbone);
        // Hand-built on purpose (options learning rate; appendix B.1.2 AdamW decay 0.1 and clipping 1), so it is verified against
        // the declared recipe rather than replaced by it. This is the only construction left now the
        // ONNX constructor is gone, so it is also what keeps [PaperOptimizer] wired (AIDN104).
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = 0.1,
                    MaxGradientNorm = 1.0
                }));
        _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();

        _channels = _options.Channels;
        InitializeNativeLayers(_options.Channels);
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        // Flamingo has one execution mode. Build the same graph the constructor builds, so a base path
        // that re-initializes layers ends with a bound model rather than an empty one. Idempotent:
        // InitializeNativeLayers clears Layers before rebuilding.
        InitializeNativeLayers(_channels);
    }

    private void InitializeNativeLayers(int channels)
    {
        int numPatches = (_imageSize / _patchSize) * (_imageSize / _patchSize);
        int gatedCrossAttnCount = _numLmLayers / 4;

        Layers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateFlamingoLayers(
                _imageSize, channels, _patchSize, _visionHiddenDim, _lmHiddenDim,
                _numVisionLayers, _numPerceiverLayers, _numPerceiverTokens,
                _numLmLayers, _numHeads, _vocabularySize, _maxSequenceLength));
        }

        RebindNativeLayerReferences();

        // Initialize vision positional embeddings
        _visionPositionalEmbeddings = new Tensor<T>([numPatches + 1, _visionHiddenDim]);
        InitializePositionalEmbeddings(_visionPositionalEmbeddings);

        // Initialize perceiver queries
        _perceiverQueries = new Tensor<T>([_numPerceiverTokens, _lmHiddenDim]);
        InitializePerceiverQueries(_perceiverQueries);

        // Text positional embeddings
        _textPositionalEmbeddings = new Tensor<T>([_maxSequenceLength, _lmHiddenDim]);
        InitializePositionalEmbeddings(_textPositionalEmbeddings);
    }

    /// <inheritdoc/>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        // The old layout omits four layers per gated block, shifting all subsequent branch indices.
        int restoredCount = Layers.Count;
        RebindNativeLayerReferences();
        if (Layers.Count != restoredCount)
        {
            InvalidateParameterCountCache();
            SetTrainingMode(false);
        }
    }

    /// <summary>
    /// Rebinds Flamingo's branch-specific layer references to the canonical base
    /// <see cref="NeuralNetworkBase{T}.Layers"/> collection.
    /// </summary>
    /// <remarks>
    /// The base clone paths replace or COW-share the canonical layer collection. Flamingo executes
    /// through its branch lists rather than walking that collection sequentially, so those lists must
    /// be rebound after cloning; copying parameters into the constructor's stale branch objects would
    /// duplicate storage and bypass the base COW contract.
    /// </remarks>
    private void RebindNativeLayerReferences()
    {
        int gatedCrossAttnCount = _numLmLayers / 4;
        CompleteGatedBlocksOfRelease0236(gatedCrossAttnCount);
        int requiredLayers = 1 + _numVisionLayers + (3 * _numPerceiverLayers)
            + (5 * gatedCrossAttnCount) + 1 + _numLmLayers + 1;
        // EXACTLY requiredLayers, NOT "at least". The distribution loop below consumes exactly
        // requiredLayers entries, so a surplus passed this guard and was then bound to nothing --
        // yet stayed in the canonical Layers collection, so it was still serialized, still counted
        // toward ParameterCount, and still updated by training, while contributing nothing to any
        // forward path. A caller who supplied one layer too many got a model that trained weights
        // it never used and reported a parameter count it could not explain.
        if (Layers.Count != requiredLayers)
        {
            throw new InvalidOperationException(
                $"Flamingo layer graph contains {Layers.Count} layers but exactly {requiredLayers} are "
                + "required; every layer is bound to a named execution branch, so a surplus would be "
                + "trained and serialized without ever being used.");
        }

        // Distribute canonical layers to the private execution branches.
        int idx = 0;

        // Patch embedding
        _patchEmbedding = Layers[idx++];

        // Vision encoder transformer layers
        _visionEncoderLayers.Clear();
        for (int i = 0; i < _numVisionLayers; i++)
            _visionEncoderLayers.Add(Layers[idx++]);

        // Perceiver Resampler layers: (CrossAttn + FFN_expand + FFN_contract) × numPerceiverLayers
        _perceiverLayers.Clear();
        for (int i = 0; i < _numPerceiverLayers; i++)
        {
            _perceiverLayers.Add(Layers[idx++]); // CrossAttention
            _perceiverLayers.Add(Layers[idx++]); // FFN expand
            _perceiverLayers.Add(Layers[idx++]); // FFN contract
        }

        // GATED XATTN-DENSE blocks: CrossAttention, tanh gate, FFW expand, FFW contract, tanh gate
        _gatedCrossAttentionLayers.Clear();
        _gatedCrossAttentionGates.Clear();
        _gatedFeedForwardExpand.Clear();
        _gatedFeedForwardContract.Clear();
        _gatedFeedForwardGates.Clear();
        for (int i = 0; i < gatedCrossAttnCount; i++)
        {
            _gatedCrossAttentionLayers.Add(Layers[idx++]);
            _gatedCrossAttentionGates.Add(Layers[idx++]);
            _gatedFeedForwardExpand.Add(Layers[idx++]);
            _gatedFeedForwardContract.Add(Layers[idx++]);
            _gatedFeedForwardGates.Add(Layers[idx++]);
        }

        // Text token embedding
        _textTokenEmbedding = Layers[idx++];

        // Language model transformer layers
        _languageModelLayers.Clear();
        for (int i = 0; i < _numLmLayers; i++)
            _languageModelLayers.Add(Layers[idx++]);

        // Output projection
        _outputProjection = Layers[idx++];
    }

    /// <summary>
    /// Completes the layers of a file from release 0.236.1 or earlier, whose gated blocks were the cross-attention alone,
    /// added in full: a gate that is open (tanh(20) is 1), and a feed-forward part whose gate is closed, so the model
    /// computes what that release computed.
    /// </summary>
    private void CompleteGatedBlocksOfRelease0236(int blocks)
    {
        int first = 1 + _numVisionLayers + (3 * _numPerceiverLayers);
        if (blocks == 0 || Architecture.Layers is { Count: > 0 } || Layers.Count != first + blocks + 1 + _numLmLayers + 1) return;
        for (int block = blocks - 1; block >= 0; block--)
        {
            var expand = new DenseLayer<T>(_lmHiddenDim * 4, (IActivationFunction<T>)new GELUActivation<T>());
            var contract = new DenseLayer<T>(_lmHiddenDim, (IActivationFunction<T>?)null);
            expand.ResolveFromShape(new[] { _lmHiddenDim });
            contract.ResolveFromShape(new[] { _lmHiddenDim * 4 });
            Layers.InsertRange(first + block + 1, new ILayer<T>[] { new TanhGateLayer<T>(20.0), expand, contract, new TanhGateLayer<T>(0.0) });
        }
    }

    private void InitializePositionalEmbeddings(Tensor<T> embeddings)
    {
        int positions = embeddings.Shape[0];
        int dim = embeddings.Shape[1];
        if (positions == 0 || dim == 0) return;

        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            // angle[i, j] = i / 10000^(2*(j/2) / dim): column j uses its sin/cos pair index. The table is
            // a constant built in double (angles reach the position count in radians, beyond what float or
            // Half carries to sin/cos) and rounded to T once, as the per-element double math was.
            var pairStart = Engine.TensorSlice(
                Engine.TensorRepeatInterleave(Engine.TensorArange<double>(0, dim, 2), 2, 0), [0], [dim]);
            var tenThousands = new Tensor<double>([dim]);
            tenThousands.Fill(10000.0);
            var denominator = Engine.TensorPower(tenThousands, Engine.TensorDivideScalar(pairStart, (double)dim));
            var angle = Engine.TensorDivide(
                Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<double>(0, positions), [positions, 1]), [positions, dim]),
                Engine.TensorBroadcastTo(Engine.Reshape(denominator, [1, dim]), [positions, dim]));

            // Even columns take sin, odd columns cos
            var evenColumn = new bool[positions * dim];
            for (int k = 0; k < evenColumn.Length; k++)
            {
                evenColumn[k] = (k % dim) % 2 == 0;
            }
            Engine.TensorWhere(evenColumn, Engine.TensorSin(angle), Engine.TensorCos(angle)).Cast<T>()
                .CopyTo(embeddings.AsWritableSpan());
        }
    }

    private void InitializePerceiverQueries(Tensor<T> queries)
    {
        if (queries.Length == 0) return;

        var rand = RandomHelper.CreateSeededRandom(42);
        double scale = 1.0 / Math.Sqrt(queries.Shape[1]);
        ConversionsHelper.FillFromSamples(queries.AsWritableSpan(), () => (rand.NextDouble() * 2 - 1) * scale);
    }

    #endregion

    #region IMultimodalEmbedding Implementation

    /// <inheritdoc/>
    public Vector<T> GetImageEmbedding(Tensor<T> image)
    {
        return GetImageEmbeddings([image]).First();
    }

    /// <inheritdoc/>
    public IEnumerable<Vector<T>> GetImageEmbeddings(IEnumerable<Tensor<T>> images)
    {
        var results = new List<Vector<T>>();
        foreach (var image in images)
        {
            var features = ExtractPerceiverFeatures(image);
            var embedding = MeanPool(features);
            var normalized = Normalize(embedding);
            results.Add(normalized);
        }
        return results;
    }

    /// <inheritdoc/>
    public Vector<T> GetTextEmbedding(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            throw new ArgumentException("Text cannot be null or empty.", nameof(text));

        return GetTextEmbeddings([text]).First();
    }

    /// <inheritdoc/>
    public IEnumerable<Vector<T>> GetTextEmbeddings(IEnumerable<string> texts)
    {
        var results = new List<Vector<T>>();

        foreach (var text in texts)
        {
            var encoded = _tokenizer.Encode(text);
            var inputIds = encoded.TokenIds;

            var paddedIds = new List<int>();
            for (int i = 0; i < _maxSequenceLength; i++)
            {
                paddedIds.Add(i < inputIds.Count ? inputIds[i] : 0);
            }

            var embedded = EmbedTextTokens(paddedIds);
            var embedding = MeanPool(embedded);
            var normalized = Normalize(embedding);
            results.Add(normalized);
        }

        return results;
    }

    private Tensor<T> EmbedTextTokens(IReadOnlyList<int> tokenIds)
    {
        int seqLen = tokenIds.Count;
        var embeddings = Tensor<T>.CreateDefault([seqLen, _lmHiddenDim], NumOps.Zero);

        if (_textTokenEmbedding is null || _textPositionalEmbeddings is null)
        {
            return embeddings;
        }

        if (seqLen == 0 || _lmHiddenDim == 0)
        {
            return embeddings;
        }

        var ids = new Tensor<int>(tokenIds.ToArray(), [seqLen]).Cast<T>();
        var tokenRows = new Tensor<T>[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            var tokenEmb = _textTokenEmbedding.Forward(Engine.TensorSlice(ids, [i], [1]));
            tokenRows[i] = Engine.TensorSlice(tokenEmb, [0, 0], [1, _lmHiddenDim]);
        }

        // token row + position row (zero past the table), as fresh values off the tape
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            int withPosition = Math.Min(seqLen, _textPositionalEmbeddings.Shape[0]);
            var positions = withPosition == seqLen
                ? Engine.TensorSlice(_textPositionalEmbeddings, [0, 0], [seqLen, _lmHiddenDim])
                : Engine.TensorConcatenate(new[]
                {
                    Engine.TensorSlice(_textPositionalEmbeddings, [0, 0], [withPosition, _lmHiddenDim]),
                    new Tensor<T>([seqLen - withPosition, _lmHiddenDim])
                }, 0);
            Engine.TensorAdd(Engine.TensorConcatenate(tokenRows, 0), positions).CopyTo(embeddings.AsWritableSpan());
        }

        return embeddings;
    }

    private Vector<T> MeanPool(Tensor<T> features)
    {
        int seqLen = features.Shape[0];
        int hiddenDim = features.Shape[1];
        var result = new Vector<T>(hiddenDim);

        if (hiddenDim == 0) return result;

        // Column sums over the sequence, divided by its length.
        var sums = seqLen > 0
            ? Engine.ReduceSum(Engine.TensorSlice(features, [0, 0], [seqLen, hiddenDim]), new[] { 0 }, keepDims: false)
            : new Tensor<T>([hiddenDim]);
        Engine.TensorDivideScalar(sums, NumOps.FromDouble(seqLen)).CopyTo(result.AsWritableSpan());

        return result;
    }

    private Vector<T> Normalize(Vector<T> vec)
    {
        return VectorHelper.Normalize(vec);
    }

    /// <inheritdoc/>
    public T ComputeSimilarity(Vector<T> embedding1, Vector<T> embedding2)
    {
        T dotProduct = NumOps.Zero;
        T norm1 = NumOps.Zero;
        T norm2 = NumOps.Zero;

        // Over the common prefix of the two embeddings.
        int length = Math.Min(embedding1.Length, embedding2.Length);
        if (length > 0)
        {
            var first = embedding1.GetSubVector(0, length);
            var second = embedding2.GetSubVector(0, length);
            dotProduct = Engine.DotProduct(first, second);
            norm1 = Engine.DotProduct(first, first);
            norm2 = Engine.DotProduct(second, second);
        }

        T normProduct = NumOps.Multiply(NumOps.Sqrt(norm1), NumOps.Sqrt(norm2));
        if (NumOps.LessThan(normProduct, NumOps.FromDouble(1e-10)))
            return NumOps.Zero;

        return NumOps.Divide(dotProduct, normProduct);
    }

    /// <inheritdoc/>
    public T ComputeImageTextSimilarity(Tensor<T> image, string text)
    {
        var imageEmbedding = GetImageEmbedding(image);
        var textEmbedding = GetTextEmbedding(text);
        return ComputeSimilarity(imageEmbedding, textEmbedding);
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ZeroShotClassify(Tensor<T> image, IEnumerable<string> classLabels)
    {
        var imageEmbedding = GetImageEmbedding(image);
        var result = new Dictionary<string, T>();
        var labels = classLabels.ToList();
        if (labels.Count == 0)
        {
            return result;
        }

        var rawScores = new T[labels.Count];
        for (int i = 0; i < labels.Count; i++)
        {
            var textEmbedding = GetTextEmbedding(labels[i]);
            rawScores[i] = ComputeSimilarity(imageEmbedding, textEmbedding);
        }

        var probabilities = Engine.Softmax(new Tensor<T>(rawScores, [labels.Count]), 0).AsSpan();
        for (int i = 0; i < labels.Count; i++)
        {
            result[labels[i]] = probabilities[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public IEnumerable<(int Index, T Score)> RetrieveImages(
        string query,
        IEnumerable<Vector<T>> imageEmbeddings,
        int topK = 10)
    {
        var queryEmbedding = GetTextEmbedding(query);
        var embeddingsList = imageEmbeddings.ToList();
        var rawScores = new T[embeddingsList.Count];

        for (int i = 0; i < embeddingsList.Count; i++)
        {
            rawScores[i] = ComputeSimilarity(queryEmbedding, embeddingsList[i]);
        }

        var sortKeys = ConversionsHelper.ToDoubles<T>(rawScores);
        return Enumerable.Range(0, rawScores.Length)
            .OrderByDescending(i => sortKeys[i])
            .Take(topK)
            .Select(i => (Index: i, Score: rawScores[i]));
    }

    /// <inheritdoc/>
    public IEnumerable<(int Index, T Score)> RetrieveTexts(
        Tensor<T> image,
        IEnumerable<string> texts,
        int topK = 10)
    {
        var imageEmbedding = GetImageEmbedding(image);
        var textsList = texts.ToList();
        var rawScores = new T[textsList.Count];

        for (int i = 0; i < textsList.Count; i++)
        {
            var textEmbedding = GetTextEmbedding(textsList[i]);
            rawScores[i] = ComputeSimilarity(imageEmbedding, textEmbedding);
        }

        var sortKeys = ConversionsHelper.ToDoubles<T>(rawScores);
        return Enumerable.Range(0, rawScores.Length)
            .OrderByDescending(i => sortKeys[i])
            .Take(topK)
            .Select(i => (Index: i, Score: rawScores[i]));
    }

    /// <inheritdoc/>
    public string GenerateCaption(Tensor<T> image, int maxLength = 77)
    {
        return FewShotGenerate([], image, "Describe this image:", maxLength);
    }

    /// <inheritdoc/>
    public string AnswerQuestion(Tensor<T> image, string question, int maxLength = 64)
    {
        return FewShotVQA([], image, question);
    }

    #endregion

    #region IFlamingoModel Implementation

    /// <inheritdoc/>
    public string FewShotGenerate(
        IEnumerable<(Tensor<T> Image, string Text)> examples,
        Tensor<T> queryImage,
        string? queryPrompt = null,
        int maxLength = 256)
    {
        var examplesList = examples.ToList();
        if (examplesList.Count > _maxImagesInContext)
        {
            throw new ArgumentException(
                $"Too many examples. Maximum allowed: {_maxImagesInContext}",
                nameof(examples));
        }

        var allImageFeatures = new List<Tensor<T>>();
        foreach (var (image, _) in examplesList)
        {
            allImageFeatures.Add(ExtractPerceiverFeatures(image));
        }
        allImageFeatures.Add(ExtractPerceiverFeatures(queryImage));

        var contextBuilder = new List<string>();
        for (int i = 0; i < examplesList.Count; i++)
        {
            contextBuilder.Add($"<image>{examplesList[i].Text}");
        }
        contextBuilder.Add($"<image>{queryPrompt ?? ""}");

        string context = string.Join(" ", contextBuilder);
        var encoded = _tokenizer.Encode(context);
        var inputIds = encoded.TokenIds;

        return GenerateWithVisualContext(inputIds, allImageFeatures, maxLength);
    }

    /// <inheritdoc/>
    public string GenerateWithMultipleImages(
        IEnumerable<Tensor<T>> images,
        string prompt,
        int maxLength = 512)
    {
        var imagesList = images.ToList();
        if (imagesList.Count > _maxImagesInContext)
        {
            throw new ArgumentException(
                $"Too many images. Maximum allowed: {_maxImagesInContext}",
                nameof(images));
        }

        var allImageFeatures = imagesList.Select(img => ExtractPerceiverFeatures(img)).ToList();
        var encoded = _tokenizer.Encode(prompt);
        var inputIds = encoded.TokenIds;

        return GenerateWithVisualContext(inputIds, allImageFeatures, maxLength);
    }

    /// <inheritdoc/>
    public Dictionary<string, T> InContextClassify(
        IEnumerable<(Tensor<T> Image, string Label)> labeledExamples,
        Tensor<T> queryImage)
    {
        var examplesList = labeledExamples.ToList();
        var labels = examplesList.Select(e => e.Label).Distinct().ToList();

        var examples = examplesList.Select(e => (e.Image, $"This is: {e.Label}")).ToList();
        var generated = FewShotGenerate(examples, queryImage, "This is:", maxLength: 50);

        var result = new Dictionary<string, T>();
        if (labels.Count == 0)
        {
            return result;
        }

        string generatedLower = generated.ToLowerInvariant();
        var rawScores = new double[labels.Count];
        double totalScore = 0;

        for (int i = 0; i < labels.Count; i++)
        {
            double score = generatedLower.Contains(labels[i].ToLowerInvariant()) ? 1.0 : 0.1;
            rawScores[i] = score;
            totalScore += score;
        }

        var normalized = new double[labels.Count];
        for (int i = 0; i < labels.Count; i++)
        {
            normalized[i] = rawScores[i] / totalScore;
        }

        var converted = ConversionsHelper.FromDoubles<T>(normalized);
        for (int i = 0; i < labels.Count; i++)
        {
            result[labels[i]] = converted[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public string FewShotVQA(
        IEnumerable<(Tensor<T> Image, string Question, string Answer)> examples,
        Tensor<T> queryImage,
        string question)
    {
        var examplesList = examples.ToList();
        var fewShotExamples = examplesList.Select(e =>
            (e.Image, $"Question: {e.Question}\nAnswer: {e.Answer}")).ToList();

        return FewShotGenerate(
            fewShotExamples,
            queryImage,
            $"Question: {question}\nAnswer:",
            maxLength: 128);
    }

    /// <inheritdoc/>
    public Tensor<T> ExtractPerceiverFeatures(Tensor<T> image)
    {
        if (image.Rank == 4)
        {
            if (image.Shape[0] != 1)
                throw new ArgumentException($"ExtractPerceiverFeatures expects a single [C, H, W] or [1, C, H, W] image; got batch size {image.Shape[0]}.", nameof(image));
            image = Engine.Reshape(image, [image.Shape[1], image.Shape[2], image.Shape[3]]);
        }

        var visionFeatures = ExtractVisionFeatures(image);
        return ExtractPerceiverFeaturesNative(visionFeatures);
    }

    private Tensor<T> ExtractPerceiverFeaturesForModelForward(Tensor<T> input)
    {
        if (input.Rank == 4)
        {
            int batch = input.Shape[0];
            int c = input.Shape[1], h = input.Shape[2], w = input.Shape[3];
            var rows = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var single = Engine.Reshape(
                    Engine.TensorSlice(input, [b, 0, 0, 0], [1, c, h, w]),
                    [c, h, w]);
                var feat = ExtractPerceiverFeaturesNative(ExtractVisionFeaturesNative(single));
                rows[b] = Engine.Reshape(feat, [1, feat.Shape[0], feat.Shape[1]]);
            }
            return Engine.TensorConcatenate(rows, 0);
        }

        return ExtractPerceiverFeatures(input);
    }

    private Tensor<T> ExtractVisionFeatures(Tensor<T> image) => ExtractVisionFeaturesNative(image);

    private Tensor<T> ExtractVisionFeaturesNative(Tensor<T> image)
    {
        if (_patchEmbedding is null || _visionPositionalEmbeddings is null)
        {
            throw new InvalidOperationException("Vision layers not initialized.");
        }

        var patchFeatures = _patchEmbedding.Forward(image);
        int numPatches = patchFeatures.Shape[0];
        int hiddenDim = patchFeatures.Shape.Length > 1 ? patchFeatures.Shape[1] : _visionHiddenDim;

        var current = PatchPlusPosition(patchFeatures, _visionPositionalEmbeddings, numPatches, hiddenDim);
        foreach (var layer in _visionEncoderLayers)
        {
            current = layer.Forward(current);
        }

        return current;
    }

    /// <summary>
    /// patch + position over the [rows, cols] block both cover, zero elsewhere, as a [numPatches, hiddenDim]
    /// tensor recorded on the tape: this is the training forward, so the patch embedding and the positional
    /// table must receive gradient.
    /// </summary>
    private Tensor<T> PatchPlusPosition(Tensor<T> patchFeatures, Tensor<T> positional, int numPatches, int hiddenDim)
    {
        int blockRows = Math.Min(numPatches, positional.Shape[0]);
        int blockCols = Math.Min(hiddenDim, positional.Shape[1]);
        if (blockRows <= 0 || blockCols <= 0)
            return Tensor<T>.CreateDefault([numPatches, hiddenDim], NumOps.Zero);

        var block = Engine.TensorAdd(
            Engine.TensorSlice(patchFeatures, [0, 0], [blockRows, blockCols]),
            Engine.TensorSlice(positional, [0, 0], [blockRows, blockCols]));
        if (blockCols < hiddenDim)
            block = Engine.TensorConcatenate(new[] { block, new Tensor<T>([blockRows, hiddenDim - blockCols]) }, 1);
        if (blockRows < numPatches)
            block = Engine.TensorConcatenate(new[] { block, new Tensor<T>([numPatches - blockRows, hiddenDim]) }, 0);
        return block;
    }

    private Tensor<T> ExtractPerceiverFeaturesNative(Tensor<T> visionFeatures)
    {
        if (_perceiverQueries is null)
        {
            throw new InvalidOperationException("Perceiver queries not initialized.");
        }

        // The leading [tokens, hidden] block of the learned queries, on the tape so the latent queries
        // (Alayrac et al. 2022, Perceiver Resampler) receive gradient in the training forward.
        var current = _numPerceiverTokens > 0 && _lmHiddenDim > 0
            ? Engine.TensorSlice(_perceiverQueries, [0, 0], [_numPerceiverTokens, _lmHiddenDim])
            : Tensor<T>.CreateDefault([_numPerceiverTokens, _lmHiddenDim], NumOps.Zero);

        for (int i = 0; i < _perceiverLayers.Count; i += 3)
        {
            if (_perceiverLayers[i] is CrossAttentionLayer<T> crossAttn)
            {
                var attnOut = crossAttn.Forward(current, visionFeatures);
                current = AddTensors(current, attnOut);
            }

            if (i + 1 < _perceiverLayers.Count && i + 2 < _perceiverLayers.Count)
            {
                var ffn1 = _perceiverLayers[i + 1].Forward(current);
                var ffn2 = _perceiverLayers[i + 2].Forward(ffn1);
                current = AddTensors(current, ffn2);
            }
        }

        return current;
    }

    /// <inheritdoc/>
    public string DescribeVideo(
        IEnumerable<Tensor<T>> frames,
        string? prompt = null,
        int maxLength = 256)
    {
        var framesList = frames.ToList();
        var sampledFrames = new List<Tensor<T>>();
        int step = Math.Max(1, framesList.Count / _maxImagesInContext);
        for (int i = 0; i < framesList.Count && sampledFrames.Count < _maxImagesInContext; i += step)
        {
            sampledFrames.Add(framesList[i]);
        }

        string videoPrompt = prompt ?? "Describe what is happening in this video:";
        return GenerateWithMultipleImages(sampledFrames, videoPrompt, maxLength);
    }

    /// <inheritdoc/>
    public T ScoreImageText(Tensor<T> image, string text)
    {
        var imageEmbedding = GetImageEmbedding(image);
        var textEmbedding = GetTextEmbedding(text);
        var similarity = ComputeSimilarity(imageEmbedding, textEmbedding);

        double logProb = Math.Log(Math.Max((NumOps.ToDouble(similarity) + 1) / 2, 1e-10));
        var encoded = _tokenizer.Encode(text);
        return NumOps.FromDouble(logProb * encoded.TokenIds.Count);
    }

    /// <inheritdoc/>
    public IEnumerable<(int Index, T Score)> FewShotImageRetrieval(
        IEnumerable<Tensor<T>> queryExamples,
        string? queryDescription,
        IEnumerable<Tensor<T>> candidateImages,
        int topK = 10)
    {
        var queryList = queryExamples.ToList();
        var candidateList = candidateImages.ToList();

        var queryEmbeddings = queryList.Select(img => GetImageEmbedding(img)).ToList();
        var avgQueryEmbedding = new Vector<T>(_embeddingDimension);

        if (_embeddingDimension > 0)
        {
            // Each query adds over its common prefix, in order; the sums are divided by the query count
            var sum = new Tensor<T>([_embeddingDimension]);
            foreach (var emb in queryEmbeddings)
            {
                sum = AddToPrefix(sum, emb);
            }
            Engine.TensorDivideScalar(sum, NumOps.FromDouble(queryEmbeddings.Count)).CopyTo(avgQueryEmbedding.AsWritableSpan());
        }

        if (queryDescription is not null && queryDescription.Length > 0)
        {
            var textEmbedding = GetTextEmbedding(queryDescription);
            int common = Math.Min(_embeddingDimension, textEmbedding.Length);
            if (common > 0)
            {
                // (average + text) / 2 over the common prefix
                var blended = Engine.TensorDivideScalar(
                    Engine.TensorAdd(
                        Tensor<T>.FromVector(avgQueryEmbedding.GetSubVector(0, common)),
                        Tensor<T>.FromVector(textEmbedding.GetSubVector(0, common))),
                    NumOps.FromDouble(2.0));
                blended.CopyTo(avgQueryEmbedding.AsWritableSpan().Slice(0, common));
            }
        }

        avgQueryEmbedding = Normalize(avgQueryEmbedding);

        var rawScores = new T[candidateList.Count];
        for (int i = 0; i < candidateList.Count; i++)
        {
            var candidateEmbedding = GetImageEmbedding(candidateList[i]);
            rawScores[i] = ComputeSimilarity(avgQueryEmbedding, candidateEmbedding);
        }

        var sortKeys = ConversionsHelper.ToDoubles<T>(rawScores);
        return Enumerable.Range(0, rawScores.Length)
            .OrderByDescending(i => sortKeys[i])
            .Take(topK)
            .Select(i => (Index: i, Score: rawScores[i]));
    }

    #endregion

    #region Helper Methods

    private string GenerateWithVisualContext(
        IReadOnlyList<int> inputIds,
        List<Tensor<T>> imageFeatures,
        int maxLength)
    {
        var generatedIds = new List<int>(inputIds);
        var specialTokens = _tokenizer.SpecialTokens;
        var eosTokenStr = specialTokens?.EosToken ?? "[SEP]";
        var eosEncoded = _tokenizer.Encode(eosTokenStr);
        int eosTokenId = eosEncoded.TokenIds.Count > 0 ? eosEncoded.TokenIds[0] : 0;

        var combinedImageFeatures = CombineImageFeatures(imageFeatures);

        if (_outputProjection is null)
        {
            // Fail fast: without the output projection there are no logits to decode, so
            // returning the (empty) suffix here would masquerade an unsupported state as a
            // successful empty generation.
            throw new InvalidOperationException(
                "Output projection must be initialized before Flamingo text generation can produce logits.");
        }

        // The shared AutoregressiveDecoder owns the loop + greedy argmax + EOS stop. The per-step
        // forward (text embed -> gated cross-attention every 4th LM layer -> output projection ->
        // last-position logits) is supplied via the closure. Flamingo decodes greedily, matching the
        // previous hand-rolled argmax (SampleFromLogits).
        var newTokens = Generation.AutoregressiveDecoder<T>.Decode(
            stepLogits: prev =>
            {
                if (prev.HasValue) generatedIds.Add(prev.Value);
                // Slide the context to the most recent _maxSequenceLength tokens — Take(seqLen)
                // would keep the FIRST tokens and silently drop every newly-generated token once
                // the sequence exceeds the window, so later forward passes never see the latest token.
                var contextIds = generatedIds
                    .Skip(Math.Max(0, generatedIds.Count - _maxSequenceLength))
                    .ToList();
                if (contextIds.Count == 0)
                {
                    throw new InvalidOperationException("Generation requires at least one prompt token.");
                }
                int seqLen = contextIds.Count;
                var current = LanguageModelStates(contextIds, combinedImageFeatures);

                // A fresh copy of the last position's first _lmHiddenDim features
                int currentColumns = current.Shape[1];
                var lastPosition = new Tensor<T>(
                    current.ToArray().AsSpan((seqLen - 1) * currentColumns, _lmHiddenDim).ToArray(), [1, _lmHiddenDim]);

                var logits = _outputProjection.Forward(lastPosition);
                int vocab = logits.Shape[1];
                var v = new Vector<T>(vocab);
                logits.ToArray().AsSpan(0, vocab).CopyTo(v.AsWritableSpan());
                return v;
            },
            maxNewTokens: maxLength,
            options: Generation.SamplingOptions.Greedy,
            isEndToken: t => t == eosTokenId);

        return _tokenizer.Decode(new List<int>(newTokens));
    }

    private Tensor<T> CombineImageFeatures(List<Tensor<T>> imageFeatures)
    {
        if (imageFeatures.Count == 0)
        {
            return Tensor<T>.CreateDefault([1, _lmHiddenDim], NumOps.Zero);
        }

        int totalTokens = imageFeatures.Sum(f => f.Shape[0]);
        int hiddenDim = imageFeatures[0].Shape[1];

        var combined = Tensor<T>.CreateDefault([totalTokens, hiddenDim], NumOps.Zero);
        var combinedSpan = combined.AsWritableSpan();
        int offset = 0;

        foreach (var features in imageFeatures)
        {
            // Each image's rows, first hiddenDim columns, stacked in order
            int rows = features.Shape[0];
            int columns = features.Shape[1];
            var values = features.ToArray();
            for (int i = 0; i < rows; i++)
            {
                values.AsSpan(i * columns, hiddenDim).CopyTo(combinedSpan.Slice((offset + i) * hiddenDim, hiddenDim));
            }
            offset += rows;
        }

        return combined;
    }

    /// <summary>
    /// Adds <paramref name="vector"/> to the leading entries of <paramref name="sum"/> they share; the
    /// rest of the sum keeps its exact value.
    /// </summary>
    private Tensor<T> AddToPrefix(Tensor<T> sum, Vector<T> vector)
    {
        int length = sum.Length;
        int common = Math.Min(length, vector.Length);
        if (common == 0) return sum;
        var part = Tensor<T>.FromVector(vector.Length == common ? vector : vector.GetSubVector(0, common));
        var added = Engine.TensorAdd(common == length ? sum : Engine.TensorSlice(sum, [0], [common]), part);
        return common == length
            ? added
            : Engine.TensorConcatenate(new[] { added, Engine.TensorSlice(sum, [common], [length - common]) }, 0);
    }

    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// The language model's states over <paramref name="tokenIds"/> conditioned on <paramref name="visual"/>: text
    /// embeddings, then the LM layers with a GATED XATTN-DENSE block before every fourth one (Alayrac et al. 2022,
    /// Sec. 2.2). Shared by generation and the captioning objective, so training runs the very branch that decodes.
    /// </summary>
    private Tensor<T> LanguageModelStates(IReadOnlyList<int> tokenIds, Tensor<T> visual)
    {
        var current = EmbedTextTokens(tokenIds);
        int gatedAttnIdx = 0;
        for (int layer = 0; layer < _numLmLayers && layer < _languageModelLayers.Count; layer++)
        {
            if (layer % 4 == 0 && gatedAttnIdx < _gatedCrossAttentionLayers.Count)
            {
                current = ApplyGatedCrossAttentionDense(gatedAttnIdx, current, visual);
                gatedAttnIdx++;
            }

            current = _languageModelLayers[layer].Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Trains the image-conditioned language model on image/caption pairs: Flamingo's objective (Alayrac et al.
    /// 2022, Sec. 3), the next-token cross-entropy of each caption given the image, through the same perceiver,
    /// gated cross-attention, language-model layers and output projection that generation runs. The tanh gates
    /// start at 0 and open only through this objective; the perceiver-feature objective of
    /// <see cref="ForwardForTraining"/> never reaches them.
    /// </summary>
    /// <param name="images">The images, <c>[batch, channels, height, width]</c> or one <c>[channels, height, width]</c>.</param>
    /// <param name="transcriptions">One caption per image.</param>
    public void TrainRecognition(Tensor<T> images, IReadOnlyList<string> transcriptions)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (transcriptions is null) throw new ArgumentNullException(nameof(transcriptions));
        int batch = images.Rank == 4 ? images.Shape[0] : 1;
        if (transcriptions.Count != batch)
            throw new ArgumentException($"{transcriptions.Count} captions for a batch of {batch} images.", nameof(transcriptions));
        var outputProjection = _outputProjection
            ?? throw new InvalidOperationException("Output projection must be initialized before Flamingo can train on captions.");

        EnsureLayerRandomSeedsWired();
        var optimizer = ResolveCustomStepOptimizer(null);
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(true);
        try
        {
            for (int b = 0; b < batch; b++)
            {
                var image = images.Rank == 4
                    ? Engine.Reshape(Engine.TensorSlice(images, [b, 0, 0, 0], [1, images.Shape[1], images.Shape[2], images.Shape[3]]),
                        [images.Shape[1], images.Shape[2], images.Shape[3]])
                    : images;
                var ids = _tokenizer.Encode(transcriptions[b] ?? throw new ArgumentException("Captions cannot be null.", nameof(transcriptions)),
                    new AiDotNet.Tokenization.Models.EncodingOptions { MaxLength = _maxSequenceLength, Truncation = true, AddSpecialTokens = true }).TokenIds;
                if (ids.Count < 2)
                    throw new ArgumentException($"Caption {b} encodes to fewer than two tokens; there is no next token to predict.", nameof(transcriptions));

                // Include the model-owned Perceiver queries alongside the layer parameters.
                var parameters = CollectModelTrainableTensors();
                LastLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
                    parameters, () => CaptionLoss(image, ids, outputProjection), optimizer);
            }
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
    }

    /// <summary>Mean next-token cross entropy of <paramref name="ids"/> given the image, teacher-forced.</summary>
    private Tensor<T> CaptionLoss(Tensor<T> image, IReadOnlyList<int> ids, ILayer<T> outputProjection)
    {
        var visual = ExtractPerceiverFeatures(image);
        int steps = ids.Count - 1;
        var context = new List<int>(steps);
        for (int i = 0; i < steps; i++) context.Add(ids[i]);

        var states = LanguageModelStates(context, visual);
        var hidden = states.Shape[1] == _lmHiddenDim ? states : Engine.TensorNarrow(states, 1, 0, _lmHiddenDim);
        var logits = outputProjection.Forward(hidden);                                  // [steps, vocab]
        int vocab = logits.Shape[1];
        var next = new int[steps];
        for (int i = 0; i < steps; i++)
        {
            next[i] = ids[i + 1];
            if (next[i] < 0 || next[i] >= vocab)
                throw new ArgumentException($"Token id {next[i]} is outside the output vocabulary ({vocab}).");
        }

        var targets = Engine.TensorOneHot<T>(new Tensor<int>(next, [steps]), vocab);
        var logLikelihood = Engine.ReduceSum(
            Engine.TensorMultiply(targets, Engine.TensorLogSoftmax(logits, 1)), new[] { 0, 1 }, keepDims: false);
        return Engine.TensorMultiplyScalar(logLikelihood, NumOps.FromDouble(-1.0 / steps));
    }

    /// <summary>
    /// One GATED XATTN-DENSE block (Alayrac et al. 2022, Sec. 2.2):
    /// <c>y = x + tanh(a_xattn) * xattn(x, v)</c>, then <c>y = y + tanh(a_dense) * ffw(y)</c>.
    /// Both alphas start at 0, so an untrained block is the identity and the frozen language model's
    /// output does not depend on the image until the gates are learned.
    /// </summary>
    private Tensor<T> ApplyGatedCrossAttentionDense(int block, Tensor<T> current, Tensor<T> visual)
    {
        if (_gatedCrossAttentionLayers[block] is CrossAttentionLayer<T> crossAttn)
        {
            var attnOut = crossAttn.Forward(current, visual);
            current = AddTensors(current, _gatedCrossAttentionGates[block].Forward(attnOut));
        }

        var ffw = _gatedFeedForwardContract[block].Forward(_gatedFeedForwardExpand[block].Forward(current));
        return AddTensors(current, _gatedFeedForwardGates[block].Forward(ffw));
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        SetTrainingMode(false);
        return Accelerate(input, () =>
        {
            var features = ExtractPerceiverFeaturesForModelForward(input);
            return features;
        });
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // The base implementation walks Layers as one flat sequential graph. Flamingo's
        // layer list is structural storage for separate vision, perceiver, gated-attention,
        // and language branches, so that walk does not represent PredictCore. Training the
        // flat list therefore optimized a different output than Predict measured and could
        // increase prediction loss even after a successful optimizer step. Run the same
        // vision/perceiver graph used by PredictCore while the caller-owned tape is active.
        EnsureLayerRandomSeedsWired();
        return ExtractPerceiverFeaturesForModelForward(input);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Layers is structural storage for four separate towers, not a sequential network. The
        // base implementation fed continuous image pixels through the text-token embedding and
        // reported an index-domain error instead of any activations. Capture the real image path
        // used by PredictCore and expose both architecturally meaningful stages.
        var visionFeatures = ExtractVisionFeatures(input);
        var perceiverFeatures = ExtractPerceiverFeaturesNative(visionFeatures);

        return new Dictionary<string, Tensor<T>>
        {
            ["vision_features"] = visionFeatures.Clone(),
            ["perceiver_features"] = perceiverFeatures.Clone(),
        };
    }

    /// <inheritdoc/>
    /// <remarks>Releases before the latent queries were parameters gave vectors without them. The queries come last, so such a
    /// vector is shorter by exactly their size, and this model's own are put in their place.</remarks>
    private protected override Vector<T> UpgradeParameters(Vector<T> parameters)
    {
        if (_perceiverQueries is not { Length: > 0 } queries || parameters.Length != ParameterCount - queries.Length) return parameters;
        System.Diagnostics.Trace.TraceWarning(
            $"These Flamingo parameters come from a release that did not train the {_numPerceiverTokens} latent queries of the "
            + "Perceiver Resampler. The model keeps its own queries; train it further to fit them.");
        return Vector<T>.Concatenate(parameters, new Vector<T>(queries.ToArray()));
    }

    // The layer streams this model holds outside Layers are discovered by ModelParameterGenerator and surfaced automatically; the hand-written hook that used to sit here was an override wearing a different name.

    // UpdateParameters restated a fold the base now derives from generated component registration.
    // Removed under AIDN082.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ImageSize", _imageSize },
                { "EmbeddingDimension", _embeddingDimension },
                { "MaxSequenceLength", _maxSequenceLength },
                { "NumPerceiverTokens", _numPerceiverTokens },
                { "MaxImagesInContext", _maxImagesInContext },
                { "VisionHiddenDim", _visionHiddenDim },
                { "LmHiddenDim", _lmHiddenDim },
                { "NumVisionLayers", _numVisionLayers },
                { "NumLmLayers", _numLmLayers },
                { "NumPerceiverLayers", _numPerceiverLayers },
                { "VocabularySize", _vocabularySize },
                { "LanguageModelBackbone", _languageModelBackbone.ToString() },
                { "UseNativeMode", true },
                { "ParameterCount", ParameterCount },
                { "TaskType", Architecture.TaskType.ToString() }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    #endregion

    #region IMultimodalEmbedding Interface (Standard API)

    /// <inheritdoc/>
    public Vector<T> EncodeText(string text)
    {
        return GetTextEmbedding(text);
    }

    /// <inheritdoc/>
    public Matrix<T> EncodeTextBatch(IEnumerable<string> texts)
    {
        var embeddings = GetTextEmbeddings(texts).ToList();
        if (embeddings.Count == 0)
        {
            return new Matrix<T>(0, EmbeddingDimension);
        }

        var matrix = new Matrix<T>(embeddings.Count, embeddings[0].Length);
        int width = embeddings[0].Length;
        var destination = matrix.AsWritableSpan();
        for (int i = 0; i < embeddings.Count; i++)
        {
            // Row i holds embedding i; a shorter embedding leaves the rest of its row zero.
            var source = embeddings[i].AsSpan();
            if (source.Length > width)
                throw new ArgumentOutOfRangeException(nameof(embeddings),
                    $"Embedding {i} has {source.Length} values but the batch width is {width}.");
            source.CopyTo(destination.Slice(i * width, width));
        }
        return matrix;
    }

    /// <inheritdoc/>
    public Vector<T> EncodeImage(double[] imageData)
    {
        // Convert double[] to Tensor<T> in CHW format
        var tensor = ConvertToTensor(imageData);
        return GetImageEmbedding(tensor);
    }

    /// <inheritdoc/>
    public Matrix<T> EncodeImageBatch(IEnumerable<double[]> imageDataBatch)
    {
        var tensors = imageDataBatch.Select(ConvertToTensor);
        var embeddings = GetImageEmbeddings(tensors).ToList();
        if (embeddings.Count == 0)
        {
            return new Matrix<T>(0, EmbeddingDimension);
        }

        var matrix = new Matrix<T>(embeddings.Count, embeddings[0].Length);
        int width = embeddings[0].Length;
        var destination = matrix.AsWritableSpan();
        for (int i = 0; i < embeddings.Count; i++)
        {
            // Row i holds embedding i; a shorter embedding leaves the rest of its row zero.
            var source = embeddings[i].AsSpan();
            if (source.Length > width)
                throw new ArgumentOutOfRangeException(nameof(embeddings),
                    $"Embedding {i} has {source.Length} values but the batch width is {width}.");
            source.CopyTo(destination.Slice(i * width, width));
        }
        return matrix;
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ZeroShotClassify(double[] imageData, IEnumerable<string> labels)
    {
        var tensor = ConvertToTensor(imageData);
        return ZeroShotClassify(tensor, labels);
    }

    /// <summary>
    /// Converts a double[] image to Tensor format.
    /// </summary>
    private Tensor<T> ConvertToTensor(double[] imageData)
    {
        if (imageData == null || imageData.Length == 0)
        {
            throw new ArgumentException("Image data cannot be null or empty.", nameof(imageData));
        }

        int channels = _channels;
        if (imageData.Length % channels != 0)
        {
            throw new ArgumentException($"Image data length ({imageData.Length}) must be divisible by {channels} channels.", nameof(imageData));
        }

        int pixels = imageData.Length / channels;
        int size = (int)Math.Sqrt(pixels);
        if (size * size != pixels)
        {
            throw new ArgumentException($"Image must be square. Got {pixels} pixels which is not a perfect square.", nameof(imageData));
        }

        var tensor = new Tensor<T>(new[] { channels, size, size });
        ConversionsHelper.FromDoubles<T>(new ReadOnlySpan<double>(imageData), tensor.AsWritableSpan());
        return tensor;
    }

    #endregion

}
