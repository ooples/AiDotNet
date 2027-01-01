using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Models;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Understanding;

/// <summary>
/// VideoCLIP model for video-text understanding and retrieval.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> VideoCLIP learns to understand both videos and text descriptions
/// in a shared "embedding space" where similar concepts are close together.
///
/// Key capabilities:
/// - Video-to-Text Search: Find text descriptions that match a video
/// - Text-to-Video Search: Find videos that match a text query
/// - Zero-Shot Classification: Classify videos into categories without training
/// - Video Captioning: Generate descriptions for videos
/// - Video Question Answering: Answer questions about video content
///
/// The model creates embeddings (numerical representations) for both videos and text
/// that can be compared using similarity measures. Videos and their corresponding
/// descriptions will have similar embeddings.
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Contrastive learning on video-text pairs
/// - Temporal transformer for video understanding
/// - Text transformer for language understanding
/// - Joint embedding space with dot-product similarity
/// - Pre-trained on large-scale video-text datasets
/// </para>
/// <para>
/// <b>Reference:</b> Xu et al., "VideoCLIP: Contrastive Pre-training for Zero-shot Video-Text Understanding"
/// EMNLP 2021.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VideoCLIP model for video-text understanding
/// var videoCLIP = new VideoCLIP&lt;double&gt;();
///
/// // Or configure with custom embedding dimensions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.MultiClassClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 400);
/// var model = new VideoCLIP&lt;double&gt;(architecture, options: new VideoCLIPVideoOptions { NumFrames = 32, EmbeddingDim = 512 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("VideoCLIP: Contrastive Pre-training for Zero-shot Video-Text Understanding",
    "https://arxiv.org/abs/2109.14084",
    Year = 2021,
    Authors = "Hu Xu, Gargi Ghosh, Po-Yao Huang, Dmytro Okhonko, Armen Aghajanyan, Florian Metze, Luke Zettlemoyer, Christoph Feichtenhofer")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98, LearningRate = 5e-5,
                WarmupSteps = 1000, Schedule = LearningRateSchedulerType.Polynomial,
                MinLearningRate = 0, MaxGradientNorm = 2.0,
                Source = "Xu et al. 2021, Training Details: Adam with betas (0.9, 0.98), initial learning rate 5e-5, 1000 warm-up steps, a polynomial decay schedule, and gradients clipped at 2.0. The decay power is not stated, so the library default of 1 applies.")]
public partial class VideoCLIP<T> : NeuralNetworkBase<T>
{
    private readonly VideoCLIPVideoOptions _options;

    #region Fields

    private readonly int _height;
    private readonly int _width;
    private readonly int _channels;
    private readonly int _numFrames;
    private readonly int _embeddingDim;
    private readonly int _textMaxLength;
    private readonly int _vocabSize;
    private readonly double _temperature;

    // Video encoder components.
    //
    // These are VIEWS into Layers, not a second ownership graph: the constructor builds the layers,
    // adds them to Layers, and then binds these fields by index. Deserialization REPLACES every
    // entry in Layers with a restored instance, so the single-layer views below cannot be readonly —
    // BindLayerViewsFromLayers() re-points them at the restored instances. Leaving them bound to the
    // constructor's now-orphaned layers made the explicit forward run on fresh random weights while
    // Layers held the trained ones, so a trained clone predicted differently from its original with
    // provably identical parameters (measured: 48173/48173 parameters and both embedding tables
    // equal to the last bit, outputs differing by 1.7e+00, and gradients on Layers pinned at zero
    // because the backward flowed through the orphans instead).
    private readonly List<ConvolutionalLayer<T>> _videoEncoder;
    private readonly List<ConvolutionalLayer<T>> _temporalTransformer;
    private ConvolutionalLayer<T> _videoProjection;

    // Text encoder components
    // Proper CLIP-style token embedding: embedding lookup table [vocab_size, hidden_dim]
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _tokenEmbeddingTable;          // Embedding lookup table
    [AiDotNet.Attributes.TrainableParameter]
    private readonly Tensor<T> _positionalEmbeddingTable;     // Learned positional embeddings
    private readonly List<ConvolutionalLayer<T>> _textTransformerQKV;      // QKV projections
    private readonly List<ConvolutionalLayer<T>> _textTransformerAttnProj; // Attention output
    private readonly List<ConvolutionalLayer<T>> _textTransformerFFN1;     // FFN expand
    private readonly List<ConvolutionalLayer<T>> _textTransformerFFN2;     // FFN contract
    private ConvolutionalLayer<T> _textProjection;
    private readonly int _textHiddenDim;

    /// <summary>
    /// Width of the vision and text trunks. CLIP ViT-B/32's 768 stays the default; it was a hardcoded
    /// local before, which left the model at ~171M parameters no matter how small a clip it was given.
    /// </summary>
    private readonly int _hiddenDim;

    // Shared components
    private ConvolutionalLayer<T> _logitScale;

    // Tokenizer for text encoding
    private readonly BpeTokenizer? _tokenizer;
    private readonly EncodingOptions _encodingOptions;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether training is supported.
    /// </summary>
    public override bool SupportsTraining => true;


    /// <summary>
    /// Gets the video frame height.
    /// </summary>
    internal int InputHeight => _height;

    /// <summary>
    /// Gets the video frame width.
    /// </summary>
    internal int InputWidth => _width;

    /// <summary>
    /// Gets the number of frames processed.
    /// </summary>
    internal int NumFrames => _numFrames;

    /// <summary>
    /// Gets the embedding dimension.
    /// </summary>
    internal int EmbeddingDimension => _embeddingDim;

    /// <summary>
    /// Gets or sets the temperature parameter for softmax.
    /// </summary>
    internal double Temperature { get; set; }

    #endregion

    #region Constructors

    /// <summary>Default clip length (frames) when neither the caller nor the architecture declares one.</summary>
    private const int DefaultNumFrames = 32;

    /// <summary>
    /// Initializes a new instance with default architecture settings (32-frame 224x224 RGB clips).
    /// </summary>
    /// <remarks>
    /// The declared input is the clip the model encodes, <c>[32, 3, 224, 224]</c>
    /// (<see cref="Enums.InputType.FourDimensional"/> with <c>inputFrames</c> equal to the default
    /// <c>numFrames</c>), matching the model's <c>[Frames, Channels, Height, Width]</c> input layout. It used
    /// to be <see cref="Enums.InputType.ThreeDimensional"/>, i.e. a single <c>[3, 224, 224]</c> frame, which
    /// <see cref="EncodeVideo"/> cannot take: a tensor of the model's own declared input shape failed Predict.
    /// </remarks>
    public VideoCLIP()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.FourDimensional,
            taskType: Enums.NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3,
            outputSize: 400,
            inputFrames: DefaultNumFrames))
    {
    }

    /// <summary>
    /// Initializes a new instance of the VideoCLIP class.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="numFrames">Number of video frames per clip (default: 32). When the architecture declares a
    /// frame count (<see cref="NeuralNetworkArchitecture{T}.InputFrames"/> &gt; 0) that count is used, as for
    /// VideoMAE and TimeSformer; passing a different non-default value throws.</param>
    /// <param name="embeddingDim">Dimension of the shared embedding space.</param>
    /// <param name="textMaxLength">Maximum text sequence length.</param>
    /// <param name="vocabSize">Vocabulary size for text encoding.</param>
    /// <param name="temperature">Temperature for softmax scaling.</param>
    /// <param name="vocabPath">Optional path to CLIP vocabulary JSON file for production tokenization.</param>
    /// <param name="mergesPath">Optional path to CLIP BPE merges file for production tokenization.</param>
    /// <param name="options">Video and text encoder configuration.</param>
    /// <param name="optimizer">Optional optimizer. Defaults to Adam configured by <paramref name="options"/>.</param>
    /// <param name="lossFunction">Optional objective for generic embedding training. Defaults to mean squared error.</param>
    /// <remarks>
    /// <para>
    /// <b>For Production Use:</b> Provide vocabPath and mergesPath to use proper CLIP tokenization.
    /// Download these files from HuggingFace's openai/clip-vit-base-patch32 repository:
    /// - vocab.json: Token vocabulary mapping
    /// - merges.txt: BPE merge rules
    ///
    /// <b>For Testing:</b> Omit vocabPath and mergesPath to use a simple test tokenizer.
    /// </para>
    /// </remarks>
    public VideoCLIP(
        NeuralNetworkArchitecture<T> architecture,
        VideoCLIPVideoOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForRawScoreHead(architecture, new MeanSquaredErrorLoss<T>()))
    {
        _options = options ?? new VideoCLIPVideoOptions();
        _options.Validate();
        Options = _options;
        _height = architecture.InputHeight > 0 ? architecture.InputHeight : 224;
        _width = architecture.InputWidth > 0 ? architecture.InputWidth : 224;
        _channels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFrames = VideoClipFrameCount.Resolve(architecture, _options.NumFrames, DefaultNumFrames);
        _embeddingDim = _options.EmbeddingDim;
        _textMaxLength = _options.TextMaxLength;
        _vocabSize = _options.VocabSize;
        _temperature = _options.Temperature;
        Temperature = _options.Temperature;

        // Initialize tokenizer
        if (_options.VocabPath is not null && _options.MergesPath is not null &&
            !string.IsNullOrEmpty(_options.VocabPath) && !string.IsNullOrEmpty(_options.MergesPath))
        {
            // Use proper CLIP tokenization from pretrained files
            _tokenizer = ClipTokenizerFactory.FromPretrained(_options.VocabPath, _options.MergesPath);
        }
        else
        {
            // Use simple tokenizer for testing (will warn in logs)
            _tokenizer = ClipTokenizerFactory.CreateSimple();
        }
        _encodingOptions = ClipTokenizerFactory.GetDefaultEncodingOptions(_textMaxLength);

        _videoEncoder = [];
        _temporalTransformer = [];
        _textTransformerQKV = [];
        _textTransformerAttnProj = [];
        _textTransformerFFN1 = [];
        _textTransformerFFN2 = [];

        Guard.Positive(_options.NumSpatialBlocks, nameof(_options.NumSpatialBlocks));
        Guard.Positive(_options.NumTemporalBlocks, nameof(_options.NumTemporalBlocks));
        Guard.Positive(_options.NumTextBlocks, nameof(_options.NumTextBlocks));
        Guard.Positive(_options.LearningRate, nameof(_options.LearningRate));

        int effectiveHiddenDim = options is null ? _options.HiddenDim : _options.HiddenDimension;
        Guard.Positive(effectiveHiddenDim, nameof(_options.HiddenDim));
        if (effectiveHiddenDim % VideoCLIPVideoOptions.TextAttentionHeads != 0)
        {
            throw new ArgumentException(
                $"The hidden width ({effectiveHiddenDim}) must be a multiple of the text tower's " +
                $"{VideoCLIPVideoOptions.TextAttentionHeads} attention heads.", nameof(options));
        }
        _hiddenDim = effectiveHiddenDim;
        _textHiddenDim = effectiveHiddenDim;
        int numSpatialBlocks = _options.NumSpatialBlocks;
        int numTemporalBlocks = _options.NumTemporalBlocks;
        int numTextBlocks = _options.NumTextBlocks;

        // Check for user-provided custom layers
        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            var layers = LayerHelper<T>.CreateVideoCLIPLayers(
                channels: _channels, height: _height, width: _width,
                hiddenDim: effectiveHiddenDim, embeddingDim: _embeddingDim,
                numSpatialBlocks: numSpatialBlocks, numTemporalBlocks: numTemporalBlocks,
                numTextBlocks: numTextBlocks, numFrames: _numFrames, textMaxLength: _textMaxLength).ToList();
            Layers.AddRange(layers);
        }

        // Distribute layers to sub-lists for forward pass
        BindLayerViewsFromLayers();

        // Initialize embedding tables (not part of layer list)
        _tokenEmbeddingTable = new Tensor<T>([_vocabSize, effectiveHiddenDim]);
        InitializeEmbeddingTable(_tokenEmbeddingTable, _vocabSize, effectiveHiddenDim);
        _positionalEmbeddingTable = new Tensor<T>([_textMaxLength, effectiveHiddenDim]);
        InitializeEmbeddingTable(_positionalEmbeddingTable, _textMaxLength, effectiveHiddenDim);

        // Paper-faithful training configuration (Xu et al. 2021, arXiv:2109.14084, Training Details):
        // "Adam ... with betas of (0.9, 0.98), an initial learning rate of 5e-5, 1000 steps of
        // warm-up, and a polynomial decay learning rate schedule ... Gradients are clipped at 2.0."
        //
        // What was here instead: AdamW at 1e-4 with clipping at 1.0 and default betas (0.9, 0.999).
        // Four departures from the paper, and the learning rate was twice what VideoCLIP specifies,
        // which is what the more-data invariant caught -- an extra step on identical data raised the
        // loss from 0.6702 to 0.7258.
        //
        // Every value stays overridable: pass `optimizer` for a different optimizer entirely, or set
        // VideoCLIPVideoOptions.LearningRate / Beta1 / Beta2 / MaxGradientNorm / WarmupSteps /
        // TotalTrainingSteps / DecayPower.
        //
        // The schedule is warm-up followed by polynomial decay, stepped per batch because the paper
        // counts warm-up in optimizer STEPS, not epochs.
        int warmupSteps = Math.Max(0, _options.WarmupSteps);
        int decaySteps = Math.Max(1, _options.TotalTrainingSteps - warmupSteps);

        var trainingOptimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    Beta1 = _options.Beta1,
                    Beta2 = _options.Beta2,
                    EnableGradientClipping = true,
                    MaxGradientNorm = _options.MaxGradientNorm,
                    // "1000 steps of warm-up, and a polynomial decay learning rate schedule."
                    // Stepped per batch because the paper counts warm-up in optimizer STEPS, not epochs.
                    LearningRateScheduler = warmupSteps > 0
                        ? new SequentialLRScheduler(
                            new ILearningRateScheduler[]
                            {
                                new LinearWarmupScheduler(_options.LearningRate, warmupSteps),
                                new PolynomialLRScheduler(_options.LearningRate, decaySteps, _options.DecayPower)
                            },
                            new[] { warmupSteps })
                        : new PolynomialLRScheduler(_options.LearningRate, decaySteps, _options.DecayPower),
                    SchedulerStepMode = SchedulerStepMode.StepPerBatch
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(trainingOptimizer);
        else SetBaseTrainOptimizer(trainingOptimizer);
    }

    #endregion

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => base.TrainingOptimizer;

    #region Public Methods

    /// <summary>
    /// Encodes a video into an embedding vector.
    /// </summary>
    /// <param name="videoFrames">Input video [T, C, H, W] or [B, T, C, H, W].</param>
    /// <returns>Video embedding [EmbeddingDim] or [B, EmbeddingDim].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This converts a video into a numerical vector (embedding).
    /// Videos with similar content will have similar embeddings.
    /// </para>
    /// </remarks>
    public Tensor<T> EncodeVideo(Tensor<T> videoFrames)
    {
        bool hasBatch = videoFrames.Rank == 5;
        if (!hasBatch)
        {
            videoFrames = AddBatchDimension5D(videoFrames);
        }

        // Process each frame through spatial encoder
        var frameFeatures = ProcessFrames(videoFrames);

        // Apply temporal transformer
        var temporalFeatures = ApplyTemporalAttention(frameFeatures);

        // Global average pooling
        var pooled = GlobalAveragePool(temporalFeatures);

        // Project to embedding space
        var embedding = _videoProjection.Forward(pooled);
        int embeddingBatchSize = embedding.Shape[0];
        embedding = Engine.Reshape(
            embedding,
            [embeddingBatchSize, embedding.Length / embeddingBatchSize]);

        if (!hasBatch)
        {
            embedding = RemoveBatchDimension(embedding);
        }

        return embedding;
    }

    /// <summary>
    /// Encodes text into an embedding vector.
    /// </summary>
    /// <param name="tokenIds">Token IDs [SeqLen] or [B, SeqLen].</param>
    /// <returns>Text embedding [EmbeddingDim] or [B, EmbeddingDim].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This converts text (as token IDs) into a numerical vector.
    /// Text with similar meaning will have similar embeddings.
    /// </para>
    /// </remarks>
    public Tensor<T> EncodeText(Tensor<T> tokenIds) => EncodeText(tokenIds, null);

    /// <summary>
    /// <see cref="EncodeText(Tensor{T})"/> with each sample's count of real tokens; the positions after it are
    /// padding, excluded as attention keys and from the pooled mean. Null treats every supplied token as real.
    /// </summary>
    private Tensor<T> EncodeText(Tensor<T> tokenIds, int[]? validLengths)
    {
        bool hasBatch = tokenIds.Rank == 2;
        if (!hasBatch)
        {
            tokenIds = AddBatchDimension2D(tokenIds);
        }

        int batchSize = tokenIds.Shape[0];
        int seqLen = Math.Min(tokenIds.Shape[1], _textMaxLength);
        if (validLengths is not null && validLengths.Length != batchSize)
        {
            throw new ArgumentException(
                $"{validLengths.Length} token length(s) given for {batchSize} sample(s).", nameof(validLengths));
        }

        var lengths = new int[batchSize];
        for (int b = 0; b < batchSize; b++)
            lengths[b] = Math.Max(1, Math.Min(validLengths?[b] ?? seqLen, seqLen));

        // Truncate or zero-pad (the padding token) to the max length
        var kept = Engine.TensorNarrow(tokenIds, 1, 0, seqLen);
        var paddedTokens = seqLen == _textMaxLength
            ? kept
            : Engine.TensorConcatenate(new[] { kept, new Tensor<T>([batchSize, _textMaxLength - seqLen]) }, 1);

        // Token embedding lookup with positional embeddings (proper CLIP style)
        var features = LookupTokenEmbeddings(paddedTokens);

        // Text transformer blocks with Pre-LN architecture (following CLIP)
        int numLayers = _textTransformerQKV.Count;
        for (int layer = 0; layer < numLayers; layer++)
        {
            // Pre-LayerNorm
            var normed = TextLayerNorm(features);

            // Bidirectional multi-head self-attention over the real tokens (BERT, as VideoCLIP's text encoder)
            var attnOut = TextMultiHeadAttention(normed, layer, lengths);

            // Residual connection
            features = AddTensors(features, attnOut);

            // FFN with Pre-LN
            var ffnNormed = TextLayerNorm(features);
            var ffnOut = TextFFN(ffnNormed, layer);

            // Residual connection
            features = AddTensors(features, ffnOut);
        }

        // Final layer norm
        features = TextLayerNorm(features);

        // VideoCLIP average-pools the valid text-token states (Xu et al.,
        // EMNLP 2021, Eq. 3). It does not use CLIP's EOS-token pooling.
        var validFeatures = Engine.TensorSlice(
            features,
            [0, 0, 0, 0],
            [batchSize, features.Shape[1], features.Shape[2], seqLen]);
        var pooledText = Array.TrueForAll(lengths, length => length == seqLen)
            ? GlobalAveragePool(validFeatures)
            : MeanOverValidTokens(validFeatures, lengths);

        // Project to embedding space
        var embedding = _textProjection.Forward(pooledText);
        embedding = Engine.Reshape(
            embedding,
            [batchSize, embedding.Length / batchSize]);

        if (!hasBatch)
        {
            embedding = RemoveBatchDimension(embedding);
        }

        return embedding;
    }

    /// <summary>
    /// Computes similarity between video and text embeddings.
    /// </summary>
    /// <param name="videoEmbedding">Video embedding.</param>
    /// <param name="textEmbedding">Text embedding.</param>
    /// <returns>Similarity score (higher = more similar).</returns>
    public double ComputeSimilarity(Tensor<T> videoEmbedding, Tensor<T> textEmbedding)
    {
        return NumOps.ToDouble(VectorHelper.DotProduct(
            videoEmbedding.ToVector(), textEmbedding.ToVector()));
    }

    /// <summary>
    /// Performs zero-shot video classification.
    /// </summary>
    /// <param name="videoFrames">Input video frames.</param>
    /// <param name="classTexts">List of class descriptions (e.g., "a video of cooking").</param>
    /// <returns>Probability distribution over classes.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This classifies videos without any training on those specific categories.
    /// Simply provide text descriptions of each class (like "a video of someone running"),
    /// and the model will determine which description best matches the video.
    /// </para>
    /// </remarks>
    public List<(string ClassName, double Probability)> ZeroShotClassify(
        Tensor<T> videoFrames,
        List<string> classTexts)
    {
        // Encode video
        var videoEmbed = EncodeVideo(videoFrames);

        // Encode all class texts
        var textEmbeds = new List<Tensor<T>>();
        foreach (var text in classTexts)
        {
            var (tokenIds, length) = Tokenize(text);
            var textEmbed = EncodeText(tokenIds, [length]);
            textEmbeds.Add(textEmbed);
        }

        // Compute similarities
        var similarities = new List<double>();
        foreach (var textEmbed in textEmbeds)
        {
            double sim = ComputeSimilarity(videoEmbed, textEmbed);
            similarities.Add(sim);
        }

        // Apply softmax with temperature
        var probabilities = Softmax(similarities, Temperature);

        // Create result pairs
        var results = new List<(string, double)>();
        for (int i = 0; i < classTexts.Count; i++)
        {
            results.Add((classTexts[i], probabilities[i]));
        }

        return results.OrderByDescending(x => x.Item2).ToList();
    }

    /// <summary>
    /// Retrieves the most similar videos to a text query.
    /// </summary>
    /// <param name="query">Text query describing the desired video.</param>
    /// <param name="videoEmbeddings">Pre-computed video embeddings.</param>
    /// <param name="topK">Number of results to return.</param>
    /// <returns>List of (videoIndex, similarity) pairs, sorted by similarity.</returns>
    public List<(int VideoIndex, double Similarity)> TextToVideoRetrieval(
        string query,
        List<Tensor<T>> videoEmbeddings,
        int topK = 10)
    {
        var (tokenIds, length) = Tokenize(query);
        var queryEmbed = EncodeText(tokenIds, [length]);

        var results = new List<(int, double)>();
        for (int i = 0; i < videoEmbeddings.Count; i++)
        {
            double sim = ComputeSimilarity(videoEmbeddings[i], queryEmbed);
            results.Add((i, sim));
        }

        return results.OrderByDescending(x => x.Item2).Take(topK).ToList();
    }

    /// <summary>
    /// Retrieves the most similar text descriptions for a video.
    /// </summary>
    /// <param name="videoFrames">Input video frames.</param>
    /// <param name="candidateTexts">List of candidate text descriptions.</param>
    /// <param name="topK">Number of results to return.</param>
    /// <returns>List of (text, similarity) pairs, sorted by similarity.</returns>
    public List<(string Text, double Similarity)> VideoToTextRetrieval(
        Tensor<T> videoFrames,
        List<string> candidateTexts,
        int topK = 10)
    {
        var videoEmbed = EncodeVideo(videoFrames);

        var results = new List<(string, double)>();
        foreach (var text in candidateTexts)
        {
            var (tokenIds, length) = Tokenize(text);
            var textEmbed = EncodeText(tokenIds, [length]);
            double sim = ComputeSimilarity(videoEmbed, textEmbed);
            results.Add((text, sim));
        }

        return results.OrderByDescending(x => x.Item2).Take(topK).ToList();
    }

    /// <summary>
    /// Computes video-text similarity matrix for a batch.
    /// </summary>
    /// <param name="videoFramesBatch">Batch of videos [B, T, C, H, W].</param>
    /// <param name="textsBatch">Batch of text token IDs [B, SeqLen].</param>
    /// <returns>Similarity matrix [B, B] where (i,j) is similarity between video i and text j.</returns>
    public Tensor<T> ComputeSimilarityMatrix(
        List<Tensor<T>> videoFramesBatch,
        List<Tensor<T>> textsBatch)
    {
        int batchSize = videoFramesBatch.Count;

        // Encode all videos
        var videoEmbeds = new List<Tensor<T>>();
        foreach (var video in videoFramesBatch)
        {
            videoEmbeds.Add(EncodeVideo(video));
        }

        // Encode all texts
        var textEmbeds = new List<Tensor<T>>();
        foreach (var text in textsBatch)
        {
            textEmbeds.Add(EncodeText(text));
        }

        // Compute similarity matrix: (i, j) = <video_i, text_j> / temperature
        if (batchSize == 0)
        {
            return new Tensor<T>([0, 0]);
        }

        Tensor<T> Rows(List<Tensor<T>> embeddings) => Engine.TensorStack(
            embeddings.Select(e => Engine.Reshape(e, [e.Length])).ToArray(), 0);
        var similarity = Engine.TensorMatMul(Rows(videoEmbeds), Engine.TensorTranspose(Rows(textEmbeds)));
        return Engine.TensorMultiplyScalar(similarity, NumOps.FromDouble(1.0 / Temperature));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Default: encode video
        return EncodeVideo(input);
    }

    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // VideoCLIP's published Layers collection contains the components of
        // several branches, not one flat sequential graph. Training must use
        // the same video path as inference so the loss sees the projected
        // embedding rather than an intermediate convolutional feature map.
        return EncodeVideo(input);
    }

    #endregion

    #region Private Methods

    private Tensor<T> ProcessFrames(Tensor<T> videoFrames)
    {
        int batchSize = videoFrames.Shape[0];
        int numFrames = videoFrames.Shape[1];
        int channels = videoFrames.Shape[2];
        int height = videoFrames.Shape[3];
        int width = videoFrames.Shape[4];


        // Process each frame
        var allFrameFeatures = new List<Tensor<T>>();

        for (int t = 0; t < numFrames; t++)
        {
            // Extract frame
            var frame = Engine.Reshape(Engine.TensorNarrow(videoFrames, 1, t, 1), [batchSize, channels, height, width]);

            // Apply spatial encoder
            var features = frame;
            foreach (var layer in _videoEncoder)
            {
                features = layer.Forward(features);
                features = ApplyGELU(features);
            }

            // This native implementation constructs its spatial encoder locally and exposes those
            // weights through the framework parameter surface. It is therefore end-to-end
            // trainable, not a wrapper around an externally pretrained frozen backbone. Detaching
            // here made the published convolution weights affect the numeric loss while their tape
            // gradients stayed exactly zero.

            allFrameFeatures.Add(features);
        }

        if (allFrameFeatures.Count == 0)
            throw new ArgumentException("A video must contain at least one frame.", nameof(videoFrames));

        // Flatten each encoder patch grid while preserving its real channel
        // count. In particular, smoke-sized/custom encoders need not use the
        // paper-scale width of 768. Keeping the reshape and concatenation on
        // the engine also preserves the training tape through this layout
        // transformation.
        var firstFeatures = allFrameFeatures[0];
        if (firstFeatures.Rank != 4 || firstFeatures.Shape[0] != batchSize)
        {
            throw new InvalidOperationException(
                "The VideoCLIP spatial encoder must produce [batch, channels, height, width] features.");
        }

        int hiddenDim = firstFeatures.Shape[1];
        int spatialDim = firstFeatures.Length / (batchSize * hiddenDim);
        var temporalSlices = new Tensor<T>[numFrames];

        for (int t = 0; t < numFrames; t++)
        {
            var features = allFrameFeatures[t];
            if (features.Rank != 4 || features.Shape[0] != batchSize ||
                features.Shape[1] != hiddenDim || features.Length != firstFeatures.Length)
            {
                throw new InvalidOperationException(
                    "All VideoCLIP frames must produce the same spatial feature shape.");
            }

            temporalSlices[t] = Engine.Reshape(
                features, [batchSize, hiddenDim, 1, spatialDim]);
        }

        return Engine.TensorConcatenate(temporalSlices, axis: 2);
    }

    private Tensor<T> ApplyTemporalAttention(Tensor<T> features)
    {
        int batchSize = features.Shape[0];
        int channels = features.Shape[1];
        int numFrames = features.Shape[2];
        int spatialDim = features.Shape[3];

        // Fold batch and spatial positions together so each patch has a
        // temporal sequence [T], while retaining the computation graph.
        var reshaped = Engine.Reshape(
            Engine.TensorPermute(features, [0, 3, 1, 2]),
            [batchSize * spatialDim, channels, 1, numFrames]);

        // Apply temporal transformer
        var attended = reshaped;
        foreach (var layer in _temporalTransformer)
        {
            attended = layer.Forward(attended);
            attended = ApplyGELU(attended);
        }

        // The temporal encoder treats each spatial location as an independent
        // sequence by folding B and S together. Restore the original layout
        // before pooling; otherwise S is mistaken for the batch dimension and
        // an unbatched clip produces S embeddings instead of one embedding.
        return Engine.TensorPermute(
            Engine.Reshape(attended, [batchSize, spatialDim, channels, numFrames]),
            [0, 2, 3, 1]);
    }

    private Tensor<T> GlobalAveragePool(Tensor<T> input)
    {
        return Engine.ReduceMean(input, [2, 3], keepDims: true);
    }

    private List<double> Softmax(List<double> values, double temperature)
    {
        var scaled = values.Select(v => v / temperature).ToList();
        double maxVal = scaled.Max();

        var exps = scaled.Select(v => Math.Exp(v - maxVal)).ToList();
        double sum = exps.Sum();

        return exps.Select(e => e / sum).ToList();
    }

    /// <summary>
    /// Tokenizes text using the CLIP BPE tokenizer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Uses proper BPE tokenization with the CLIP vocabulary.
    /// The tokenizer handles:
    /// - Subword segmentation using BPE merges
    /// - Special token insertion (BOS/EOS)
    /// - Padding to max length
    /// - Truncation for long texts
    /// </para>
    /// </remarks>
    private (Tensor<T> Ids, int Length) Tokenize(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer is not initialized.");

        // Encode text using the BPE tokenizer
        var encoded = _tokenizer.Encode(text, _encodingOptions);
        var tokenIds = encoded.TokenIds;

        // Convert to tensor, truncated or padded with the padding token 0
        var ids = new int[_textMaxLength];
        // The encoder pads TokenIds to MaxLength; the attention mask marks the real tokens, so pooling and key
        // masking cover those alone.
        int count = Math.Min(Math.Min(encoded.AttentionMask.Sum(), tokenIds.Count), _textMaxLength);
        for (int i = 0; i < count; i++)
        {
            ids[i] = tokenIds[i];
        }

        return (new Tensor<int>(ids, [_textMaxLength]).Cast<T>(), count);
    }

    /// <summary>
    /// Mean of <paramref name="features"/> <c>[B, C, H, S]</c> over each sample's first <paramref name="lengths"/>
    /// positions, as <c>[B, C, 1, 1]</c> (the shape <c>GlobalAveragePool</c> gives).
    /// </summary>
    private Tensor<T> MeanOverValidTokens(Tensor<T> features, int[] lengths)
    {
        int batchSize = features.Shape[0], rows = features.Shape[2], seqLen = features.Shape[3];
        var mask = new int[batchSize * seqLen];
        var inverseCounts = new double[batchSize];
        for (int b = 0; b < batchSize; b++)
        {
            for (int j = 0; j < lengths[b]; j++) mask[(b * seqLen) + j] = 1;
            inverseCounts[b] = 1.0 / ((double)lengths[b] * rows);
        }

        var masked = Engine.TensorMultiply(features, Engine.TensorBroadcastTo(
            new Tensor<int>(mask, [batchSize, 1, 1, seqLen]).Cast<T>(), features._shape));
        var sums = Engine.ReduceSum(masked, [2, 3], true);
        return Engine.TensorMultiply(sums, Engine.TensorBroadcastTo(
            new Tensor<double>(inverseCounts, [batchSize, 1, 1, 1]).Cast<T>(), sums._shape));
    }

    private Tensor<T> ApplyGELU(Tensor<T> input)
    {
        return Engine.GELU(input);
    }

    /// <summary>
    /// Initializes an embedding table with Xavier/Glorot uniform initialization.
    /// </summary>
    private void InitializeEmbeddingTable(Tensor<T> table, int numEmbeddings, int embeddingDim)
    {
        var random = ModelRandom;

        // Xavier/Glorot uniform: range = sqrt(6 / (fan_in + fan_out))
        // For embeddings: fan_in = 1, fan_out = embeddingDim
        double limit = Math.Sqrt(6.0 / (1 + embeddingDim));

        // One uniform draw per entry in row-major order, mapped to [-limit, limit)
        var draws = new double[numEmbeddings * embeddingDim];
        for (int i = 0; i < draws.Length; i++)
        {
            draws[i] = (random.NextDouble() * 2 - 1) * limit;
        }

        new Tensor<double>(draws, [draws.Length]).Cast<T>().Data.Span.CopyTo(table.Data.Span);
    }

    /// <summary>
    /// Performs embedding lookup from the token embedding table.
    /// </summary>
    /// <param name="tokenIds">Input token IDs [batch, seq_len].</param>
    /// <returns>Embedded tokens [batch, hidden_dim, 1, seq_len].</returns>
    private Tensor<T> LookupTokenEmbeddings(Tensor<T> tokenIds)
    {
        int batchSize = tokenIds.Shape[0];
        int seqLen = tokenIds.Shape.Length > 1 ? tokenIds.Shape[1] : _textMaxLength;

        // Token ids clamped to the vocabulary, then token embedding + positional embedding per position
        var ids = TensorCopyHelper.CastLogical<T, int>(Engine.TensorClamp(
            Engine.Reshape(Engine.TensorNarrow(Engine.Reshape(tokenIds, [batchSize, tokenIds.Length / batchSize]), 1, 0, seqLen), [batchSize * seqLen]),
            NumOps.Zero, NumOps.FromDouble(_vocabSize - 1)));
        var tokens = Engine.TensorIndexSelect(_tokenEmbeddingTable, ids, 0);                      // [B*S, D]
        var positions = Engine.TensorNarrow(_positionalEmbeddingTable, 0, 0, seqLen);            // [S, D]
        var embedded = Engine.TensorAdd(
            Engine.Reshape(tokens, [batchSize, seqLen, _textHiddenDim]),
            Engine.TensorBroadcastTo(Engine.Reshape(positions, [1, seqLen, _textHiddenDim]), [batchSize, seqLen, _textHiddenDim]));
        return Engine.Reshape(Engine.TensorPermute(embedded, [0, 2, 1]), [batchSize, _textHiddenDim, 1, seqLen]);
    }

    /// <summary>
    /// Text transformer multi-head self-attention: bidirectional, as in VideoCLIP's BERT text encoder (Xu et al.,
    /// EMNLP 2021, Sec. 3.1), with the padding positions at and after <paramref name="validLength"/> excluded as keys
    /// (BERT's attention mask).
    /// </summary>
    /// <remarks>
    /// This used to apply CLIP's causal mask, so a token never saw the tokens after it; VideoCLIP's text tower is a
    /// BERT encoder that attends in both directions.
    /// </remarks>
    internal Tensor<T> TextMultiHeadAttention(Tensor<T> input, int layerIdx, int validLength)
    {
        var lengths = new int[input.Shape[0]];
        for (int b = 0; b < lengths.Length; b++) lengths[b] = validLength;
        return TextMultiHeadAttention(input, layerIdx, lengths);
    }

    /// <summary>
    /// <see cref="TextMultiHeadAttention(Tensor{T}, int, int)"/> with one count of real tokens per sample.
    /// </summary>
    private Tensor<T> TextMultiHeadAttention(Tensor<T> input, int layerIdx, int[] validLengths)
    {
        int batchSize = input.Shape[0];
        int channels = input.Shape[1];
        int seqLen = input.Shape[3];
        int numHeads = VideoCLIPVideoOptions.TextAttentionHeads;
        int headDim = channels / numHeads;
        double scale = 1.0 / Math.Sqrt(headDim);

        // Compute QKV projections
        var qkv = _textTransformerQKV[layerIdx].Forward(input);

        // Split into Q, K, V: [B, C, S] each
        Tensor<T> Part(int index) => Engine.Reshape(
            Engine.TensorNarrow(qkv, 1, index * channels, channels), [batchSize, channels, seqLen]);

        // Heads [B * heads, headDim, S] over the first heads x headDim channels
        int headed = numHeads * headDim;
        Tensor<T> Heads(Tensor<T> part) => Engine.Reshape(
            Engine.TensorNarrow(part, 1, 0, headed), [batchSize * numHeads, headDim, seqLen]);
        var query = Heads(Part(0));
        var key = Heads(Part(1));
        var value = Heads(Part(2));

        // Every query attends to every real token; padding keys are set to -1e9 before the softmax
        var scores = Engine.TensorMultiplyScalar(
            Engine.BatchMatMul(Engine.TensorPermute(query, [0, 2, 1]), key), NumOps.FromDouble(scale));
        // One mask per sample: the heads of sample b are rows [b * heads, (b + 1) * heads) of the scores
        var padding = new int[batchSize * seqLen];
        bool anyPadding = false;
        for (int b = 0; b < batchSize; b++)
        {
            int valid = Math.Max(1, Math.Min(validLengths[b], seqLen));
            for (int j = valid; j < seqLen; j++)
            {
                padding[(b * seqLen) + j] = 1;
                anyPadding = true;
            }
        }

        if (anyPadding)
        {
            var paddingKeys = Engine.Reshape(
                Engine.TensorBroadcastTo(
                    new Tensor<int>(padding, [batchSize, 1, 1, seqLen]).Cast<T>(), [batchSize, numHeads, seqLen, seqLen]),
                [batchSize * numHeads, seqLen, seqLen]);
            scores = Engine.TensorWhere(paddingKeys, Tensor<T>.CreateDefault(scores._shape, NumOps.FromDouble(-1e9)), scores);
        }

        var probabilities = Engine.TensorSoftmax(scores, 2);

        // Weighted sum of values: out[d, i] = sum_j p[i, j] v[d, j]
        var attended = Engine.Reshape(
            Engine.BatchMatMul(value, Engine.TensorPermute(probabilities, [0, 2, 1])), [batchSize, headed, seqLen]);
        if (headed < channels)
        {
            attended = Engine.TensorConcatenate(new[] { attended, new Tensor<T>([batchSize, channels - headed, seqLen]) }, 1);
        }

        var output = Engine.Reshape(attended, [batchSize, channels, 1, seqLen]);

        // Output projection
        return _textTransformerAttnProj[layerIdx].Forward(output);
    }

    /// <summary>
    /// Text transformer feed-forward network with quick GELU activation.
    /// </summary>
    private Tensor<T> TextFFN(Tensor<T> input, int layerIdx)
    {
        // Expand: hidden_dim -> 4 * hidden_dim
        var expanded = _textTransformerFFN1[layerIdx].Forward(input);
        // Quick GELU (following CLIP implementation)
        expanded = ApplyQuickGELU(expanded);
        // Contract: 4 * hidden_dim -> hidden_dim
        return _textTransformerFFN2[layerIdx].Forward(expanded);
    }

    /// <summary>
    /// Quick GELU approximation as used in OpenAI CLIP.
    /// </summary>
    private Tensor<T> ApplyQuickGELU(Tensor<T> input)
    {
        // x * sigmoid(1.702 x), recorded on the tape (the element transform it replaces was not)
        return Engine.TensorMultiply(input, Engine.TensorSigmoid(Engine.TensorMultiplyScalar(input, NumOps.FromDouble(1.702))));
    }

    /// <summary>
    /// Layer normalization for text transformer.
    /// </summary>
    private Tensor<T> TextLayerNorm(Tensor<T> input)
    {
        int batchSize = input.Shape[0];
        int channels = input.Shape[1];
        int seqLen = input.Shape[3];
        // Normalize each position over the channels with the biased variance and eps = 1e-5. The deviations are
        // scaled by their peak before squaring so the variance cannot overflow T.
        int[] channelAxis = [1];
        var centered = Engine.TensorSubtract(
            input, Engine.TensorBroadcastTo(Engine.ReduceMean(input, channelAxis, true), input._shape));
        var peak = Engine.ReduceMax(Engine.TensorAbs(centered), channelAxis, true);
        // The whole calculation stays in scaled units, x/s over sqrt(var/s^2 + eps/s^2), with s = max(peak, 1):
        // squaring the peak itself overflows a float for a peak near 1e20 even where the variance is representable.
        var scale = Engine.TensorWhere(
            Engine.TensorGreaterThan(peak, NumOps.One), peak, Engine.TensorOnesLike(peak));
        var unit = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(scale, input._shape));
        var inverseScale = Engine.TensorReciprocal(scale);
        var scaledEpsilon = Engine.TensorMultiplyScalar(
            Engine.TensorMultiply(inverseScale, inverseScale), NumOps.FromDouble(1e-5));
        var std = Engine.TensorSqrt(Engine.TensorAdd(
            Engine.ReduceMean(Engine.TensorMultiply(unit, unit), channelAxis, true), scaledEpsilon));
        return Engine.TensorDivide(unit, Engine.TensorBroadcastTo(std, input._shape));
    }

    /// <summary>
    /// Element-wise tensor addition for residual connections.
    /// </summary>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorAdd(a, b);
    }

    // A reshape through the engine: a copy made outside it is a constant to compiled training, which then trains every
    // later step on the first clip.
    private Tensor<T> AddBatchDimension5D(Tensor<T> tensor)
        => Engine.Reshape(tensor, [1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2], tensor.Shape[3]]);

    private Tensor<T> AddBatchDimension2D(Tensor<T> tensor)
        => Engine.Reshape(tensor, [1, tensor.Shape[0]]);

    private Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
    {
        if (tensor.Shape[0] != 1)
        {
            throw new InvalidOperationException(
                $"Cannot remove a non-singleton batch dimension of size {tensor.Shape[0]}.");
        }

        int[] newShape = new int[tensor.Shape.Length - 1];
        for (int i = 0; i < newShape.Length; i++)
        {
            newShape[i] = tensor.Shape[i + 1];
        }

        return Engine.Reshape(tensor, newShape);
    }

    #endregion

    #region Abstract Implementation

    /// <summary>
    /// The shape the lazy layers are resolved from ahead of the first forward: ONE frame,
    /// <c>[1, C, H, W]</c>.
    /// </summary>
    /// <remarks>
    /// The layer stack runs per frame (the spatial encoder consumes frames, not clips), so the
    /// architecture-driven lazy-shape walk must start from a frame. It used to get exactly that by
    /// accident: the default architecture declared a single <c>[3, 224, 224]</c> frame. Now that it declares
    /// the clip Predict takes, <c>[Frames, C, H, W]</c>, the base walk would start from a rank-5 tensor the
    /// first convolution rejects, leave the stack unresolved until the first forward, and under-report
    /// <c>ParameterCount</c> until then (38.0M instead of 211.1M for the default model) - the count that
    /// memory decisions such as weight streaming are gated on.
    /// </remarks>
    protected override int[]? TryGetArchitectureInputShape()
    {
        if (Architecture.IsLayerOnly)
        {
            return base.TryGetArchitectureInputShape();
        }

        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        int height = Architecture.InputHeight > 0 ? Architecture.InputHeight : 224;
        int width = Architecture.InputWidth > 0 ? Architecture.InputWidth : 224;
        return [1, channels, height, width];
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        ClearLayers();

        foreach (var layer in _videoEncoder) Layers.Add(layer);
        foreach (var layer in _temporalTransformer) Layers.Add(layer);
        Layers.Add(_videoProjection);
        foreach (var layer in _textTransformerQKV) Layers.Add(layer);
        foreach (var layer in _textTransformerAttnProj) Layers.Add(layer);
        foreach (var layer in _textTransformerFFN1) Layers.Add(layer);
        foreach (var layer in _textTransformerFFN2) Layers.Add(layer);
        Layers.Add(_textProjection);
        Layers.Add(_logitScale);
    }

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "VideoCLIP" },
            { "Description", "Video-Text Understanding and Retrieval Model" },
            { "InputHeight", _height },
            { "InputWidth", _width },
            { "NumFrames", _numFrames },
            { "EmbeddingDim", _embeddingDim },
            { "TextMaxLength", _textMaxLength },
            { "Temperature", _temperature },
            { "NumLayers", Layers.Count }
        };

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    /// <summary>
    /// (Re)binds the per-stage layer views to the current contents of <c>Layers</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <c>Layers</c> is the single ownership graph; <c>_videoEncoder</c>, <c>_temporalTransformer</c>,
    /// <c>_videoProjection</c>, the four text-transformer lists, <c>_textProjection</c> and
    /// <c>_logitScale</c> are ordered views into it that the explicit forward walks. The constructor
    /// calls this after populating <c>Layers</c>; <see cref="DeserializeNetworkSpecificData"/> calls
    /// it again because the base deserializer REPLACES every entry in <c>Layers</c> with a restored
    /// instance, which orphans any view still bound to the constructor's layers.
    /// </para>
    /// <para>
    /// Idempotent, so the copy-on-write clone path — which calls
    /// <c>DeserializeNetworkSpecificData</c> without replacing <c>Layers</c> — simply re-binds each
    /// view to the object it already referenced.
    /// </para>
    /// <para>
    /// Same contract <c>MusicSourceSeparator.TryBindDemucsTopologyFromLayers</c> maintains for its
    /// Demucs encoder/decoder views, and the reason it exists there too.
    /// </para>
    /// </remarks>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(_videoProjection), nameof(_textProjection), nameof(_logitScale))]
    private void BindLayerViewsFromLayers()
    {
        _videoEncoder.Clear();
        _temporalTransformer.Clear();
        _textTransformerQKV.Clear();
        _textTransformerAttnProj.Clear();
        _textTransformerFFN1.Clear();
        _textTransformerFFN2.Clear();

        int idx = 0;
        // Video encoder: 1 patch embed + NumSpatialBlocks * 2
        int videoEncoderCount = 1 + _options.NumSpatialBlocks * 2;
        for (int i = 0; i < videoEncoderCount; i++)
            _videoEncoder.Add((ConvolutionalLayer<T>)Layers[idx++]);

        // Temporal transformer
        for (int i = 0; i < _options.NumTemporalBlocks; i++)
            _temporalTransformer.Add((ConvolutionalLayer<T>)Layers[idx++]);

        // Video projection
        _videoProjection = (ConvolutionalLayer<T>)Layers[idx++];

        // Text transformer: 4 layers per block (QKV, AttnProj, FFN1, FFN2)
        for (int i = 0; i < _options.NumTextBlocks; i++)
        {
            _textTransformerQKV.Add((ConvolutionalLayer<T>)Layers[idx++]);
            _textTransformerAttnProj.Add((ConvolutionalLayer<T>)Layers[idx++]);
            _textTransformerFFN1.Add((ConvolutionalLayer<T>)Layers[idx++]);
            _textTransformerFFN2.Add((ConvolutionalLayer<T>)Layers[idx++]);
        }

        // Text projection
        _textProjection = (ConvolutionalLayer<T>)Layers[idx++];

        // Logit scale
        _logitScale = (ConvolutionalLayer<T>)Layers[idx++];
    }

    #endregion
}
