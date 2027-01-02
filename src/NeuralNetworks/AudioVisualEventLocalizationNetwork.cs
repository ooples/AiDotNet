using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Diffusion.Audio;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Neural network for audio-visual event localization - identifying WHEN and WHERE events occur
/// in video by jointly analyzing audio and visual streams with precise temporal boundaries.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// This network jointly analyzes audio and visual streams to identify when and where events
/// occur in video, producing precise temporal boundaries for detected events.
/// </para>
/// <para><b>For Beginners:</b> This model watches and listens to video simultaneously to find
/// specific events. For example, in a concert video it can identify:
/// - WHEN the guitar solo starts and ends (temporal localization)
/// - WHERE on screen the guitar player is (spatial localization)
///
/// It works by processing audio and video frames in parallel, then using cross-modal
/// attention to find moments where what's heard matches what's seen. This is useful for
/// video surveillance, sports analysis, and content moderation.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.ObjectDetection,
///     inputSize: 512,
///     outputSize: 128);
///
/// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 512);
/// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 128);
///
/// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(new AudioVisualEventLocalizationNetwork&lt;float&gt;(architecture))
///     .Build(trainX, trainY);
///
/// var inputTensor = Tensor&lt;float&gt;.CreateRandom(1, 512);
/// Tensor&lt;float&gt; detections = result.Predict(inputTensor);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Audio)]
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Audio-Visual Event Localization in Unconstrained Videos", "https://arxiv.org/abs/1803.08842")]
public partial class AudioVisualEventLocalizationNetwork<T> : MultimodalModelLayoutBase<T>, IAudioVisualEventLocalizationModel<T>
{
    private readonly AudioVisualEventLocalizationOptions _options;

    #region Constants

    private const int DEFAULT_EMBEDDING_DIM = 512;
    private const double DEFAULT_TEMPORAL_RESOLUTION = 0.1; // 100ms resolution
    private const int DEFAULT_NUM_CATEGORIES = 100;

    /// <summary>
    /// Number of patches each video frame is split into before the visual encoder sees it.
    /// </summary>
    /// <remarks>
    /// The visual encoder is an attention stack, and attention needs a sequence to attend over. A
    /// single flattened frame is one vector with nothing to compare against; splitting it into
    /// patches gives the encoder the tokens it needs, exactly as in Dosovitskiy et al. (2021),
    /// "An Image Is Worth 16x16 Words". Sixteen patches of 48 values preserves the 768-value budget
    /// the visual input projection was already built for.
    /// </remarks>
    private const int VISUAL_PATCH_COUNT = 16;

    /// <summary>
    /// Number of values in each visual patch. <see cref="VISUAL_PATCH_COUNT"/> times this is 768.
    /// </summary>
    private const int VISUAL_PATCH_DIMENSION = 48;

    #endregion

    #region Fields

    private readonly INumericOperations<T> _numOps;
    private readonly int _embeddingDimension;
    private readonly double _temporalResolution;
    private readonly int _numEncoderLayers;
    private readonly IReadOnlyList<string> _supportedCategories;
    private readonly Random _random;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;

    // Audio front-end. The mel transform holds no trainable parameters (its filterbank is fixed),
    // so it is NOT part of Layers; the VGGish embedding IS trainable and is registered there.
    private readonly VGGishLogMelSpectrogram<T> _audioFrontEnd;
    private readonly int _audioEmbeddingFullyConnectedWidth;
    private readonly int _audioEmbeddingSize;
    private VGGishAudioEmbedding<T> _audioEmbedding;

    // Audio encoder
    private DenseLayer<T> _audioInputProjection;
    private MultiHeadAttentionLayer<T>[] _audioEncoderLayers;
    private DenseLayer<T> _audioOutputProjection;

    // Visual encoder
    private DenseLayer<T> _visualInputProjection;
    private MultiHeadAttentionLayer<T>[] _visualEncoderLayers;
    private DenseLayer<T> _visualOutputProjection;

    // Temporal modeling
    private MultiHeadAttentionLayer<T>[] _temporalAttentionLayers;
    private DenseLayer<T> _temporalProposalHead;

    // Cross-modal fusion for event detection
    private MultiHeadAttentionLayer<T>[] _crossModalAttentionLayers;

    // Task-specific heads
    private DenseLayer<T> _eventClassificationHead;
    private DenseLayer<T> _temporalBoundaryHead;
    private DenseLayer<T> _spatialLocalizationHead;
    private DenseLayer<T> _anomalyDetectionHead;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public double TemporalResolution => _temporalResolution;

    /// <inheritdoc/>
    public IReadOnlyList<string> SupportedEventCategories => _supportedCategories;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public AudioVisualEventLocalizationNetwork()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.BinaryClassification,
            inputSize: 512,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Initializes a new instance of the AudioVisualEventLocalizationNetwork.
    /// </summary>
    public AudioVisualEventLocalizationNetwork(
        NeuralNetworkArchitecture<T> architecture,
        AudioVisualEventLocalizationOptions? options = null,
        IEnumerable<string>? eventCategories = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        int? seed = null)
        : base(architecture, lossFunction ?? new CrossEntropyWithLogitsLoss<T>(), 1.0)
    {
        _options = options ?? new AudioVisualEventLocalizationOptions();
        _options.Validate();
        Options = _options;

        _numOps = MathHelper.GetNumericOperations<T>();
        _embeddingDimension = _options.EmbeddingDimension;
        _temporalResolution = _options.TemporalResolution;
        _numEncoderLayers = _options.NumEncoderLayers;
        // Published VGGish widths by default. Exposed because the published network is ~67M
        // parameters, which is right for fidelity and wrong for a fixture; a caller can shrink it
        // without a second implementation existing.
        _audioEmbeddingFullyConnectedWidth = _options.AudioEmbeddingFullyConnectedWidth;
        _audioEmbeddingSize = _options.AudioEmbeddingSize;
        _random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSeededRandom(42);
        _lossFunction = lossFunction ?? new CrossEntropyWithLogitsLoss<T>();
        // Built with the rate this model publishes. Bare, the optimizer would use Adam's own
        // default and LearningRate would be configuration nothing reads -- #2090's defect form (5).
        _optimizer = optimizer ?? new Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });

        // Default event categories
        _supportedCategories = (eventCategories?.ToList() ?? GetDefaultEventCategories()).AsReadOnly();

        // Real log-mel at the geometry VGGish was defined against. Previously this model computed
        // its own "spectrogram" -- the waveform chopped into 128 chunks with each chunk's RMS energy
        // -- which had no FFT, no mel filterbank, no log, and, fatally, no time axis: it returned a
        // single rank-1 vector, so the attention encoder below had no sequence to attend over and
        // MultiHeadAttentionLayer rejected it outright.
        // VGGish's own recipe (unpadded frames, 512-point FFT magnitude, HTK mel matrix), not the librosa-style
        // MelSpectrogram, which on these settings took the power of centered 400-point frames.
        _audioFrontEnd = new VGGishLogMelSpectrogram<T>();

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    [System.Diagnostics.CodeAnalysis.MemberNotNull(
        nameof(_audioEmbedding),
        nameof(_audioInputProjection), nameof(_audioEncoderLayers), nameof(_audioOutputProjection),
        nameof(_visualInputProjection), nameof(_visualEncoderLayers), nameof(_visualOutputProjection),
        nameof(_temporalAttentionLayers), nameof(_temporalProposalHead),
        nameof(_crossModalAttentionLayers),
        nameof(_eventClassificationHead), nameof(_temporalBoundaryHead),
        nameof(_spatialLocalizationHead), nameof(_anomalyDetectionHead))]
    protected override void InitializeLayers()
    {
        Layers.Clear();

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateAudioVisualEventLocalizationLayers(
                inputSize: Architecture.InputSize,
                embeddingDimension: _embeddingDimension,
                numEncoderLayers: _numEncoderLayers,
                numCategories: _supportedCategories.Count,
                audioEmbeddingFullyConnectedWidth: _audioEmbeddingFullyConnectedWidth,
                audioEmbeddingSize: _audioEmbeddingSize));
        }

        // Distribute layers to internal fields
        int idx = 0;

        // Audio encoder: input projection + attention × numEncoderLayers + output projection
        _audioInputProjection = (DenseLayer<T>)Layers[idx++];
        _audioEncoderLayers = new MultiHeadAttentionLayer<T>[_numEncoderLayers];
        for (int i = 0; i < _numEncoderLayers; i++)
            _audioEncoderLayers[i] = (MultiHeadAttentionLayer<T>)Layers[idx++];
        _audioOutputProjection = (DenseLayer<T>)Layers[idx++];

        // Visual encoder: input projection + attention × numEncoderLayers + output projection
        _visualInputProjection = (DenseLayer<T>)Layers[idx++];
        _visualEncoderLayers = new MultiHeadAttentionLayer<T>[_numEncoderLayers];
        for (int i = 0; i < _numEncoderLayers; i++)
            _visualEncoderLayers[i] = (MultiHeadAttentionLayer<T>)Layers[idx++];
        _visualOutputProjection = (DenseLayer<T>)Layers[idx++];

        // Temporal modeling: 4 attention layers + proposal head
        _temporalAttentionLayers = new MultiHeadAttentionLayer<T>[4];
        for (int i = 0; i < 4; i++)
            _temporalAttentionLayers[i] = (MultiHeadAttentionLayer<T>)Layers[idx++];
        _temporalProposalHead = (DenseLayer<T>)Layers[idx++];

        // Cross-modal fusion: 4 attention layers
        _crossModalAttentionLayers = new MultiHeadAttentionLayer<T>[4];
        for (int i = 0; i < 4; i++)
            _crossModalAttentionLayers[i] = (MultiHeadAttentionLayer<T>)Layers[idx++];

        // Task-specific heads
        _eventClassificationHead = (DenseLayer<T>)Layers[idx++];
        _temporalBoundaryHead = (DenseLayer<T>)Layers[idx++];
        _spatialLocalizationHead = (DenseLayer<T>)Layers[idx++];
        _anomalyDetectionHead = (DenseLayer<T>)Layers[idx++];

        // Appended LAST on purpose: every index above keeps the position it had before the audio
        // front-end existed, so this addition cannot shift the existing [idx++] contract.
        // This claim reads idx without advancing it, since nothing below consumes another layer.
        // Anything appended after this one must restore the increment here first.
        _audioEmbedding = (VGGishAudioEmbedding<T>)Layers[idx];
    }

    private static List<string> GetDefaultEventCategories()
    {
        return new List<string>
        {
            "speech", "music", "applause", "laughter", "crying", "shouting",
            "dog_bark", "cat_meow", "bird_chirp", "car_horn", "siren",
            "door_slam", "glass_break", "explosion", "gunshot", "thunder",
            "rain", "wind", "footsteps", "typing", "phone_ring",
            "cooking", "eating", "drinking", "coughing", "sneezing",
            "engine_start", "engine_idle", "tire_screech", "crash",
            "sports_crowd", "whistle", "ball_bounce", "ball_kick",
            "unknown"
        };
    }

    #endregion

    #region Audio/Visual Encoding

    /// <summary>
    /// Runs the audio branch and returns the pooled embedding as a TENSOR, keeping every step on the
    /// autodiff tape.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This exists because <see cref="EncodeAudio"/> returns <c>Vector&lt;T&gt;</c>, and a
    /// Tensor -> Vector -> Tensor round-trip severs the tape: the conversion copies values out of the
    /// graph, so no gradient reaches the audio encoder, the VGGish embedding, or anything before
    /// them. Training then reports "no parameters changed" while the forward pass keeps producing
    /// plausible numbers -- a silent failure, which is why the training path uses this method and
    /// <see cref="EncodeAudio"/> is left for the inference callers that genuinely want a vector.
    /// </para>
    /// </remarks>
    private Tensor<T> EncodeAudioTensor(Tensor<T> audioWaveform)
    {
        var segmentEmbeddings = ComputeAudioSegmentEmbeddings(audioWaveform);
        var projected = _audioInputProjection.Forward(segmentEmbeddings);

        var encoded = projected;
        foreach (var layer in _audioEncoderLayers)
        {
            encoded = layer.Forward(encoded);
        }

        var output = _audioOutputProjection.Forward(encoded);
        return MeanOverSegments(output);
    }

    /// <summary>
    /// Averages a <c>[segments, features]</c> sequence over its segment axis using traced ops.
    /// </summary>
    /// <remarks>
    /// Slice-add-scale rather than a manual loop, so the mean stays part of the graph. The previous
    /// pooling flattened the tensor and averaged arbitrary contiguous CHUNKS of it, which is not a
    /// mean over time and also left the tape behind.
    /// </remarks>
    private Tensor<T> MeanOverSegments(Tensor<T> sequence)
    {
        if (sequence.Shape.Length < 2) return sequence;

        int segments = sequence.Shape[0];
        if (segments <= 1) return Engine.TensorSliceAxis(sequence, 0, 0);

        var accumulated = Engine.TensorSliceAxis(sequence, 0, 0);
        for (int i = 1; i < segments; i++)
        {
            accumulated = Engine.TensorAdd(accumulated, Engine.TensorSliceAxis(sequence, 0, i));
        }

        return Engine.TensorMultiplyScalar(accumulated, _numOps.FromDouble(1.0 / segments));
    }

    private Vector<T> EncodeAudio(Tensor<T> audioWaveform)
    {
        // [segments, embeddingSize] -- a real sequence, which is what the attention stack below
        // requires and what the previous rank-1 energy vector could never provide.
        var segmentEmbeddings = ComputeAudioSegmentEmbeddings(audioWaveform);

        // Project to embedding dimension
        var projected = _audioInputProjection.Forward(segmentEmbeddings);

        // Apply transformer encoder layers
        var encoded = projected;
        foreach (var layer in _audioEncoderLayers)
        {
            encoded = layer.Forward(encoded);
        }

        // Final projection and pooling
        var output = _audioOutputProjection.Forward(encoded);
        return GlobalAveragePool(output);
    }

    private Vector<T> EncodeVisual(IEnumerable<Tensor<T>> frames)
    {
        var frameList = frames.ToList();
        if (frameList.Count == 0)
        {
            return new Vector<T>(_embeddingDimension);
        }

        var frameEmbeddings = new List<Vector<T>>();

        foreach (var frame in frameList)
        {
            // Split the frame into patches. FromVector would hand the encoder a rank-1 tensor, and
            // the attention layers below it need a sequence axis to attend over.
            var frameTensor = SplitFrameIntoPatches(frame);

            // Project to embedding dimension
            var projected = _visualInputProjection.Forward(frameTensor);

            // Apply transformer encoder layers
            var encoded = projected;
            foreach (var layer in _visualEncoderLayers)
            {
                encoded = layer.Forward(encoded);
            }

            var output = _visualOutputProjection.Forward(encoded);
            frameEmbeddings.Add(GlobalAveragePool(output));
        }

        // Average across frames
        return AverageVectors(frameEmbeddings);
    }

    /// <summary>
    /// Turns a waveform into the sequence of per-segment embeddings the audio encoder consumes.
    /// </summary>
    /// <param name="waveform">Raw audio samples.</param>
    /// <returns>A <c>[segments, embeddingSize]</c> tensor.</returns>
    /// <remarks>
    /// <para>
    /// The published pipeline (Tian et al. 2018) takes its audio features from VGGish: a stabilised
    /// log-mel spectrogram at 16 kHz, 25 ms window, 10 ms hop, 64 mel bins over 125-7500 Hz, cut
    /// into 96-frame (0.96 s) patches, each patch reduced to one embedding. That yields a genuine
    /// time axis, which is the whole point -- an event localiser has to say WHEN something happened,
    /// and attention cannot localise across a sequence of length one.
    /// </para>
    /// <para>
    /// Short clips are edge-padded to fill a patch rather than rejected. Repeating the final frame
    /// keeps the spectral content of the clip's end, where zero-padding would inject a silence edge
    /// that the convolution reads as a real onset.
    /// </para>
    /// </remarks>
    private Tensor<T> ComputeAudioSegmentEmbeddings(Tensor<T> waveform)
    {
        var mel = _audioFrontEnd.Forward(waveform);
        if (mel.Shape.Length < 2)
        {
            throw new InvalidOperationException(
                $"The mel front-end returned rank {mel.Shape.Length}; a [frames, mels] tensor is required.");
        }

        int frames = mel.Shape[mel.Shape.Length - 2];
        int mels = mel.Shape[mel.Shape.Length - 1];
        int patchFrames = VGGishAudioEmbedding<double>.PaperPatchFrames;
        int segments = Math.Max(1, frames / patchFrames);

        var segmentEmbeddings = new Tensor<T>[segments];

        for (int segment = 0; segment < segments; segment++)
        {
            // Cut through the engine: no gradient is needed here, but a patch copied on the host is a constant to
            // compiled training, which then hears the first waveform on every step.
            int start = segment * patchFrames, kept = Math.Min(patchFrames, frames - start);
            var patch = Engine.TensorNarrow(mel, 0, start, kept);
            if (kept < patchFrames)
            {
                // Past the end of a short clip the last frame repeats.
                var last = Engine.TensorNarrow(mel, 0, frames - 1, 1);
                patch = Engine.TensorConcatenate(
                    new[] { patch, Engine.TensorBroadcastTo(last, new[] { patchFrames - kept, mels }) }, 0);
            }

            // The OUTPUT may not. Writing the embedding's values into a fresh tensor element by
            // element severs the autodiff tape: the copy is not a traced operation, so no gradient
            // reaches VGGish or anything before it and the whole audio branch trains to a standstill
            // -- silently, since the forward pass still produces plausible numbers. Keep each
            // segment's embedding as the tensor the layer returned and join them with a traced
            // concatenation instead.
            var embedded = _audioEmbedding.Forward(patch);
            segmentEmbeddings[segment] = embedded.Shape.Length == 1
                ? embedded.Reshape(new[] { 1, embedded.Shape[0] })
                : embedded;
        }

        return segments == 1
            ? segmentEmbeddings[0]
            : Engine.TensorConcatenate(segmentEmbeddings, axis: 0);
    }

    private Vector<T> FlattenFrame(Tensor<T> frame, int targetSize)
    {
        var result = new Vector<T>(targetSize);
        var frameData = frame.ToVector();

        // The frame's values in order, truncated or zero-padded to targetSize
        int kept = Math.Min(frameData.Length, targetSize);
        frameData.AsSpan().Slice(0, kept).CopyTo(result.AsWritableSpan());

        return result;
    }

    /// <summary>
    /// Splits a video frame into a sequence of patches the visual encoder can attend over.
    /// </summary>
    /// <param name="frame">One video frame, of any shape.</param>
    /// <returns>A [<see cref="VISUAL_PATCH_COUNT"/>, <see cref="VISUAL_PATCH_DIMENSION"/>] tensor.</returns>
    /// <remarks>
    /// <para>
    /// The frame's values are read in order, truncated or zero-padded to the fixed patch budget, and
    /// laid out one patch per row. Fixing both dimensions matters: the visual input projection sizes
    /// itself from the first tensor it sees, so a patch width that varied with the frame's resolution
    /// would lock in one width and then reject every differently-sized frame afterwards.
    /// </para>
    /// </remarks>
    private Tensor<T> SplitFrameIntoPatches(Tensor<T> frame)
    {
        var flattened = FlattenFrame(frame, VISUAL_PATCH_COUNT * VISUAL_PATCH_DIMENSION);
        // One patch per row, in order
        return new Tensor<T>(flattened.ToArray(), new[] { VISUAL_PATCH_COUNT, VISUAL_PATCH_DIMENSION });
    }

    /// <summary>
    /// Averages an encoder's output over its sequence axis, giving one embedding per stream.
    /// </summary>
    /// <param name="tensor">The encoder output, [steps, features] or a single [features] vector.</param>
    /// <returns>A vector of at most <see cref="_embeddingDimension"/> features.</returns>
    /// <remarks>
    /// <para>
    /// "Global average pooling" means averaging each feature across the sequence: feature <c>i</c> of
    /// the result is the mean of feature <c>i</c> over every step. The previous implementation
    /// flattened the tensor first and then averaged CONSECUTIVE runs of the flat buffer, which in
    /// row-major order groups together several different features of the SAME step rather than one
    /// feature across steps. That was invisible while the encoders produced rank-1 output, because a
    /// single step makes the two readings coincide; it becomes wrong the moment there is a real
    /// sequence to pool, which is now.
    /// </para>
    /// </remarks>
    private Vector<T> GlobalAveragePool(Tensor<T> tensor)
    {
        if (tensor.Shape.Length < 2)
        {
            var flat = tensor.ToVector();
            int width = Math.Min(_embeddingDimension, Math.Max(flat.Length, 1));
            var single = new Vector<T>(width);
            int kept = Math.Min(width, flat.Length);
            flat.AsSpan().Slice(0, kept).CopyTo(single.AsWritableSpan());

            return single;
        }

        int features = tensor.Shape[tensor.Shape.Length - 1];
        int steps = tensor.Length / Math.Max(features, 1);
        int outputSize = Math.Min(_embeddingDimension, features);

        var data = tensor.ToVector();
        var result = new Vector<T>(outputSize);
        if (outputSize <= 0) return result;

        // Feature i is the mean of feature i over the steps of the [steps, features] layout
        var engine = Engine;
        var sums = steps > 0
            ? engine.ReduceSum(
                engine.TensorSlice(
                    new Tensor<T>(data.AsSpan().Slice(0, steps * features).ToArray(), new[] { steps, features }),
                    new[] { 0, 0 }, new[] { steps, outputSize }),
                new[] { 0 }, keepDims: false)
            : new Tensor<T>(new[] { outputSize });
        engine.TensorDivideScalar(sums, _numOps.FromDouble(steps)).CopyTo(result.AsWritableSpan());

        return result;
    }

    private Vector<T> AverageVectors(List<Vector<T>> vectors)
    {
        if (vectors.Count == 0)
        {
            return new Vector<T>(_embeddingDimension);
        }

        return MeanOfPrefixes(vectors);
    }

    /// <summary>
    /// The mean of the vectors over the first vector's length: each vector adds its common prefix, in
    /// list order, and the sums are divided by the vector count.
    /// </summary>
    private Vector<T> MeanOfPrefixes(List<Vector<T>> vectors)
    {
        int length = vectors[0].Length;
        var result = new Vector<T>(length);
        if (length == 0) return result;

        var engine = Engine;
        var sum = new Tensor<T>(new[] { length });
        foreach (var vec in vectors)
        {
            int common = Math.Min(length, vec.Length);
            if (common == 0) continue;
            var prefix = common == length
                ? Tensor<T>.FromVector(vec.GetSubVector(0, length))
                : engine.TensorConcatenate(
                    new[] { Tensor<T>.FromVector(vec.GetSubVector(0, common)), new Tensor<T>(new[] { length - common }) }, 0);
            var added = engine.TensorAdd(sum, prefix);
            // Entries past this vector's length keep their exact value (x + 0 would turn -0 into +0)
            sum = common == length
                ? added
                : engine.TensorConcatenate(
                    new[] { engine.TensorSlice(added, new[] { 0 }, new[] { common }), engine.TensorSlice(sum, new[] { common }, new[] { length - common }) }, 0);
        }

        engine.TensorDivideScalar(sum, _numOps.FromDouble(vectors.Count)).CopyTo(result.AsWritableSpan());
        return result;
    }

    #endregion

    #region IAudioVisualEventLocalizationModel Implementation

    /// <inheritdoc/>
    public IEnumerable<AudioVisualEvent> DetectEvents(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var frameList = frames.ToList();
        if (frameList.Count == 0)
        {
            return Enumerable.Empty<AudioVisualEvent>();
        }

        var events = new List<AudioVisualEvent>();
        var proposals = GenerateProposals(audioWaveform, frameList, frameRate).ToList();
        if (proposals.Count == 0)
        {
            return events;
        }

        var rawProposalScores = new T[proposals.Count];
        for (int i = 0; i < proposals.Count; i++)
        {
            rawProposalScores[i] = proposals[i].EventnessScore;
        }
        var proposalScores = ConversionsHelper.ToDoubles<T>(rawProposalScores);

        for (int i = 0; i < proposals.Count; i++)
        {
            if (proposalScores[i] < 0.5)
            {
                continue;
            }

            var proposal = proposals[i];

            // Extract segment
            var (audioSegment, frameSegment) = ExtractSegment(
                audioWaveform, frameList, proposal.StartTime, proposal.EndTime, frameRate);

            // Classify the event
            var classification = ClassifyEvent(audioSegment, frameSegment, _supportedCategories);
            var (bestLabel, bestConfidence) = SelectBestLabel(classification);

            // Get spatial localization
            var bbox = LocalizeSpatially(audioSegment, frameSegment);

            events.Add(new AudioVisualEvent
            {
                StartTime = proposal.StartTime,
                EndTime = proposal.EndTime,
                Label = bestLabel,
                Confidence = bestConfidence,
                Modality = DetermineModality(audioSegment, frameSegment),
                BoundingBox = bbox
            });
        }

        return events.OrderBy(e => e.StartTime);
    }

    /// <inheritdoc/>
    public IEnumerable<AudioVisualEvent> DetectSpecificEvents(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        IEnumerable<string> targetCategories,
        double frameRate)
    {
        var allEvents = DetectEvents(audioWaveform, frames, frameRate);
        var targetSet = new HashSet<string>(targetCategories, StringComparer.OrdinalIgnoreCase);

        return allEvents.Where(e => targetSet.Contains(e.Label));
    }

    /// <inheritdoc/>
    public IEnumerable<(double StartTime, double EndTime, T Confidence)> LocalizeEventByDescription(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        string eventDescription,
        double frameRate)
    {
        var frameList = frames.ToList();
        var results = new List<(double StartTime, double EndTime, T Confidence)>();

        // Use temporal proposals and check similarity to description
        var proposals = GenerateProposals(audioWaveform, frameList, frameRate).ToList();
        if (proposals.Count == 0)
        {
            return results;
        }

        var descriptionEmbedding = EncodeTextDescription(eventDescription);
        var rawSimilarities = new double[proposals.Count];

        for (int i = 0; i < proposals.Count; i++)
        {
            var proposal = proposals[i];
            var (audioSegment, frameSegment) = ExtractSegment(
                audioWaveform, frameList, proposal.StartTime, proposal.EndTime, frameRate);

            // Encode segment features
            var audioFeatures = EncodeAudio(audioSegment);
            var visualFeatures = EncodeVisual(frameSegment);
            var fusedFeatures = FuseFeatures(audioFeatures, visualFeatures);

            // Compute text-to-feature similarity
            rawSimilarities[i] = VectorHelper.CosineSimilarity(fusedFeatures, descriptionEmbedding);
        }

        var simT = ConversionsHelper.FromDoubles<T>(rawSimilarities);
        var simDoubles = ConversionsHelper.ToDoubles<T>(simT);
        var matchingIndices = new List<int>();
        for (int i = 0; i < proposals.Count; i++)
        {
            if (simDoubles[i] > 0.3)
            {
                matchingIndices.Add(i);
            }
        }

        return matchingIndices
            .OrderByDescending(i => simDoubles[i])
            .Select(i => (proposals[i].StartTime, proposals[i].EndTime, simT[i]));
    }

    /// <inheritdoc/>
    public IEnumerable<(double StartTime, double EndTime, T EventnessScore)> GenerateProposals(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var frameList = frames.ToList();
        var proposals = new List<(double, double, T)>();

        if (frameList.Count == 0)
        {
            return proposals;
        }

        double videoDuration = frameList.Count / frameRate;
        int numSegments = (int)(videoDuration / _temporalResolution);
        if (numSegments <= 0)
        {
            return proposals;
        }

        // Compute per-segment features
        T zero = _numOps.Zero;
        var rawFirstOutputs = new T[numSegments];

        for (int i = 0; i < numSegments; i++)
        {
            double segmentStart = i * _temporalResolution;
            double segmentEnd = (i + 1) * _temporalResolution;

            var (audioSegment, frameSegment) = ExtractSegment(
                audioWaveform, frameList, segmentStart, segmentEnd, frameRate);

            var audioFeatures = EncodeAudio(audioSegment);
            var visualFeatures = EncodeVisual(frameSegment);
            var fusedFeatures = FuseFeatures(audioFeatures, visualFeatures);

            // Apply temporal proposal head
            var proposalTensor = Tensor<T>.FromVector(fusedFeatures);
            var proposalOutput = _temporalProposalHead.Forward(proposalTensor);
            var proposalData = proposalOutput.ToVector();

            rawFirstOutputs[i] = proposalData.Length > 0 ? proposalData.AsSpan()[0] : zero;
        }

        // Eventness scores and threshold mask via vectorized Engine ops
        var scoresTensor = Engine.TensorAbs(new Tensor<T>(rawFirstOutputs, new[] { numSegments }));
        var segmentScores = new List<T>(scoresTensor.ToArray());
        var isEventMask = Engine.TensorGreaterThan(scoresTensor, _numOps.FromDouble(0.3));
        var isEventFlags = ConversionsHelper.ToDoubles(isEventMask.AsSpan());

        // Find contiguous high-scoring regions
        int regionStart = -1;

        for (int i = 0; i < segmentScores.Count; i++)
        {
            bool isEvent = isEventFlags[i] > 0.0;

            if (isEvent && regionStart < 0)
            {
                regionStart = i;
            }
            else if (!isEvent && regionStart >= 0)
            {
                // End of region
                T avgScore = ComputeAverageScore(segmentScores, regionStart, i);
                proposals.Add((
                    regionStart * _temporalResolution,
                    i * _temporalResolution,
                    avgScore));
                regionStart = -1;
            }
        }

        // Handle region that extends to end
        if (regionStart >= 0)
        {
            T avgScore = ComputeAverageScore(segmentScores, regionStart, segmentScores.Count);
            proposals.Add((
                regionStart * _temporalResolution,
                segmentScores.Count * _temporalResolution,
                avgScore));
        }

        var proposalScoreValues = new T[proposals.Count];
        for (int i = 0; i < proposals.Count; i++)
        {
            proposalScoreValues[i] = proposals[i].Item3;
        }
        var sortKeys = ConversionsHelper.ToDoubles<T>(proposalScoreValues);

        return Enumerable.Range(0, proposals.Count)
            .OrderByDescending(i => sortKeys[i])
            .Select(i => proposals[i]);
    }

    /// <inheritdoc/>
    public Dictionary<string, T> ClassifyEvent(
        Tensor<T> audioSegment,
        IEnumerable<Tensor<T>> frameSegment,
        IEnumerable<string> candidateLabels)
    {
        if (candidateLabels is null) throw new ArgumentNullException(nameof(candidateLabels));
        var labelList = candidateLabels.Distinct().ToList();
        if (labelList.Count == 0)
            throw new ArgumentException("At least one candidate label is required.", nameof(candidateLabels));

        // Each candidate is scored by its own category's logit: the head has one output per supported category, so
        // the candidates are looked up by name rather than paired with the first outputs by position.
        var categoryIndex = new int[labelList.Count];
        for (int i = 0; i < labelList.Count; i++)
        {
            categoryIndex[i] = IndexOfCategory(labelList[i]);
            if (categoryIndex[i] < 0)
                throw new ArgumentException(
                    $"'{labelList[i]}' is not one of this model's event categories ({string.Join(", ", _supportedCategories)}).",
                    nameof(candidateLabels));
        }

        var audioFeatures = EncodeAudio(audioSegment);
        var visualFeatures = EncodeVisual(frameSegment);
        var fusedFeatures = FuseFeatures(audioFeatures, visualFeatures);

        // Apply classification head
        var fusedTensor = Tensor<T>.FromVector(fusedFeatures);
        var logits = Engine.Reshape(_eventClassificationHead.Forward(fusedTensor), new[] { _supportedCategories.Count });

        // Softmax over the candidates' logits: a distribution over the labels asked about, summing to 1.
        var candidateLogits = Engine.TensorIndexSelect(logits, new Tensor<int>(new[] { categoryIndex.Length }, new Vector<int>(categoryIndex)), 0);
        var probs = Softmax(candidateLogits.ToVector()).ToArray();

        var result = new Dictionary<string, T>();
        for (int i = 0; i < labelList.Count; i++)
        {
            result[labelList[i]] = probs[i];
        }

        return result;
    }

    /// <inheritdoc/>
    public IEnumerable<AudioVisualEvent> TrackEvent(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        AudioVisualEvent initialEvent,
        double frameRate)
    {
        var frameList = frames.ToList();
        var trajectory = new List<AudioVisualEvent> { initialEvent };

        double currentTime = initialEvent.EndTime;
        double videoDuration = frameList.Count / frameRate;
        double windowSize = initialEvent.EndTime - initialEvent.StartTime;

        // Get reference features from initial event
        var (initAudio, initFrames) = ExtractSegment(
            audioWaveform, frameList, initialEvent.StartTime, initialEvent.EndTime, frameRate);
        var referenceFeatures = FuseFeatures(EncodeAudio(initAudio), EncodeVisual(initFrames));

        // Track forward in time
        while (currentTime < videoDuration)
        {
            double searchStart = currentTime;
            double searchEnd = Math.Min(currentTime + windowSize * 2, videoDuration);

            var (searchAudio, searchFrames) = ExtractSegment(
                audioWaveform, frameList, searchStart, searchEnd, frameRate);

            var searchFeatures = FuseFeatures(EncodeAudio(searchAudio), EncodeVisual(searchFrames));
            var similarity = _numOps.FromDouble(VectorHelper.CosineSimilarity(referenceFeatures, searchFeatures));

            if (_numOps.ToDouble(similarity) < 0.5)
            {
                break; // Event ended
            }

            // Refine boundaries
            var bbox = LocalizeSpatially(searchAudio, searchFrames);

            trajectory.Add(new AudioVisualEvent
            {
                StartTime = searchStart,
                EndTime = searchEnd,
                Label = initialEvent.Label,
                Confidence = _numOps.ToDouble(similarity),
                Modality = initialEvent.Modality,
                BoundingBox = bbox
            });

            currentTime = searchEnd;
        }

        return trajectory;
    }

    /// <inheritdoc/>
    public IEnumerable<(double StartTime, double EndTime, T SyncQuality, string Description)> DetectSyncEvents(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var frameList = frames.ToList();
        var syncEvents = new List<(double, double, T, string)>();

        if (frameList.Count == 0)
        {
            return syncEvents;
        }

        double videoDuration = frameList.Count / frameRate;
        double windowSize = 1.0; // 1 second windows

        for (double t = 0; t < videoDuration - windowSize; t += windowSize / 2)
        {
            var (audioSeg, frameSeg) = ExtractSegment(
                audioWaveform, frameList, t, t + windowSize, frameRate);

            var audioFeatures = EncodeAudio(audioSeg);
            var visualFeatures = EncodeVisual(frameSeg);

            // Measure sync quality via cross-correlation of feature magnitudes
            var syncQuality = ComputeSyncQuality(audioFeatures, visualFeatures);

            if (_numOps.ToDouble(syncQuality) > 0.6)
            {
                string description = DescribeSyncEvent(audioSeg, frameSeg);
                syncEvents.Add((t, t + windowSize, syncQuality, description));
            }
        }

        return MergeOverlappingSyncEvents(syncEvents);
    }

    /// <inheritdoc/>
    public IEnumerable<(double StartTime, double EndTime, string SceneDescription)> SegmentScenes(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var frameList = frames.ToList();
        var scenes = new List<(double, double, string)>();

        if (frameList.Count == 0)
        {
            return scenes;
        }

        double videoDuration = frameList.Count / frameRate;
        var segmentFeatures = new List<(double Time, Vector<T> Features)>();

        // Compute features at regular intervals
        double interval = 0.5; // 500ms intervals
        for (double t = 0; t < videoDuration; t += interval)
        {
            var (audioSeg, frameSeg) = ExtractSegment(
                audioWaveform, frameList, t, Math.Min(t + interval, videoDuration), frameRate);

            var features = FuseFeatures(EncodeAudio(audioSeg), EncodeVisual(frameSeg));
            segmentFeatures.Add((t, features));
        }

        // Find scene boundaries via feature discontinuities
        var boundaries = new List<int> { 0 };

        if (segmentFeatures.Count > 1)
        {
            int pairCount = segmentFeatures.Count - 1;
            var rawSimilarities = new double[pairCount];
            for (int i = 0; i < pairCount; i++)
            {
                rawSimilarities[i] = VectorHelper.CosineSimilarity(
                    segmentFeatures[i].Features,
                    segmentFeatures[i + 1].Features);
            }

            var simTensor = new Tensor<T>(ConversionsHelper.FromDoubles<T>(rawSimilarities), new[] { pairCount });
            var ones = new Tensor<T>(new[] { pairCount });
            ones.Fill(_numOps.One);
            var discontinuity = Engine.TensorSubtract(ones, simTensor);
            var isBoundaryMask = Engine.TensorGreaterThan(discontinuity, _numOps.FromDouble(0.4));
            var isBoundaryFlags = ConversionsHelper.ToDoubles(isBoundaryMask.AsSpan());

            for (int i = 0; i < pairCount; i++)
            {
                if (isBoundaryFlags[i] > 0.0)
                {
                    boundaries.Add(i + 1);
                }
            }
        }
        boundaries.Add(segmentFeatures.Count);

        // Create scene segments
        for (int i = 0; i < boundaries.Count - 1; i++)
        {
            int startIdx = boundaries[i];
            int endIdx = boundaries[i + 1];
            double startTime = segmentFeatures[startIdx].Time;
            double endTime = segmentFeatures[Math.Min(endIdx, segmentFeatures.Count - 1)].Time + interval;

            var (audioSeg, frameSeg) = ExtractSegment(audioWaveform, frameList, startTime, endTime, frameRate);
            string description = GenerateSceneDescription(audioSeg, frameSeg);

            scenes.Add((startTime, endTime, description));
        }

        return scenes;
    }

    /// <inheritdoc/>
    public IEnumerable<(double Time, string Caption)> GenerateDenseCaptions(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var events = DetectEvents(audioWaveform, frames, frameRate).ToList();
        var captions = new List<(double, string)>();

        foreach (var evt in events)
        {
            double midTime = (evt.StartTime + evt.EndTime) / 2;
            string caption = $"{evt.Label} detected ({evt.Confidence:F2} confidence)";

            if (evt.BoundingBox.HasValue)
            {
                var box = evt.BoundingBox.Value;
                caption += $" at position ({box.X}, {box.Y})";
            }

            captions.Add((midTime, caption));
        }

        return captions.OrderBy(c => c.Item1);
    }

    /// <inheritdoc/>
    public (string Answer, IEnumerable<(double StartTime, double EndTime)> Evidence) AnswerEventQuestion(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        string question,
        double frameRate)
    {
        var events = DetectEvents(audioWaveform, frames, frameRate).ToList();
        var evidence = new List<(double, double)>();
        string answer;

        // Parse question type
        var questionLower = question.ToLowerInvariant();

        if (questionLower.Contains("when") || questionLower.Contains("what time"))
        {
            // Temporal question
            var relevantEvents = FindRelevantEvents(events, question);
            if (relevantEvents.Any())
            {
                var evt = relevantEvents.First();
                answer = $"The event occurs from {evt.StartTime:F1}s to {evt.EndTime:F1}s";
                evidence.AddRange(relevantEvents.Select(e => (e.StartTime, e.EndTime)));
            }
            else
            {
                answer = "No relevant event found in the video.";
            }
        }
        else if (questionLower.Contains("where"))
        {
            // Spatial question
            var relevantEvents = FindRelevantEvents(events, question).Where(e => e.BoundingBox.HasValue);
            if (relevantEvents.Any())
            {
                var evt = relevantEvents.First();
                var box = evt.BoundingBox ?? throw new InvalidOperationException("BoundingBox should have a value after filtering.");
                answer = $"The event is located at position ({box.X}, {box.Y}) with size ({box.Width}x{box.Height})";
                evidence.AddRange(relevantEvents.Select(e => (e.StartTime, e.EndTime)));
            }
            else
            {
                answer = "Could not determine spatial location.";
            }
        }
        else if (questionLower.Contains("how many") || questionLower.Contains("count"))
        {
            // Counting question
            var relevantEvents = FindRelevantEvents(events, question);
            answer = $"Found {relevantEvents.Count()} occurrences";
            evidence.AddRange(relevantEvents.Select(e => (e.StartTime, e.EndTime)));
        }
        else
        {
            // General question
            var relevantEvents = FindRelevantEvents(events, question);
            if (relevantEvents.Any())
            {
                var labels = relevantEvents.Select(e => e.Label).Distinct();
                answer = $"Detected: {string.Join(", ", labels)}";
                evidence.AddRange(relevantEvents.Select(e => (e.StartTime, e.EndTime)));
            }
            else
            {
                answer = "No relevant events found.";
            }
        }

        return (answer, evidence);
    }

    /// <inheritdoc/>
    public IEnumerable<(double StartTime, double EndTime, T AnomalyScore, string Description)> DetectAnomalies(
        Tensor<T> audioWaveform,
        IEnumerable<Tensor<T>> frames,
        double frameRate)
    {
        var frameList = frames.ToList();
        var anomalies = new List<(double, double, T, string)>();

        if (frameList.Count == 0)
        {
            return anomalies;
        }

        double videoDuration = frameList.Count / frameRate;
        var allFeatures = new List<Vector<T>>();

        // Compute features for all segments
        for (double t = 0; t < videoDuration; t += _temporalResolution)
        {
            var (audioSeg, frameSeg) = ExtractSegment(
                audioWaveform, frameList, t, t + _temporalResolution, frameRate);
            allFeatures.Add(FuseFeatures(EncodeAudio(audioSeg), EncodeVisual(frameSeg)));
        }

        // Compute mean and variance
        if (allFeatures.Count == 0)
        {
            return anomalies;
        }

        var meanFeatures = ComputeMeanVector(allFeatures);

        // Find anomalies based on distance from mean
        T zero = _numOps.Zero;
        var rawLogits = new T[allFeatures.Count];
        var fallbackDistances = new T[allFeatures.Count];
        var hasHeadOutput = new bool[allFeatures.Count];

        for (int i = 0; i < allFeatures.Count; i++)
        {
            fallbackDistances[i] = VectorHelper.EuclideanDistance(allFeatures[i], meanFeatures);

            // Apply anomaly detection head
            var featureTensor = Tensor<T>.FromVector(allFeatures[i]);
            var anomalyOutput = _anomalyDetectionHead.Forward(featureTensor);
            var anomalyData = anomalyOutput.ToVector();

            if (anomalyData.Length > 0)
            {
                rawLogits[i] = anomalyData.AsSpan()[0];
                hasHeadOutput[i] = true;
            }
            else
            {
                rawLogits[i] = zero;
            }
        }

        var sigmoidScores = Engine.Sigmoid(new Tensor<T>(rawLogits, new[] { allFeatures.Count })).ToArray();
        var anomalyScores = new T[allFeatures.Count];
        for (int i = 0; i < allFeatures.Count; i++)
        {
            anomalyScores[i] = hasHeadOutput[i] ? sigmoidScores[i] : fallbackDistances[i];
        }

        var scoreDoubles = ConversionsHelper.ToDoubles<T>(anomalyScores);
        for (int i = 0; i < allFeatures.Count; i++)
        {
            if (scoreDoubles[i] > 0.7)
            {
                double startTime = i * _temporalResolution;
                double endTime = (i + 1) * _temporalResolution;
                string description = DescribeAnomaly(allFeatures[i], meanFeatures);

                anomalies.Add((startTime, endTime, anomalyScores[i], description));
            }
        }

        return MergeContiguousAnomalies(anomalies);
    }

    /// <inheritdoc/>
    public (Tensor<T> AudioToVisualAttention, Tensor<T> VisualToAudioAttention) ComputeEventAttention(
        Tensor<T> audioSegment,
        IEnumerable<Tensor<T>> frameSegment)
    {
        var audioFeatures = EncodeAudio(audioSegment);
        var visualFeatures = EncodeVisual(frameSegment);

        // Compute attention matrices
        int audioLen = audioFeatures.Length;
        int visualLen = visualFeatures.Length;

        // Compute attention weights: the outer product a_i * v_j and its transpose
        var engine = Engine;
        var a2vTensor = audioLen == 0 || visualLen == 0
            ? new Tensor<T>(new[] { audioLen, visualLen })
            : engine.TensorOuter(Tensor<T>.FromVector(audioFeatures), Tensor<T>.FromVector(visualFeatures));
        var v2aTensor = audioLen == 0 || visualLen == 0
            ? new Tensor<T>(new[] { visualLen, audioLen })
            : engine.TensorTranspose(a2vTensor).Clone();

        return (SoftmaxTensor(a2vTensor, axis: 1), SoftmaxTensor(v2aTensor, axis: 1));
    }

    #endregion

    #region Helper Methods

    private (Tensor<T> Audio, List<Tensor<T>> Frames) ExtractSegment(
        Tensor<T> audioWaveform,
        List<Tensor<T>> frames,
        double startTime,
        double endTime,
        double frameRate)
    {
        // Extract audio segment
        var audioData = audioWaveform.ToVector();
        int audioSampleRate = 16000; // Assume 16kHz
        int startSample = Math.Max(0, (int)(startTime * audioSampleRate));
        int endSample = Math.Min(audioData.Length, (int)(endTime * audioSampleRate));

        int audioLength = Math.Max(1, endSample - startSample);
        var segmentAudioVector = new Vector<T>(audioLength);
        int available = Math.Max(0, Math.Min(audioLength, audioData.Length - startSample));
        if (available > 0)
            audioData.AsSpan().Slice(startSample, available).CopyTo(segmentAudioVector.AsWritableSpan());

        // Extract frame segment
        int startFrame = Math.Max(0, (int)(startTime * frameRate));
        int endFrame = Math.Min(frames.Count, (int)(endTime * frameRate));

        var segmentFrames = new List<Tensor<T>>();
        for (int i = startFrame; i < endFrame; i++)
        {
            segmentFrames.Add(frames[i]);
        }

        if (segmentFrames.Count == 0 && frames.Count > 0)
        {
            segmentFrames.Add(frames[Math.Min(startFrame, frames.Count - 1)]);
        }

        return (Tensor<T>.FromVector(segmentAudioVector), segmentFrames);
    }

    /// <summary>
    /// Cross-modal attention over the two modality tokens: the audio and visual embeddings are stacked as a
    /// [2, dim] sequence (one token per modality), attended by the cross-modal layers so each token mixes in the
    /// other, and returned flattened as [audio token, visual token]. The concatenation used to be handed to the
    /// attention layers as one rank-1 tensor, which they reject, so every fused method threw.
    /// </summary>
    private Vector<T> FuseFeatures(Vector<T> audioFeatures, Vector<T> visualFeatures)
    {
        if (audioFeatures.Length != visualFeatures.Length)
            throw new InvalidOperationException(
                $"Audio ({audioFeatures.Length}) and visual ({visualFeatures.Length}) embeddings must have the same width.");

        var engine = Engine;
        int dim = audioFeatures.Length;
        var attended = engine.TensorConcatenate(new[]
        {
            engine.Reshape(Tensor<T>.FromVector(audioFeatures), new[] { 1, dim }),
            engine.Reshape(Tensor<T>.FromVector(visualFeatures), new[] { 1, dim }),
        }, 0);
        foreach (var layer in _crossModalAttentionLayers)
        {
            attended = layer.Forward(attended);
        }

        return attended.ToVector();
    }

    private (int X, int Y, int Width, int Height)? LocalizeSpatially(
        Tensor<T> audioSegment,
        IEnumerable<Tensor<T>> frameSegment)
    {
        var audioFeatures = EncodeAudio(audioSegment);
        var visualFeatures = EncodeVisual(frameSegment);
        var fusedFeatures = FuseFeatures(audioFeatures, visualFeatures);

        // Apply spatial localization head
        var fusedTensor = Tensor<T>.FromVector(fusedFeatures);
        var spatialOutput = _spatialLocalizationHead.Forward(fusedTensor);
        var bbox = spatialOutput.ToVector();

        if (bbox.Length < 4)
        {
            return null;
        }

        // Convert normalized coordinates to pixel coordinates (assuming 224x224)
        int imgSize = 224;
        int x = (int)(_numOps.ToDouble(MathHelper.Sigmoid(bbox[0])) * imgSize);
        int y = (int)(_numOps.ToDouble(MathHelper.Sigmoid(bbox[1])) * imgSize);
        int w = (int)(_numOps.ToDouble(MathHelper.Sigmoid(bbox[2])) * imgSize);
        int h = (int)(_numOps.ToDouble(MathHelper.Sigmoid(bbox[3])) * imgSize);

        return (x, y, Math.Max(1, w), Math.Max(1, h));
    }

    private string DetermineModality(Tensor<T> audioSegment, IEnumerable<Tensor<T>> frameSegment)
    {
        var audioEnergy = ComputeEnergy(audioSegment.ToVector());
        var visualActivity = ComputeVisualActivity(frameSegment.ToList());

        double audioVal = _numOps.ToDouble(audioEnergy);
        double visualVal = _numOps.ToDouble(visualActivity);

        if (audioVal > 0.7 && visualVal > 0.7) return "both";
        if (audioVal > visualVal) return "audio";
        return "visual";
    }

    private T ComputeEnergy(Vector<T> signal)
    {
        T sum = signal.Length == 0 ? _numOps.Zero : Engine.DotProduct(signal, signal);
        return _numOps.Sqrt(_numOps.Divide(sum, _numOps.FromDouble(Math.Max(1, signal.Length))));
    }

    private T ComputeVisualActivity(List<Tensor<T>> frames)
    {
        if (frames.Count < 2)
        {
            return _numOps.Zero;
        }

        // Sum of |frame_i - frame_(i-1)| over each pair's common prefix
        var engine = Engine;
        var pairSums = new List<T>(frames.Count - 1);
        for (int i = 1; i < frames.Count; i++)
        {
            var curr = frames[i].ToVector();
            var prev = frames[i - 1].ToVector();

            int minLen = Math.Min(curr.Length, prev.Length);
            if (minLen == 0) continue;
            pairSums.Add(engine.TensorSum(engine.TensorAbs(engine.TensorSubtract(
                Tensor<T>.FromVector(curr.GetSubVector(0, minLen)), Tensor<T>.FromVector(prev.GetSubVector(0, minLen))))));
        }

        T totalDiff = pairSums.Count == 0
            ? _numOps.Zero
            : engine.TensorSum(new Tensor<T>(pairSums.ToArray(), new[] { pairSums.Count }));

        return _numOps.Divide(totalDiff, _numOps.FromDouble((double)frames.Count * frames[0].ToVector().Length));
    }

    private Vector<T> EncodeTextDescription(string description)
    {
        // Simple bag-of-words encoding
        var result = new Vector<T>(_embeddingDimension);
        var words = description.ToLowerInvariant().Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);

        // Use deterministic FNV-1a hash instead of string.GetHashCode()
        // which is not deterministic across .NET versions or processes; each word adds one to its bucket
        var buckets = words.Select(word => Math.Abs(GetDeterministicHashCode(word)) % _embeddingDimension).ToArray();
        if (buckets.Length > 0)
        {
            var ones = new Tensor<T>(new[] { buckets.Length });
            ones.Fill(_numOps.One);
            Engine.TensorScatterAdd(
                new Tensor<T>(new[] { _embeddingDimension }), new Tensor<int>(buckets, new[] { buckets.Length }), ones, 0)
                .CopyTo(result.AsWritableSpan());
        }

        // L2 normalize
        return VectorHelper.Normalize(result);
    }

    /// <summary>
    /// Computes a deterministic hash code using the FNV-1a algorithm.
    /// Unlike string.GetHashCode(), this produces consistent results across runs.
    /// </summary>
    private static int GetDeterministicHashCode(string str)
    {
        unchecked
        {
            const int FNV_OFFSET_BASIS = unchecked((int)2166136261);
            const int FNV_PRIME = 16777619;

            int hash = FNV_OFFSET_BASIS;
            foreach (char c in str)
            {
                hash ^= c;
                hash *= FNV_PRIME;
            }
            return hash;
        }
    }

    private T ComputeAverageScore(List<T> scores, int start, int end)
    {
        T sum = end > start
            ? Engine.TensorSum(new Tensor<T>(scores.Skip(start).Take(end - start).ToArray(), new[] { end - start }))
            : _numOps.Zero;
        return _numOps.Divide(sum, _numOps.FromDouble(end - start));
    }

    private int IndexOfCategory(string label)
    {
        for (int i = 0; i < _supportedCategories.Count; i++)
        {
            if (string.Equals(_supportedCategories[i], label, StringComparison.Ordinal)) return i;
        }

        return -1;
    }

    private Vector<T> Softmax(Vector<T> logits)
    {
        // The max as the scan found it: the first strictly larger value under Compare, which orders NaN
        // below every number (so a NaN start is replaced and NaN is never taken).
        var engine = Engine;
        var values = Tensor<T>.FromVector(logits);
        var floor = new Tensor<T>(new[] { logits.Length });
        floor.Fill(_numOps.FromDouble(double.NegativeInfinity));
        int maxIndex = engine.TensorArgMax(engine.TensorWhere(engine.TensorIsNan(values), floor, values), 0)[0];
        T maxVal = logits[maxIndex];

        var exps = engine.TensorExp(engine.TensorSubtractScalar(values, maxVal));
        return engine.TensorDivideScalar(exps, engine.TensorSum(exps)).ToVector();
    }

    private Tensor<T> SoftmaxTensor(Tensor<T> tensor, int axis)
    {
        // Use the Engine's vectorized Softmax implementation which handles
        // arbitrary tensor ranks and axis parameters efficiently
        return Engine.Softmax(tensor, axis);
    }

    private T ComputeSyncQuality(Vector<T> audioFeatures, Vector<T> visualFeatures)
    {
        return _numOps.FromDouble(VectorHelper.CosineSimilarity(audioFeatures, visualFeatures));
    }

    private string DescribeSyncEvent(Tensor<T> audioSeg, IEnumerable<Tensor<T>> frameSeg)
    {
        return "Audio-visual synchronization detected";
    }

    private IEnumerable<(double, double, T, string)> MergeOverlappingSyncEvents(
        List<(double StartTime, double EndTime, T SyncQuality, string Description)> events)
    {
        if (events.Count == 0)
        {
            return events;
        }

        var sorted = events.OrderBy(e => e.StartTime).ToList();
        var qualities = new T[sorted.Count];
        for (int i = 0; i < sorted.Count; i++)
        {
            qualities[i] = sorted[i].SyncQuality;
        }

        var merged = new List<(double, double, T, string)>();
        int runStart = 0;
        double currentStart = sorted[0].StartTime;
        double currentEnd = sorted[0].EndTime;
        string currentDescription = sorted[0].Description;

        for (int i = 1; i < sorted.Count; i++)
        {
            if (sorted[i].StartTime <= currentEnd)
            {
                currentEnd = Math.Max(currentEnd, sorted[i].EndTime);
            }
            else
            {
                int bestOffset = NumericOrdering.IndexOfMax<T>(new ReadOnlySpan<T>(qualities, runStart, i - runStart));
                merged.Add((currentStart, currentEnd, qualities[runStart + bestOffset], currentDescription));
                runStart = i;
                currentStart = sorted[i].StartTime;
                currentEnd = sorted[i].EndTime;
                currentDescription = sorted[i].Description;
            }
        }

        int lastBestOffset = NumericOrdering.IndexOfMax<T>(new ReadOnlySpan<T>(qualities, runStart, sorted.Count - runStart));
        merged.Add((currentStart, currentEnd, qualities[runStart + lastBestOffset], currentDescription));

        return merged;
    }

    private static (string Label, double Confidence) SelectBestLabel(Dictionary<string, T> classification)
    {
        var keys = new string[classification.Count];
        var values = new T[classification.Count];
        int idx = 0;
        foreach (var kvp in classification)
        {
            keys[idx] = kvp.Key;
            values[idx] = kvp.Value;
            idx++;
        }

        var scores = ConversionsHelper.ToDoubles<T>(values);
        int bestIdx = 0;
        for (int i = 1; i < scores.Length; i++)
        {
            if (double.IsNaN(scores[bestIdx]) ? !double.IsNaN(scores[i]) : scores[i] > scores[bestIdx])
            {
                bestIdx = i;
            }
        }

        return (keys[bestIdx], scores[bestIdx]);
    }

    private string GenerateSceneDescription(Tensor<T> audioSeg, IEnumerable<Tensor<T>> frameSeg)
    {
        var classification = ClassifyEvent(audioSeg, frameSeg, _supportedCategories);
        var (topLabel, _) = SelectBestLabel(classification);
        return $"Scene with {topLabel}";
    }

    private IEnumerable<AudioVisualEvent> FindRelevantEvents(List<AudioVisualEvent> events, string query)
    {
        var queryWords = query.ToLowerInvariant()
            .Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries)
            .ToHashSet();

        return events.Where(e =>
        {
            var labelWords = e.Label.ToLowerInvariant().Replace('_', ' ').Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            return labelWords.Any(w => queryWords.Contains(w));
        });
    }

    private Vector<T> ComputeMeanVector(List<Vector<T>> vectors)
    {
        if (vectors.Count == 0)
        {
            return new Vector<T>(_embeddingDimension * 2);
        }

        return MeanOfPrefixes(vectors);
    }


    private string DescribeAnomaly(Vector<T> features, Vector<T> mean)
    {
        return "Anomalous audio-visual pattern detected";
    }

    private IEnumerable<(double, double, T, string)> MergeContiguousAnomalies(
        List<(double StartTime, double EndTime, T AnomalyScore, string Description)> anomalies)
    {
        if (anomalies.Count == 0)
        {
            return anomalies;
        }

        var sorted = anomalies.OrderBy(a => a.StartTime).ToList();
        var scores = new T[sorted.Count];
        for (int i = 0; i < sorted.Count; i++)
        {
            scores[i] = sorted[i].AnomalyScore;
        }

        var merged = new List<(double, double, T, string)>();
        int runStart = 0;
        double currentStart = sorted[0].StartTime;
        double currentEnd = sorted[0].EndTime;
        string currentDescription = sorted[0].Description;

        for (int i = 1; i < sorted.Count; i++)
        {
            if (sorted[i].StartTime <= currentEnd + _temporalResolution)
            {
                currentEnd = sorted[i].EndTime;
            }
            else
            {
                int bestOffset = NumericOrdering.IndexOfMax<T>(new ReadOnlySpan<T>(scores, runStart, i - runStart));
                merged.Add((currentStart, currentEnd, scores[runStart + bestOffset], currentDescription));
                runStart = i;
                currentStart = sorted[i].StartTime;
                currentEnd = sorted[i].EndTime;
                currentDescription = sorted[i].Description;
            }
        }

        int lastBestOffset = NumericOrdering.IndexOfMax<T>(new ReadOnlySpan<T>(scores, runStart, sorted.Count - runStart));
        merged.Add((currentStart, currentEnd, scores[runStart + lastBestOffset], currentDescription));

        return merged;
    }

    #endregion

    #region NeuralNetworkBase Implementation

    /// <inheritdoc/>
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Mirrors <see cref="PredictCore"/> instead of inheriting the base's sequential walk over
    /// <c>Layers</c>. That walk is not this model's topology: <c>Layers</c> holds two independent
    /// encoder stacks (audio and visual), the temporal and cross-modal attention blocks and four
    /// task heads, and chaining them end to end feeds each stage an activation the next was never
    /// built to receive. It also bypasses the audio front-end entirely, handing the raw rank-1
    /// waveform straight to the first layer.
    /// </para>
    /// <para>
    /// Training therefore runs the same audio path inference does -- log-mel, VGGish per segment,
    /// then the audio encoder -- so the gradients the optimizer sees correspond to the computation
    /// the model actually performs. A single training tensor is the audio waveform, which is the
    /// interpretation <see cref="PredictCore"/> already fixes for this model.
    /// </para>
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => EncodeAudioTensor(input);

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {

        return Accelerate(input, () =>
        {
            var audioFeatures = EncodeAudio(input);
            return Tensor<T>.FromVector(audioFeatures);
        });
    }

    // UpdateParameters applied a GRADIENT STEP, but its one-argument form is the value setter and every caller passes values -- the override corrupted the model. Removed under AIDN082.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "AudioVisualEventLocalizationNetwork",
            FeatureCount = _embeddingDimension,
            Complexity = _numEncoderLayers * 2 + 4,
            Description = "Audio-visual event localization network for temporal and spatial event detection"
        };
        metadata.AdditionalInfo["EmbeddingDimension"] = _embeddingDimension;
        metadata.AdditionalInfo["TemporalResolution"] = _temporalResolution;
        metadata.AdditionalInfo["NumEncoderLayers"] = _numEncoderLayers;
        metadata.AdditionalInfo["NumEventCategories"] = _supportedCategories.Count;
        metadata.AdditionalInfo["ParameterCount"] = ParameterCount;
        return metadata;
    }

    #endregion
}
