using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Segmentation;

/// <summary>
/// Cutie: Cutting-edge Video Instance Segmentation with transformer memory.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Cutie is designed for semi-supervised video object segmentation (VOS).
/// Given a mask for an object in the first frame, Cutie tracks and segments that object
/// throughout the entire video with high accuracy.
/// </para>
/// <para>
/// <b>For Beginners:</b> Cutie tracks objects in video. You provide a mask showing
/// where the object is in the first frame, and Cutie finds that same object in all
/// following frames - even when it moves, changes shape, or gets partially hidden.
///
/// Key features:
/// - Object permanence understanding (tracks objects even when briefly occluded)
/// - Efficient memory management for long videos
/// - High-quality mask predictions
/// - Multi-object tracking support
///
/// Example usage (native mode for training):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
/// var model = new Cutie&lt;double&gt;(arch);
/// var masks = model.TrackObject(videoFrames, initialMask);
/// </code>
///
/// Example usage (ONNX mode for inference):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
/// var model = new Cutie&lt;double&gt;(arch, "cutie.onnx");
/// var masks = model.TrackObject(videoFrames, initialMask);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "Putting the Object Back into Video Object Segmentation"
/// https://arxiv.org/abs/2310.12982
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Putting the Object Back into Video Object Segmentation",
    "https://arxiv.org/abs/2310.12982",
    Year = 2024,
    Authors = "Ho Kei Cheng, Seoung Wug Oh, Brian Price, Joon-Young Lee, Alexander Schwing")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, WeightDecay = 0.001,
                ReferenceBatchSize = 16,
                Source = "Cheng et al. 2024, Sec. 4: the AdamW optimizer with a learning rate of 1e-4, "
                        + "a batch size of 16 and a weight decay of 0.001.")]
public partial class Cutie<T> : NeuralNetworkBase<T>, AiDotNet.Interfaces.IVideoMaskPropagation<T>
{
    private readonly CutieOptions _options;

    #region Execution Mode

    /// <summary>
    /// Indicates whether this model uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// The ONNX inference session for the model.
    /// </summary>
    private readonly InferenceSession? _onnxSession;

    /// <summary>
    /// Path to the ONNX model file.
    /// </summary>
    private readonly string? _onnxModelPath;

    #endregion

    #region Native Mode Fields

    /// <summary>
    /// The optimizer used for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;

    /// <summary>
    /// Input frame height.
    /// </summary>
    private readonly int _inputHeight;

    /// <summary>
    /// Input frame width.
    /// </summary>
    private readonly int _inputWidth;

    /// <summary>
    /// Number of input channels.
    /// </summary>
    private readonly int _inputChannels;

    /// <summary>
    /// Feature dimension for the model.
    /// </summary>
    private readonly int _numFeatures;

    /// <summary>
    /// Maximum size of the memory bank.
    /// </summary>
    private readonly int _memorySize;

    /// <summary>
    /// Memory bank storing key-value pairs for object tracking.
    /// </summary>
    private readonly List<(Tensor<T> Key, Tensor<T> Value)> _memoryBank;

    #endregion

    #region Properties

    /// <summary>
    /// Gets whether this model uses native mode (true) or ONNX mode (false).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets whether training is supported (only in native mode).
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the input height.
    /// </summary>
    internal int InputHeight => _inputHeight;

    /// <summary>
    /// Gets the input width.
    /// </summary>
    internal int InputWidth => _inputWidth;

    /// <summary>
    /// Gets the maximum memory size.
    /// </summary>
    internal int MemorySize => _memorySize;

    /// <summary>
    /// Gets the current number of items in the memory bank.
    /// </summary>
    internal int CurrentMemoryCount => _memoryBank.Count;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Cutie model using native layers for training and inference.
    /// </summary>
    /// <param name="architecture">Architecture for the segmentation network.</param>
    /// <param name="optimizer">Optional optimizer for training. Default: Adam.</param>
    /// <param name="lossFunction">Optional loss function. Default: Binary cross-entropy.</param>
    /// <param name="numFeatures">Feature dimension (default: 256).</param>
    /// <param name="memorySize">Maximum memory bank size (default: 50).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Create a trainable Cutie model:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
    /// var model = new Cutie&lt;double&gt;(arch);
    /// </code>
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public Cutie()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.BinaryClassification,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 1))
    {
    }

    public Cutie(
        NeuralNetworkArchitecture<T> architecture,
        CutieOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new CutieOptions();
        _options.Validate();
        Options = _options;
        if (_options.NumFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumFeatures), _options.NumFeatures, "Feature dimension must be at least 1.");
        if (_options.MemorySize < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.MemorySize), _options.MemorySize, "Memory size must be at least 1.");

        _useNativeMode = true;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;
        _inputChannels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        _memorySize = _options.MemorySize;
        _memoryBank = [];

        _lossFunction = lossFunction ?? new BinaryCrossEntropyLoss<T>();
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a Cutie model using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained ONNX model.</param>
    /// <param name="memorySize">Maximum memory bank size (default: 50).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained model
    /// in ONNX format. Training is not supported in ONNX mode.
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
    ///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
    /// var model = new Cutie&lt;double&gt;(arch, "cutie.onnx");
    /// var masks = model.TrackObject(frames, initialMask);
    /// </code>
    /// </para>
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    public Cutie(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        CutieOptions? options = null)
        : base(architecture: architecture, new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new CutieOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"Cutie ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;
        _inputChannels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _memorySize = _options.MemorySize;
        _memoryBank = [];
        _lossFunction = new BinaryCrossEntropyLoss<T>();

        try
        {
            _onnxSession = new InferenceSession(onnxModelPath);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex);
        }

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Tracks and segments an object across video frames.
    /// </summary>
    /// <param name="frames">List of video frames.</param>
    /// <param name="initialMask">Object mask for the first frame.</param>
    /// <returns>List of segmentation masks for each frame.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main method for tracking objects.
    /// Provide video frames and a mask showing the object in the first frame.
    /// The method returns masks for the object in all frames.
    /// </para>
    /// </remarks>
    public List<Tensor<T>> TrackObject(List<Tensor<T>> frames, Tensor<T> initialMask)
    {
        if (frames is null || frames.Count == 0)
            throw new ArgumentException("Frames list cannot be null or empty.", nameof(frames));
        if (initialMask is null)
            throw new ArgumentNullException(nameof(initialMask));

        ClearMemory();
        var masks = new List<Tensor<T>>();

        for (int i = 0; i < frames.Count; i++)
        {
            var frame = frames[i];
            bool hasBatch = frame.Rank == 4;
            if (!hasBatch) frame = AddBatchDimension(frame);

            Tensor<T> mask;
            if (i == 0)
            {
                mask = ProcessFirstFrame(initialMask);
            }
            else
            {
                mask = PropagateFromMemory(frame);
            }

            UpdateMemory(frame, mask);

            if (!hasBatch) mask = RemoveBatchDimension(mask);
            masks.Add(mask);
        }

        return masks;
    }

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.IVideoMaskPropagation<T>.PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame) =>
        ComputerVision.Segmentation.Common.VideoMaskOps.Run(frames, mask, maskFrame, anyFrame: false, nameof(Cutie<T>), (video, regions) =>
        {
            if (!_useNativeMode)
                throw new NotSupportedException(
                    "Mask propagation requires native mode because the ONNX model accepts only frame images.");

            // The memory of another video is put back afterwards.
            var banks = new[] { _memoryBank };
            var kept = banks.Select(bank => bank.ToArray()).ToArray();
            bool training = IsTrainingMode;
            SetTrainingMode(false);
            try
            {
                return ComputerVision.Segmentation.Common.VideoMaskOps.EachObject(video.Count, regions, region =>
                    TrackObject(video, Engine.Reshape(region, new[] { 1, 1, region.Shape[0], region.Shape[1] })));
            }
            finally
            {
                SetTrainingMode(training);
                for (int i = 0; i < banks.Length; i++)
                {
                    banks[i].Clear();
                    banks[i].AddRange(kept[i]);
                }
            }
        });

    /// <summary>
    /// Segments a single frame using the current memory state.
    /// </summary>
    /// <param name="frame">Input video frame.</param>
    /// <returns>Segmentation mask for the frame.</returns>
    public Tensor<T> SegmentFrame(Tensor<T> frame)
    {
        if (frame is null)
            throw new ArgumentNullException(nameof(frame));

        bool hasBatch = frame.Rank == 4;
        if (!hasBatch) frame = AddBatchDimension(frame);

        var mask = PropagateFromMemory(frame);

        if (!hasBatch) mask = RemoveBatchDimension(mask);
        return mask;
    }

    /// <summary>
    /// Adds a new object to track by storing its features in memory.
    /// </summary>
    /// <param name="frame">Frame containing the object.</param>
    /// <param name="mask">Mask indicating the object location.</param>
    public void AddObject(Tensor<T> frame, Tensor<T> mask)
    {
        if (frame is null)
            throw new ArgumentNullException(nameof(frame));
        if (mask is null)
            throw new ArgumentNullException(nameof(mask));

        if (frame.Rank == 3) frame = AddBatchDimension(frame);
        if (mask.Rank == 3) mask = AddBatchDimension(mask);

        var features = EncodeImage(frame);
        var objectFeatures = EncodeObject(features, mask);

        // Store key-value pair in memory
        _memoryBank.Add(CreateMemoryEntry(features, objectFeatures));
        TrimMemory();
    }

    /// <summary>
    /// Clears the memory bank.
    /// </summary>
    public void ClearMemory() => _memoryBank.Clear();

    #endregion

    #region Inference

    /// <summary>
    /// Performs a forward pass through the network.
    /// </summary>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var result = input;
        foreach (var layer in Layers)
        {
            result = layer.Forward(result);
        }
        return result;
    }

    /// <summary>
    /// Performs inference using the ONNX model.
    /// </summary>
    private Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = TensorCopyHelper.CastLogical<T, float>(input).ToArray();

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = _onnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new Tensor<float>(outputTensor.ToDenseTensor().Buffer.ToArray(), [(int)outputTensor.Length])
            .Cast<T>().ToArray();

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return SegmentFrame(input);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
        {
            return new Dictionary<string, Tensor<T>>
            {
                ["ONNXOutput"] = PredictOnnx(input)
            };
        }

        EnsureLayerRandomSeedsWired();

        bool hasBatch = input.Rank == 4;
        var frame = hasBatch ? input : AddBatchDimension(input);
        var activations = new Dictionary<string, Tensor<T>>();

        // Cutie is a grouped graph rather than a sequential stack. In particular,
        // the object encoder consumes image features concatenated with a mask, so
        // the base sequential activation walker feeds it 32 channels instead of
        // the required 33. Follow the same grouped path as training and expose one
        // meaningful activation per stage.
        var imageFeatures = EncodeImage(frame);
        activations["ImageEncoder"] = imageFeatures;

        var provisionalMask = Engine.ReduceMean(imageFeatures, new[] { 1 }, keepDims: true);
        var objectFeatures = EncodeObject(imageFeatures, provisionalMask);
        activations["ObjectEncoder"] = objectFeatures;

        _memoryBank.Add(CreateMemoryEntry(imageFeatures, objectFeatures));
        Tensor<T> attended;
        try
        {
            attended = AttendToMemory(imageFeatures);
        }
        finally
        {
            _memoryBank.RemoveAt(_memoryBank.Count - 1);
        }

        activations["MemoryAttention"] = attended;
        activations["MaskDecoder"] = DecodeMask(attended, frame.Shape[2], frame.Shape[3]);
        return activations;
    }

    /// <summary>
    /// Training forward. Cutie's layers are used in GROUPS (image encoder 0-4, object encoder 5-6,
    /// memory attention 10-13, mask decoder 14+), so the base sequential walk over ALL <c>Layers</c>
    /// would optimize a graph inference never runs. Plain <see cref="SegmentFrame"/> is not enough
    /// either: with an empty memory bank its attention short-circuits and the object encoder is never
    /// invoked, so layer groups 5-6 and 10-13 would receive NO gradients and collapse post-training.
    /// This grouped forward encodes a reference-memory entry from the input UNDER THE SAME TAPE (so the
    /// object encoder trains), then runs the tape-aware memory attention (which now always executes
    /// layers 10-13) and the mask decoder — covering every trainable group in one differentiable graph.
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        EnsureLayerRandomSeedsWired();

        bool hasBatch = input.Rank == 4;
        var frame = hasBatch ? input : AddBatchDimension(input);

        // 1. Image encoder (layers 0-4).
        var features = EncodeImage(frame);

        // 2. Build a reference-memory entry UNDER THE TAPE so the object encoder (layers 5-6) trains.
        //    Derive a provisional single-channel mask from the encoded features (tape-aware channel-mean)
        //    at exactly the feature resolution the object encoder expects — no ground-truth mask is
        //    available on the training forward, and this keeps the whole memory path differentiable.
        var provisionalMask = Engine.ReduceMean(features, new[] { 1 }, keepDims: true); // [B,1,h,w]
        var objectFeatures = EncodeObject(features, provisionalMask);                    // layers 5-6

        // 3. Temporarily register the tape-connected memory entry for the attention pass, then remove it
        //    so the training forward leaves no residue in the inference-time memory bank.
        _memoryBank.Add(CreateMemoryEntry(features, objectFeatures));
        Tensor<T> attended;
        try
        {
            attended = AttendToMemory(features); // tape-aware attention + layers 10-13
        }
        finally
        {
            _memoryBank.RemoveAt(_memoryBank.Count - 1);
        }

        // 4. Mask decoder (layers 14+).
        var mask = DecodeMask(attended, frame.Shape[2], frame.Shape[3]);
        return hasBatch ? mask : RemoveBatchDimension(mask);
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// Frame 0's result is the user's mask itself; the caller then stores frame 0 with it in memory.
    /// </summary>
    /// <remarks>
    /// This used to return the mask after a nearest-neighbour round trip through the stride-16 feature grid, which
    /// snapped it to 16-pixel blocks, and it also stored frame 0 a second time on top of the caller's update.
    /// </remarks>
    private Tensor<T> ProcessFirstFrame(Tensor<T> mask)
        => (mask.Rank == 3 ? AddBatchDimension(mask) : mask).Clone();

    private Tensor<T> PropagateFromMemory(Tensor<T> frame)
    {
        if (_useNativeMode)
        {
            var features = EncodeImage(frame);
            var attended = AttendToMemory(features);
            return DecodeMask(attended, frame.Shape[2], frame.Shape[3]);
        }
        else
        {
            return PredictOnnx(frame);
        }
    }

    private void UpdateMemory(Tensor<T> frame, Tensor<T> mask)
    {
        var features = EncodeImage(frame);
        var downsampledMask = DownsampleMask(ComputerVision.Segmentation.Common.VideoMaskOps.PadToStride(mask), features.Shape[2], features.Shape[3]);
        var objectFeatures = EncodeObject(features, downsampledMask);

        _memoryBank.Add(CreateMemoryEntry(features, objectFeatures));
        TrimMemory();
    }

    private void TrimMemory()
    {
        while (_memoryBank.Count > _memorySize)
            _memoryBank.RemoveAt(0);
    }

    private Tensor<T> EncodeImage(Tensor<T> frame)
    {
        // Use first 5 layers (image encoder)
        var features = ComputerVision.Segmentation.Common.VideoMaskOps.PadToStride(frame);
        for (int i = 0; i < 5 && i < Layers.Count; i++)
        {
            features = Layers[i].Forward(features);
        }
        return features;
    }

    private Tensor<T> EncodeObject(Tensor<T> imageFeatures, Tensor<T> mask)
    {
        var concat = ConcatenateChannels(imageFeatures, mask);

        // Use object encoder layers (indices 5-6)
        var features = concat;
        for (int i = 5; i < 7 && i < Layers.Count; i++)
        {
            features = Layers[i].Forward(features);
        }
        return features;
    }

    /// <summary>
    /// The memory entry Cutie stores for a frame: a key from the image features through the key projection
    /// (layer 8) and a value from the object (mask) encoder through the value projection (layer 9).
    /// </summary>
    private (Tensor<T> Key, Tensor<T> Value) CreateMemoryEntry(Tensor<T> imageFeatures, Tensor<T> objectFeatures)
    {
        var key = Layers.Count > 8 ? Layers[8].Forward(imageFeatures) : imageFeatures;
        var value = Layers.Count > 9 ? Layers[9].Forward(objectFeatures) : objectFeatures;
        return (key, value);
    }

    /// <summary>
    /// Space-time memory attention: each query pixel reads a softmax over every pixel of every memory frame.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The query is the current frame's image features through the query projection (layer 7). For query pixel
    /// <c>j</c> the weight of memory pixel <c>i</c> (any position, any stored frame) is
    /// <c>softmax_i(q_j . k_i / sqrt(C))</c>, and the readout is <c>sum_i w_ij v_i</c>. The softmax is the engine's
    /// max-subtracted one, so large scores cannot overflow.
    /// </para>
    /// <para>
    /// This used to score each memory entry only at the query's own pixel and normalize over the entries, with the
    /// key and the value being the same object-encoder tensor. With one entry the weight was exactly 1, so every
    /// frame after the first got the same mask whatever its content, and an object that moved could never be
    /// matched.
    /// </para>
    /// <para>
    /// Every operation is a tape-recorded engine op, and the attention layers 10-13 always run (even with an
    /// empty memory) so the training graph reaches them.
    /// </para>
    /// </remarks>
    private Tensor<T> AttendToMemory(Tensor<T> imageFeatures)
    {
        Tensor<T> attended = imageFeatures;
        if (_memoryBank.Count > 0)
        {
            attended = ReadMemory(imageFeatures);
        }

        for (int i = 10; i < 14 && i < Layers.Count; i++)
        {
            attended = Layers[i].Forward(attended);
        }

        return attended;
    }

    /// <summary>
    /// The space-time memory readout <c>[B, Cv, h, w]</c> for the current frame's image features (see
    /// <see cref="AttendToMemory"/>).
    /// </summary>
    internal Tensor<T> ReadMemory(Tensor<T> imageFeatures)
    {
        var query = Layers.Count > 7 ? Layers[7].Forward(imageFeatures) : imageFeatures;
        int batch = query.Shape[0], channels = query.Shape[1], height = query.Shape[2], width = query.Shape[3];

        var keys = new Tensor<T>[_memoryBank.Count];
        var values = new Tensor<T>[_memoryBank.Count];
        int valueChannels = _memoryBank[0].Value.Shape[1];
        for (int m = 0; m < _memoryBank.Count; m++)
        {
            var (key, value) = _memoryBank[m];
            keys[m] = MemoryTokens(key, batch, channels);
            values[m] = MemoryTokens(value, batch, valueChannels);
        }

        var memoryKeys = Engine.TensorConcatenate(keys, 2);                                     // [B, C, N]
        var memoryValues = Engine.TensorConcatenate(values, 2);                                 // [B, Cv, N]
        T scale = NumOps.FromDouble(1.0 / Math.Sqrt(channels));
        int pixels = height * width, memoryPixels = memoryKeys.Shape[2];
        var queryTokens = Engine.TensorPermute(Engine.Reshape(query, [batch, channels, pixels]), [0, 2, 1]); // [B, HW, C]
        var valuesByToken = Engine.TensorPermute(memoryValues, [0, 2, 1]);                      // [B, N, Cv]

        // Query pixels in blocks: each query pixel's softmax runs over its own row of scores only, so blocks give the
        // same readout as one [B, HW, N] score tensor - which at 480x854 with a 50-entry bank was 131 million scores
        // (525 MB in float) and at 1080p exceeded the tensor length limit.
        int block = (int)Math.Max(1, Math.Min(pixels, MemoryScoreBlockElements / Math.Max(1L, (long)batch * memoryPixels)));
        var reads = new List<Tensor<T>>((pixels + block - 1) / block);
        for (int start = 0; start < pixels; start += block)
        {
            int count = Math.Min(block, pixels - start);
            var queryBlock = count == pixels
                ? queryTokens
                : Engine.TensorSlice(queryTokens, [0, start, 0], [batch, count, channels]);     // [B, b, C]
            var scores = ComputeFiniteMemoryAttentionScoreForTokens(queryBlock, memoryKeys, scale); // [B, b, N]
            var weights = Engine.Softmax(scores, axis: -1);
            reads.Add(Engine.BatchMatMul(weights, valuesByToken));                              // [B, b, Cv]
        }

        var read = reads.Count == 1 ? reads[0] : Engine.TensorConcatenate(reads.ToArray(), 1); // [B, HW, Cv]
        return Engine.Reshape(Engine.TensorPermute(read, [0, 2, 1]), [batch, valueChannels, height, width]);
    }

    /// <summary>The most query-by-memory scores <see cref="ReadMemory"/> materializes at once (4M per block).</summary>
    internal const long MemoryScoreBlockElements = 4L * 1024 * 1024;

    /// <summary>A memory map <c>[b, C, h, w]</c> as tokens <c>[B, C, h*w]</c>; a single-sample memory serves every sample.</summary>
    private Tensor<T> MemoryTokens(Tensor<T> map, int batch, int channels)
    {
        if (map.Shape[1] != channels)
            throw new InvalidOperationException(
                $"A memory tensor has {map.Shape[1]} channels where {channels} were expected.");
        var tokens = Engine.Reshape(map, [map.Shape[0], channels, map.Shape[2] * map.Shape[3]]);
        if (map.Shape[0] == batch) return tokens;
        if (map.Shape[0] != 1)
            throw new InvalidOperationException(
                $"The memory holds {map.Shape[0]} samples but the query has {batch}.");
        return Engine.TensorBroadcastTo(tokens, [batch, channels, tokens.Shape[2]]);
    }

    /// <summary>
    /// Computes the scaled query-to-memory scores <c>[B, HW, N]</c> (query pixels by memory pixels) and rejects
    /// non-finite results before they can enter the max-subtracted softmax. Max subtraction stabilizes
    /// exponentiation, but it cannot repair an overflowed dot product: Infinity - Infinity is NaN.
    /// </summary>
    /// <param name="query">The query map <c>[B, C, h, w]</c>.</param>
    /// <param name="keys">The memory keys as tokens <c>[B, C, N]</c>, every pixel of every memory frame.</param>
    /// <param name="scale">The score scale, <c>1 / sqrt(C)</c>.</param>
    internal Tensor<T> ComputeFiniteMemoryAttentionScore(Tensor<T> query, Tensor<T> keys, T scale)
    {
        int batch = query.Shape[0], channels = query.Shape[1], pixels = query.Shape[2] * query.Shape[3];
        var queryTokens = Engine.TensorPermute(Engine.Reshape(query, [batch, channels, pixels]), [0, 2, 1]);
        return ComputeFiniteMemoryAttentionScoreForTokens(queryTokens, keys, scale);
    }

    /// <summary>
    /// <see cref="ComputeFiniteMemoryAttentionScore"/> for query pixels already laid out as tokens <c>[B, P, C]</c>,
    /// returning <c>[B, P, N]</c>; <see cref="ReadMemory"/> calls it on one block of query pixels at a time.
    /// </summary>
    internal Tensor<T> ComputeFiniteMemoryAttentionScoreForTokens(Tensor<T> queryTokens, Tensor<T> keys, T scale)
    {
        var score = Engine.TensorMultiplyScalar(Engine.BatchMatMul(queryTokens, keys), scale);
        // A compiled training step traces the score and does not read it on the host, so the check runs eagerly only.
        if (score.LazySource is { IsRealized: false }) return score;
        try
        {
            using var finiteMask = Engine.TensorIsFinite(score);
            if (Engine.TensorMinValue(finiteMask) == AiDotNet.Tensors.Bit.False)
            {
                // The tensor reduction keeps the common finite path on-device. Locate the offending
                // element only after failure so the established exception type and indexed diagnostic
                // remain unchanged without downloading every healthy score in GPU execution.
                var flatScore = Engine.Reshape(score, [score.Length]);
                var nonFinite = Engine.TensorWhere(
                    Engine.TensorIsFinite(flatScore), Engine.TensorZerosLike(flatScore), Engine.TensorOnesLike(flatScore));
                var offending = Engine.TensorNonzero(nonFinite);
                if (offending.Length > 0)
                {
                    int first = offending[0, 0];
                    throw new ArithmeticException(
                        $"Memory attention score[{first}] is non-finite; query/key magnitudes overflowed the dot product.");
                }

                throw new ArithmeticException(
                    "Memory attention score is non-finite; query/key magnitudes overflowed the dot product.");
            }

            return score;
        }
        catch
        {
            score.Dispose();
            throw;
        }
    }

    // The mask of a frame of the given size, which the encoder padded.
    private Tensor<T> DecodeMask(Tensor<T> features, int height, int width)
    {
        // Mask decoder (layers 14+). The decoder stack ALREADY interleaves its own UpsamplingLayer(2)
        // between conv blocks (see CreateDefaultCutieLayers), so it upsamples the feature map back
        // toward the input resolution on its own. The previous code ALSO called Upsample2x before each
        // decoder layer — doubling on top of the layer's own doubling (x4 per upsampling block) — which
        // exploded the spatial size to hundreds of pixels, ran the convs at that blown-up resolution
        // (~80 s per forward) and produced a wrong-size, degenerate mask. Just walk the decoder layers.
        var decoded = features;
        for (int i = 14; i < Layers.Count; i++)
            decoded = Layers[i].Forward(decoded);

        int paddedHeight = ComputerVision.Segmentation.Common.VideoMaskOps.Padded(height), paddedWidth = ComputerVision.Segmentation.Common.VideoMaskOps.Padded(width);

        // The decoder's strided upsampling may land a power-of-two short of the input resolution;
        // finish with vectorized 2x nearest upsamples until BOTH axes reach the target.
        while (decoded.Shape[2] < paddedHeight || decoded.Shape[3] < paddedWidth)
            decoded = Upsample2x(decoded);

        // Upsample2x doubles BOTH axes, so it can overshoot: when only one axis was short it still
        // doubles the already-correct one, and a non-power-of-two gap lands past the target. Crop each
        // axis back to the padded resolution (tape-aware narrow at offset 0) regardless of the gap shape.
        if (decoded.Shape[2] > paddedHeight)
            decoded = Engine.TensorNarrow(decoded, dim: 2, start: 0, length: paddedHeight);
        if (decoded.Shape[3] > paddedWidth)
            decoded = Engine.TensorNarrow(decoded, dim: 3, start: 0, length: paddedWidth);

        return ComputerVision.Segmentation.Common.VideoMaskOps.CropFromStride(decoded, height, width);
    }

    private Tensor<T> DownsampleMask(Tensor<T> mask, int targetH, int targetW)
        => NearestResizeFirstChannel(mask, targetH, targetW);

    /// <summary>
    /// Nearest-neighbour resize of channel 0 to <c>[batch, 1, targetH, targetW]</c>: output pixel (h, w) reads
    /// source pixel <c>(min(floor(h * srcH / targetH), srcH - 1), min(floor(w * srcW / targetW), srcW - 1))</c>,
    /// with the scale computed as <c>srcH / targetH</c> first, as before.
    /// </summary>
    private Tensor<T> NearestResizeFirstChannel(Tensor<T> mask, int targetH, int targetW)
    {
        var rows = NearestSourceIndices(mask.Shape[2], targetH);
        var cols = NearestSourceIndices(mask.Shape[3], targetW);
        var firstChannel = Engine.TensorNarrow(mask, 1, 0, 1);
        return Engine.TensorIndexSelect(Engine.TensorIndexSelect(firstChannel, rows, 2), cols, 3);
    }

    private static Tensor<int> NearestSourceIndices(int source, int target)
    {
        double scale = (double)source / target;
        var indices = new int[target];
        for (int i = 0; i < target; i++)
        {
            indices[i] = Math.Max(0, Math.Min((int)(i * scale), source - 1));
        }

        return new Tensor<int>(indices, [target]);
    }

    private Tensor<T> ConcatenateChannels(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorConcatenate([a, b], axis: 1);
    }

    private Tensor<T> Upsample2x(Tensor<T> input)
        // Nearest-neighbor 2x upsample via the vectorized, tape-tracked Engine op (the same call
        // UpsamplingLayer uses). The previous scalar b*c*h*w loop with rank-4 indexers
        // (output[b,c,h*2,w*2] = ...) heap-allocated an int[4] per element access and, called
        // repeatedly across the mask decoder's upsampling ladder, made a single [3,32,32] forward
        // take ~46 s and time out Training. Engine.Upsample is a single vectorized kernel.
        => Engine.Upsample(input, 2, 2);

    // Tape-tracked reshapes (Engine.Reshape), NOT raw Data.Span copies into a fresh Tensor: the copy
    // produced a tensor with no GradFn, severing the autograd tape at the batch-axis add/remove so no
    // gradient flowed back into the encoder/decoder during training.
    private Tensor<T> AddBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, new[] { 1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2] });

    private Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, new[] { tensor.Shape[1], tensor.Shape[2], tensor.Shape[3] });

    #endregion

    #region Layer Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
        {
            ClearLayers();
            return;
        }

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultCutieLayers(
                inputChannels: _inputChannels,
                inputHeight: _inputHeight,
                inputWidth: _inputWidth,
                numFeatures: _numFeatures));
        }
    }

    #endregion

    #region Serialization

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "Cutie" },
            { "Description", "Cutting-edge Video Instance Segmentation" },
            { "InputHeight", _inputHeight },
            { "InputWidth", _inputWidth },
            { "InputChannels", _inputChannels },
            { "NumFeatures", _numFeatures },
            { "MemorySize", _memorySize },
            { "UseNativeMode", _useNativeMode }
        };

        if (!_useNativeMode && _onnxModelPath != null)
        {
            additionalInfo["OnnxModelPath"] = _onnxModelPath;
        }

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion
}
