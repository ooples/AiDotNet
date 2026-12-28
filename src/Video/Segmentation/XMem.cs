using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Segmentation;

/// <summary>
/// XMem: Long-Term Video Object Segmentation with Atkinson-Shiffrin memory model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// XMem is designed for tracking objects in very long videos using a three-tier
/// memory system inspired by human memory.
/// </para>
/// <para>
/// <b>For Beginners:</b> XMem can track objects in hour-long videos without
/// running out of memory. It uses three types of memory:
/// - Sensory memory: Very recent frames (high detail, fast to forget)
/// - Working memory: Important recent frames (moderate detail)
/// - Long-term memory: Key historical frames (compressed, permanent)
///
/// Example usage (native mode for training):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
/// var model = new XMem&lt;double&gt;(arch);
/// var masks = model.TrackObjectLongTerm(videoFrames, initialMask);
/// </code>
///
/// Example usage (ONNX mode for inference):
/// <code>
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 480, inputWidth: 854, inputDepth: 3);
/// var model = new XMem&lt;double&gt;(arch, "xmem.onnx");
/// var masks = model.TrackObjectLongTerm(videoFrames, initialMask);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> "XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model"
/// https://arxiv.org/abs/2207.07115
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("XMem: Long-Term Video Object Segmentation with an Atkinson-Shiffrin Memory Model",
    "https://arxiv.org/abs/2207.07115",
    Year = 2022,
    Authors = "Ho Kei Cheng, Alexander G. Schwing")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Frames, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, WeightDecay = 0.05,
                ReferenceBatchSize = 16, Phase = TrainingPhase.PreTraining,
                Source = "Cheng and Schwing 2022, Sec. 4: AdamW with a learning rate of 1e-5 and a "
                        + "weight decay of 0.05, for 150K iterations at a batch size of 16 in static "
                        + "image pre-training.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-5, WeightDecay = 0.05,
                ReferenceBatchSize = 8, Phase = TrainingPhase.FineTuning,
                Source = "Cheng and Schwing 2022, Sec. 4: main training runs 110K iterations at a batch "
                        + "size of 8, otherwise as the pre-training stage.")]
public partial class XMem<T> : NeuralNetworkBase<T>, AiDotNet.Interfaces.IVideoMaskPropagation<T>
{
    private readonly XMemOptions _options;

    #region Execution Mode

    private readonly bool _useNativeMode;

    #endregion

    #region ONNX Mode Fields

    private readonly InferenceSession? _onnxSession;
    private readonly string? _onnxModelPath;

    #endregion

    #region Native Mode Fields

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => base.TrainingOptimizer;

    private readonly ILossFunction<T> _lossFunction;
    private readonly int _inputHeight;
    private readonly int _inputWidth;
    private readonly int _inputChannels;
    private readonly int _numFeatures;
    private readonly int _sensoryMemorySize;
    private readonly int _workingMemorySize;
    private readonly int _longTermMemorySize;

    // Memory banks (three-tier system). Each entry pairs the frame's key (the query encoder's features, shared by
    // query and memory as in XMem) with its value (the mask-weighted features, compressed for the older tiers).
    [Scratch]
    private readonly List<(Tensor<T> Key, Tensor<T> Value)> _sensoryMemory;
    [Scratch]
    private readonly List<(Tensor<T> Key, Tensor<T> Value)> _workingMemory;
    [Scratch]
    private readonly List<(Tensor<T> Key, Tensor<T> Value)> _longTermMemory;

    #endregion

    #region Properties

    internal bool UseNativeMode => _useNativeMode;
    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;
    internal int InputHeight => _inputHeight;
    internal int InputWidth => _inputWidth;
    internal int SensoryMemoryCount => _sensoryMemory.Count;
    internal int WorkingMemoryCount => _workingMemory.Count;
    internal int LongTermMemoryCount => _longTermMemory.Count;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an XMem model using native layers for training and inference.
    /// </summary>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public XMem()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.BinaryClassification,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 1))
    {
    }

    public XMem(
        NeuralNetworkArchitecture<T> architecture,
        XMemOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new XMemOptions();
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;
        _inputChannels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        _sensoryMemorySize = _options.SensoryMemorySize;
        _workingMemorySize = _options.WorkingMemorySize;
        _longTermMemorySize = _options.LongTermMemorySize;

        _sensoryMemory = [];
        _workingMemory = [];
        _longTermMemory = [];

        _lossFunction = lossFunction ?? new BinaryCrossEntropyLoss<T>();
        // Cheng and Schwing train XMem with AdamW at 1e-5 and weight decay 0.05.
        // Keep the optimizer injectable, but make the native default reproduce those
        // settings instead of silently using the framework's generic Adam defaults.
        var trainingOptimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = _options.LearningRate,
                    WeightDecay = _options.WeightDecay,
                    UseAdaptiveLearningRate = false,
                }));
        if (optimizer is null) AdoptConfiguredOptimizer(trainingOptimizer);
        else SetBaseTrainOptimizer(trainingOptimizer);

        InitializeLayers();
    }

    /// <summary>
    /// Creates an XMem model using a pretrained ONNX model for inference.
    /// </summary>
    public XMem(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        XMemOptions? options = null)
        : base(architecture: architecture, new BinaryCrossEntropyLoss<T>())
    {
        _options = options ?? new XMemOptions();
        Options = _options;
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"XMem ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        _inputHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _inputWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;
        _inputChannels = architecture.InputDepth > 0 ? architecture.InputDepth : 3;
        _numFeatures = _options.NumFeatures;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _sensoryMemorySize = _options.SensoryMemorySize;
        _workingMemorySize = _options.WorkingMemorySize;
        _longTermMemorySize = _options.LongTermMemorySize;

        _sensoryMemory = [];
        _workingMemory = [];
        _longTermMemory = [];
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
    /// Tracks an object through a long video sequence.
    /// </summary>
    public List<Tensor<T>> TrackObjectLongTerm(List<Tensor<T>> frames, Tensor<T> initialMask)
    {
        if (frames is null || frames.Count == 0)
            throw new ArgumentException("Frames list cannot be null or empty.", nameof(frames));
        if (initialMask is null)
            throw new ArgumentNullException(nameof(initialMask));

        ClearAllMemory();
        var masks = new List<Tensor<T>>();

        for (int i = 0; i < frames.Count; i++)
        {
            var frame = frames[i];
            bool hasBatch = frame.Rank == 4;
            if (!hasBatch) frame = AddBatchDimension(frame);

            Tensor<T> mask;
            if (i == 0)
            {
                mask = InitializeWithMask(initialMask);
            }
            else
            {
                mask = SegmentWithMemory(frame);
            }

            UpdateMemoryHierarchy(frame, mask, i);

            if (!hasBatch) mask = RemoveBatchDimension(mask);
            masks.Add(mask);
        }

        return masks;
    }

    /// <inheritdoc/>
    Tensor<T> AiDotNet.Interfaces.IVideoMaskPropagation<T>.PropagateMask(Tensor<T> frames, Tensor<T> mask, int maskFrame)
    {
        if (!_useNativeMode)
            throw new NotSupportedException("The XMem ONNX adapter accepts only an image. Use the native model to propagate a mask.");

        return ComputerVision.Segmentation.Common.VideoMaskOps.Run(frames, mask, maskFrame, anyFrame: false, nameof(XMem<T>), (video, regions) =>
        {
            // The memory of another video is put back afterwards.
            var banks = new[] { _sensoryMemory, _workingMemory, _longTermMemory };
            var kept = banks.Select(bank => bank.ToArray()).ToArray();
            bool training = IsTrainingMode;
            SetTrainingMode(false);
            try
            {
                return ComputerVision.Segmentation.Common.VideoMaskOps.EachObject(video.Count, regions, region =>
                    TrackObjectLongTerm(video, Engine.Reshape(region, new[] { 1, 1, region.Shape[0], region.Shape[1] })));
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
    }

    /// <summary>
    /// Segments a single frame using the memory hierarchy.
    /// </summary>
    public Tensor<T> SegmentFrame(Tensor<T> frame)
    {
        if (frame is null)
            throw new ArgumentNullException(nameof(frame));

        bool hasBatch = frame.Rank == 4;
        if (!hasBatch) frame = AddBatchDimension(frame);

        var mask = SegmentWithMemory(frame);

        if (!hasBatch) mask = RemoveBatchDimension(mask);
        return mask;
    }

    /// <summary>
    /// Clears all memory banks.
    /// </summary>
    public void ClearAllMemory()
    {
        _sensoryMemory.Clear();
        _workingMemory.Clear();
        _longTermMemory.Clear();
    }

    /// <summary>
    /// Gets memory statistics.
    /// </summary>
    public (int Sensory, int Working, int LongTerm) GetMemoryStats() =>
        (_sensoryMemory.Count, _workingMemory.Count, _longTermMemory.Count);

    #endregion

    #region Inference

    private Tensor<T> Forward(Tensor<T> input)
    {
        var result = input;
        foreach (var layer in Layers)
        {
            result = layer.Forward(result);
        }
        return result;
    }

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

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => SegmentFrame(input);

    /// <summary>
    /// Routes training through XMem's grouped encoder, memory-read, and decoder graph.
    /// </summary>
    /// <remarks>
    /// XMem's layer list contains parallel memory projections, so the base class's flat
    /// sequential walk is not a valid XMem forward pass. Keeping these operations on the
    /// tensor engine also preserves the autodiff graph through every trainable layer group.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is not supported in ONNX mode.");

        EnsureLayerRandomSeedsWired();

        bool hasBatch = input.Rank == 4;
        var frame = hasBatch ? input : AddBatchDimension(input);
        var mask = SegmentWithMemory(frame);
        return hasBatch ? mask : RemoveBatchDimension(mask);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
        {
            return new Dictionary<string, Tensor<T>>
            {
                ["Output"] = PredictOnnx(input).Clone(),
            };
        }

        bool hasBatch = input.Rank == 4;
        var frame = hasBatch ? input : AddBatchDimension(input);
        var activations = new Dictionary<string, Tensor<T>>();

        void Record(int layerIndex, Tensor<T> value) =>
            activations[$"Layer_{layerIndex}_{Layers[layerIndex].GetType().Name}"] = value.Clone();

        var queryFeatures = frame;
        for (int i = 0; i < 4 && i < Layers.Count; i++)
        {
            queryFeatures = Layers[i].Forward(queryFeatures);
            Record(i, queryFeatures);
        }

        Tensor<T> RunMemoryBranch(List<(Tensor<T> Key, Tensor<T> Value)> memory, int startLayer, int endLayer)
        {
            var branch = queryFeatures;
            for (int i = startLayer; i < endLayer && i < Layers.Count; i++)
            {
                branch = Layers[i].Forward(branch);
                Record(i, branch);
            }

            return memory.Count == 0
                ? branch
                : Engine.TensorAdd(branch, ReadMemory(queryFeatures, memory, branch._shape));
        }

        var sensory = RunMemoryBranch(_sensoryMemory, 4, 6);
        var working = RunMemoryBranch(_workingMemory, 6, 8);
        var longTerm = RunMemoryBranch(_longTermMemory, 8, 10);

        var current = ConcatenateChannels(ConcatenateChannels(sensory, working), longTerm);
        if (Layers.Count > 10)
        {
            current = Layers[10].Forward(current);
            Record(10, current);
        }

        for (int i = 11; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            Record(i, current);
        }

        return activations;
    }

    #endregion

    #region Private Methods

    /// <summary>
    /// Returns the user's mask as frame 0's result (the caller then stores frame 0 and this mask in memory).
    /// </summary>
    /// <remarks>
    /// The reference trackers output the given annotation for the frame it was given on. This used to return the
    /// mask after a nearest-neighbour round trip through the stride-16 feature grid, which snapped it to 16-pixel
    /// blocks (766 of 4096 pixels wrong for a 17x32 rectangle on a 64x64 clip).
    /// </remarks>
    private Tensor<T> InitializeWithMask(Tensor<T> mask)
    {
        if (mask.Rank == 3) mask = AddBatchDimension(mask);

        // The caller's mask itself is what the frame-0 result is; nothing below may alias it.
        return mask.Clone();
    }

    private Tensor<T> SegmentWithMemory(Tensor<T> frame)
    {
        if (_useNativeMode)
        {
            var queryFeatures = EncodeFrame(frame);
            // The paper decodes a memory readout together with query-encoder skip features.
            // In the compact native implementation each memory branch projects the current
            // query and adds its matching memory readout. This keeps an empty-memory forward
            // input-dependent and gives training a connected graph through all three stores.
            var sensoryResponse = ReadMemoryBranch(queryFeatures, _sensoryMemory, 4, 6);
            var workingResponse = ReadMemoryBranch(queryFeatures, _workingMemory, 6, 8);
            var longTermResponse = ReadMemoryBranch(queryFeatures, _longTermMemory, 8, 10);

            var fused = FuseMemoryResponses(sensoryResponse, workingResponse, longTermResponse);
            return DecodeMask(fused, frame.Shape[2], frame.Shape[3]);
        }
        else
        {
            return PredictOnnx(frame);
        }
    }

    private Tensor<T> ReadMemoryBranch(
        Tensor<T> queryFeatures,
        List<(Tensor<T> Key, Tensor<T> Value)> memory,
        int startLayer,
        int endLayer)
    {
        var projectedQuery = queryFeatures;
        for (int i = startLayer; i < endLayer && i < Layers.Count; i++)
        {
            projectedQuery = Layers[i].Forward(projectedQuery);
        }

        if (memory.Count == 0)
            return projectedQuery;

        var memoryReadout = ReadMemory(queryFeatures, memory, projectedQuery._shape);
        return Engine.TensorAdd(projectedQuery, memoryReadout);
    }

    private void UpdateMemoryHierarchy(Tensor<T> frame, Tensor<T> mask, int frameIndex)
    {
        var features = EncodeFrame(frame);
        var maskedFeatures = CreateMaskedFeatures(features, mask);

        _sensoryMemory.Add((features, maskedFeatures));

        // Promotion compresses the value only: the key stays in the query encoder's space so every tier can be
        // matched against the current frame's key.
        while (_sensoryMemory.Count > _sensoryMemorySize)
        {
            var promoted = _sensoryMemory[0];
            _sensoryMemory.RemoveAt(0);
            _workingMemory.Add((promoted.Key, CompressFeatures(promoted.Value, _numFeatures / 2)));
        }

        while (_workingMemory.Count > _workingMemorySize)
        {
            var promoted = _workingMemory[0];
            _workingMemory.RemoveAt(0);
            _longTermMemory.Add((promoted.Key, CompressFeatures(promoted.Value, _numFeatures / 4)));
        }

        while (_longTermMemory.Count > _longTermMemorySize)
            _longTermMemory.RemoveAt(0);
    }

    private Tensor<T> EncodeFrame(Tensor<T> frame)
    {
        var features = frame;
        for (int i = 0; i < 4 && i < Layers.Count; i++)
        {
            features = Layers[i].Forward(features);
        }
        return features;
    }

    private Tensor<T> CreateMaskedFeatures(Tensor<T> features, Tensor<T> mask)
    {
        var downsampledMask = DownsampleMask(mask, features.Shape[2], features.Shape[3]);

        // Every channel scaled by the mask's first channel
        var maskPlane = Engine.TensorNarrow(downsampledMask, 1, 0, 1);
        return Engine.TensorMultiply(features, Engine.TensorBroadcastTo(maskPlane, features._shape));
    }

    /// <summary>
    /// XMem's space-time memory read: every query pixel attends to every pixel of every stored frame in the tier.
    /// </summary>
    /// <param name="queryKey">The current frame's key <c>[B, Ck, h, w]</c> (the query encoder output).</param>
    /// <param name="memory">The tier's (key, value) entries.</param>
    /// <param name="shape">The readout shape <c>[B, Cv, h, w]</c>, the projected query's.</param>
    /// <remarks>
    /// The affinity of memory pixel <c>i</c> to query pixel <c>j</c> is <c>-|k_i - q_j|^2 / sqrt(Ck)</c>
    /// (<c>get_affinity</c> in XMem's memory_util.py); each query pixel keeps its
    /// <see cref="XMemOptions.MemoryTopK"/> highest affinities, softmaxes them and reads the memory values through
    /// the weights (<c>do_softmax</c> with top-k, then the value readout). This used to return the mean of the
    /// stored values, so the readout was the same for every query frame.
    /// </remarks>
    private Tensor<T> ReadMemory(Tensor<T> queryKey, List<(Tensor<T> Key, Tensor<T> Value)> memory, int[] shape)
    {
        int batch = queryKey.Shape[0], keyChannels = queryKey.Shape[1];
        int height = queryKey.Shape[2], width = queryKey.Shape[3];
        int valueChannels = shape[1];
        if (shape[2] != height || shape[3] != width)
            throw new InvalidOperationException(
                $"The memory readout grid {shape[2]}x{shape[3]} does not match the query key grid {height}x{width}.");

        var reads = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
        {
            var keys = new Tensor<T>[memory.Count];
            var values = new Tensor<T>[memory.Count];
            for (int m = 0; m < memory.Count; m++)
            {
                var (key, value) = memory[m];
                if (key.Shape[1] != keyChannels)
                    throw new InvalidOperationException(
                        $"A memory key has {key.Shape[1]} channels; the query key has {keyChannels}.");
                if (value.Shape[1] != valueChannels)
                    throw new InvalidOperationException(
                        $"A memory value has {value.Shape[1]} channels; this memory tier reads {valueChannels}.");
                // A memory written from a single-sample clip serves every query sample.
                int source = key.Shape[0] == batch ? b : 0;
                int pixels = key.Shape[2] * key.Shape[3];
                keys[m] = Engine.Reshape(Engine.TensorNarrow(key, 0, source, 1), [keyChannels, pixels]);
                values[m] = Engine.Reshape(
                    Engine.TensorNarrow(value, 0, source, 1), [valueChannels, value.Shape[2] * value.Shape[3]]);
            }

            var query = Engine.Reshape(Engine.TensorNarrow(queryKey, 0, b, 1), [keyChannels, height * width]);
            var read = AiDotNet.ComputerVision.Segmentation.Common.VideoTrackingOps.ReadMemory(
                Engine.TensorConcatenate(keys, 1), Engine.TensorConcatenate(values, 1), query, _options.MemoryTopK);
            reads[b] = Engine.Reshape(read, [1, valueChannels, height, width]);
        }

        return batch == 1 ? reads[0] : Engine.TensorConcatenate(reads, 0);
    }

    private Tensor<T> CompressFeatures(Tensor<T> features, int targetChannels)
    {
        // Simple compression by averaging groups of channels
        int srcChannels = features.Shape[1];
        int ratio = srcChannels / targetChannels;
        if (ratio < 1) return features;

        int batchSize = features.Shape[0];
        int height = features.Shape[2];
        int width = features.Shape[3];

        // Channel tc is the mean of source channels [tc * ratio, (tc + 1) * ratio)
        var grouped = Engine.Reshape(
            Engine.TensorNarrow(features, 1, 0, targetChannels * ratio),
            [batchSize, targetChannels, ratio, height, width]);
        return Engine.ReduceMean(grouped, [2], false);
    }

    private Tensor<T> FuseMemoryResponses(Tensor<T> sensory, Tensor<T> working, Tensor<T> longTerm)
    {
        var concat = ConcatenateChannels(sensory, working);
        concat = ConcatenateChannels(concat, longTerm);

        // Encoder: 0-3; memory branches: 4-9; memory fusion: 10.
        if (Layers.Count > 10)
        {
            return Layers[10].Forward(concat);
        }

        return concat;
    }

    /// <summary>
    /// Runs the decoder over the fused readout to produce the mask.
    /// </summary>
    /// <remarks>
    /// The decoder stack built by CreateDefaultXMemLayers ALREADY carries its own UpsamplingLayer(2)
    /// between convolution stages — four of them, which is exactly the stride-16 to full-resolution
    /// climb the paper describes ("iteratively upsamples by 2x at a time"), ending in a 1-channel
    /// sigmoid mask head. This method additionally called Upsample2x once per layer on top of that, so
    /// the mask was upsampled twice over and a 32x32 clip decoded to 2048x2048. Let the layers do the
    /// upsampling they were built to do, then trim any padding introduced by the encoder's strides.
    /// </remarks>
    private Tensor<T> DecodeMask(Tensor<T> features, int height, int width)
    {
        var decoded = features;
        // Decoder begins at 11. UpsamplingLayer instances in the layer list perform
        // the four 2x steps from stride 16 back to input resolution.
        for (int i = 11; i < Layers.Count; i++)
        {
            decoded = Layers[i].Forward(decoded);
        }

        // A 480 x 854 frame produces a 30 x 54 feature map and a 480 x 864 decoder output.
        // Trim bottom/right padding before the mask enters memory or is stacked with the prompt.
        if (decoded.Shape[2] > height) decoded = Engine.TensorNarrow(decoded, 2, 0, height);
        if (decoded.Shape[3] > width) decoded = Engine.TensorNarrow(decoded, 3, 0, width);
        return decoded.Contiguous();
    }

    private Tensor<T> ConcatenateChannels(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorConcatenate([a, b], axis: 1);
    }

    private Tensor<T> DownsampleMask(Tensor<T> mask, int targetH, int targetW)
        => NearestResizeFirstChannel(mask, targetH, targetW);

    /// <summary>
    /// Nearest-neighbour resize of channel 0 to <c>[batch, 1, targetH, targetW]</c>: output pixel (h, w) reads
    /// source pixel <c>(min(floor(h * srcH / targetH), srcH - 1), min(floor(w * srcW / targetW), srcW - 1))</c>.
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
        var indices = new int[target];
        for (int i = 0; i < target; i++)
        {
            indices[i] = Math.Min((int)((double)i * source / target), source - 1);
        }

        return new Tensor<int>(indices, [target]);
    }

    private Tensor<T> AddBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, [1, tensor.Shape[0], tensor.Shape[1], tensor.Shape[2]]);

    private Tensor<T> RemoveBatchDimension(Tensor<T> tensor)
        => Engine.Reshape(tensor, [tensor.Shape[1], tensor.Shape[2], tensor.Shape[3]]);

    #endregion

    #region Layer Initialization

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
            Layers.AddRange(LayerHelper<T>.CreateDefaultXMemLayers(
                inputChannels: _inputChannels,
                inputHeight: _inputHeight,
                inputWidth: _inputWidth,
                numFeatures: _numFeatures));

            PinMemoryFusionInputDepth();
        }
    }

    /// <summary>
    /// Pins the memory-fusion layer's input depth to the width of the concatenated memory readout.
    /// </summary>
    /// <remarks>
    /// ConvolutionalLayer resolves its input depth lazily from the first tensor that reaches it, and
    /// this model does NOT use its layers in list order — the encoder, the three memory branches, the
    /// fusion layer and the decoder are wired by SegmentWithMemory. So the fusion layer was pinned by
    /// a sequential shape walk to its list predecessor's width and then rejected the real readout with
    /// "Expected input depth 128, but got 448". 448 is sensory + working + long-term, exactly the
    /// total the layer factory computes for this layer and then never applies, since there is no
    /// constructor overload that takes an input depth. Resolve it up front instead.
    /// </remarks>
    private void PinMemoryFusionInputDepth()
    {
        const int MemoryFusionLayerIndex = 10;
        if (Layers.Count <= MemoryFusionLayerIndex) return;
        if (Layers[MemoryFusionLayerIndex] is not LayerBase<T> fusion) return;

        int fusedChannels = _numFeatures + (_numFeatures / 2) + (_numFeatures / 4);

        // The encoder is four stride-2 convolutions, so the readout is the frame reduced by 16.
        int featureHeight = Math.Max(1, _inputHeight / 16);
        int featureWidth = Math.Max(1, _inputWidth / 16);

        fusion.ResolveShapesOnly(new[] { fusedChannels, featureHeight, featureWidth });
    }

    #endregion

    #region Serialization

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "XMem" },
            { "Description", "Long-Term Video Object Segmentation with Hierarchical Memory" },
            { "InputHeight", _inputHeight },
            { "InputWidth", _inputWidth },
            { "InputChannels", _inputChannels },
            { "NumFeatures", _numFeatures },
            { "SensoryMemorySize", _sensoryMemorySize },
            { "WorkingMemorySize", _workingMemorySize },
            { "LongTermMemorySize", _longTermMemorySize },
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





    #endregion
}
