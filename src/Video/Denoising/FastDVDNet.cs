using AiDotNet.Optimizers;
using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Denoising;

/// <summary>
/// FastDVDNet: Towards Real-Time Deep Video Denoising Without Flow Estimation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> FastDVDNet removes noise from video while preserving details
/// and maintaining temporal consistency across frames. Unlike image denoisers,
/// it uses multiple frames to reduce noise more effectively.
///
/// Key advantages:
/// - Real-time video denoising
/// - No optical flow computation needed
/// - Handles various noise levels
/// - Preserves temporal consistency
///
/// Example usage:
/// <code>
/// var model = new FastDVDNet&lt;double&gt;(arch);
/// var denoisedFrames = model.Denoise(noisyFrames, noiseLevel: 25);
/// </code>
/// </para>
/// <para>
/// <b>Technical Details:</b>
/// - Two-stage denoising pipeline
/// - Stage 1: Denoise groups of 3 frames
/// - Stage 2: Fuse stage 1 outputs temporally
/// - Noise map as additional input for noise-level adaptation
/// </para>
/// <para>
/// <b>Reference:</b> "FastDVDnet: Towards Real-Time Deep Video Denoising Without Flow Estimation"
/// https://arxiv.org/abs/1907.01361
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FastDVDnet: Towards Real-Time Deep Video Denoising Without Flow Estimation",
    "https://arxiv.org/abs/1907.01361",
    Year = 2020,
    Authors = "Matias Tassano, Julie Delon, Thomas Veit")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 96,
                DecayRate = 0.1, Milestones = [50, 60],
                Schedule = LearningRateSchedulerType.MultiStep,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Tassano et al. 2020, Sec. 4: the ADAM algorithm with its other "
                        + "hyper-parameters at their defaults, a mini-batch size of 96 over 80 epochs, "
                        + "and a learning rate starting at 1e-3 for the first 50 epochs then changing to "
                        + "1e-4 for the following 10.")]
public partial class FastDVDNet<T> : VideoDenoisingBase<T>
{
    private readonly FastDVDNetOptions _options;

    #region Fields

    private readonly bool _useNativeMode;
    private readonly InferenceSession? _onnxSession;
    private readonly string? _onnxModelPath;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private int _numFeatures;
    private int _numInputFrames;
    private int _imageHeight;
    private int _imageWidth;

    #endregion

    #region Properties

    internal bool UseNativeMode => _useNativeMode;
    /// <inheritdoc />
    public override bool SupportsTraining => _useNativeMode;
    internal int NumFeatures => _numFeatures;
    internal int NumInputFrames => _numInputFrames;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public FastDVDNet()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 3))
    {
    }

    public FastDVDNet(
        NeuralNetworkArchitecture<T> architecture,
        FastDVDNetOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture: architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new FastDVDNetOptions();
        _options.Validate();
        Options = _options;

        _useNativeMode = true;
        _numFeatures = _options.NumFeatures;
        _numInputFrames = _options.NumInputFrames;
        _imageHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _imageWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    // The official train_fastdvdnet.py uses torch.optim.Adam at 1e-3.
                    InitialLearningRate = _options.LearningRate,
                    Beta1 = 0.9,
                    Beta2 = 0.999,
                    Epsilon = 1e-8,
                    UseAdaptiveLearningRate = false,
                    UseAdaptiveBetas = false,
                    UseAMSGrad = false
                }));

        InitializeLayers();
    }

    public FastDVDNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        FastDVDNetOptions? options = null)
        : base(architecture: architecture, new MeanSquaredErrorLoss<T>())
    {
        _options = options ?? new FastDVDNetOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"FastDVDNet ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        // Validated after the path check so a missing model file reports itself as
        // FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _numFeatures = _options.NumFeatures;
        _numInputFrames = _options.NumInputFrames;
        _imageHeight = architecture.InputHeight > 0 ? architecture.InputHeight : 480;
        _imageWidth = architecture.InputWidth > 0 ? architecture.InputWidth : 854;
        _lossFunction = new MeanSquaredErrorLoss<T>();

        try { _onnxSession = new InferenceSession(onnxModelPath); }
        catch (Exception ex) { throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex); }

        InitializeLayers();
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Denoises a sequence of video frames.
    /// </summary>
    /// <param name="frames">Noisy video frames.</param>
    /// <param name="noiseLevel">Estimated noise standard deviation (sigma, typically 0-75).</param>
    public List<Tensor<T>> Denoise(List<Tensor<T>> frames, double noiseLevel = 25.0)
    {
        var denoised = new List<Tensor<T>>();
        // The two-stage cascade reads exactly five frames (FastDVDnet.forward).
        int halfWindow = CascadeFrames / 2;

        for (int i = 0; i < frames.Count; i++)
        {
            var inputFrames = new List<Tensor<T>>();
            for (int j = -halfWindow; j <= halfWindow; j++)
            {
                int idx = MathHelper.Clamp(i + j, 0, frames.Count - 1);
                inputFrames.Add(frames[idx]);
            }

            var denoisedFrame = DenoiseFrame(inputFrames, noiseLevel);
            denoised.Add(denoisedFrame);
        }

        return denoised;
    }

    /// <summary>
    /// Denoises a single frame using neighboring frames.
    /// </summary>
    public Tensor<T> DenoiseFrame(List<Tensor<T>> neighborFrames, double noiseLevel = 25.0)
    {
        if (neighborFrames is null)
            throw new ArgumentNullException(nameof(neighborFrames));
        if (_useNativeMode && neighborFrames.Count != CascadeFrames)
            throw new ArgumentException($"FastDVDnet denoises the center of exactly {CascadeFrames} frames; got {neighborFrames.Count}.", nameof(neighborFrames));

        var noiseMap = CreateNoiseMap(neighborFrames[0], noiseLevel);
        var stacked = StackFramesWithNoiseMap(neighborFrames, noiseMap);

        return _useNativeMode ? Forward(stacked) : PredictOnnx(stacked);
    }

    /// <summary>
    /// Estimates the noise level in a frame.
    /// </summary>
    public override double EstimateNoiseLevel(Tensor<T> frame)
    {
        // Handle both 4D [N, C, H, W] and 3D [C, H, W] or 2D [H, W] tensors
        int h, w;
        if (frame.Rank == 4)
        {
            h = frame.Shape[2];
            w = frame.Shape[3];
        }
        else if (frame.Rank == 3)
        {
            h = frame.Shape[1];
            w = frame.Shape[2];
        }
        else
        {
            h = frame.Shape[0];
            w = frame.Shape[1];
        }

        // Laplacian MAD estimate on the first [height, width] plane (first batch element, first channel)
        var plane = Engine.Reshape(Engine.TensorNarrow(Engine.Reshape(frame, [frame.Length]), 0, 0, h * w), [1, h, w]);
        return LaplacianNoiseSigma(plane);
    }

    /// <summary>
    /// Adds synthetic noise to frames for testing.
    /// </summary>
    public Tensor<T> AddGaussianNoise(Tensor<T> frame, double sigma)
    {
        var random = RandomHelper.CreateSecureRandom();

        // One Gaussian draw per element, in element order
        double scale = sigma / 255.0;
        var draws = new double[frame.Length];
        for (int i = 0; i < draws.Length; i++)
        {
            draws[i] = random.NextGaussian() * scale;
        }

        var noise = new Tensor<double>(draws, frame._shape).Cast<T>();
        return Engine.TensorClamp(Engine.TensorAdd(frame, noise), NumOps.Zero, NumOps.One);
    }

    #endregion

    #region Private Methods

    // Layers per denoising block (see LayerHelper.CreateDefaultFastDVDNetLayers): InputCvBlock 4, two DownBlocks
    // 6 each, two UpBlocks 6 each, OutputCvBlock 3. The first block's layers come first, then the second block's.
    private const int DenBlockLayerCount = 31;

    // True when InitializeLayers built the FastDVDnet graph; a caller-supplied layer list runs as a plain chain
    // whatever its length.
    private bool _defaultCascade;
    private const int CascadeFrames = 5;

    /// <inheritdoc />
    /// <remarks>
    /// Accepts the stacked window <c>[B, 5C + 1, H, W]</c> that <see cref="DenoiseFrame"/> builds (five frames then a
    /// noise map) and returns the denoised center frame <c>[B, C, H, W]</c>. Any other input is read as a frame
    /// sequence <c>[N, C, H, W]</c> (or one frame <c>[C, H, W]</c>): every frame is denoised from the five frames
    /// around it (indexes clamped at the ends) with a noise map at the sequence's estimated noise level.
    /// </remarks>
    protected override Tensor<T> Forward(Tensor<T> input) => RunCascade(input);

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => RunCascade(PreprocessFrames(input));

    private Tensor<T> RunCascade(Tensor<T> input)
    {
        if (!_defaultCascade || Layers.Count != 2 * DenBlockLayerCount)
        {
            // A caller-supplied layer list is not the FastDVDnet graph; run it as the chain it was given.
            var result = input;
            foreach (var layer in Layers) result = layer.Forward(result);
            return result;
        }

        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        bool unbatched = input.Rank == 3;
        var x = unbatched ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (x.Rank != 4)
            throw new ArgumentException($"FastDVDNet expects [N, C, H, W] frames or a stacked [B, {CascadeFrames}C + 1, H, W] window; got rank {input.Rank}.", nameof(input));

        Tensor<T> frames, noiseMap;
        if (x.Shape[1] == CascadeFrames * channels + 1)
        {
            frames = Engine.TensorNarrow(x, 1, 0, CascadeFrames * channels);
            noiseMap = Engine.TensorNarrow(x, 1, CascadeFrames * channels, 1);
        }
        else
        {
            (frames, noiseMap) = BuildWindows(x);
            channels = x.Shape[1];
        }

        var output = DenoiseWindows(frames, noiseMap, channels);
        return unbatched ? Engine.Reshape(output, new[] { output.Shape[1], output.Shape[2], output.Shape[3] }) : output;
    }

    // [N, C, H, W] frame sequence -> [N, 5C, H, W] windows centered on each frame, and [N, 1, H, W] noise maps at the
    // sequence's Laplacian noise estimate (the noise map carries sigma on the frames' own scale, as sigma / 255 does
    // for 8-bit frames in the reference). Both are built from engine operations on the sequence, never from its host
    // storage, so a compiled training plan records them and recomputes them from each step's clip rather than
    // replaying the clip it was traced on.
    private (Tensor<T> Frames, Tensor<T> NoiseMap) BuildWindows(Tensor<T> sequence)
    {
        int n = sequence.Shape[0], c = sequence.Shape[1], h = sequence.Shape[2], w = sequence.Shape[3];
        int half = CascadeFrames / 2;

        // Frame i's window is frames i-2..i+2, indexes clamped at the ends; the gather order lays the five frames of
        // each window out consecutively, so the reshape stacks them along the channel axis.
        var order = new int[n * CascadeFrames];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < CascadeFrames; j++)
                order[i * CascadeFrames + j] = MathHelper.Clamp(i + j - half, 0, n - 1);
        var gathered = Engine.TensorIndexSelect(sequence, new Tensor<int>(order, new[] { order.Length }), 0);
        var windows = Engine.Reshape(gathered, new[] { n, CascadeFrames * c, h, w });

        var sigma = NoiseSigmaTensor(sequence, h, w);
        var noiseMap = Engine.TensorBroadcastTo(Engine.Reshape(sigma, new[] { 1, 1, 1, 1 }), new[] { n, 1, h, w });
        return (windows, noiseMap);
    }

    // EstimateNoiseLevel as a one-element tensor: the MAD of the 4-neighbour Laplacian over the interior of the first
    // [H, W] plane, divided by 0.6745 * sqrt(20). The median is the upper one, as TensorKthvalue(count / 2 + 1)
    // gives in LaplacianNoiseSigma.
    internal Tensor<T> NoiseSigmaTensor(Tensor<T> sequence, int h, int w)
    {
        if (h < 3 || w < 3) return new Tensor<T>(new[] { 1 });

        var plane = Engine.Reshape(Engine.TensorNarrow(Engine.Reshape(sequence, new[] { sequence.Length }), 0, 0, h * w),
            new[] { h, w });
        Tensor<T> Shifted(int dh, int dw) =>
            Engine.TensorNarrow(Engine.TensorNarrow(plane, 0, 1 + dh, h - 2), 1, 1 + dw, w - 2);
        var neighbours = Engine.TensorAdd(
            Engine.TensorAdd(Shifted(-1, 0), Shifted(1, 0)),
            Engine.TensorAdd(Shifted(0, -1), Shifted(0, 1)));
        var laplacian = Engine.TensorSubtract(Engine.TensorMultiplyScalar(Shifted(0, 0), NumOps.FromDouble(4.0)), neighbours);
        var magnitude = Engine.Reshape(Engine.TensorAbs(laplacian), new[] { (h - 2) * (w - 2) });
        // The 0.5 quantile's higher neighbour is element count / 2 of the ascending order: the upper median, which
        // TensorQuantile records in a compiled graph (TensorSort, with its index output, cannot be captured).
        var median = Engine.TensorQuantile(magnitude, 0.5, 0, true, AiDotNet.Tensors.Engines.QuantileInterpolation.Higher);
        // Divided, not multiplied by the reciprocal, so it rounds exactly as LaplacianNoiseSigma does.
        return Engine.TensorDivideScalar(median, NumOps.FromDouble(0.6745 * Math.Sqrt(20.0)));
    }

    // FastDVDnet.forward (models.py): the first block denoises the triplets (0,1,2), (1,2,3) and (2,3,4) with shared
    // weights, the second block denoises their three outputs. Frames whose sides are not multiples of four are
    // reflect-padded first and the result cropped back (the reference's temp_denoise).
    private Tensor<T> DenoiseWindows(Tensor<T> frames, Tensor<T> noiseMap, int channels)
    {
        int h = frames.Shape[2], w = frames.Shape[3];
        int padH = (4 - h % 4) % 4, padW = (4 - w % 4) % 4;
        if (padH > 0 || padW > 0)
        {
            var pad = new[] { 0, padW, 0, padH };
            frames = Engine.PadNd(frames, pad, AiDotNet.Tensors.Engines.PadMode.Reflect, NumOps.Zero);
            noiseMap = Engine.PadNd(noiseMap, pad, AiDotNet.Tensors.Engines.PadMode.Reflect, NumOps.Zero);
        }

        var f = new Tensor<T>[CascadeFrames];
        for (int k = 0; k < CascadeFrames; k++)
            f[k] = Engine.TensorNarrow(frames, 1, k * channels, channels);

        var x20 = RunDenBlock(0, f[0], f[1], f[2], noiseMap);
        var x21 = RunDenBlock(0, f[1], f[2], f[3], noiseMap);
        var x22 = RunDenBlock(0, f[2], f[3], f[4], noiseMap);
        var output = RunDenBlock(DenBlockLayerCount, x20, x21, x22, noiseMap);

        if (padH > 0 || padW > 0)
            output = Engine.TensorNarrow(Engine.TensorNarrow(output, 2, 0, h), 3, 0, w);
        return output;
    }

    // DenBlock.forward: a U-Net over cat(in0, noise, in1, noise, in2, noise) whose output is subtracted from in1.
    private Tensor<T> RunDenBlock(int start, Tensor<T> in0, Tensor<T> in1, Tensor<T> in2, Tensor<T> noiseMap)
    {
        int i = start;
        Tensor<T> ConvBnRelu(Tensor<T> t)
        {
            var y = Engine.ReLU(Layers[i + 1].Forward(Layers[i].Forward(t)));
            i += 2;
            return y;
        }

        Tensor<T> Next(Tensor<T> t) => Layers[i++].Forward(t);

        var x0 = ConvBnRelu(Engine.TensorConcatenate(new[] { in0, noiseMap, in1, noiseMap, in2, noiseMap }, 1));
        x0 = ConvBnRelu(x0);                                         // InputCvBlock
        var x1 = ConvBnRelu(ConvBnRelu(ConvBnRelu(x0)));             // DownBlock 0
        var x2 = ConvBnRelu(ConvBnRelu(ConvBnRelu(x1)));             // DownBlock 1
        x2 = Next(Next(ConvBnRelu(ConvBnRelu(x2))));                 // UpBlock 2: CvBlock, conv, pixel shuffle
        x1 = Next(Next(ConvBnRelu(ConvBnRelu(Engine.TensorAdd(x1, x2))))); // UpBlock 1
        var x = Next(ConvBnRelu(Engine.TensorAdd(x0, x1)));          // OutputCvBlock
        return Engine.TensorSubtract(in1, x);
    }

    private Tensor<T> PredictOnnx(Tensor<T> input)
    {
        if (_onnxSession is null) throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = TensorCopyHelper.CastLogical<T, float>(input).ToArray();

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_onnxSession.InputMetadata.Keys.First(), onnxInput) };

        using var results = _onnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputData = new Tensor<float>(outputTensor.ToDenseTensor().Buffer.ToArray(), [(int)outputTensor.Length])
            .Cast<T>().ToArray();

        return new Tensor<T>(outputTensor.Dimensions.ToArray(), new Vector<T>(outputData));
    }

    private Tensor<T> CreateNoiseMap(Tensor<T> frame, double noiseLevel)
    {
        // Handle all tensor ranks correctly to avoid IndexOutOfRangeException
        int h, w;
        if (frame.Rank == 4)
        {
            // 4D tensor: [batch, channels, height, width]
            h = frame.Shape[2];
            w = frame.Shape[3];
        }
        else if (frame.Rank == 3)
        {
            // 3D tensor: [channels, height, width]
            h = frame.Shape[1];
            w = frame.Shape[2];
        }
        else
        {
            // 2D tensor: [height, width]
            h = frame.Shape[0];
            w = frame.Shape[1];
        }

        return Tensor<T>.CreateDefault([1, 1, h, w], NumOps.FromDouble(noiseLevel / 255.0));
    }

    private Tensor<T> StackFramesWithNoiseMap(List<Tensor<T>> frames, Tensor<T> noiseMap)
    {
        var first = frames[0];

        // Validate that 4D inputs have batch size == 1
        if (first.Rank == 4 && first.Shape[0] != 1)
        {
            throw new ArgumentException(
                $"Input frames must have batch size 1, but got {first.Shape[0]}. " +
                "Process each batch element separately.", nameof(frames));
        }

        // Handle all tensor ranks correctly to avoid IndexOutOfRangeException
        int c, h, w;
        if (first.Rank == 4)
        {
            // 4D tensor: [batch, channels, height, width]
            c = first.Shape[1];
            h = first.Shape[2];
            w = first.Shape[3];
        }
        else if (first.Rank == 3)
        {
            // 3D tensor: [channels, height, width]
            c = first.Shape[0];
            h = first.Shape[1];
            w = first.Shape[2];
        }
        else
        {
            // 2D tensor: [height, width] - treat as single channel
            c = 1;
            h = first.Shape[0];
            w = first.Shape[1];
        }

        int totalChannels = c * frames.Count + 1; // frames + noise map
        var stacked = new Tensor<T>([1, totalChannels, h, w]);

        // Use fixed frame size to avoid buffer overflow with batched inputs (N > 1)
        int frameSize = c * h * w;
        int offset = 0;
        foreach (var frame in frames)
        {
            // Only copy single-frame data (first batch if batched input)
            // This handles 2D [H,W], 3D [C,H,W] and 4D [N,C,H,W] inputs correctly
            frame.Data.Span.Slice(0, frameSize).CopyTo(stacked.Data.Span.Slice(offset, frameSize));
            offset += frameSize;
        }

        // Add noise map (single channel, same H x W)
        int noiseMapSize = h * w;
        noiseMap.Data.Span.Slice(0, noiseMapSize).CopyTo(stacked.Data.Span.Slice(offset, noiseMapSize));

        return stacked;
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input) => Denoise(input);

    /// <inheritdoc/>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer ?? base.GetOrCreateBaseOptimizer();

    #endregion

    #region Serialization

    protected override void InitializeLayers()
    {
        _defaultCascade = false;
        if (!_useNativeMode) { ClearLayers(); return; }

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
            Layers.AddRange(Architecture.Layers);
        else
        {
            _defaultCascade = true;
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            Layers.AddRange(LayerHelper<T>.CreateDefaultFastDVDNetLayers(ch, _imageHeight, _imageWidth, _numFeatures, _numInputFrames));
        }
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "FastDVDNet" }, { "NumFeatures", _numFeatures },
            { "NumInputFrames", _numInputFrames }
        },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : []
    };





    #endregion

    #region Base Class Abstract Methods

    /// <inheritdoc/>
    public override Tensor<T> Denoise(Tensor<T> noisyFrames)
    {
        var preprocessed = PreprocessFrames(noisyFrames);
        var output = _useNativeMode ? Forward(preprocessed) : PredictOnnx(preprocessed);
        return PostprocessOutput(output);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames)
    {
        return NormalizeFrames(rawFrames);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput)
    {
        return DenormalizeFrames(modelOutput);
    }

    #endregion

}
