using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using AiDotNet.Video.Options;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Video.Enhancement;

/// <summary>
/// BasicVSR++ (Basic Video Super-Resolution++) for temporal video super-resolution.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// BasicVSR++ (Chan et al. 2022) improves upon BasicVSR with:
/// - Second-order grid propagation for better temporal modeling
/// - Flow-guided deformable alignment for accurate feature alignment
/// - Bidirectional propagation for utilizing both past and future frames
/// </para>
/// <para>
/// <b>Implementation fidelity note:</b> This native implementation realizes flow-guided
/// deformable alignment and SECOND-ORDER bidirectional grid propagation faithfully and
/// trains them end-to-end through the autodiff tape (see <see cref="Train"/>). Each
/// propagation step aggregates BOTH the immediately adjacent frame (i±1) and the second
/// neighbour (i±2), with the i→i±2 flow formed by COMPOSING the two adjacent flows
/// (Chan et al. 2022, Sec. 3.1); the deformable-alignment layer resolves its widened
/// (current + i±1 + i±2) input-channel count lazily on the first forward. One
/// simplification remains: the SPyNet flow estimator acts as a fixed sampling guide — its
/// warp keeps the sampled features on the tape (gradients reach the reconstruction
/// network) but SPyNet's own weights are not fine-tuned here, matching the common
/// "pre-trained flow" setup rather than the paper's fully joint training.
/// </para>
/// <para>
/// <b>For Beginners:</b> BasicVSR++ is a video super-resolution model that upscales
/// low-resolution videos to higher resolution while maintaining temporal consistency.
/// Unlike single-image methods (like RealESRGAN), it uses information from multiple
/// frames to produce sharper and more consistent results.
///
/// Key concepts:
/// 1. <b>Bidirectional Propagation:</b> Uses both past and future frames to enhance
///    the current frame, ensuring temporal coherence.
/// 2. <b>Optical Flow:</b> Estimates how pixels move between frames to align features.
/// 3. <b>Deformable Alignment:</b> Uses learned offsets to precisely align features
///    even with complex motions.
///
/// Example usage:
/// <code>
/// // Create architecture for video input
/// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 64, inputWidth: 64, inputDepth: 3);
///
/// // Create model with 4x upscaling
/// var model = new BasicVSRPlusPlus&lt;double&gt;(arch, scaleFactor: 4);
///
/// // Super-resolve video frames (shape: [numFrames, 3, H, W])
/// var highResFrames = model.EnhanceVideo(lowResFrames);
/// </code>
/// </para>
/// <para>
/// <b>Reference:</b> Chan et al., "BasicVSR++: Improving Video Super-Resolution with
/// Enhanced Propagation and Alignment", CVPR 2022. https://arxiv.org/abs/2104.13371
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("BasicVSR++: Improving Video Super-Resolution with Enhanced Propagation and Alignment",
    "https://arxiv.org/abs/2104.13371",
    Year = 2022,
    Authors = "Kelvin C.K. Chan, Shangchen Zhou, Xiangyu Xu, Chen Change Loy")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.99,
    Schedule = LearningRateSchedulerType.CosineAnnealing, TrainingSteps = 600000, MinLearningRate = 1e-7,
    Source = "Chan et al., BasicVSR_PlusPlus/configs/basicvsr_plusplus_reds4.py, generator and lr_config.")]
public partial class BasicVSRPlusPlus<T> : VideoSuperResolutionBase<T>, AiDotNet.Inference.IResolvesInferenceBranches
{
    private readonly BasicVSRPlusPlusOptions _options;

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
    /// The SPyNet flow estimator for optical flow between frames.
    /// </summary>
    private SpyNetLayer<T>? _flowEstimator;

    /// <summary>
    /// Feature extraction layer at the input.
    /// </summary>
    private ConvolutionalLayer<T>? _featExtract;

    /// <summary>
    /// Residual blocks for feature extraction.
    /// </summary>
    private readonly List<ResidualDenseBlock<T>> _residualBlocks;

    /// <summary>
    /// Deformable alignment modules for backward propagation.
    /// </summary>
    private readonly List<DeformableConvolutionalLayer<T>> _backwardAlignments;

    /// <summary>
    /// Deformable alignment modules for forward propagation.
    /// </summary>
    private readonly List<DeformableConvolutionalLayer<T>> _forwardAlignments;

    /// <summary>
    /// Propagation convolutions for backward pass.
    /// </summary>
    private readonly List<ConvolutionalLayer<T>> _backwardConvs;

    /// <summary>
    /// Propagation convolutions for forward pass.
    /// </summary>
    private readonly List<ConvolutionalLayer<T>> _forwardConvs;

    /// <summary>
    /// Upsampling layers using PixelShuffle.
    /// </summary>
    private readonly List<PixelShuffleLayer<T>> _upsampleLayers;

    /// <summary>
    /// The convolution before each pixel shuffle (mmagic upconv1 and upconv2; LeakyReLU 0.1).
    /// </summary>
    private readonly List<ConvolutionalLayer<T>> _upsampleConvs = [];

    /// <summary>
    /// conv_hr: the 64-channel convolution at the output resolution (LeakyReLU 0.1).
    /// </summary>
    private ConvolutionalLayer<T>? _convHr;

    /// <summary>
    /// Final convolution for output reconstruction.
    /// </summary>
    private ConvolutionalLayer<T>? _outputConv;

    // This object holds canonical indices, never a second copy of any weights.
    private BasicVsrPlusPlusGrid<T>? _grid;

    // The 2x extension retains its 3C deformable alignment and uses the same
    // six-level RGB flow estimator as the 4x grid on newly constructed models.
    private SpyNetFlowBlock<T>? _twoFoldFlow;

    /// <summary>
    /// The upscaling factor (2 or 4).
    /// </summary>
    private readonly int _scaleFactor;

    /// <summary>
    /// Number of feature channels in the network.
    /// </summary>
    private readonly int _numFeatures;

    /// <summary>
    /// Number of residual blocks.
    /// </summary>
    private readonly int _numResidualBlocks;

    /// <summary>
    /// Number of propagation iterations per direction.
    /// </summary>
    private readonly int _numPropagations;

    /// <summary>
    /// Learning rate for training.
    /// </summary>
    private readonly double _learningRate;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _paperOptimizer;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> PaperAdam()
        => _paperOptimizer ??= PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(
            this, learningRateOverride: _learningRate)
            ?? throw new InvalidOperationException("BasicVSR++ requires its Adam training recipe.");

    /// <summary>
    /// Test-only hook: when true, the first-order (i±1) warped neighbour is zeroed in every propagation
    /// step, leaving ONLY the second-order (i±2) contribution. This isolates the direct two-step
    /// propagation path so a test can prove that i→i±2 information transfer works, independent of the
    /// ordinary i±1 recurrence that would otherwise carry the same information transitively (2→1→0).
    /// Defaults to false, so production behaviour is unchanged.
    /// </summary>
    internal bool DisableFirstOrderPropagationForTesting { get; set; }

    /// <summary>
    /// Test-only hook: if set, invoked for each frame index during BACKWARD propagation with that frame's
    /// deformable-alignment input tensor [current | first-order warp | second-order warp] (channel-axis
    /// concatenation). Lets a test record and inspect the second-order channel slice
    /// (<c>[2·numFeatures, 3·numFeatures)</c>) to verify it responds to a two-step-away perturbation.
    /// Null in production, so it adds no overhead there.
    /// </summary>
    internal Action<int, Tensor<T>>? BackwardAlignInputRecorder { get; set; }

    #endregion

    #region Properties

    // These names are part of the saved format. Even an alias with no separately
    // owned weights has a generated auxiliary-layer group in historical files.
    // The 4x grid has none of the legacy layers, so enumeration must allow null.
    private ConvolutionalLayer<T>? FeatExtract => _featExtract;
    private ConvolutionalLayer<T>? OutputConv => _outputConv;
    private SpyNetLayer<T>? FlowEstimator => _flowEstimator;

    private ConvolutionalLayer<T> LegacyFeatureExtractor() => FeatExtract ?? throw new InvalidOperationException(
        $"{GetType().Name}: Native BasicVSR++ layers are not initialized. This member is only available in native mode after successful construction.");

    private ConvolutionalLayer<T> LegacyOutput() => OutputConv ?? throw new InvalidOperationException(
        $"{GetType().Name}: Native BasicVSR++ layers are not initialized. This member is only available in native mode after successful construction.");

    private SpyNetLayer<T> LegacyFlow() => FlowEstimator ?? throw new InvalidOperationException(
        $"{GetType().Name}: Flow estimator is only available in native mode after successful native-layer initialization.");

    /// <summary>
    /// Gets whether this model uses native mode (true) or ONNX mode (false).
    /// </summary>
    internal bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets whether training is supported (only in native mode).
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the upscaling factor for this model.
    /// </summary>
    internal int UpscaleFactor => _scaleFactor;

    /// <summary>
    /// Gets the number of feature channels.
    /// </summary>
    internal int NumFeatures => _numFeatures;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public BasicVSRPlusPlus()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.ThreeDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputHeight: 256, inputWidth: 256, inputDepth: 3,
            outputSize: 2))
    {
    }

    /// <summary>
    /// Creates a BasicVSR++ model for native training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Model settings supplied through AiModelBuilder. The native 4x RGB
    /// graph defaults to 64 feature channels, seven residual blocks in each of four propagation
    /// branches and a peak learning rate of 0.0001. The 2x extension retains its own layout.</param>
    public BasicVSRPlusPlus(
        NeuralNetworkArchitecture<T> architecture,
        BasicVSRPlusPlusOptions? options = null)
        : base(architecture: architecture, new CharbonnierLoss<T>())
    {
        _options = options ?? new BasicVSRPlusPlusOptions();
        _options.Validate();
        Options = _options;

        if (_options.ScaleFactor != 2 && _options.ScaleFactor != 4)
            throw new ArgumentOutOfRangeException(nameof(_options.ScaleFactor), "Scale factor must be 2 or 4.");
        if (_options.NumFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumFeatures), "Number of features must be at least 1.");
        if (_options.NumResidualBlocks < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumResidualBlocks), "Number of residual blocks must be at least 1.");

        _useNativeMode = true;
        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;
        _numFeatures = _options.NumFeatures;
        _numResidualBlocks = _options.NumResidualBlocks;
        _numPropagations = _options.NumPropagations;
        _learningRate = _options.LearningRate;
        SetBaseTrainOptimizer(PaperAdam());

        _residualBlocks = [];
        _backwardAlignments = [];
        _forwardAlignments = [];
        _backwardConvs = [];
        _forwardConvs = [];
        _upsampleLayers = [];

        InitializeNativeLayers(architecture);
    }

    /// <summary>
    /// Creates a BasicVSR++ model using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained ONNX model.</param>
    /// <param name="options">Architecture metadata matching the supplied ONNX model.</param>
    public BasicVSRPlusPlus(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        BasicVSRPlusPlusOptions? options = null)
        : base(architecture: architecture, new CharbonnierLoss<T>())
    {
        _options = options ?? new BasicVSRPlusPlusOptions();
        Options = _options;

        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"BasicVSR++ ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        _onnxModelPath = onnxModelPath;
        // Validated after the path checks so a missing model file reports itself
        // as FileNotFoundException rather than being pre-empted by the options.
        _options.Validate();

        _scaleFactor = _options.ScaleFactor;
        ScaleFactor = _options.ScaleFactor;
        _numFeatures = _options.NumFeatures;
        _numResidualBlocks = _options.NumResidualBlocks;
        _numPropagations = _options.NumPropagations;
        _learningRate = _options.LearningRate;
        SetBaseTrainOptimizer(PaperAdam());

        _residualBlocks = [];
        _backwardAlignments = [];
        _forwardAlignments = [];
        _backwardConvs = [];
        _forwardConvs = [];
        _upsampleLayers = [];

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

    private void InitializeNativeLayers(NeuralNetworkArchitecture<T> arch)
    {
        int height = arch.InputHeight > 0 ? arch.InputHeight : 64;
        int width = arch.InputWidth > 0 ? arch.InputWidth : 64;
        int channels = arch.InputDepth > 0 ? arch.InputDepth : 3;

        if (Architecture.Layers != null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else if (_scaleFactor == 4 && channels == 3)
        {
            _grid = new BasicVsrPlusPlusGrid<T>(Layers, _numFeatures, _numResidualBlocks, _numPropagations);
            return;
        }
        else
        {
            var layers = LayerHelper<T>.CreateBasicVSRPlusPlusLayers(
                channels, height, width,
                _numFeatures, _scaleFactor,
                _numResidualBlocks, _numPropagations,
                numLevels: 5, deformGroups: 8, growthChannels: 32).ToList();
            if (_scaleFactor == 2 && channels == 3)
            {
                // Keep the legacy helper's feature, alignment and upsampling
                // layers. The new flow estimator precedes them in Layers.
                (layers[0] as IDisposable)?.Dispose();
                layers.RemoveAt(0);
                _twoFoldFlow = new SpyNetFlowBlock<T>(Layers);
            }
            Layers.AddRange(layers);
        }

        BindNativeLayout();
    }

    // Older 2x and 4x files start with one SpyNetLayer. New RGB layouts start
    // with the first 7x7 convolution of the six-level SPyNet.
    private void BindNativeLayout()
    {
        if (Layers.Count == 0) return;
        if (Layers[0] is ConvolutionalLayer<T> && _scaleFactor == 4)
        {
            if (_grid is null)
                BuildFromConstructionSequence(() => _grid = new BasicVsrPlusPlusGrid<T>(new List<ILayer<T>>(), _numFeatures, _numResidualBlocks, _numPropagations));
            if (_grid is null || Layers.Count != _grid.LayerCount)
                throw new InvalidOperationException($"BasicVSR++ needs {_grid?.LayerCount ?? 0} layers for its grid, found {Layers.Count}.");
            return;
        }
        bool twoFold = _scaleFactor == 2 && Layers[0] is ConvolutionalLayer<T>;
        if (_grid is null && _outputConv is not null &&
            (twoFold ? _twoFoldFlow is not null && ReferenceEquals(_featExtract, Layers[_twoFoldFlow.Count])
                     : ReferenceEquals(_flowEstimator, Layers[0]))
            && ReferenceEquals(_outputConv, Layers[Layers.Count - 1])
            && _residualBlocks.Count == _numResidualBlocks) return;
        _grid = null;
        _residualBlocks.Clear();
        _backwardAlignments.Clear();
        _forwardAlignments.Clear();
        _backwardConvs.Clear();
        _forwardConvs.Clear();
        _upsampleConvs.Clear();
        _upsampleLayers.Clear();
        int idx = 0;

        if (twoFold)
        {
            _flowEstimator = null;
            if (_twoFoldFlow is null)
                BuildFromConstructionSequence(() => _twoFoldFlow = new SpyNetFlowBlock<T>(new List<ILayer<T>>()));
            idx = _twoFoldFlow is not null ? _twoFoldFlow.Count : 0;
        }
        else
        {
            _twoFoldFlow = null;
            _flowEstimator = (SpyNetLayer<T>)Layers[idx++];
        }

        // Feature extraction
        _featExtract = (ConvolutionalLayer<T>)Layers[idx++];

        // Residual blocks
        for (int i = 0; i < _numResidualBlocks; i++)
            _residualBlocks.Add((ResidualDenseBlock<T>)Layers[idx++]);

        // Deformable alignment + propagation convolutions per propagation iteration
        for (int i = 0; i < _numPropagations; i++)
        {
            _backwardAlignments.Add((DeformableConvolutionalLayer<T>)Layers[idx++]);
            _forwardAlignments.Add((DeformableConvolutionalLayer<T>)Layers[idx++]);
            _backwardConvs.Add((ConvolutionalLayer<T>)Layers[idx++]);
            _forwardConvs.Add((ConvolutionalLayer<T>)Layers[idx++]);
        }

        // Upsampler: [upconv, pixel shuffle] per x2 stage, then conv_hr
        int numUpsample = _scaleFactor == 4 ? 2 : 1;
        for (int i = 0; i < numUpsample; i++)
        {
            _upsampleConvs.Add((ConvolutionalLayer<T>)Layers[idx++]);
            _upsampleLayers.Add((PixelShuffleLayer<T>)Layers[idx++]);
        }

        _convHr = (ConvolutionalLayer<T>)Layers[idx++];

        // Output convolution
        _outputConv = (ConvolutionalLayer<T>)Layers[idx++];
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes()
    {
        if (LayerShapesResolved || !_useNativeMode || Layers.Count == 0) return;
        BindNativeLayout();

        // The flat parameter order is not the forward graph. Alignment receives the current
        // feature and two temporal neighbours (3C), and propagation receives the current and
        // aligned features (2C). A sequential shape walk sizes both kernels for C channels.
        // Two frames exercise both directions, including the zero-filled second-order slots.
        using var noGrad = new NoGradScope<T>();
        int side = _grid is null && _twoFoldFlow is null ? 1 << (LegacyFlow().NumLevels - 1) : 16;
        int channels = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
        using var clip = new Tensor<T>([2, channels, side, side]);
        using var output = EnhanceNormalized(clip);
        MarkLayerShapesResolved();
    }

    // Older singleton-batch models were laid out as a sequential chain. The alignment
    // and fusion kernels all took C inputs. These saved kernels cannot process 3C
    // temporal features, and the released forward only applied the spatial head.
    // Use the actual widths so a clone and a re-saved file retain the same behavior.
    private bool HasFrameOnlyLayout()
    {
        if (_numPropagations == 0 || _backwardConvs[0].InputDepth != _numFeatures) return false;
        for (int i = 0; i < _numPropagations; i++)
        {
            if (_backwardConvs[i].InputDepth != _numFeatures ||
                _forwardConvs[i].InputDepth != _numFeatures ||
                _backwardAlignments[i].GetInputShape()[0] != _numFeatures ||
                _forwardAlignments[i].GetInputShape()[0] != _numFeatures)
                return false;
        }
        return true;
    }

    #endregion

    #region Public Methods

    /// <summary>
    /// Enhances a sequence of video frames using temporal super-resolution.
    /// </summary>
    /// <param name="frames">A single frame [C,H,W], a clip [T,C,H,W], or a batch [B,T,C,H,W].</param>
    /// <returns>Enhanced frames with the same leading dimensions and both spatial dimensions multiplied by the scale.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pass your low-resolution video frames as a 4D tensor:
    /// <code>
    /// // Load video frames into tensor [numFrames, 3, H, W]
    /// var lrFrames = LoadVideoFrames("input.mp4");
    /// var hrFrames = model.EnhanceVideo(lrFrames);
    /// SaveVideoFrames(hrFrames, "output_4x.mp4");
    /// </code>
    /// </para>
    /// <para>
    /// A single frame <c>[C, H, W]</c> - the shape this model's own default architecture declares - is
    /// the degenerate one-frame clip of the super-resolution family contract: it is upscaled as a clip of
    /// length one (no neighbours, so no propagation) and returned without the frame axis. It used to be
    /// read as a clip of <c>C</c> two-dimensional "frames", so the model could not run on its own declared
    /// input shape.
    /// </para>
    /// </remarks>
    public Tensor<T> EnhanceVideo(Tensor<T> frames)
    {
        if (frames == null)
            throw new ArgumentNullException(nameof(frames));

        return PostprocessOutput(EnhanceNormalized(PreprocessFrames(frames)));
    }

    // The network itself: frames in [0, 1] in, unclamped frames on the same scale out.
    private Tensor<T> EnhanceNormalized(Tensor<T> frames, Dictionary<string, Tensor<T>>? activations = null)
    {
        if (_useNativeMode)
        {
            BindNativeLayout();
            if (_grid is null && _twoFoldFlow is null && (frames.Rank is 4 or 5) && HasFrameOnlyLayout())
            {
                // Restore the old [1, T, C, H, W] execution: time was the image batch
                // and there was one spatial step. Keep separate clips independent.
                var shape = frames.Shape.ToArray();
                int images = shape.Length == 5 ? checked(shape[0] * shape[1]) : shape[0];
                if (images == 0)
                    throw new ArgumentException("BasicVSR++ requires at least one frame.", nameof(frames));
                var batch = Engine.Reshape(frames, [1, images, shape[^3], shape[^2], shape[^1]]);
                var enhanced = EnhanceVideoNative(batch, activations);
                shape[^2] = enhanced.Shape[3];
                shape[^1] = enhanced.Shape[4];
                return Engine.Reshape(enhanced, shape);
            }

            if (frames.Rank == 5)
            {
                // Streaming loaders add a batch axis to each clip. Keep propagation inside
                // each example, including singleton batches where interpreting B as time
                // would skip every alignment layer. Slicing and stacking stay on the tape.
                if (frames.Shape[0] == 0)
                    throw new ArgumentException("BasicVSR++ requires at least one clip.", nameof(frames));
                var enhancedClips = new Tensor<T>[frames.Shape[0]];
                for (int i = 0; i < enhancedClips.Length; i++)
                {
                    var captured = activations is null ? null : new Dictionary<string, Tensor<T>>();
                    enhancedClips[i] = EnhanceVideoNative(Engine.TensorSliceAxis(frames, 0, i), captured);
                    if (activations is not null && captured is not null)
                        foreach (var entry in captured)
                            activations[$"Clip{i}_{entry.Key}"] = entry.Value;
                }
                return Engine.TensorStack(enhancedClips, axis: 0);
            }

            if (frames.Rank == 3)
            {
                // Recorded reshapes, so training through a single frame keeps its gradient path.
                var clip = Engine.Reshape(frames, [1, frames.Shape[0], frames.Shape[1], frames.Shape[2]]);
                var enhanced = EnhanceVideoNative(clip, activations);
                return Engine.Reshape(enhanced, [enhanced.Shape[1], enhanced.Shape[2], enhanced.Shape[3]]);
            }

            return EnhanceVideoNative(frames, activations);
        }
        else
        {
            return EnhanceVideoOnnx(frames);
        }
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return EnhanceVideo(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The configured loss (Charbonnier by default) over all frames. The REDS recipe uses Adam with
    /// cosine decay unless the caller has configured an optimizer through the builder.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var loss = LossFunction as LossFunctionBase<T>
            ?? throw new InvalidOperationException(
                "BasicVSR++ tape training requires a LossFunctionBase<T> (Charbonnier by default).");
        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { input, expectedOutput },
                data => loss.ComputeTapeLoss(EnhanceNormalized(PreprocessFrames(data[0])), NormalizeFrames(data[1])))
            {
                Optimizer = TrainingOptimizer ?? PaperAdam(),
                Parameters = () => TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// BasicVSR++ is recurrent, so the generic sequential <see cref="NeuralNetworkBase{T}.ForwardForTraining"/>
    /// (which would feed SPyNet a single frame and throw) does not model it. Route the tape forward
    /// through the real recurrent graph behind <see cref="EnhanceVideo"/> so that <see cref="NeuralNetworkBase{T}.ComputeGradients"/>
    /// — and the finite-difference gradient check built on it (#1872) — trace the true computation graph.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        return _useNativeMode ? EnhanceNormalized(PreprocessFrames(input)) : base.ForwardForTraining(input);
    }

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => PreprocessFrames(target);

    #endregion

    #region Native Implementation

    /// <summary>
    /// mmagic BasicVSRPlusPlus.upsample: upconv -> pixel shuffle -> LeakyReLU per x2 stage, conv_hr, conv_last, plus
    /// the low-resolution frame upsampled bilinearly (align_corners = false), so the network predicts the residual
    /// over a bilinear upscale.
    /// </summary>
    private Tensor<T> Upsample(Tensor<T> features, Tensor<T> lowResFrame)
    {
        var hr = features;
        for (int i = 0; i < _upsampleLayers.Count; i++)
            hr = _upsampleLayers[i].Forward(_upsampleConvs[i].Forward(hr));
        var convHr = _convHr ?? throw new InvalidOperationException("conv_hr has not been initialized.");
        hr = LegacyOutput().Forward(convHr.Forward(hr));

        bool unbatched = lowResFrame.Rank == 3;
        var lq = unbatched
            ? Engine.Reshape(lowResFrame, new[] { 1, lowResFrame.Shape[0], lowResFrame.Shape[1], lowResFrame.Shape[2] })
            : lowResFrame;
        var bilinear = Engine.Interpolate(lq, new[] { lq.Shape[2] * _scaleFactor, lq.Shape[3] * _scaleFactor },
            AiDotNet.Tensors.Engines.InterpolateMode.Bilinear, false);
        if (unbatched)
            bilinear = Engine.Reshape(bilinear, new[] { bilinear.Shape[1], bilinear.Shape[2], bilinear.Shape[3] });
        return Engine.TensorAdd(hr, bilinear);
    }

    private Tensor<T> EnhanceVideoNative(Tensor<T> frames, Dictionary<string, Tensor<T>>? activations = null)
    {
        if (_grid is not null)
            return _grid.Forward(Engine, Layers, frames, DisableFirstOrderPropagationForTesting,
                BackwardAlignInputRecorder, activations);

        int numFrames = frames.Shape[0];

        // --- 1. Shallow feature extraction per frame (tape-differentiable) ---
        // FeatExtract lifts each RGB frame [C, H, W] into the numFeatures feature
        // space that every downstream stage operates in.
        var frameFeatures = new List<Tensor<T>>(numFrames);
        for (int i = 0; i < numFrames; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var frame = ExtractFrameTape(frames, i);
            frameFeatures.Add(LegacyFeatureExtractor().Forward(frame));
            if (activations is not null) activations[$"FeatExtract_Frame{i}"] = frameFeatures[i].Clone();
        }

        // --- 2. Optical flow between adjacent frames (motion guidance) ---
        // Preserve the original fixed sampling guides for older checkpoints.
        // The six-level RGB estimator learns from the reconstruction gradient.
        var flows = ComputeFlows(frames, numFrames);
        if (activations is not null && flows.Count > 0) activations["Flow_Forward_0"] = flows[0].forward.Clone();

        // --- 3. Flow-guided bidirectional grid propagation ---
        var propagated = BidirectionalPropagation(frameFeatures, flows, numFrames);

        if (activations is not null)
            for (int i = 0; i < numFrames; i++) activations[$"Propagated_Frame{i}"] = propagated[i].Clone();

        // --- 4. Per-frame reconstruction: residual blocks -> upsample -> head ---
        var outputFrames = new List<Tensor<T>>(numFrames);
        for (int i = 0; i < numFrames; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var feat = propagated[i];

            foreach (var block in _residualBlocks)
                feat = block.Forward(feat);

            outputFrames.Add(Upsample(feat, ExtractFrameTape(frames, i)));
            if (activations is not null) activations[$"Output_Frame{i}"] = outputFrames[i].Clone();
        }

        // --- 5. Stack the per-frame outputs into [numFrames, C, H*scale, W*scale] ---
        // TensorStack keeps every frame's reconstruction on the tape, so a loss over
        // the assembled clip backpropagates into every layer above. (The previous
        // implementation copied each frame into a fresh tensor with StoreFrameBatch,
        // severing the graph and leaving Train() with no gradient path — which is why
        // it needed the hand-rolled backward pass this rewrite removes.)
        return Engine.TensorStack(outputFrames.ToArray(), axis: 0);
    }

    /// <summary>
    /// Extracts frame <paramref name="frameIndex"/> from a [frames, C, H, W] clip as a
    /// tape-differentiable [C, H, W] slice.
    /// </summary>
    private Tensor<T> ExtractFrameTape(Tensor<T> frames, int frameIndex)
        => Engine.TensorSliceAxis(frames, axis: 0, index: frameIndex);

    /// <summary>
    /// Concatenates two feature maps along the channel axis on the autodiff tape.
    /// Handles both [C, H, W] (rank 3) and [batch, C, H, W] (rank 4) layouts.
    /// </summary>
    private Tensor<T> ConcatenateFeaturesTape(Tensor<T> feat1, Tensor<T> feat2)
    {
        int channelAxis = feat1.Rank == 4 ? 1 : 0;
        return Engine.TensorConcatenate(new[] { feat1, feat2 }, channelAxis);
    }

    /// <summary>
    /// Three-input channel-axis concatenation on the tape — used by second-order propagation to fuse the
    /// current feature with its first-order (i±1) and second-order (i±2) warped neighbours.
    /// </summary>
    private Tensor<T> ConcatenateFeaturesTape(Tensor<T> feat1, Tensor<T> feat2, Tensor<T> feat3)
    {
        int channelAxis = feat1.Rank == 4 ? 1 : 0;
        return Engine.TensorConcatenate(new[] { feat1, feat2, feat3 }, channelAxis);
    }

    /// <summary>
    /// Composes two optical-flow fields into the two-hop flow used by second-order propagation (Chan et
    /// al. 2022): the flow from frame i to frame i±2 is <paramref name="baseFlow"/> (i→i±1) followed by
    /// <paramref name="nextFlow"/> (i±1→i±2). At pixel p the composed displacement is
    /// baseFlow(p) + nextFlow(p + baseFlow(p)) — sample the second hop at the location the first hop lands
    /// on, then add the two hops. The composition is a recorded add, so a compiled
    /// plan composes each clip's own flows. <see cref="BuildFlowGrid"/> keeps
    /// sampling guides fixed only on the original compact-flow layout.
    /// </summary>
    private Tensor<T> ComposeFlow(Tensor<T> baseFlow, Tensor<T> nextFlow)
    {
        // Warp the second-hop flow into the first frame's grid (bilinear grid-sample), then add the
        // first-hop flow. WarpFeatureTape treats the [2, H, W] flow field exactly like a 2-channel
        // feature map, so p+baseFlow(p) sampling is reused verbatim.
        var warpedNext = WarpFeatureTape(nextFlow, baseFlow);
        return Engine.TensorAdd(baseFlow, warpedNext);
    }

    /// <summary>
    /// A zero feature map matching <paramref name="template"/>'s shape — the second-order slot for an edge
    /// frame that has no i±2 neighbour, so the alignment input keeps a constant channel count.
    /// </summary>
    private static Tensor<T> ZerosLike(Tensor<T> template) => new Tensor<T>(template._shape);

    private List<(Tensor<T> forward, Tensor<T> backward)> ComputeFlows(Tensor<T> frames, int numFrames)
    {
        var flows = new List<(Tensor<T> forward, Tensor<T> backward)>();

        if (_twoFoldFlow is not null && numFrames > 1)
        {
            int pairs = numFrames - 1;
            var first = Engine.TensorNarrow(frames, 0, 0, pairs);
            var last = Engine.TensorNarrow(frames, 0, 1, pairs);
            var both = _twoFoldFlow.Flow(Engine, Layers,
                Engine.TensorConcatenate(new[] { first, last }, 0),
                Engine.TensorConcatenate(new[] { last, first }, 0));
            for (int i = 0; i < pairs; i++)
                flows.Add((Engine.TensorSliceAxis(both, 0, i), Engine.TensorSliceAxis(both, 0, pairs + i)));
            return flows;
        }

        for (int i = 0; i < numFrames - 1; i++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            var frame1 = ExtractFrameTape(frames, i);
            var frame2 = ExtractFrameTape(frames, i + 1);

            // Forward flow: frame i -> frame i+1; backward flow: frame i+1 -> frame i.
            var forwardFlow = LegacyFlow().EstimateFlowOfUnitFrames(frame1, frame2);
            var backwardFlow = LegacyFlow().EstimateFlowOfUnitFrames(frame2, frame1);

            flows.Add((forwardFlow, backwardFlow));
        }

        return flows;
    }

    /// <summary>
    /// Flow-guided bidirectional propagation (Chan et al. 2022). For each propagation
    /// iteration, features are propagated backward (last -> first) and then forward
    /// (first -> last). Each step warps the neighbouring frame's feature along the
    /// optical flow, refines the alignment with a deformable-convolution alignment
    /// layer, and fuses it with the current feature through a propagation conv. Every
    /// operation runs through tape-aware Engine ops (grid sample, concat, conv) so the
    /// whole recurrent graph is differentiable end-to-end.
    /// </summary>
    private List<Tensor<T>> BidirectionalPropagation(
        List<Tensor<T>> features,
        List<(Tensor<T> forward, Tensor<T> backward)> flows,
        int numFrames)
    {
        var propagatedFeatures = new List<Tensor<T>>(features);

        for (int iter = 0; iter < _numPropagations; iter++)
        {
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
            // Backward propagation (last -> first): SECOND-ORDER grid propagation (Chan et al. 2022,
            // Sec. 3.1). Each frame aggregates BOTH its immediate successor (i+1) and its second successor
            // (i+2). GridSample maps a target pixel p to source p + flow[p], so aligning frame i+1 onto
            // frame i uses the forward flow i -> i+1 (flows[i].forward); the second-order warp of i+2 uses
            // the paper's COMPOSITION of the two adjacent forward flows (i -> i+1 then i+1 -> i+2). At the
            // tail edge (no i+2) the second-order slot is zero-filled so the alignment layer always sees
            // the same channel count (current + first-order + second-order = 3 * numFeatures, resolved
            // lazily on the deformable-alignment layer's first forward).
            var backwardFeats = new List<Tensor<T>>(propagatedFeatures);
            for (int i = numFrames - 2; i >= 0; i--)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var warp1 = WarpFeatureTape(backwardFeats[i + 1], flows[i].forward);
                var warp2 = (i + 2 < numFrames)
                    ? WarpFeatureTape(backwardFeats[i + 2], ComposeFlow(flows[i].forward, flows[i + 1].forward))
                    : ZerosLike(warp1);
                // Test-only isolation: zero the first-order slot so the only route by which a two-step-away
                // frame reaches this one is the second-order (i+2) warp above.
                if (DisableFirstOrderPropagationForTesting) warp1 = ZerosLike(warp1);
                var alignInput = ConcatenateFeaturesTape(propagatedFeatures[i], warp1, warp2);
                BackwardAlignInputRecorder?.Invoke(i, alignInput);
                var aligned = _backwardAlignments[iter].Forward(alignInput);
                var fuseInput = ConcatenateFeaturesTape(propagatedFeatures[i], aligned);
                backwardFeats[i] = _backwardConvs[iter].Forward(fuseInput);
            }

            // Forward propagation (first -> last): mirror the second-order pass over predecessors i-1 and
            // i-2. Aligning frame i-1 onto frame i uses the backward flow i -> i-1 (flows[i-1].backward,
            // since flows[i-1] = (i-1 -> i, i -> i-1)); the i -> i-2 flow composes flows[i-1].backward with
            // flows[i-2].backward. The head edge (no i-2) zero-fills the second-order slot.
            var forwardFeats = new List<Tensor<T>>(backwardFeats);
            for (int i = 1; i < numFrames; i++)
            {
                AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
                var warp1 = WarpFeatureTape(forwardFeats[i - 1], flows[i - 1].backward);
                var warp2 = (i - 2 >= 0)
                    ? WarpFeatureTape(forwardFeats[i - 2], ComposeFlow(flows[i - 1].backward, flows[i - 2].backward))
                    : ZerosLike(warp1);
                if (DisableFirstOrderPropagationForTesting) warp1 = ZerosLike(warp1);
                var alignInput = ConcatenateFeaturesTape(backwardFeats[i], warp1, warp2);
                var aligned = _forwardAlignments[iter].Forward(alignInput);
                var fuseInput = ConcatenateFeaturesTape(backwardFeats[i], aligned);
                forwardFeats[i] = _forwardConvs[iter].Forward(fuseInput);
            }

            propagatedFeatures = forwardFeats;
        }

        return propagatedFeatures;
    }

    /// <summary>
    /// Warps <paramref name="feature"/> along an optical-flow field using bilinear grid
    /// sampling on the autodiff tape. The flow is a fixed sampling guide (its own values
    /// are not differentiated), but the sampled feature stays on the tape so gradients
    /// flow back to whatever produced it.
    /// </summary>
    internal Tensor<T> WarpFeatureTape(Tensor<T> feature, Tensor<T> flow)
    {
        bool hasBatch = feature.Rank == 4;
        int height = hasBatch ? feature.Shape[2] : feature.Shape[1];
        int width = hasBatch ? feature.Shape[3] : feature.Shape[2];

        // Sampling grid in GridSample's [batch, H, W, 2] normalized-coordinate layout.
        var grid = BuildFlowGrid(flow, height, width);

        // Engine.GridSample is NCHW (PyTorch F.grid_sample convention, Tensors #777): input
        // [batch, C, H, W], grid [batch, outH, outW, 2] -> output [batch, C, outH, outW]. Features
        // are already channels-first, so pass them directly — no permute.
        var feature4D = hasBatch ? feature : Engine.TensorExpandDims(feature, 0);
        // The grid uses the align_corners=True mapping, so the sampler must too (mmedit flow_warp:
        // grid_sample(mode="bilinear", padding_mode="zeros", align_corners=True)). The two-argument overload
        // is the align_corners=False shim and decoded every coordinate with a half-pixel shift and stretch.
        var warped = Engine.GridSample(feature4D, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros, true);

        return hasBatch ? warped : Engine.TensorSqueeze(warped, axis: 0);
    }

    /// <summary>
    /// Builds a GridSample sampling grid [1, H, W, 2] from a [2, H, W] (or [1, 2, H, W])
    /// optical-flow field. Grid coordinates are normalized to [-1, 1] via
    /// grid = (pixel + flow) * 2 / (size - 1) - 1, matching SPyNet's warp convention.
    /// </summary>
    private Tensor<T> BuildFlowGrid(Tensor<T> flow, int height, int width)
    {
        // Older layouts use a fixed sampling guide. For both layouts, building the grid from
        // recorded ops (the pixel grid is a constant, the displacement is not) rather than reading the flow's values
        // on the host keeps a compiled training plan sampling along each clip's own flow. Reading them baked the
        // first clip's flow into the plan.
        double widthNorm = width > 1 ? 2.0 / (width - 1) : 0.0;
        double heightNorm = height > 1 ? 2.0 / (height - 1) : 0.0;
        var (columns, rows) = Engine.TensorMeshgrid(
            Engine.TensorArange<T>(0, width, 1), Engine.TensorArange<T>(0, height, 1));
        var pixelX = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(columns, NumOps.FromDouble(widthNorm)), NumOps.FromDouble(-1.0));
        var pixelY = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(rows, NumOps.FromDouble(heightNorm)), NumOps.FromDouble(-1.0));
        var pixels = Engine.Reshape(Engine.TensorStack([pixelX, pixelY], 2), new[] { 1, height, width, 2 });
        var normalization = new Tensor<T>(
            new[] { NumOps.FromDouble(widthNorm), NumOps.FromDouble(heightNorm) }, new[] { 1, 1, 1, 2 });

        // Flow channel 0 = dx, channel 1 = dy (channels-first [2, H, W], or [1, 2, H, W]).
        var guide = Engine.Reshape(_twoFoldFlow is null ? Engine.StopGradient(flow) : flow, new[] { 1, 2, height, width });
        var displacement = Engine.TensorPermute(guide, new[] { 0, 2, 3, 1 });
        return Engine.TensorAdd(pixels, Engine.TensorMultiply(displacement, normalization));
    }

    #endregion

    #region ONNX Implementation

    private Tensor<T> EnhanceVideoOnnx(Tensor<T> frames)
    {
        if (_onnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert to ONNX format
        var inputData = TensorCopyHelper.CastLogical<T, float>(frames).ToArray();

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, frames._shape);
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

    #endregion

    #region Named Activations

    /// <summary>
    /// Captures intermediate activations from BasicVSR++'s real recurrent forward pass
    /// for inspection/debugging. The generic base implementation chains every layer in
    /// <c>Layers</c> sequentially, which is invalid here: the first layer is SPyNet,
    /// which needs two stacked frames and rejects a single RGB frame. This override runs
    /// the true forward — per-frame feature extraction, flow-guided bidirectional
    /// propagation, and reconstruction — and records the meaningful stage outputs. The
    /// recorded frames are on the network's 0-1 scale, before they are turned back into pixels.
    /// </summary>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        // The recorded pass is the one Predict runs, on the same normalized frames.
        using var noGrad = new NoGradScope<T>();
        var activations = new Dictionary<string, Tensor<T>>();
        EnhanceNormalized(PreprocessFrames(input), activations);
        return activations;
    }

    #endregion

    #region Layer Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_grid is not null && Layers.Count == _grid.LayerCount) return;
        if (_twoFoldFlow is not null && Layers.Count > _twoFoldFlow.Count && Layers[0] is ConvolutionalLayer<T>) return;
        ClearLayers();

        // Mirror InitializeNativeLayers' construction order exactly so the flat
        // Layers list is consistent with the sub-list distribution (and with the
        // GetParameters/UpdateParameters ordering below): flow estimator, feature
        // extraction, residual blocks, then per-iteration [backward align, forward
        // align, backward conv, forward conv], upsampling, and the output head.
        // Residual blocks were previously omitted here, and the alignment/conv
        // layers were grouped instead of interleaved — leaving Layers out of sync
        // with the model's actual structure whenever this ran.
        if (_flowEstimator is not null) Layers.Add(_flowEstimator);
        if (_featExtract is not null) Layers.Add(_featExtract);
        foreach (var block in _residualBlocks) Layers.Add(block);
        for (int i = 0; i < _numPropagations; i++)
        {
            if (i < _backwardAlignments.Count) Layers.Add(_backwardAlignments[i]);
            if (i < _forwardAlignments.Count) Layers.Add(_forwardAlignments[i]);
            if (i < _backwardConvs.Count) Layers.Add(_backwardConvs[i]);
            if (i < _forwardConvs.Count) Layers.Add(_forwardConvs[i]);
        }
        for (int i = 0; i < _upsampleLayers.Count; i++)
        {
            if (i < _upsampleConvs.Count) Layers.Add(_upsampleConvs[i]);
            Layers.Add(_upsampleLayers[i]);
        }
        if (_convHr is not null) Layers.Add(_convHr);
        if (_outputConv is not null) Layers.Add(_outputConv);
    }

    #endregion

    #region Serialization

    /// <inheritdoc />
    /// <remarks>The weights belong to the loaded graph in this mode. The base refuses
    /// the write on every parameter surface, so the guard is stated once, here.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "ModelName", "BasicVSRPlusPlus" },
            { "ScaleFactor", _scaleFactor },
            { "NumFeatures", _numFeatures },
            { "NumResidualBlocks", _numResidualBlocks },
            { "NumPropagations", _numPropagations },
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


    private void SerializeLayerParameters(BinaryWriter writer, Vector<T> parameters)
    {
        writer.Write(parameters.Length);
        foreach (double value in parameters.AsTensor().Cast<double>().ToArray())
        {
            writer.Write(value);
        }
    }

    /// <inheritdoc/>


    private Vector<T> DeserializeLayerParameters(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        var values = new double[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = reader.ReadDouble();
        }

        return new Tensor<double>(values, [count]).Cast<T>().ToVector();
    }

    #endregion

    #region Base Class Abstract Methods

    /// <inheritdoc/>
    /// <remarks>
    /// Runs the model's own bidirectional propagation graph (<see cref="EnhanceVideo"/>), between the base's
    /// pre- and post-processing. The generic sequential <c>Forward</c> fed SPyNet a single frame and threw.
    /// </remarks>
    public override Tensor<T> Upscale(Tensor<T> lowResFrames)
    {
        if (lowResFrames is null) throw new ArgumentNullException(nameof(lowResFrames));
        return EnhanceVideo(lowResFrames);
    }

    /// <summary>Frames are pixels on the 0-255 scale; the network divides them by 255.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetInputDomain(int[]? inputShape) => VideoPixelInputDomain.Value;

    /// <summary>The output frames come back on the same 0-255 scale.</summary>
    public override AiDotNet.NeuralNetworks.Layers.LayerInputDomain GetOutputDomain(int[]? outputShape) => VideoPixelInputDomain.Value;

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

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
}
