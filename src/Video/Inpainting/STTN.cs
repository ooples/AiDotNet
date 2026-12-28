using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// STTN spatial-temporal transformer network for video inpainting with multi-scale attention.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "Learning Joint Spatial-Temporal Transformations for Video Inpainting" (Zeng et al., ECCV 2020)</item>
/// </list></para>
/// <para><b>For Beginners:</b> STTN (Spatial-Temporal Transformer Network) performs video inpainting using transformers that jointly attend to spatial and temporal dimensions to fill holes consistently across frames.</para>
/// <para>
/// STTN uses multi-scale spatial-temporal transformers that jointly search for and attend to
/// relevant patches across both space and time dimensions. Multi-head attention at multiple
/// feature scales enables both fine-grained texture transfer and large-scale structure completion.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an STTN model for spatial-temporal video inpainting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new STTNOptions();
/// var sttn = new STTN&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var sttnOnnx = new STTN&lt;double&gt;(architecture, "sttn_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Learning Joint Spatial-Temporal Transformations for Video Inpainting",
    "https://arxiv.org/abs/2007.10247",
    Year = 2020,
    Authors = "Yanhong Zeng, Jianlong Fu, Hongyang Chao")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.0, Beta2 = 0.99, ReferenceBatchSize = 8,
                DecayRate = 0.1, Milestones = [150000, 300000],
                Schedule = LearningRateSchedulerType.MultiStep,
                Source = "configs/youtube-vos.json and core/trainer.py of the release: Adam with betas (0, 0.99) at 1e-4, "
                        + "batch 8, times 0.1 every 150k iterations until 300k. Zeng et al. 2020, Sec. 4 gives the same "
                        + "rate, decay and batch size and names no optimizer.")]
public partial class STTN<T> : VideoInpaintingBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly STTNOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a STTN model for ONNX inference.
    /// </summary>
    public STTN(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        STTNOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new STTNOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsTemporalPropagation = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a STTN model for native training and inference.
    /// </summary>
    public STTN(
        NeuralNetworkArchitecture<T> architecture,
        STTNOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new STTNOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer ?? PaperOptimizerFactory.VerifyHandBuilt(this,
            InpaintingAdversary<T>.ReleaseAdam(this, _options.LearningRate, ReleaseMilestones));
        SupportsTemporalPropagation = true;
        InitializeLayers();
    }

    /// <inheritdoc/>
    public override Tensor<T> Inpaint(Tensor<T> frames, Tensor<T> masks)
    {
        ThrowIfDisposed();
        var preprocessed = NormalizeVisibleFrames(frames, masks);
        var combined = ConcatFramesAndMasks(preprocessed, masks, blankHoles: true);
        var output = IsOnnxMode ? RunOnnxInference(combined) : CropToFrames(Engine.Tanh(Forward(combined)), frames);
        return PostprocessOutput(output);
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else
        {
            int ch = Architecture.InputDepth > 0 ? Architecture.InputDepth : 3;
            Layers.AddRange(CreateSTTNLayers(ch));
        }
    }

    private IEnumerable<ILayer<T>> CreateSTTNLayers(int inputChannels)
    {
        if (_options.NumFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(_options.NumFeatures));
        int baseFeatures = _options.NumFeatures;
        int nf = _options.Variant switch
        {
            VideoModelVariant.Tiny => Math.Max(1, (int)Math.Round(baseFeatures * 0.5)),
            VideoModelVariant.Small => Math.Max(1, (int)Math.Round(baseFeatures * 0.75)),
            VideoModelVariant.Base => baseFeatures,
            VideoModelVariant.Pro => Math.Max(1, (int)Math.Round(baseFeatures * 1.25)),
            VideoModelVariant.Large => Math.Max(1, (int)Math.Round(baseFeatures * 1.5)),
            VideoModelVariant.XLarge => checked(baseFeatures * 2),
            _ => baseFeatures
        };

        int numHeads = Math.Max(1, _options.NumHeads);
        int numTransformerLayers = Math.Max(1, _options.NumTransformerLayers);
        int numScales = Math.Max(1, _options.NumScales);
        int attnChannels = checked(numHeads * nf);

        // Encoder (two stride-2 convolutions => 1/4 spatial resolution)
        yield return new ConvolutionalLayer<T>(nf, 5, 1, 2, new ReLUActivation<T>() as IActivationFunction<T>);
        yield return new ConvolutionalLayer<T>(nf, 3, 2, 1, new ReLUActivation<T>() as IActivationFunction<T>);
        yield return new ConvolutionalLayer<T>(nf * 2, 3, 1, 1, new ReLUActivation<T>() as IActivationFunction<T>);
        yield return new ConvolutionalLayer<T>(nf * 2, 3, 2, 1, new ReLUActivation<T>() as IActivationFunction<T>);

        // Multi-scale patch matching projections (one per scale: 3x3, 5x5, 7x7, ...)
        for (int s = 0; s < numScales; s++)
        {
            int kernelSize = 3 + 2 * (s % 3);
            int padding = kernelSize / 2;
            yield return new ConvolutionalLayer<T>(attnChannels, kernelSize, 1, padding, new ReLUActivation<T>() as IActivationFunction<T>);
        }

        // Spatial-temporal transformer layers
        for (int l = 0; l < numTransformerLayers; l++)
        {
            yield return new TemporalPatchAttentionLayer<T>(numHeads, nf, _options.DropoutRate);
        }

        // Bottleneck projection back to decoder width
        yield return new ConvolutionalLayer<T>(nf * 2, 3, 1, 1, new ReLUActivation<T>() as IActivationFunction<T>);

        // Decoder (two x2 upsamples => restore full input resolution)
        yield return new UpsamplingLayer<T>(2);
        yield return new ConvolutionalLayer<T>(nf, 3, 1, 1, new ReLUActivation<T>() as IActivationFunction<T>);
        yield return new UpsamplingLayer<T>(2);
        yield return new ConvolutionalLayer<T>(nf, 3, 1, 1, new ReLUActivation<T>() as IActivationFunction<T>);

        // Output head
        yield return new ConvolutionalLayer<T>(inputChannels, 3, 1, 1);
    }

    /// <inheritdoc/>
    protected override Tensor<T> PreprocessFrames(Tensor<T> rawFrames) => NormalizeInpaintFrames(rawFrames);

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> modelOutput) => DenormalizeInpaintFrames(modelOutput);


    /// <inheritdoc/>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        // Training must apply the SAME transform inference does (Inpaint): normalize the frames,
        // concatenate a 1-channel mask (InputDepth -> InputDepth+1 so the encoder conv matches),
        // run the layer stack and bound it with tanh. The result stays on the network's scale, as does
        // the target; only inference turns it into pixels. Feeding the raw InputDepth frames straight through
        // the base would resolve/expect a different first-conv depth than inference AND train in a
        // different value space, so the two paths would diverge. Delegate the actual layer walk
        // (autodiff tape, gradient checkpointing, seed-wiring) to the base by handing it the
        // mask-concatenated tensor.
        // Use a fresh RANDOM per-step hole mask (PyTorch video-inpainting recipe). A mask that varies
        // every step exercises the encoder's mask-channel weights without becoming a constant the model
        // can exploit as a shortcut — so training keeps using the frame content and stays input-sensitive.
        // Inference's PredictCore uses the deterministic CreateDefaultInpaintingMask.
        var mask = CreateTrainingMask(input.Shape[0], input.Shape[2], input.Shape[3]);
        return ReconstructMasked(input, mask);
    }

    private protected override Tensor<T> ReconstructMasked(Tensor<T> frames, Tensor<T> mask)
        => CropToFrames(Engine.Tanh(base.ForwardForTraining(ConcatFramesAndMasks(PreprocessFrames(frames), mask, blankHoles: true))), frames);

    // configs/youtube-vos.json ("lr": 1e-4, "niter": 15e4, "niter_steady": 30e4: a tenth after 150k iterations and again after
    // 300k), model/sttn.py (nf = 64) and core/trainer.py, where the discriminator steps first.
    private static int[] ReleaseMilestones => [150000, 300000];

    private protected override InpaintingAdversary<T>? CreateAdversary()
        => _useNativeMode
            ? new(Architecture.InputDepth > 0 ? Architecture.InputDepth : 3, width: 64, _options.LearningRate, ReleaseMilestones,
                discriminatorFirst: true)
            : null;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target) => EvaluateReconstruction(input, target);

    // The release reads frames in [-1, 1] with blanked holes (core/dataset.py, core/trainer.py), ends in tanh
    // (model/sttn.py) and trains on that scale: github.com/researchmm/STTN.
    private protected override bool UsesSignedFrames => true;

    /// <inheritdoc />
    private protected override bool TrainsOnNetworkScale => true;

    /// <inheritdoc />
    private protected override Tensor<T> PrepareTrainingTarget(Tensor<T> target) => ToNetworkScale(target);

    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.


    /// <summary>
    /// Parameters cannot be written while the model is backed by a loaded ONNX graph: the weights
    /// belong to that graph, not to this instance.
    /// </summary>
    /// <remarks>
    /// Replaces a hand-written throw that used to sit inside UpdateParameters. The base checks this
    /// on every mutating entry point rather than the one member the throw happened to guard, and
    /// reading -- ParameterCount and GetParameters -- stays available either way.
    /// </remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelName", "STTN" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumTransformerLayers", _options.NumTransformerLayers },
                { "NumHeads", _options.NumHeads },
                { "NumScales", _options.NumScales }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(STTN<T>));
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        if (disposing) OnnxModel?.Dispose();
        base.Dispose(disposing);
    }
}
