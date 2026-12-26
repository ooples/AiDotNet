using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;

namespace AiDotNet.Video.Inpainting;

/// <summary>
/// FlowLens optical-flow-guided video inpainting with flow completion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "FlowLens: Seeing Beyond the FoV via Optical Flow Completion" (Xu et al., ECCV 2022)</item>
/// </list></para>
/// <para><b>For Beginners:</b> FlowLens performs video inpainting by using optical flow as a lens to guide content from visible regions into masked areas. It produces temporally consistent fills for removed objects.</para>
/// <para>
/// FlowLens decouples motion estimation from pixel synthesis by first completing optical flow
/// in masked regions, then using the completed flow for temporal propagation of known pixels,
/// followed by a refinement network for remaining holes, achieving sharp and temporally
/// consistent inpainting.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FlowLens model for optical-flow-guided video inpainting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new FlowLensOptions();
/// var flowLens = new FlowLens&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var flowLensOnnx = new FlowLens&lt;double&gt;(architecture, "flowlens_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Beyond the Field-of-View: Enhancing Scene Visibility and Perception with Clip-Recurrent Transformer",
    "https://arxiv.org/abs/2211.11293",
    Year = 2022,
    Authors = "Hao Luo, Peng Zhao, Ling Pei")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 2.5e-5, Beta1 = 0.0, Beta2 = 0.99, ReferenceBatchSize = 2,
                DecayRate = 0.1, Milestones = [400000],
                Schedule = LearningRateSchedulerType.MultiStep,
                Source = "configs/KITTI360EX-I_FlowLens.json of the release: Adam with betas (0, 0.99) at 0.25e-4, batch 2, "
                        + "times 0.1 after 400k of 500k iterations. Shi et al. 2022, Sec. 4 gives 1e-4 at batch 8 for "
                        + "offline inpainting.")]
public partial class FlowLens<T> : VideoInpaintingBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly FlowLensOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a FlowLens model for ONNX inference.
    /// </summary>
    public FlowLens(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        FlowLensOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new FlowLensOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsTemporalPropagation = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a FlowLens model for native training and inference.
    /// </summary>
    public FlowLens(
        NeuralNetworkArchitecture<T> architecture,
        FlowLensOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new FlowLensOptions();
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
        // Inference MUST apply the same normalize -> concat-mask -> forward -> denormalize pipeline that
        // ForwardForTraining trains on (and that every sibling model — STTN/AVID/FuseFormer — uses).
        // Omitting PreprocessFrames/PostprocessOutput here left Predict measuring the model in a
        // different value space than training optimized, so trained improvements did not show up at
        // inference (Training_ShouldReduceLoss saw loss go 0.19 -> 0.34 even though the model was
        // learning identically to STTN).
        var preprocessed = NormalizeVisibleFrames(frames, masks);
        var combined = ConcatFramesAndMasks(preprocessed, masks);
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
            int h = Architecture.InputHeight > 0 ? Architecture.InputHeight : 128;
            int w = Architecture.InputWidth > 0 ? Architecture.InputWidth : 128;
            Layers.AddRange(LayerHelper<T>.CreateDefaultVideoInpaintingLayers(
                inputChannels: ch, inputHeight: h, inputWidth: w,
                numFeatures: _options.NumFeatures));
        }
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
        => CropToFrames(Engine.Tanh(base.ForwardForTraining(ConcatFramesAndMasks(PreprocessFrames(frames), mask))), frames);

    // configs/KITTI360EX-I_FlowLens.json ("lr": 0.25e-4, milestones [400e3]), model/flowlens.py (nf = 32) and core/trainer.py,
    // where the discriminator steps first. The release's flow loss is left out: this network estimates no flow.
    private static int[] ReleaseMilestones => [400000];

    private protected override InpaintingAdversary<T>? CreateAdversary()
        => _useNativeMode
            ? new(Architecture.InputDepth > 0 ? Architecture.InputDepth : 3, width: 32, _options.LearningRate, ReleaseMilestones,
                discriminatorFirst: true)
            : null;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target) => EvaluateReconstruction(input, target);

    // The release reads frames in [-1, 1] with blanked holes (core/dataset.py, core/trainer.py), ends in tanh
    // (model/flowlens.py) and trains on that scale: github.com/MasterHow/FlowLens.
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
                { "ModelName", "FlowLens" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumFlowIters", _options.NumFlowIters },
                { "NumLevels", _options.NumLevels },
                { "NumResBlocks", _options.NumResBlocks }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    // Joins the frames, blank where the mask is 1, and the mask.
    private Tensor<T> ConcatFramesAndMasks(Tensor<T> frames, Tensor<T> masks)
    {
        if (frames.Rank != 4)
            throw new ArgumentException($"Frames must be rank 4 [N, C, H, W], got rank {frames.Rank}.", nameof(frames));
        if (masks.Rank != 4)
            throw new ArgumentException($"Masks must be rank 4 [N, 1, H, W], got rank {masks.Rank}.", nameof(masks));
        int n = frames.Shape[0];
        int c = frames.Shape[1];
        int h = frames.Shape[2];
        int w = frames.Shape[3];
        if (masks.Shape[0] != n || masks.Shape[2] != h || masks.Shape[3] != w)
            throw new ArgumentException($"Masks spatial dimensions must match frames. Frames: [{n},{c},{h},{w}], Masks: [{masks.Shape[0]},{masks.Shape[1]},{masks.Shape[2]},{masks.Shape[3]}].", nameof(masks));
        frames = BlankHoles(frames, masks);
        var combined = new Tensor<T>([n, c + 1, h, w]);
        int frameSize = c * h * w;
        int maskSize = h * w;
        int combinedSize = (c + 1) * h * w;
        for (int f = 0; f < n; f++)
        {
            for (int i = 0; i < frameSize; i++)
                combined.Data.Span[f * combinedSize + i] = frames.Data.Span[f * frameSize + i];
            for (int i = 0; i < maskSize; i++)
                combined.Data.Span[f * combinedSize + frameSize + i] = masks.Data.Span[f * maskSize + i];
        }
        return combined;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(FlowLens<T>));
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
