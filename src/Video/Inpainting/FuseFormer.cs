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
/// FuseFormer transformer-based video inpainting with fine-grained spatial-temporal fusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Paper: "FuseFormer: Fusing Fine-Grained Information in Transformers for Video Inpainting" (Liu et al., ICCV 2021)</item>
/// </list></para>
/// <para><b>For Beginners:</b> FuseFormer uses transformer attention to fuse information from multiple frames for video inpainting. It fills missing regions by attending to relevant visible content across the entire video.</para>
/// <para>
/// FuseFormer applies soft split and soft composition operations within a transformer encoder
/// to fuse fine-grained spatial-temporal features from overlapping patches, attending to both
/// local texture details and global structure across frames for high-quality inpainting.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FuseFormer model for transformer-based video inpainting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.Generative,
///     inputHeight: 256, inputWidth: 256, inputDepth: 3);
/// var options = new FuseFormerOptions();
/// var fuseFormer = new FuseFormer&lt;double&gt;(architecture, options);
///
/// // Or load a pre-trained ONNX model for inference
/// var fuseFormerOnnx = new FuseFormer&lt;double&gt;(architecture, "fuseformer_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Video)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FuseFormer: Fusing Fine-Grained Information in Transformers for Video Inpainting",
    "https://arxiv.org/abs/2109.02974",
    Year = 2021,
    Authors = "Rui Liu, Hanming Deng, Yangyi Huang, Xiaoyu Shi, Lewei Lu, Wenxiu Sun, Xiaogang Wang, Jifeng Dai, Hongsheng Li")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4, Beta1 = 0.0, Beta2 = 0.99, ReferenceBatchSize = 8,
                DecayRate = 0.1, Milestones = [400000],
                Schedule = LearningRateSchedulerType.MultiStep,
                Source = "configs/youtube-vos.json and core/trainer.py of the release: Adam with betas (0, 0.99) at 1e-4, "
                        + "batch 8, times 0.1 after 400k of 500k iterations. The paper's text (Liu et al. 2021, Sec. 4) gives "
                        + "0.01 and a decay at 200k of 250k iterations instead.")]
public partial class FuseFormer<T> : VideoInpaintingBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly FuseFormerOptions _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    /// <summary>
    /// Creates a FuseFormer model for ONNX inference.
    /// </summary>
    public FuseFormer(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        FuseFormerOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrEmpty(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        _options = options ?? new FuseFormerOptions();
        Options = _options;
        _useNativeMode = false;
        SupportsTemporalPropagation = true;
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>
    /// Creates a FuseFormer model for native training and inference.
    /// </summary>
    public FuseFormer(
        NeuralNetworkArchitecture<T> architecture,
        FuseFormerOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new FuseFormerOptions();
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

    // configs/youtube-vos.json ("lr": 1e-4, "niter": 40e4: a tenth after 400k iterations), model/fuseformer.py (nf = 32) and
    // core/trainer.py, where the discriminator steps first.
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
    // (model/fuseformer.py) and trains on that scale: github.com/ruiliu-ai/FuseFormer.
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
                { "ModelName", "FuseFormer" },
                { "Variant", _options.Variant.ToString() },
                { "NumFeatures", _options.NumFeatures },
                { "NumTransformerLayers", _options.NumTransformerLayers },
                { "NumHeads", _options.NumHeads },
                { "PatchSize", _options.PatchSize }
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
        if (masks.Shape[1] != 1)
            throw new ArgumentException($"Masks must be single-channel [N, 1, H, W], got {masks.Shape[1]} channels.", nameof(masks));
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
        if (_disposed) throw new ObjectDisposedException(GetType().FullName ?? nameof(FuseFormer<T>));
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
