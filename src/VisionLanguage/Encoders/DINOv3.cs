using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Initialization;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.ActivationFunctions;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// DINOv3 self-supervised vision encoder scaled to 7B parameters on 1.7B images.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// DINOv3 (Meta, 2025) scales self-supervised ViT training to 7B parameters on 1.7B images,
/// outperforming SigLIP 2 on most vision benchmarks. It uses improved training recipes with
/// SwiGLU FFN, enhanced data augmentation, and longer training schedules.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "DINOv3: Self-Supervised Vision at Scale" (Meta, 2025)</item></list></para>
/// <para><b>For Beginners:</b> DINOv3 from Meta scales self-supervised vision training to
/// 7 billion parameters on 1.7 billion images, outperforming even contrastive models like
/// SigLIP 2 on most vision benchmarks. It uses improved training recipes with SwiGLU feed-
/// forward networks and enhanced data augmentation, producing the strongest open-source
/// self-supervised vision encoder available. Default values follow the original paper
/// settings.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a DINOv3 model for 7B-scale self-supervised visual features
/// // outperforming SigLIP 2 on most vision benchmarks
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.TwoDimensional,
///     taskType: NeuralNetworkTaskType.ImageClassification,
///     inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 512);
///
/// var model = new DINOv3&lt;double&gt;(architecture, new DINOv3Options());
/// var image = Tensor&lt;double&gt;.CreateRandom(3, 224, 224);   // [3, H, W] RGB, the architecture's input size
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Segmentation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DINOv3",
    "https://arxiv.org/abs/2508.10104",
    Year = 2025,
    Authors = "Oriane Siméoni et al. (Meta AI Research)"
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 4e-4, WeightDecay = 0.04,
                ReferenceBatchSize = 4096, WarmupSteps = 100000, EmaDecay = 0.999,
                LayerwiseLearningRateDecay = 0.98,
                Schedule = LearningRateSchedulerType.Constant,
                Source = "Simeoni et al. 2025, Sec. 4: AdamW at a total batch size of 4096 images, a "
                        + "constant learning rate of 0.0004 with a warmup of 100k iterations, a weight "
                        + "decay of 0.04, a per-layer learning rate decay factor of 0.98 and an EMA "
                        + "factor of 0.999.")]
public partial class DINOv3<T> : VisionLanguageModelBase<T>, IVisualEncoder<T>
{
    private readonly DINOv3Options _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private bool _useNativeMode;
    private bool _disposed;

    public DINOv3(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        DINOv3Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new DINOv3Options();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.EmbeddingDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public DINOv3(
        NeuralNetworkArchitecture<T> architecture,
        DINOv3Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new DINOv3Options();
        Options = _options;
        if (architecture.InputType == InputType.ThreeDimensional && architecture.InputHeight > 0)
        {
            if (architecture.InputWidth > 0 && architecture.InputWidth != architecture.InputHeight)
                throw new ArgumentException(
                    "DINOv3 native mode requires square images (InputWidth must equal InputHeight).",
                    nameof(architecture)
                );
            if (architecture.InputDepth > 0 && architecture.InputDepth != 3)
                throw new ArgumentException(
                    "DINOv3 native mode requires 3-channel RGB input (InputDepth must equal 3).",
                    nameof(architecture)
                );
            _options = new DINOv3Options(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.EmbeddingDim;
        InitializeLayers();
        BuildSelfDistillationHeads();
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.EmbeddingDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        // The released DINOv3 backbone is the EMA teacher (ModelOptions.EvalWithEmaWeights).
        if (_options.EvalWithEmaWeights && !IsOnnxMode && TrainedWeightAverageModel() is DINOv3<T> teacher && !ReferenceEquals(teacher, this))
            return teacher.EncodeImage(image);
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        var c = p;
        foreach (var l in Layers)
            c = l.Forward(c);
        return L2Normalize(c);
    }

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            Layers.AddRange(Architecture.Layers);
        else
            Layers.AddRange(
                LayerHelper<T>.CreateDefaultViTLayers(
                    _options.EmbeddingDim,
                    _options.NumLayers,
                    _options.NumHeads,
                    _options.DropoutRate,
                    patchSize: _options.PatchSize
                )
            );
    }

    /// <inheritdoc />
    /// <remarks>The patch embedding, then each transformer block; the final normalization trains at the full rate.</remarks>
    protected override IReadOnlyList<IReadOnlyList<Tensor<T>>> GetLearningRateDepthGroups()
        => LearningRateDepthGroupsByBlock<TransformerEncoderLayer<T>>();

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var c = PreprocessPredictImage(input);
        foreach (var l in Layers)
            c = l.Forward(c);
        return c;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "DINOv3-Native" : "DINOv3-ONNX",
            Description = "DINOv3: Self-Supervised Vision at Scale (Meta, 2025)",
            FeatureCount = _options.EmbeddingDim,
            Complexity = _options.NumLayers,
        };
        m.AdditionalInfo["Architecture"] = "DINOv3";
        m.AdditionalInfo["UseSwiGLU"] = _options.UseSwiGLU.ToString();
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(DINOv3<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}

/// <summary>
/// DINOv3's self-distillation objective (Siméoni et al. 2025, Sec. 3 and 4; official code and configs at
/// github.com/facebookresearch/dinov3): a student trained to match an exponential-moving-average teacher with the
/// DINO image-level loss, the iBOT masked-patch loss and the KoLeo regularizer, and, in the later phase, Gram anchoring.
/// </summary>
/// <remarks>
/// <para>
/// The teacher is the network's weight average (<see cref="AiDotNet.Models.Options.ModelOptions.EmaDecay"/>), read at
/// every step; the library's optimizer-step hook updates it after the student's step, as the paper's
/// <c>teacher = m * teacher + (1 - m) * student</c>. The expected output passed to <c>Train</c> is not read: the
/// objective is self-supervised.
/// </para>
/// <para>
/// Values, from <c>dinov3/configs/train/dinov3_vit7b16_pretrain.yaml</c> and <c>dinov3_vit7b16_gram_anchor.yaml</c>
/// unless noted: student temperature 0.1 (<c>DINOLoss</c>/<c>iBOTPatchLoss</c> default); teacher temperature 0.04 to
/// 0.07 linearly over the first 100 epochs of 1000 iterations, then 0.07; Sinkhorn-Knopp centering of the teacher
/// (<c>train.centering: sinkhorn_knopp</c>, 3 iterations); DINO, iBOT and KoLeo weights 1.0, 1.0 and 0.1; half of
/// the images masked (<c>mask_sample_probability: 0.5</c>) at ratios spread over [0.1, <see cref="DINOv3Options.IBOTMaskRatio"/>]
/// (<c>mask_ratio_min_max: [0.1, 0.5]</c>); separate 3-layer DINO and iBOT heads; two global crops of scale
/// [0.32, 1] without flips; Gram anchoring from iteration 1,000,000, its weight ramped to 2.0 over 1000
/// iterations, its teacher refreshed from the EMA teacher at iterations 1,010,000, 1,020,000 and 1,030,000
/// (<c>it_first_update</c>, <c>update_frequency: 10000</c>, <c>max_updates: 3</c>).
/// </para>
/// <para>
/// Not reproduced: the eight 112-pixel local crops and the photometric augmentations (colour jitter, blur,
/// solarization), because the library has no image augmentation pipeline for a training step and the encoder reads
/// one resolution; block-wise masks (masks here are random patches); the class and register tokens and RoPE of the
/// paper's backbone (the image-level token here is the mean of the patch tokens); the Gram teacher's 512-pixel
/// crops (it reads the same crops as the student).
/// </para>
/// </remarks>
public partial class DINOv3<T>
{
    // Student softmax temperature: DINOLoss(student_temp=0.1) and iBOTPatchLoss(student_temp=0.1) in dinov3/loss.
    private const double StudentTemperature = 0.1;
    // teacher_temp schedule: start 0.04, peak 0.07, warmup_epochs 100 x OFFICIAL_EPOCH_LENGTH 1000.
    private const double TeacherTemperatureStart = 0.04;
    private const double TeacherTemperature = 0.07;
    private const long TeacherTemperatureWarmupSteps = 100_000;
    // dino.koleo_loss_weight: 0.1; dino.loss_weight and ibot.loss_weight: 1.0.
    private const double KoLeoWeight = 0.1;
    // ibot.mask_sample_probability: 0.5; the lower end of ibot.mask_ratio_min_max: 0.1.
    private const double MaskSampleProbability = 0.5;
    private const double MinimumMaskRatio = 0.1;
    // crops.global_crops_scale: [0.32, 1.0]; torchvision RandomResizedCrop's aspect range [3/4, 4/3].
    private const double GlobalCropMinimumScale = 0.32;
    // gram: loss_weight_schedule end 2.0 after warmup_epochs 1000 (x 1000 iterations), cosine_epochs 1;
    // it_first_update 1,010,000, update_frequency 10,000, max_updates 3.
    private const long GramStartStep = 1_000_000;
    private const long GramRampSteps = 1_000;
    private const double GramWeight = 2.0;
    private const long GramFirstRefresh = 1_010_000;
    private const long GramRefreshInterval = 10_000;
    private const int GramMaxRefreshes = 3;
    private const int SinkhornIterations = 3;

    // The DINO and iBOT heads (dino.head_* and ibot.head_*, separate_head: true), which only training reads.
    private List<ILayer<T>>? _dinoHead;
    private List<ILayer<T>>? _ibotHead;
    // iBOT's learnable mask token, zero-initialized as in the reference backbone: the weights of a bias-free
    // dense layer applied to a constant 1, so it trains and saves with the other layers.
    private List<ILayer<T>>? _maskToken;
    // Optimizer steps taken by the self-distillation objective; drives the teacher temperature and Gram schedules.
    private long _selfDistillationStep;
    // The Gram teacher's weights: the EMA teacher's, taken when Gram anchoring starts and at each refresh.
    private Vector<T>? _gramTeacherParameters;
    // The Gram teacher network, rebuilt from its weights on first use.
    [AiDotNet.Attributes.Scratch]
    private DINOv3<T>? _gramTeacher;
    // The network whose forward produced the current step's teacher targets.
    [AiDotNet.Attributes.Scratch]
    private NeuralNetworkBase<T>? _lastTeacher;
    [AiDotNet.Attributes.Scratch]
    private SelfDistillationTargets? _stepTargets;

    /// <summary>The network that produced the last step's teacher targets: the weight average, not this student.</summary>
    internal NeuralNetworkBase<T>? GetLastTeacher() => _lastTeacher;

    /// <summary>The objective's step count, which the teacher-temperature and Gram schedules read.</summary>
    internal long GetSelfDistillationStep() => _selfDistillationStep;

    /// <summary>Moves the objective's schedules to <paramref name="step"/>.</summary>
    internal void SetSelfDistillationStep(long step) => _selfDistillationStep = step;

    /// <summary>The teacher temperature at a step: linear warmup from 0.04 to 0.07 over 100,000 steps.</summary>
    internal static double TeacherTemperatureAt(long step)
        => step >= TeacherTemperatureWarmupSteps
            ? TeacherTemperature
            : TeacherTemperatureStart + (TeacherTemperature - TeacherTemperatureStart) * step / TeacherTemperatureWarmupSteps;

    /// <summary>The Gram-anchoring weight at a step: 0 before 1,000,000, a cosine ramp to 2.0, then 2.0.</summary>
    internal static double GramWeightAt(long step)
    {
        if (step < GramStartStep) return 0.0;
        if (step >= GramStartStep + GramRampSteps) return GramWeight;
        double progress = (double)(step - GramStartStep) / GramRampSteps;
        return GramWeight * 0.5 * (1.0 - Math.Cos(Math.PI * progress));
    }

    private void BuildSelfDistillationHeads()
    {
        int dim = _options.EmbeddingDim;
        int prototypes = _options.DINOHeadDim;
        if (prototypes < 1)
            throw new ArgumentOutOfRangeException(nameof(DINOv3Options.DINOHeadDim), prototypes, "The DINO head needs at least one prototype.");
        // The 7B configuration: dino head 8192 hidden, 512 bottleneck, 262,144 prototypes; ibot head 4096 hidden,
        // 384 bottleneck, 98,304 prototypes, for a 4096-wide backbone. The widths scale with the backbone and the
        // iBOT prototypes with DINOHeadDim by those ratios, so the 7B model gets exactly those heads.
        _dinoHead = CreateHead(hidden: 2 * dim, bottleneck: Math.Max(1, dim / 8), prototypes);
        _ibotHead = CreateHead(hidden: dim, bottleneck: Math.Max(1, 3 * dim / 32),
            prototypes: Math.Max(1, (int)((long)prototypes * 98_304 / 262_144)));
        _maskToken = new List<ILayer<T>>
        {
            new DenseLayer<T>(dim, activationFunction: new IdentityActivation<T>(),
                initializationStrategy: new ZeroInitializationStrategy<T>(), biasMode: BiasMode.Never),
        };
    }

    /// <inheritdoc />
    /// <remarks>
    /// Sizes the DINO and iBOT heads and the mask token, which read the backbone's width and no image, so the parameter
    /// layout is the same before and after the first training step.
    /// </remarks>
    protected override void EnsureParametersReady()
    {
        base.EnsureParametersReady();
        if (_dinoHead is null || _ibotHead is null || _maskToken is null) return;
        bool unsized = _dinoHead.Concat(_ibotHead).Concat(_maskToken).Any(layer => layer is LayerBase<T> { IsShapeResolved: false });
        if (!unsized) return;
        using (new NoGradScope<T>())
        {
            var token = new Tensor<T>(new[] { 1, _options.EmbeddingDim });
            _ = HeadForward(_dinoHead, token);
            _ = HeadForward(_ibotHead, token);
            _ = _maskToken[0].Forward(new Tensor<T>(new[] { NumOps.One }, new[] { 1, 1 }));
        }
    }

    // head_n_layers 3: Linear-GELU-Linear-GELU-Linear to the bottleneck, L2 normalization, and a bias-free
    // prototype layer (head_norm_last_layer: false, so the prototypes are not weight-normalized).
    private static List<ILayer<T>> CreateHead(int hidden, int bottleneck, int prototypes) => new()
    {
        new DenseLayer<T>(hidden, activationFunction: new GELUActivation<T>()),
        new DenseLayer<T>(hidden, activationFunction: new GELUActivation<T>()),
        new DenseLayer<T>(bottleneck, activationFunction: new IdentityActivation<T>()),
        new DenseLayer<T>(prototypes, activationFunction: new IdentityActivation<T>(), biasMode: BiasMode.Never),
    };

    /// <inheritdoc />
    /// <remarks>
    /// One optimizer step of the DINOv3 objective. The step's crops, masks and teacher targets are drawn when the
    /// step runs, after the previous step has updated the teacher.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expected)
    {
        if (!_useNativeMode || _dinoHead is null || _ibotHead is null || _maskToken is null) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(
                () => DrawSelfDistillationStep(input),
                data => SelfDistillationLoss(data))
            {
                // The crops, masks, nearest neighbours of KoLeo and the teacher's targets are drawn on the host for
                // every step, so the step runs on the eager tape rather than a replayed plan.
                EagerReason = "DINOv3 draws crops, masks and EMA-teacher targets on the host at every step",
                AfterStep = () =>
                {
                    _selfDistillationStep++;
                    _stepTargets = null;
                },
            },
        };
    }

    private sealed class SelfDistillationTargets
    {
        public int Batch;
        public int Patches;
        public Tensor<T>[] Views = Array.Empty<Tensor<T>>();
        public Tensor<T>?[] Masks = Array.Empty<Tensor<T>?>();
        public int[][] MaskedIndices = Array.Empty<int[]>();
        public Tensor<T>? MaskedWeights;
        public Tensor<T>[] ImageTargets = Array.Empty<Tensor<T>>();
        public Tensor<T>? PatchTargets;
        public Tensor<T>?[] GramTargets = Array.Empty<Tensor<T>?>();
        public double GramWeight;
    }

    private IReadOnlyList<Tensor<T>> DrawSelfDistillationStep(Tensor<T> input)
    {
        var batch = input.Rank == 3 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1], input.Shape[2] }) : input;
        if (batch.Rank != 4)
            throw new ArgumentException($"DINOv3 trains on images [B, C, H, W] or [C, H, W]; got rank {input.Rank}.", nameof(input));
        int b = batch.Shape[0];
        var random = Random;
        var views = new[]
        {
            PreprocessPredictImage(RandomResizedCrop(batch, random)),
            PreprocessPredictImage(RandomResizedCrop(batch, random)),
        };

        NeuralNetworkBase<T> teacherNetwork;
        using (new NoGradScope<T>())
        {
            if (WeightAverageModel() is null)
            {
                // Lazy layers take their shapes on the first forward; build them so the average can copy them.
                foreach (var view in views) _ = HeadForward(_dinoHead, MeanToken(BackboneTokens(view, null)));
                foreach (var view in views) _ = HeadForward(_ibotHead, Flatten(BackboneTokens(view, null)));
                _ = _maskToken?[0].Forward(new Tensor<T>(new[] { NumOps.One }, new[] { 1, 1 }));
            }

            // With EmaDecay 0 the average equals the weights, so the student's own weights are the teacher.
            teacherNetwork = WeightAverageModel() ?? this;
        }

        var teacher = teacherNetwork as DINOv3<T>
            ?? throw new InvalidOperationException("The weight average of a DINOv3 network is not a DINOv3 network.");
        _lastTeacher = teacherNetwork;
        double temperature = TeacherTemperatureAt(_selfDistillationStep);
        var targets = new SelfDistillationTargets { Batch = b, Views = views };

        using (new NoGradScope<T>())
        {
            var teacherTokens = views.Select(view => teacher.BackboneTokens(view, null)).ToArray();
            int n = teacherTokens[0].Shape[1];
            targets.Patches = n;
            DrawMasks(targets, b, n, random);

            // Sinkhorn-Knopp over both global crops together (sinkhorn_knopp_teacher on the concatenated crops).
            var imageLogits = Engine.TensorConcatenate(
                teacherTokens.Select(tokens => teacher.HeadForward(teacher._dinoHead, MeanToken(tokens))).ToArray(), 0);
            var imageTargets = Sinkhorn(imageLogits, temperature);
            int k = imageTargets.Shape[1];
            targets.ImageTargets = new[]
            {
                Engine.TensorSlice(imageTargets, new[] { 0, 0 }, new[] { b, k }),
                Engine.TensorSlice(imageTargets, new[] { b, 0 }, new[] { b, k }),
            };

            // The teacher's patch targets at the student's masked positions, over all masked patches of both crops.
            var masked = new List<Tensor<T>>();
            for (int v = 0; v < 2; v++)
            {
                if (targets.MaskedIndices[v].Length == 0) continue;
                masked.Add(Engine.TensorIndexSelect(Flatten(teacherTokens[v]),
                    new Tensor<int>(targets.MaskedIndices[v], new[] { targets.MaskedIndices[v].Length }), 0));
            }

            if (masked.Count > 0)
            {
                var patchLogits = teacher.HeadForward(teacher._ibotHead,
                    masked.Count == 1 ? masked[0] : Engine.TensorConcatenate(masked.ToArray(), 0));
                targets.PatchTargets = Sinkhorn(patchLogits, temperature);
            }

            targets.GramWeight = GramWeightAt(_selfDistillationStep);
            targets.GramTargets = new Tensor<T>?[2];
            if (targets.GramWeight > 0 && GramTeacher(teacher) is { } gramTeacher)
            {
                for (int v = 0; v < 2; v++)
                    targets.GramTargets[v] = PatchGram(gramTeacher.BackboneTokens(views[v], null));
            }
        }

        _stepTargets = targets;
        return views;
    }

    private Tensor<T> SelfDistillationLoss(IReadOnlyList<Tensor<T>> views)
    {
        var targets = _stepTargets ?? throw new InvalidOperationException("The DINOv3 step ran without its drawn targets.");
        if (_dinoHead is null || _ibotHead is null)
            throw new InvalidOperationException("DINOv3 self-distillation needs its native heads.");
        int b = targets.Batch;
        var tokens = new Tensor<T>[2];
        var imageTokens = new Tensor<T>[2];
        var imageLogits = new Tensor<T>[2];
        for (int v = 0; v < 2; v++)
        {
            tokens[v] = BackboneTokens(views[v], targets.Masks[v]);
            imageTokens[v] = MeanToken(tokens[v]);
            imageLogits[v] = HeadForward(_dinoHead, imageTokens[v]);
        }

        // DINO: each crop's student against the other crop's teacher (global_ignore_diagonal: true), averaged.
        var dino = Engine.TensorMultiplyScalar(
            Engine.TensorAdd(CrossEntropy(imageLogits[0], targets.ImageTargets[1], b),
                CrossEntropy(imageLogits[1], targets.ImageTargets[0], b)),
            NumOps.FromDouble(0.5));

        // KoLeo on the backbone's image-level tokens, summed over the crops.
        var koleoTerm = new KoLeoRegularizer<T>();
        var koleo = Engine.TensorAdd(koleoTerm.Compute(imageTokens[0]), koleoTerm.Compute(imageTokens[1]));
        var loss = Engine.TensorAdd(Engine.Reshape(dino, new[] { 1 }),
            Engine.TensorMultiplyScalar(koleo, NumOps.FromDouble(KoLeoWeight)));

        // iBOT: the masked patches' student logits against the teacher's, each image's patches weighted by 1 / its
        // masked count and the sum divided by the number of images in both crops.
        if (targets.PatchTargets is { } patchTargets)
        {
            var maskedTokens = new List<Tensor<T>>();
            for (int v = 0; v < 2; v++)
            {
                if (targets.MaskedIndices[v].Length == 0) continue;
                maskedTokens.Add(Engine.TensorIndexSelect(Flatten(tokens[v]),
                    new Tensor<int>(targets.MaskedIndices[v], new[] { targets.MaskedIndices[v].Length }), 0));
            }

            var patchLogits = HeadForward(_ibotHead,
                maskedTokens.Count == 1 ? maskedTokens[0] : Engine.TensorConcatenate(maskedTokens.ToArray(), 0));
            var perPatch = Engine.ReduceSum(Engine.TensorMultiply(patchTargets,
                Engine.TensorLogSoftmax(Engine.TensorMultiplyScalar(patchLogits, NumOps.FromDouble(1.0 / StudentTemperature)), -1)),
                new[] { 1 }, false);
            var weights = targets.MaskedWeights ?? throw new InvalidOperationException("The iBOT step has no patch weights.");
            var ibot = Engine.TensorNegate(Engine.TensorDivideScalar(
                Engine.ReduceSum(Engine.TensorMultiply(perPatch, weights), new[] { 0 }, false), NumOps.FromDouble(2 * b)));
            loss = Engine.TensorAdd(loss, Engine.Reshape(ibot, new[] { 1 }));
        }

        // Gram anchoring: the student's patch-similarity matrices against the Gram teacher's (mean squared error).
        if (targets.GramWeight > 0)
        {
            for (int v = 0; v < 2; v++)
            {
                if (targets.GramTargets[v] is not { } gramTarget) continue;
                var difference = Engine.TensorSubtract(PatchGram(tokens[v]), gramTarget);
                var gram = Engine.ReduceMean(Engine.TensorSquare(difference), Enumerable.Range(0, difference.Rank).ToArray(), false);
                loss = Engine.TensorAdd(loss, Engine.Reshape(
                    Engine.TensorMultiplyScalar(gram, NumOps.FromDouble(targets.GramWeight * 0.5)), new[] { 1 }));
            }
        }

        return loss;
    }

    /// <summary>-mean over rows of sum(target * log_softmax(student / 0.1)).</summary>
    private Tensor<T> CrossEntropy(Tensor<T> studentLogits, Tensor<T> teacherTargets, int rows)
    {
        var logProbabilities = Engine.TensorLogSoftmax(
            Engine.TensorMultiplyScalar(studentLogits, NumOps.FromDouble(1.0 / StudentTemperature)), -1);
        var total = Engine.ReduceSum(Engine.TensorMultiply(teacherTargets, logProbabilities),
            Enumerable.Range(0, logProbabilities.Rank).ToArray(), false);
        return Engine.TensorNegate(Engine.TensorDivideScalar(total, NumOps.FromDouble(rows)));
    }

    private Tensor<T> Sinkhorn(Tensor<T> teacherLogits, double temperature)
        => new SinkhornKnoppCentering<T>(SinkhornIterations).Center(teacherLogits, temperature);

    /// <summary>The backbone's patch tokens [B, N, D], with iBOT's mask token at the masked positions.</summary>
    private Tensor<T> BackboneTokens(Tensor<T> image, Tensor<T>? mask)
    {
        if (Layers.Count == 0) throw new InvalidOperationException("DINOv3 self-distillation needs the native backbone.");
        var tokens = Layers[0].Forward(image);
        if (tokens.Rank != 3)
            throw new InvalidOperationException($"DINOv3's patch embedding returned rank {tokens.Rank}; tokens [B, N, D] are required.");
        if (mask is not null && _maskToken is not null)
        {
            var shape = tokens.Shape.ToArray();
            var one = new Tensor<T>(new[] { NumOps.One }, new[] { 1, 1 });
            var token = Engine.TensorBroadcastTo(Engine.Reshape(_maskToken[0].Forward(one), new[] { 1, 1, shape[2] }), shape);
            var where = Engine.TensorBroadcastTo(mask, shape);
            tokens = Engine.TensorAdd(tokens, Engine.TensorMultiply(where, Engine.TensorSubtract(token, tokens)));
        }

        for (int i = 1; i < Layers.Count; i++)
            tokens = Layers[i].Forward(tokens);
        return tokens;
    }

    private Tensor<T> MeanToken(Tensor<T> tokens) => Engine.ReduceMean(tokens, new[] { 1 }, false);

    private Tensor<T> Flatten(Tensor<T> tokens)
        => Engine.Reshape(tokens, new[] { tokens.Shape[0] * tokens.Shape[1], tokens.Shape[2] });

    private Tensor<T> HeadForward(List<ILayer<T>>? head, Tensor<T> x)
    {
        if (head is null) throw new InvalidOperationException("DINOv3 self-distillation needs its native heads.");
        for (int i = 0; i < head.Count - 1; i++)
            x = head[i].Forward(x);
        x = NormalizeRows(x);
        return head[head.Count - 1].Forward(x);
    }

    private Tensor<T> NormalizeRows(Tensor<T> x)
    {
        int last = x.Rank - 1;
        var norm = Engine.TensorClampMin(
            Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(x), new[] { last }, true)), NumOps.FromDouble(1e-12));
        return Engine.TensorDivide(x, Engine.TensorBroadcastTo(norm, x.Shape.ToArray()));
    }

    /// <summary>Per image, the Gram matrix of the L2-normalized patch tokens, [B, N, N].</summary>
    private Tensor<T> PatchGram(Tensor<T> tokens)
    {
        int b = tokens.Shape[0], n = tokens.Shape[1], d = tokens.Shape[2];
        var normalized = NormalizeRows(tokens);
        var grams = new Tensor<T>[b];
        for (int i = 0; i < b; i++)
        {
            var x = Engine.Reshape(Engine.TensorSlice(normalized, new[] { i, 0, 0 }, new[] { 1, n, d }), new[] { n, d });
            grams[i] = Engine.Reshape(Engine.TensorMatMul(x, Engine.TensorPermute(x, new[] { 1, 0 })), new[] { 1, n, n });
        }

        return b == 1 ? grams[0] : Engine.TensorConcatenate(grams, 0);
    }

    /// <summary>The Gram teacher: the EMA teacher as it stood at the start of Gram anchoring and at each refresh.</summary>
    private DINOv3<T>? GramTeacher(DINOv3<T> emaTeacher)
    {
        long step = _selfDistillationStep;
        bool refresh = step >= GramFirstRefresh && (step - GramFirstRefresh) % GramRefreshInterval == 0
            && (step - GramFirstRefresh) / GramRefreshInterval < GramMaxRefreshes;
        if (_gramTeacherParameters is null || refresh)
        {
            _gramTeacherParameters = emaTeacher.GetParameters();
            _gramTeacher = null;
        }

        if (_gramTeacher is null)
        {
            var copy = emaTeacher.DeepCopy() as DINOv3<T>
                ?? throw new InvalidOperationException("A copy of the DINOv3 teacher is not a DINOv3 network.");
            copy.SetParameters(_gramTeacherParameters);
            copy.SetTrainingMode(false);
            _gramTeacher = copy;
        }

        return _gramTeacher;
    }

    /// <summary>
    /// iBOT masks: half of the images (mask_sample_probability 0.5), at ratios spread evenly over
    /// [0.1, IBOTMaskRatio] as the reference collate does, each a random set of patches.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host-side preparation of one step's masks, a few hundred entries, before the tape runs.")]
    private void DrawMasks(SelfDistillationTargets targets, int b, int n, Random random)
    {
        targets.Masks = new Tensor<T>?[2];
        targets.MaskedIndices = new int[2][];
        var weights = new List<double>();
        double maxRatio = _options.IBOTMaskRatio;
        if (!(maxRatio >= MinimumMaskRatio && maxRatio < 1.0))
            throw new ArgumentOutOfRangeException(nameof(DINOv3Options.IBOTMaskRatio), maxRatio,
                $"IBOTMaskRatio is the largest mask ratio and must be in [{MinimumMaskRatio}, 1).");
        for (int v = 0; v < 2; v++)
        {
            int maskedImages = (int)(b * MaskSampleProbability);
            var order = Enumerable.Range(0, b).OrderBy(_ => random.Next()).ToArray();
            var mask = new T[b * n];
            var counts = new int[b];
            for (int m = 0; m < maskedImages; m++)
            {
                double ratio = maskedImages == 1
                    ? MinimumMaskRatio
                    : MinimumMaskRatio + (maxRatio - MinimumMaskRatio) * m / (maskedImages - 1);
                int count = Math.Max(1, Math.Min(n, (int)Math.Round(ratio * n)));
                int image = order[m];
                counts[image] = count;
                foreach (int p in Enumerable.Range(0, n).OrderBy(_ => random.Next()).Take(count))
                    mask[image * n + p] = NumOps.One;
            }

            // Row-major order over (image, patch), the order the flattened tokens are gathered in.
            var indices = new List<int>();
            for (int i = 0; i < b * n; i++)
            {
                if (counts[i / n] == 0 || NumOps.Equals(mask[i], NumOps.Zero)) continue;
                indices.Add(i);
                weights.Add(1.0 / counts[i / n]);
            }

            targets.MaskedIndices[v] = indices.ToArray();
            targets.Masks[v] = indices.Count == 0 ? null : new Tensor<T>(mask, new[] { b, n, 1 });
        }

        targets.MaskedWeights = weights.Count == 0 ? null
            : new Tensor<T>(weights.Select(weight => NumOps.FromDouble(weight)).ToArray(), new[] { weights.Count });
    }

    /// <summary>
    /// A random crop of scale [0.32, 1] and aspect ratio [3/4, 4/3] of each image, resized back to its size with
    /// bilinear interpolation (torchvision RandomResizedCrop, as the reference global crops are drawn).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Host-side bilinear resampling of the step's crops before the tape runs; the library has no resized-crop op.")]
    private Tensor<T> RandomResizedCrop(Tensor<T> batch, Random random)
    {
        int b = batch.Shape[0], c = batch.Shape[1], h = batch.Shape[2], w = batch.Shape[3];
        var source = batch.ToArray();
        var result = new T[source.Length];
        double area = (double)h * w;
        for (int i = 0; i < b; i++)
        {
            int cropH = h, cropW = w, top = 0, left = 0;
            for (int attempt = 0; attempt < 10; attempt++)
            {
                double target = area * (GlobalCropMinimumScale + (1.0 - GlobalCropMinimumScale) * random.NextDouble());
                double logRatio = Math.Log(3.0 / 4.0) + (Math.Log(4.0 / 3.0) - Math.Log(3.0 / 4.0)) * random.NextDouble();
                double ratio = Math.Exp(logRatio);
                int cw = (int)Math.Round(Math.Sqrt(target * ratio));
                int ch = (int)Math.Round(Math.Sqrt(target / ratio));
                if (cw > 0 && ch > 0 && cw <= w && ch <= h)
                {
                    cropW = cw;
                    cropH = ch;
                    top = random.Next(h - ch + 1);
                    left = random.Next(w - cw + 1);
                    break;
                }
            }

            for (int ch = 0; ch < c; ch++)
            {
                int plane = (i * c + ch) * h * w;
                for (int y = 0; y < h; y++)
                {
                    double sy = Math.Min(cropH - 1, Math.Max(0.0, (y + 0.5) * cropH / h - 0.5)) + top;
                    int y0 = (int)Math.Floor(sy);
                    int y1 = Math.Min(y0 + 1, top + cropH - 1);
                    double fy = sy - y0;
                    for (int x = 0; x < w; x++)
                    {
                        double sx = Math.Min(cropW - 1, Math.Max(0.0, (x + 0.5) * cropW / w - 0.5)) + left;
                        int x0 = (int)Math.Floor(sx);
                        int x1 = Math.Min(x0 + 1, left + cropW - 1);
                        double fx = sx - x0;
                        double value =
                            (1 - fy) * ((1 - fx) * NumOps.ToDouble(source[plane + y0 * w + x0]) + fx * NumOps.ToDouble(source[plane + y0 * w + x1]))
                            + fy * ((1 - fx) * NumOps.ToDouble(source[plane + y1 * w + x0]) + fx * NumOps.ToDouble(source[plane + y1 * w + x1]));
                        result[plane + y * w + x] = NumOps.FromDouble(value);
                    }
                }
            }
        }

        return new Tensor<T>(result, batch.Shape.ToArray());
    }
}
