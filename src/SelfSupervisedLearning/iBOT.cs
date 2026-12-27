using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// iBOT: Image BERT Pre-Training with Online Tokenizer - combining DINO with masked image modeling.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> iBOT combines the best of DINO (self-distillation) with
/// masked image modeling (like MAE). It masks patches in the student view and predicts
/// both the CLS token (like DINO) and the masked patches (like BERT for images).</para>
///
/// <para><b>Key innovations:</b></para>
/// <list type="bullet">
/// <item><b>Dual objective:</b> CLS token distillation + masked patch prediction</item>
/// <item><b>Online tokenizer:</b> Uses teacher to provide targets for masked patches</item>
/// <item><b>Shared architecture:</b> Single network handles both objectives</item>
/// <item><b>Better representations:</b> Combines global (CLS) and local (patch) learning</item>
/// </list>
///
/// <para><b>Loss formula:</b></para>
/// <code>
/// L = L_cls (DINO loss on CLS token) + λ * L_mim (masked patch prediction)
/// </code>
///
/// <para><b>Reference:</b> Zhou et al., "iBOT: Image BERT Pre-Training with Online Tokenizer"
/// (ICLR 2022)</para>
///
/// <para><b>Best for:</b> Combining generative and discriminative approaches.</para>
/// <para><b>Pros:</b> Best of both worlds (DINO + MAE-like objectives).</para>
/// <para><b>Cons:</b> More complex than pure DINO or MAE.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("iBOT: Image BERT Pre-Training with Online Tokenizer", "https://arxiv.org/abs/2111.07832", Year = 2022, Authors = "Jinghao Zhou, Chen Wei, Huiber Wang, Wei Shen, Cihang Xie, Alan Yuille, Tao Kong")]
public class iBOT<T> : TeacherStudentSSL<T>
{
    private readonly DINOLoss<T> _clsLoss;
    private readonly DINOLoss<T> _patchLoss;
    private readonly int _outputDim;
    private readonly double _mimWeight;
    private readonly double _maskRatio;

    /// <inheritdoc />
    public override string Name => "iBOT";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.SelfDistillation;

    /// <summary>
    /// Gets the weight for masked image modeling loss.
    /// </summary>
    public double MIMWeight => _mimWeight;

    /// <summary>
    /// Gets the mask ratio for patches.
    /// </summary>
    public double MaskRatio => _maskRatio;

    /// <summary>
    /// Initializes a new instance of the iBOT class.
    /// </summary>
    /// <param name="studentEncoder">The student encoder (ViT required).</param>
    /// <param name="teacherEncoder">The teacher encoder (momentum-updated copy).</param>
    /// <param name="studentProjector">Projection head for student.</param>
    /// <param name="teacherProjector">Projection head for teacher.</param>
    /// <param name="outputDim">Output dimension of the projection heads.</param>
    /// <param name="mimWeight">Weight for masked image modeling loss (default: 1.0).</param>
    /// <param name="maskRatio">Ratio of patches to mask (default: 0.3, --pred_ratio of the authors' main_ibot.py).</param>
    /// <param name="config">Optional SSL configuration.</param>
    public iBOT(
        INeuralNetwork<T> studentEncoder,
        IMomentumEncoder<T> teacherEncoder,
        IProjectorHead<T> studentProjector,
        IProjectorHead<T> teacherProjector,
        int outputDim = 8192,
        double mimWeight = 1.0,
        double maskRatio = 0.3,
        SelfSupervisedLearningConfig<T>? config = null)
        : base(studentEncoder, teacherEncoder, studentProjector, teacherProjector,
               outputDim, config ?? new SelfSupervisedLearningConfig<T>())
    {
        _outputDim = outputDim;
        _mimWeight = mimWeight;
        _maskRatio = maskRatio;

        var dinoConfig = _config.DINO ?? new DINOConfig();
        var studentTemp = dinoConfig.StudentTemperature ?? 0.1;
        var teacherTemp = dinoConfig.TeacherTemperatureStart ?? 0.04;
        var centerMomentum = dinoConfig.CenterMomentum ?? 0.9;

        // Separate losses for CLS and patch prediction
        _clsLoss = new DINOLoss<T>(outputDim, studentTemp, teacherTemp, centerMomentum);
        _patchLoss = new DINOLoss<T>(outputDim, studentTemp, teacherTemp, centerMomentum);

        NumGlobalCrops = 2;
        NumLocalCrops = 0;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The defaults of the authors' main_ibot.py: the class token's temperature stays at 0.04 and the patches' rises from
    /// 0.04 to 0.07 during the first 30 epochs (--teacher_temp, --teacher_patch_temp, --warmup_teacher_temp_epochs).
    /// </remarks>
    private protected override void SetTeacherTemperatures(int epoch)
    {
        var dino = _config.DINO ?? new DINOConfig();
        double start = dino.TeacherTemperatureStart ?? 0.04;
        int warmup = dino.TeacherTemperatureWarmupEpochs ?? 30;
        _clsLoss.SetTeacherTemperature(TeacherTemperature(start, dino.TeacherTemperatureEnd ?? start, warmup, epoch));
        _patchLoss.SetTeacherTemperature(TeacherTemperature(
            start, dino.TeacherTemperatureEnd ?? Math.Max(start, 0.07), warmup, epoch));
    }

    private sealed record StepMaskState(
        Tensor<T> View1,
        Tensor<T> View2,
        Tensor<T>? Keep1,
        Tensor<T>? Keep2,
        Tensor<T>? Rows1,
        Tensor<T>? Rows2);

    [Scratch]
    private StepMaskState? _stepState;
    [Scratch]
    private Random? _maskRandom;

    // How many tokens the encoder makes of a picture of this size.
    [Scratch]
    private (int Height, int Width, int Tokens)? _pictureTokens;

    /// <inheritdoc />
    private protected override void RestartRun()
    {
        base.RestartRun();
        _maskRandom = null;
        _stepState = null;
        _pictureTokens = null;
    }

    /// <inheritdoc />
    /// <remarks>The masks are drawn here, outside the recorded objective.</remarks>
    private protected override void PrepareStep(Tensor<T> view1, Tensor<T> view2)
    {
        base.PrepareStep(view1, view2);
        _stepState = DrawMasks(view1, view2);
    }

    /// <inheritdoc />
    /// <remarks>The head is shared by the class token and the patches, so it reads every token as a row.</remarks>
    private protected override Tensor<T> ProjectRows(IProjectorHead<T> head, Tensor<T> encoded)
    {
        if (encoded.Rank != 3) return base.ProjectRows(head, encoded);
        int batch = encoded.Shape[0], tokens = encoded.Shape[1];
        var projected = head.Project(Engine.Reshape(encoded, new[] { batch * tokens, encoded.Shape[2] }));
        return Engine.Reshape(projected, new[] { batch, tokens, projected.Shape[1] });
    }

    private StepMaskState DrawMasks(Tensor<T> view1, Tensor<T> view2)
    {
        var (keep1, rows1) = BuildPatchMaskLeaves(view1);
        var (keep2, rows2) = BuildPatchMaskLeaves(view2);
        return new StepMaskState(view1, view2, keep1, keep2, rows1, rows2);
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Zhou et al. 2022, Eq. 3: L = L_[CLS] + lambda * L_MIM. L_[CLS] is DINO's self-distillation between the two global
    /// views' class outputs. L_MIM distills, at each masked patch of a view, the teacher's patch distribution (from the
    /// unmasked view) into the student's (from the masked one). Teachers carry no gradient and follow by EMA; each
    /// loss's center advances once per step.
    /// </para>
    /// <para>
    /// The masked term needs per-token outputs, [batch, tokens, dim] with the class token first. A generic encoder has no
    /// learnable [MASK] embedding to substitute, so a masked input token is zeroed; of pictures [batch, channels, height,
    /// width] the pixels of the masked patch are zeroed, when the patch tokens form a square grid over the picture. On
    /// [batch, dim] outputs only the class term applies.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        StepMaskState state;
        if (_stepState is { } existing
            && ReferenceEquals(existing.View1, view1)
            && ReferenceEquals(existing.View2, view2))
        {
            state = existing;
        }
        else
        {
            state = DrawMasks(view1, view2);
            _stepState = state;
        }

        var s1 = ForwardStudent(state.Keep1 is null ? view1 : Engine.TensorMultiply(view1, Engine.TensorBroadcastTo(state.Keep1, view1._shape)));
        var s2 = ForwardStudent(state.Keep2 is null ? view2 : Engine.TensorMultiply(view2, Engine.TensorBroadcastTo(state.Keep2, view2._shape)));
        var t1 = TargetOf(view1);
        var t2 = TargetOf(view2);

        var s1Cls = ClassToken(s1);
        var s2Cls = ClassToken(s2);
        var t1Cls = ClassToken(t1);
        var t2Cls = ClassToken(t2);
        var loss = Engine.TensorMultiplyScalar(Engine.TensorAdd(
            _clsLoss.ComputeDifferentiableLoss(s1Cls, t2Cls, updateCenter: false),
            _clsLoss.ComputeDifferentiableLoss(s2Cls, t1Cls, updateCenter: false)), NumOps.FromDouble(0.5));

        if (state.Rows1 is null || state.Rows2 is null || s1.Rank != 3 || t1.Rank != 3)
            return loss;

        var studentRows1 = GatherMaskedRows(s1, state.Rows1);
        var studentRows2 = GatherMaskedRows(s2, state.Rows2);
        var teacherRows1 = GatherMaskedRows(t1, state.Rows1);
        var teacherRows2 = GatherMaskedRows(t2, state.Rows2);
        var mim = Engine.TensorMultiplyScalar(Engine.TensorAdd(
            _patchLoss.ComputeDifferentiableLoss(studentRows1, teacherRows1, updateCenter: false),
            _patchLoss.ComputeDifferentiableLoss(studentRows2, teacherRows2, updateCenter: false)), NumOps.FromDouble(0.5));
        return Engine.TensorAdd(loss, Engine.TensorMultiplyScalar(mim, NumOps.FromDouble(_mimWeight)));
    }

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
        var state = _stepState;
        _stepState = null;
        if (state is not null)
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            // The outputs this step's loss used, before the teacher moves (iBOTLoss in the authors' main_ibot.py).
            var t1 = TargetOf(state.View1);
            var t2 = TargetOf(state.View2);
            _clsLoss.UpdateCenter(Engine.Concat(new[] { ClassToken(t1), ClassToken(t2) }, 0));
            if (state.Rows1 is not null && state.Rows2 is not null && t1.Rank == 3 && t2.Rank == 3)
            {
                _patchLoss.UpdateCenter(Engine.Concat(new[]
                {
                    GatherMaskedRows(t1, state.Rows1),
                    GatherMaskedRows(t2, state.Rows2),
                }, 0));
            }
        }
        base.AfterOptimizerStep();
    }

    // [batch, tokens, dim] -> its class token [batch, dim]; a [batch, dim] output is already one vector per sample.
    private Tensor<T> ClassToken(Tensor<T> output) =>
        output.Rank == 3
            ? Engine.Reshape(Engine.TensorSlice(output, new[] { 0, 0, 0 }, new[] { output.Shape[0], 1, output.Shape[2] }),
                new[] { output.Shape[0], output.Shape[2] })
            : output;

    // The tokens of a picture, class token included, or 0 when the encoder does not make a square grid of patches of it.
    private int PictureTokens(Tensor<T> view)
    {
        int height = view.Shape[2], width = view.Shape[3];
        if (_pictureTokens is { } known && known.Height == height && known.Width == width) return known.Tokens;

        int tokens = 0;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var encoded = TeacherEncoder.Encode(view);
            if (encoded.Rank == 3)
            {
                int side = GridSide(encoded.Shape[1]);
                if (side > 0 && side * side == encoded.Shape[1] - 1 && height % side == 0 && width % side == 0)
                    tokens = encoded.Shape[1];
            }
        }

        _pictureTokens = (height, width, tokens);
        return tokens;
    }

    // The side of the square grid the patch tokens form next to the class token.
    private static int GridSide(int tokens) => (int)Math.Round(Math.Sqrt(tokens - 1));

    // Builds external-leaf keep masks ([batch, tokens, 1], or [batch, 1, height, width] for pictures) and flattened
    // masked row indices [batch * toMask] so compiled closure plans have a fixed graph topology across random per-step patch masks.
    private (Tensor<T>? Keep, Tensor<T>? Rows) BuildPatchMaskLeaves(Tensor<T> view)
    {
        int tokens = view.Rank == 3 ? view.Shape[1] : view.Rank == 4 ? PictureTokens(view) : 0;
        if (tokens < 2) return (null, null);
        var rng = _maskRandom ??= _config.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_config.Seed.Value)
            : RandomHelper.CreateSecureRandom();
        int batch = view.Shape[0];
        int toMask = Math.Max(1, (int)Math.Round((tokens - 1) * _maskRatio));
        var keepValues = new double[batch * tokens];
        for (int i = 0; i < keepValues.Length; i++) keepValues[i] = 1.0;
        var rowIndices = new double[batch * toMask];
        for (int b = 0; b < batch; b++)
        {
            var order = Enumerable.Range(1, tokens - 1).OrderBy(_ => rng.Next()).Take(toMask).OrderBy(t => t).ToArray();
            for (int m = 0; m < toMask; m++)
            {
                int flatIdx = b * tokens + order[m];
                keepValues[flatIdx] = 0.0;
                rowIndices[b * toMask + m] = flatIdx;
            }
        }

        var tokenKeep = new Tensor<double>(new[] { batch, tokens, 1 }, new Vector<double>(keepValues));
        var keep = (view.Rank == 4 ? PixelKeep(tokenKeep, view.Shape[2], view.Shape[3]) : tokenKeep).Cast<T>();
        var rows = new Tensor<double>(new[] { batch * toMask }, new Vector<double>(rowIndices)).Cast<T>();
        return (keep, rows);
    }

    // [batch, tokens, 1] -> [batch, 1, height, width]: every pixel gets the value of its patch.
    private static Tensor<double> PixelKeep(Tensor<double> tokenKeep, int height, int width)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = tokenKeep.Shape[0], patches = tokenKeep.Shape[1] - 1, side = GridSide(tokenKeep.Shape[1]);
        var grid = engine.TensorSlice(tokenKeep, new[] { 0, 1, 0 }, new[] { batch, patches, 1 })
            .Contiguous().Reshape(batch, 1, side, side);
        return engine.TensorRepeatInterleave(engine.TensorRepeatInterleave(grid, height / side, 2), width / side, 3);
    }

    private Tensor<T> GatherMaskedRows(Tensor<T> sequence, Tensor<T> flatRowIndices)
    {
        int batch = sequence.Shape[0], tokens = sequence.Shape[1], dim = sequence.Shape[2];
        return Engine.TensorEmbeddingLookupFromFloatIndices(
            Engine.Reshape(sequence, new[] { batch * tokens, dim }), flatRowIndices);
    }

    /// <summary>
    /// Creates an iBOT instance with default configuration.
    /// </summary>
    public static iBOT<T> Create(
        INeuralNetwork<T> encoder,
        Func<INeuralNetwork<T>, INeuralNetwork<T>> createEncoderCopy,
        int encoderOutputDim,
        int outputDim = 8192,
        int hiddenDim = 2048,
        double mimWeight = 1.0,
        double maskRatio = 0.3)
    {
        // The DINO head with its bottleneck of 256, shared by the class token and the patches (arXiv:2111.07832, Sec. 3.3;
        // iBOTHead in the authors' models/head.py)
        var studentProjector = UnnormalizedProjector<T>.Dino(
            encoderOutputDim, hiddenDim, bottleneckDim: 256, outputDim, HeadSeed(encoder));
        var teacherProjector = UnnormalizedProjector<T>.Dino(
            encoderOutputDim, hiddenDim, bottleneckDim: 256, outputDim, seed: null);

        ProjectorParameterTransfer<T>.Copy(studentProjector, teacherProjector);

        var encoderCopy = createEncoderCopy(encoder);
        var teacherEncoder = new MomentumEncoder<T>(encoderCopy, 0.996);

        return new iBOT<T>(encoder, teacherEncoder, studentProjector, teacherProjector,
                          outputDim, mimWeight, maskRatio);
    

}
}
