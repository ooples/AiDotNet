using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// DINO: Self-Distillation with No Labels - a self-supervised method for Vision Transformers.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DINO is a self-supervised method specifically designed for
/// Vision Transformers (ViT). It learns by having a student network predict the output
/// of a teacher network, where the teacher is an EMA of the student.</para>
///
/// <para><b>Key innovations:</b></para>
/// <list type="bullet">
/// <item><b>Self-distillation:</b> Student learns from teacher's soft labels</item>
/// <item><b>Centering and sharpening:</b> Prevents collapse without negative samples</item>
/// <item><b>Multi-crop training:</b> Uses global and local crops for efficiency</item>
/// <item><b>Emergent properties:</b> Learns features that segment objects without supervision</item>
/// </list>
///
/// <para><b>Architecture:</b></para>
/// <code>
/// Global views → Teacher → Softmax(z/τ_t - center) → P_t
/// All views → Student → Softmax(z/τ_s) → P_s
/// Loss: Cross-entropy(P_s, P_t)
/// </code>
///
/// <para><b>Reference:</b> Caron et al., "Emerging Properties in Self-Supervised Vision
/// Transformers" (ICCV 2021)</para>
///
/// <para><b>Best for:</b> Vision Transformers, emergent attention properties.</para>
/// <para><b>Pros:</b> Emergent attention maps, strong ViT performance.</para>
/// <para><b>Cons:</b> Primarily designed for Vision Transformers.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Emerging Properties in Self-Supervised Vision Transformers", "https://arxiv.org/abs/2104.14294", Year = 2021, Authors = "Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin")]
public class DINO<T> : TeacherStudentSSL<T>
{
    private readonly DINOLoss<T> _loss;
    private readonly int _outputDim;

    /// <inheritdoc />
    /// <remarks>
    /// Caron et al. 2021, Alg. 1 with multi-crop (Sec. 3.1): the student's distribution for every crop is matched to the
    /// teacher's sharpened, centered distribution for each global crop other than itself, averaged over those pairs
    /// (2 + 2 x local crops of them). The teacher sees only the two global crops and carries no gradient; it follows by
    /// EMA, and the center advances once per step from the teacher's outputs.
    /// </remarks>
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var s1 = ForwardStudent(view1);
        var s2 = ForwardStudent(view2);
        var t1 = TargetOf(view1);
        var t2 = TargetOf(view2);
        var loss = Engine.TensorAdd(
            _loss.ComputeDifferentiableLoss(s1, t2, updateCenter: false),
            _loss.ComputeDifferentiableLoss(s2, t1, updateCenter: false));
        int pairs = 2;
        foreach (var local in LocalViews)
        {
            var s = ForwardStudent(local);
            loss = Engine.TensorAdd(loss, Engine.TensorAdd(
                _loss.ComputeDifferentiableLoss(s, t1, updateCenter: false),
                _loss.ComputeDifferentiableLoss(s, t2, updateCenter: false)));
            pairs += 2;
        }
        return Engine.TensorMultiplyScalar(loss, NumOps.FromDouble(1.0 / pairs));
    }

    /// <inheritdoc />
    /// <remarks>From 0.04 to 0.07 during the first 30 epochs (arXiv:2104.14294, Sec. 3.2).</remarks>
    private protected override void SetTeacherTemperatures(int epoch)
    {
        var dino = _config.DINO ?? new DINOConfig();
        double start = dino.TeacherTemperatureStart ?? 0.04;
        _loss.SetTeacherTemperature(TeacherTemperature(
            start, dino.TeacherTemperatureEnd ?? Math.Max(start, 0.07), dino.TeacherTemperatureWarmupEpochs ?? 30, epoch));
    }

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
        // The center follows the teacher outputs this step's loss used, so before the teacher moves (DINOLoss in the
        // authors' main_dino.py).
        if (_lastStepView1 is { } v1 && _lastStepView2 is { } v2)
        {
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                _loss.UpdateCenter(Engine.Concat(new[] { TargetOf(v1), TargetOf(v2) }, 0));
            }
            _lastStepView1 = null;
            _lastStepView2 = null;
        }
        base.AfterOptimizerStep();
    }

    /// <inheritdoc />
    public override string Name => "DINO";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.SelfDistillation;

    /// <summary>
    /// Initializes a new instance of the DINO class.
    /// </summary>
    /// <param name="studentEncoder">The student encoder (ViT recommended).</param>
    /// <param name="teacherEncoder">The teacher encoder (momentum-updated copy).</param>
    /// <param name="studentProjector">Projection head for student.</param>
    /// <param name="teacherProjector">Projection head for teacher.</param>
    /// <param name="outputDim">Output dimension of the projection heads.</param>
    /// <param name="config">Optional SSL configuration.</param>
    public DINO(
        INeuralNetwork<T> studentEncoder,
        IMomentumEncoder<T> teacherEncoder,
        IProjectorHead<T> studentProjector,
        IProjectorHead<T> teacherProjector,
        int outputDim = 65536,
        SelfSupervisedLearningConfig<T>? config = null)
        : base(studentEncoder, teacherEncoder, studentProjector, teacherProjector,
               outputDim, config ?? new SelfSupervisedLearningConfig<T>())
    {
        _outputDim = outputDim;

        var dinoConfig = _config.DINO ?? new DINOConfig();
        var studentTemp = dinoConfig.StudentTemperature ?? 0.1;
        var teacherTemp = dinoConfig.TeacherTemperatureStart ?? 0.04;
        var centerMomentum = dinoConfig.CenterMomentum ?? 0.9;

        _loss = new DINOLoss<T>(outputDim, studentTemp, teacherTemp, centerMomentum);

        // Multi-crop: the paper's two global crops (the views a training step compares) and any number of local ones.
        NumGlobalCrops = dinoConfig.NumGlobalCrops ?? 2;
        if (NumGlobalCrops != 2)
            throw new ArgumentException($"DINO trains on two global crops; NumGlobalCrops is {NumGlobalCrops}.", nameof(config));
        // DINOConfig's documented default, the official recipe's local_crops_number of 8.
        NumLocalCrops = dinoConfig.NumLocalCrops ?? 8;
        if (NumLocalCrops < 0)
            throw new ArgumentException($"NumLocalCrops must be non-negative; got {NumLocalCrops}.", nameof(config));
    }

    /// <summary>
    /// Creates a DINO instance with default configuration.
    /// </summary>
    /// <param name="encoder">The backbone encoder (ViT recommended).</param>
    /// <param name="createEncoderCopy">Function to create a copy of the encoder for teacher.</param>
    /// <param name="encoderOutputDim">Output dimension of the encoder.</param>
    /// <param name="projectionDim">Width of the head's normalized bottleneck (default: 256).</param>
    /// <param name="hiddenDim">Hidden dimension of the projector MLP (default: 2048).</param>
    /// <param name="outputDim">Output dimension for softmax (default: 65536).</param>
    /// <returns>A configured DINO instance.</returns>
    public static DINO<T> Create(
        INeuralNetwork<T> encoder,
        Func<INeuralNetwork<T>, INeuralNetwork<T>> createEncoderCopy,
        int encoderOutputDim,
        int projectionDim = 256,
        int hiddenDim = 2048,
        int outputDim = 65536)
    {
        // The DINO head: three layers with GELU, an L2-normalized bottleneck of projectionDim and a weight-normalized
        // output layer (arXiv:2104.14294, Sec. 3.1; DINOHead in the authors' vision_transformer.py)
        var studentProjector = UnnormalizedProjector<T>.Dino(
            encoderOutputDim, hiddenDim, projectionDim, outputDim, HeadSeed(encoder));
        var teacherProjector = UnnormalizedProjector<T>.Dino(
            encoderOutputDim, hiddenDim, projectionDim, outputDim, seed: null);

        // Copy projector parameters
        ProjectorParameterTransfer<T>.Copy(studentProjector, teacherProjector);

        // Create teacher encoder
        var encoderCopy = createEncoderCopy(encoder);
        var teacherEncoder = new MomentumEncoder<T>(encoderCopy, 0.996);

        return new DINO<T>(encoder, teacherEncoder, studentProjector, teacherProjector, outputDim);
    

}
}
