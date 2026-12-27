using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MoCo v2: Improved Baselines with Momentum Contrastive Learning.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> MoCo v2 improves on MoCo v1 by incorporating ideas from SimCLR:
/// an MLP projection head and stronger augmentations. This combines MoCo's memory efficiency
/// with SimCLR's representation quality improvements.</para>
///
/// <para><b>Key improvements over MoCo v1:</b></para>
/// <list type="bullet">
/// <item><b>MLP projection head:</b> 2-layer MLP instead of linear (from SimCLR)</item>
/// <item><b>Stronger augmentations:</b> Added blur and more color distortion (from SimCLR)</item>
/// <item><b>Cosine learning rate schedule:</b> Better training dynamics</item>
/// </list>
///
/// <para><b>Result:</b> MoCo v2 matches SimCLR performance with much smaller batch sizes
/// (256 vs 4096-8192).</para>
///
/// <para><b>Reference:</b> Chen et al., "Improved Baselines with Momentum Contrastive Learning"
/// (arXiv 2020)</para>
///
/// <para><b>Best for:</b> Better performance than MoCo v1 with similar efficiency.</para>
/// <para><b>Pros:</b> Combines MoCo efficiency with SimCLR improvements.</para>
/// <para><b>Cons:</b> Slightly more complex than MoCo v1.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Improved Baselines with Momentum Contrastive Learning", "https://arxiv.org/abs/2003.04297", Year = 2020, Authors = "Xinlei Chen, Haoqi Fan, Ross Girshick, Kaiming He")]
public class MoCoV2<T> : MoCo<T>
{
    /// <inheritdoc />
    public override string Name => "MoCo v2";

    /// <summary>
    /// Initializes a new instance of the MoCoV2 class.
    /// </summary>
    /// <param name="encoder">The online encoder network.</param>
    /// <param name="momentumEncoder">The momentum encoder.</param>
    /// <param name="projector">The MLP projection head for online encoder.</param>
    /// <param name="momentumProjector">The MLP projection head for momentum encoder.</param>
    /// <param name="embeddingDim">Dimension of the output embeddings.</param>
    /// <param name="config">Optional SSL configuration.</param>
    public MoCoV2(
        INeuralNetwork<T> encoder,
        IMomentumEncoder<T> momentumEncoder,
        IProjectorHead<T> projector,
        IProjectorHead<T> momentumProjector,
        int embeddingDim = 128,
        SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, momentumEncoder, projector, momentumProjector, embeddingDim,
              config ?? CreateMoCoV2Config())
    {
    }

    /// <inheritdoc />
    /// <remarks>0.2, the best of the paper's temperatures with the MLP head (arXiv:2003.04297, Sec. 3).</remarks>
    private protected override double DefaultTemperature => 0.2;

    /// <inheritdoc />
    /// <remarks>MoCo v2 decays by cosine (arXiv:2003.04297, Sec. 3), not in MoCo's steps.</remarks>
    private protected override double? StepDecayFactor(int epoch) => null;

    private static SelfSupervisedLearningConfig<T> CreateMoCoV2Config()
    {
        return new SelfSupervisedLearningConfig<T>
        {
            UseCosineDecay = true,
            MoCo = new MoCoConfig { UseMLPProjector = true }
        };
    }

    /// <summary>
    /// Creates a MoCo v2 instance with default configuration.
    /// </summary>
    /// <param name="encoder">The backbone encoder.</param>
    /// <param name="createEncoderCopy">Function to create a copy of the encoder for momentum.</param>
    /// <param name="encoderOutputDim">Output dimension of the encoder.</param>
    /// <param name="projectionDim">Dimension of the projection space (default: 128).</param>
    /// <param name="hiddenDim">Hidden dimension of the projector MLP (default: 2048).</param>
    /// <param name="queueSize">Size of the memory queue (default: 65536).</param>
    /// <returns>A configured MoCo v2 instance.</returns>
    public static MoCoV2<T> Create(
        INeuralNetwork<T> encoder,
        Func<INeuralNetwork<T>, INeuralNetwork<T>> createEncoderCopy,
        int encoderOutputDim,
        int projectionDim = 128,
        int hiddenDim = 2048,
        int queueSize = 65536)
    {
        // Create projectors
        // A two-layer head with ReLU and no batch normalization (arXiv:2003.04297, Sec. 3).
        var projector = UnnormalizedProjector<T>.MoCoV2(encoderOutputDim, hiddenDim, projectionDim, HeadSeed(encoder));
        var momentumProjector = UnnormalizedProjector<T>.MoCoV2(encoderOutputDim, hiddenDim, projectionDim, seed: null);

        // Copy projector parameters
        ProjectorParameterTransfer<T>.Copy(projector, momentumProjector);

        // Create momentum encoder
        var encoderCopy = createEncoderCopy(encoder);
        var momentumEncoder = new MomentumEncoder<T>(encoderCopy, 0.999);

        var config = CreateMoCoV2Config();
        var mocoConfig = config.MoCo ?? throw new InvalidOperationException("MoCo config has not been initialized.");
        mocoConfig.QueueSize = queueSize;

        return new MoCoV2<T>(encoder, momentumEncoder, projector, momentumProjector, projectionDim, config);
    }
}
