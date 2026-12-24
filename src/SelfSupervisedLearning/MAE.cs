using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MAE (He et al. 2022): most patches of an image are hidden, the encoder sees only the rest, and a small decoder draws the hidden ones.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>It needs an encoder that works on patches, <see cref="IPatchEncoder{T}"/>, such as
/// <see cref="SelfSupervisedVisionTransformer{T}"/>, whose fixed positions are the published ones.</para>
/// <para><b>For Beginners:</b> Because the encoder skips three quarters of every image, pretraining is several times faster than with
/// the other methods.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Masked Autoencoders Are Scalable Vision Learners", "https://arxiv.org/abs/2111.06377", Year = 2022, Authors = "Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick")]
public partial class MAE<T> : SelfSupervisedLearningMethodBase<T>
{
    [TrainableParameter]
    private readonly MAEDecoder<T> _decoder;

    /// <summary>Creates MAE with its published decoder.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public MAE(IPatchEncoder<T> encoder, SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, null, config)
    {
        var settings = Settings;
        _decoder = new MAEDecoder<T>(encoder.EmbeddingDimension, settings.DecoderEmbedDimension ?? 512, settings.DecoderDepth ?? 8,
            settings.DecoderNumHeads ?? 16, settings.DecoderFeedForwardRatio ?? 4, encoder.Channels * encoder.PatchSize * encoder.PatchSize,
            _config.Seed);
    }

    private MAEConfig Settings => _config.MAE ?? new MAEConfig();

    internal MAEDecoder<T> Decoder => _decoder;

    /// <inheritdoc />
    public override string Name => "MAE";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.Generative;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => false;

    /// <summary>Gets the share of patches that are hidden.</summary>
    public double MaskRatio => Settings.MaskRatio ?? 0.75;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView => SelfSupervisedLearningAugmentationPolicies<T>.MAE;

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe => new()
    {
        Optimizer = SelfSupervisedLearningOptimizerType.AdamW,
        Epochs = 800,
        BatchSize = 4096,
        LearningRate = 1.5e-4,
        WeightDecay = 0.05,
        WarmupEpochs = 40,
        Beta2 = 0.95,
    };

    /// <summary>MAE uses one view.</summary>
    /// <param name="batch">The images.</param>
    /// <param name="augmentationContext">A context with a view of your own takes that view.</param>
    protected override (Tensor<T> View1, Tensor<T> View2) CreateViews(
        Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext)
    {
        var view = augmentationContext?.PrecomputedView
            ?? new SelfSupervisedLearningAugmentationPolicies<T>(StepRandom).Apply(batch, _config.FirstViewAugmentation ?? FirstView);
        return (view, view);
    }

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var encoder = (IPatchEncoder<T>)_encoder;
        if (view1.Rank != 4)
            throw new ArgumentException($"{Name} needs images [samples, channels, height, width].", nameof(view1));
        int patches = view1.Shape[2] / encoder.PatchSize * (view1.Shape[3] / encoder.PatchSize);
        if (GivenHiddenPatches is { } hidden)
        {
            CheckHiddenPatches(hidden, view1.Shape[0], patches);
            if (hidden[0].Length == 0 || hidden[0].Length == patches || hidden.Any(of => of.Length != hidden[0].Length))
                throw new ArgumentException($"{Name} hides the same number of patches in every image, at least one and not all.", nameof(view1));
            return ComputeObjective(view1, hidden.Select(of => Enumerable.Range(0, patches).Except(of).ToArray()).ToArray());
        }

        int kept = (int)(patches * (1 - MaskRatio));
        if (kept < 1 || kept == patches)
            throw new ArgumentException($"With a mask ratio of {MaskRatio}, {patches} patches leave {kept} to encode; at least one must be seen and one hidden.", nameof(view1));
        var random = StepRandom;
        var visible = Enumerable.Range(0, view1.Shape[0])
            .Select(_ => Enumerable.Range(0, patches).OrderBy(_ => random.NextDouble()).Take(kept).ToArray()).ToArray();
        return ComputeObjective(view1, visible);
    }

    /// <inheritdoc />
    private protected override IEnumerable<IReadOnlyList<Tensor<T>>> ClippedTogether()
        => base.ClippedTogether().Concat(VisionTransformerInitialization.JointProjections(_decoder.Tower));

    /// <summary>The loss when the encoder sees the given patches of every image.</summary>
    internal Tensor<T> ComputeObjective(Tensor<T> images, int[][] visible)
    {
        var encoder = (IPatchEncoder<T>)_encoder;
        int size = encoder.PatchSize, rows = images.Shape[2] / size, columns = images.Shape[3] / size;
        int batch = images.Shape[0], patches = rows * columns, kept = visible[0].Length;
        var tokens = encoder.AddPositions(encoder.EmbedPatches(images), rows, columns);
        int width = tokens.Shape[2];
        var places = visible.SelectMany((seen, sample) => seen.Select(patch => sample * patches + patch)).ToArray();
        var seen = Engine.Reshape(Engine.TensorIndexSelect(
            Engine.Reshape(tokens, new[] { batch * patches, width }), new Tensor<int>(places, new[] { places.Length }), 0), new[] { batch, kept, width });
        var drawn = _decoder.Reconstruct(encoder.EncodeTokens(seen), visible, rows, columns);

        var target = ImagePatches.Split(images, size, channelsLast: true);
        if (Settings.NormalizeTarget ?? true) target = NormalizedPatchTargets(target);
        var weights = new double[batch * patches];
        for (int i = 0; i < weights.Length; i++) weights[i] = 1.0 / (batch * (patches - kept) * target.Shape[2]);
        foreach (int place in places) weights[place] = 0;
        var weight = new Tensor<T>(new[] { batch, patches, 1 });
        ConversionsHelper.FromDoubles<T>(weights, weight.AsWritableSpan());
        var difference = Engine.TensorSubtract(drawn, target);
        return Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorMultiply(difference, difference), weight), null, keepDims: false);
    }

    /// <summary>Scales every patch to mean 0 and variance 1, the variance divided by n - 1; computed in double.</summary>
    internal static Tensor<T> NormalizedPatchTargets(Tensor<T> patches)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        double count = patches.Shape[2];
        var values = patches.Cast<double>();
        var centered = engine.TensorSubtract(values,
            engine.TensorDivideScalar(engine.ReduceSum(values, new[] { 2 }, keepDims: true), count));
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 2 }, keepDims: true), Math.Max(1, count - 1));
        return engine.TensorDivide(centered, engine.TensorSqrt(engine.TensorAddScalar(variance, 1e-6))).Cast<T>();
    }

    /// <inheritdoc />
    protected override IReadOnlyList<Tensor<T>> GetOnlineTrainableTensors()
        => base.GetOnlineTrainableTensors().Concat(EncoderTrainableTensors(_decoder)).ToList();

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        _decoder.SetTrainingMode(isTraining);
    }
}
