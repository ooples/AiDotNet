using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// iBOT (Zhou et al. 2022): DINO's loss for whole images, and the same loss for patches that are hidden from the student but not from the
/// teacher.
/// </summary>
/// <typeparam name="T">The numeric type used for computations (typically float or double).</typeparam>
/// <remarks>
/// <para>It needs an encoder that works on patches, <see cref="IPatchEncoder{T}"/>, such as
/// <see cref="SelfSupervisedVisionTransformer{T}"/>.</para>
/// <para><b>For Beginners:</b> The student must guess what the teacher sees in the covered parts of the image.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("iBOT: Image BERT Pre-Training with Online Tokenizer", "https://arxiv.org/abs/2111.07832", Year = 2022, Authors = "Jinghao Zhou, Chen Wei, Huiber Wang, Wei Shen, Cihang Xie, Alan Yuille, Tao Kong")]
public partial class iBOT<T> : DINO<T>
{
    [Buffer]
    private readonly CenteringMechanism<T> _patchCenter;

    // Takes the place of a hidden patch; the published code starts it at zero.
    [TrainableParameter]
    private readonly Tensor<T> _maskToken;

    [Scratch]
    private Tensor<T>? _pendingPatches;

    /// <summary>Creates iBOT with its published head.</summary>
    /// <param name="encoder">The network that learns.</param>
    /// <param name="config">The settings, or null for the published ones.</param>
    public iBOT(IPatchEncoder<T> encoder, SelfSupervisedLearningConfig<T>? config = null)
        : this(encoder, StudentHead(encoder, config), config)
    {
    }

    private iBOT(IPatchEncoder<T> encoder, PrototypeHead<T> head, SelfSupervisedLearningConfig<T>? config)
        : base(encoder, head, config?.IBOT?.ShareTeacherHead ?? true ? head.CloneWithSharedPrototypes() : null, config)
    {
        var teacher = (PrototypeHead<T>)TeacherProjector;
        if (teacher.PatchOutputDimension != head.PatchOutputDimension)
            throw new ArgumentException("A teacher with one last layer for both needs as many outputs for patches as for images.", nameof(config));
        _patchCenter = new CenteringMechanism<T>(head.PatchOutputDimension, _config.IBOT?.PatchCenterMomentum ?? 0.9);
        _maskToken = new Tensor<T>(new[] { 1, encoder.EmbeddingDimension });
    }

    private static PrototypeHead<T> StudentHead(IPatchEncoder<T> encoder, SelfSupervisedLearningConfig<T>? config)
    {
        Guard.NotNull(encoder);
        int outputs = config?.ProjectorOutputDimension ?? 8192;
        return Head(encoder.EmbeddingDimension, outputs,
            config?.IBOT?.ShareStudentHead ?? false ? null : config?.IBOT?.PatchOutputDimension ?? outputs, config);
    }

    private IBOTConfig PatchSettings => _config.IBOT ?? new IBOTConfig();

    /// <inheritdoc />
    public override string Name => "iBOT";

    private protected override int DefaultLocalCrops => 0;

    private protected override int DefaultTemperatureWarmupEpochs => 30;

    /// <inheritdoc />
    protected override ViewAugmentation FirstView
    {
        get
        {
            var view = base.FirstView;
            view.MinimumCropArea = 0.14;
            return view;
        }
    }

    /// <inheritdoc />
    protected override ViewAugmentation SecondView
    {
        get
        {
            var view = base.SecondView;
            view.MinimumCropArea = 0.14;
            return view;
        }
    }

    /// <inheritdoc />
    protected override SelfSupervisedLearningRecipe Recipe
    {
        get
        {
            var recipe = base.Recipe;
            recipe.BatchSize = 128;
            return recipe;
        }
    }

    /// <summary>Gets the teacher's temperature for patches in the current epoch.</summary>
    public double TeacherPatchTemperature
        => Warmup(PatchSettings.TeacherPatchTemperatureStart ?? 0.04, PatchSettings.TeacherPatchTemperatureEnd ?? 0.07);

    /// <inheritdoc />
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var encoder = (IPatchEncoder<T>)_encoder;
        var large = Engine.TensorConcatenate(new[] { view1, view2 }, 0);
        var embedded = encoder.EmbedPatches(large);
        int crops = embedded.Shape[0], patches = embedded.Shape[1], width = embedded.Shape[2];
        int rows = large.Shape[2] / encoder.PatchSize, columns = large.Shape[3] / encoder.PatchSize;
        if (GivenHiddenPatches is { } given) CheckHiddenPatches(given, crops, patches);
        var hidden = (GivenHiddenPatches ?? Enumerable.Range(0, crops).Select(_ => DrawMask(rows, columns))).ToArray();

        var (teacherClasses, teacherPatches) = Teacher(large);
        var output = encoder.EncodeTokens(encoder.AddPositions(Hide(embedded, hidden), rows, columns));
        var head = (PrototypeHead<T>)Projector;
        var (classes, patchOutputs) = head.Project(ClassToken(output),
            Engine.Reshape(Engine.TensorSlice(output, new[] { 0, 1, 0 }, new[] { crops, patches, width }), new[] { crops * patches, width }));
        if (LocalViews.Count > 0)
            classes = Engine.TensorConcatenate(new[]
            {
                classes, head.Project(ClassToken(EncodeForTraining(_encoder, Engine.TensorConcatenate(LocalViews.ToArray(), 0)))),
            }, 0);

        var loss = Engine.TensorMultiplyScalar(
            ClassLoss(classes, teacherClasses, view1.Shape[0]), NumOps.FromDouble(PatchSettings.ClassLossWeight ?? 1));
        _pendingPatches = teacherPatches;
        var places = hidden.SelectMany((mask, crop) => mask.Select(patch => crop * patches + patch)).ToArray();
        if (places.Length == 0) return loss;

        // Every image counts the same, however many of its patches are hidden.
        var weights = new Tensor<T>(new[] { places.Length, 1 });
        ConversionsHelper.FromDoubles<T>(
            hidden.SelectMany(mask => mask.Select(_ => 1.0 / (crops * mask.Length))).ToArray(), weights.AsWritableSpan());
        var index = new Tensor<int>(places, new[] { places.Length });
        var targets = Sharpen(Engine.TensorIndexSelect(teacherPatches, index, 0), _patchCenter, TeacherPatchTemperature);
        var agreement = Engine.ReduceSum(Engine.TensorMultiply(
            Engine.TensorMultiply(targets, weights), LogProbabilities(Engine.TensorIndexSelect(patchOutputs, index, 0))), null, keepDims: false);
        return Engine.TensorSubtract(loss,
            Engine.TensorMultiplyScalar(agreement, NumOps.FromDouble(PatchSettings.PatchLossWeight ?? 1)));
    }

    private (Tensor<T> Classes, Tensor<T> Patches) Teacher(Tensor<T> images)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var encoder = (IPatchEncoder<T>)TeacherEncoder.Encoder;
        encoder.SetTrainingMode(false);
        var output = encoder.EncodeTokens(encoder.AddPositions(
            encoder.EmbedPatches(images), images.Shape[2] / encoder.PatchSize, images.Shape[3] / encoder.PatchSize));
        int crops = output.Shape[0], patches = output.Shape[1] - 1, width = output.Shape[2];
        return ((PrototypeHead<T>)TeacherProjector).Project(ClassToken(output),
            Engine.Reshape(Engine.TensorSlice(output, new[] { 0, 1, 0 }, new[] { crops, patches, width }), new[] { crops * patches, width }));
    }

    private Tensor<T> Hide(Tensor<T> tokens, int[][] hidden)
    {
        int crops = tokens.Shape[0], patches = tokens.Shape[1], width = tokens.Shape[2];
        var places = Enumerable.Range(0, crops * patches).ToArray();
        for (int crop = 0; crop < crops; crop++)
            foreach (int patch in hidden[crop]) places[crop * patches + patch] = crops * patches;
        var source = Engine.TensorConcatenate(new[] { Engine.Reshape(tokens, new[] { crops * patches, width }), _maskToken }, 0);
        return Engine.Reshape(Engine.TensorIndexSelect(source, new Tensor<int>(places, new[] { places.Length }), 0), new[] { crops, patches, width });
    }

    /// <summary>Draws the hidden patches of one crop, as blocks (Bao et al. 2022) or one by one.</summary>
    private int[] DrawMask(int rows, int columns)
    {
        var settings = PatchSettings;
        var random = StepRandom;
        if (_currentEpoch < (settings.MaskStartEpoch ?? 0) || random.NextDouble() >= (settings.MaskProbability ?? 1)) return [];
        double ratio = settings.MaskRatio ?? 0.3, spread = settings.MaskRatioSpread ?? 0;
        double wanted = (ratio + (2 * random.NextDouble() - 1) * spread) * rows * columns;
        if (settings.MaskShape == PatchMaskShape.Random)
            return Enumerable.Range(0, rows * columns).OrderBy(_ => random.Next()).Take((int)wanted).OrderBy(patch => patch).ToArray();

        var mask = new bool[rows * columns];
        int count = 0;
        double smallest = Math.Min(rows, columns) / 3, limit = Math.Log(0.3);
        while (count < wanted)
        {
            int added = 0;
            for (int attempt = 0; attempt < 10 && added == 0; attempt++)
            {
                double most = wanted - count;
                double area = smallest * smallest + random.NextDouble() * (most - smallest * smallest);
                double aspect = Math.Exp(limit - 2 * limit * random.NextDouble());
                int height = (int)Math.Round(Math.Sqrt(area * aspect)), width = (int)Math.Round(Math.Sqrt(area / aspect));
                if (width >= columns || height >= rows) continue;
                int top = random.Next(rows - height + 1), left = random.Next(columns - width + 1);
                var fresh = Enumerable.Range(0, height * width)
                    .Select(i => (top + i / width) * columns + left + i % width).Where(patch => !mask[patch]).ToArray();
                if (fresh.Length == 0 || fresh.Length > most) continue;
                foreach (int patch in fresh) mask[patch] = true;
                added = fresh.Length;
            }

            if (added == 0) break;
            count += added;
        }

        return Enumerable.Range(0, mask.Length).Where(patch => mask[patch]).ToArray();
    }

    /// <inheritdoc />
    protected override void AfterOptimizerStep()
    {
        base.AfterOptimizerStep();
        if (_pendingPatches is { } patches) UpdateCenter(_patchCenter, patches);
        _pendingPatches = null;
    }

    /// <inheritdoc />
    protected override IReadOnlyList<Tensor<T>> GetOnlineTrainableTensors()
        => base.GetOnlineTrainableTensors().Append(_maskToken).ToList();

    /// <inheritdoc />
    public override void Reset()
    {
        base.Reset();
        _patchCenter.Reset();
    }
}
