using System.IO;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// DINO (DETR with Improved deNoising anchOr boxes).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DINO is an end-to-end detector: it predicts a fixed set of boxes and learns
/// which of them are objects, so it needs no anchors or non-maximum suppression. It trains faster and more
/// accurately than the original DETR through three ideas. Contrastive denoising teaches the decoder to
/// repair noised copies of the real boxes and to reject harder negatives. Mixed query selection starts the
/// queries from the encoder's best positions. "Look forward twice" lets each layer's box correction
/// improve the layer before it.</para>
/// <para>
/// The architecture follows the reference implementation (IDEA-Research/DINO) at DINO-4scale:
/// <list type="bullet">
/// <item>The backbone's C3-C5 (C2-C5 at five scales) plus an extra stride-2 level are projected to 256
/// channels with GroupNorm. The backbone is torchvision's ResNet or the Swin transformer of the Swin authors' detection code.</item>
/// <item>Six deformable encoder layers (<see cref="MultiScaleDeformableAttention{T}"/>).</item>
/// <item>Two-stage proposals: the encoder's top-K positions are the anchors, and the content queries
/// are learnable.</item>
/// <item>Six decoder layers (self-attention, deformable cross-attention, FFN) with iterative box
/// refinement.</item>
/// <item>Sigmoid class and box heads, shared by the decoder layers.</item>
/// </list>
/// The training objective is the reference's: focal + L1 + GIoU with Hungarian matching on the final
/// layer, on each intermediate layer and on the encoder proposals. On top of that come the contrastive
/// denoising losses of every layer. <see cref="LoadWeightsAsync"/> reads the authors' published checkpoints.
/// </para>
/// <para>Reference: Zhang et al., "DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection", ICLR 2023</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection",
    "https://arxiv.org/abs/2203.03605",
    Year = 2023,
    Authors = "Hao Zhang, Feng Li, Shilong Liu, Lei Zhang, Hang Su, Jun Zhu, Lionel M. Ni, Heung-Yeung Shum")]
public partial class DINO<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>
{
    private const int WeightFileMagic = 0x44494E4F; // "DINO" in ASCII
    private const int WeightFileVersion = 3;

    // The width of COCO's category ids, 0 to 90, which the published models predict.
    private const int CocoCategoryIds = 91;

    private readonly DinoSettings _settings;
    private readonly DinoDetectionTransformer<T> _transformer;
    private readonly AiDotNet.ComputerVision.Detection.Losses.DETRSetLoss<T> _detectionLoss;

    // Draws the denoising queries.
    private readonly Random _denoisingRandom;

    // Set once published weights are loaded and saved with the model: the authors start from a pretrained ResNet whose stem,
    // first stage and batch norms stay fixed.
    private bool _publishedBackbone;

    /// <inheritdoc/>
    public override string Name => $"DINO-{Options.Size}";

    /// <summary>
    /// Creates DINO. Pass a <see cref="DINOOptions{T}"/> to change the network or its training; plain
    /// <see cref="ObjectDetectionOptions{T}"/> use the authors' values.
    /// </summary>
    /// <exception cref="ArgumentException">A setting is invalid, or two do not fit together.</exception>
    public DINO(ObjectDetectionOptions<T> options) : base(options)
    {
        _settings = DinoSettings.Create(options);
        var lossOptions = options.SetPredictionLoss ?? AiDotNet.ComputerVision.Detection.Losses.DetrSetLossOptions.ForDino();
        if (lossOptions.ClassificationLoss == SetPredictionClassificationLoss.SoftmaxCrossEntropy)
            throw new ArgumentException("DINO's class head has independent sigmoid classes and no no-object class; use a sigmoid focal or varifocal set loss.", nameof(options));
        _detectionLoss = new AiDotNet.ComputerVision.Detection.Losses.DETRSetLoss<T>(options.NumClasses, lossOptions);

        Backbone = _settings.Swin is { } swin
            ? new SwinTransformer<T>(new SwinTransformerOptions
            {
                Variant = swin,
                WindowSize = _settings.WindowSize,
                StochasticDepthRate = _settings.StochasticDepth,
                FirstNormalizedStage = BackboneStages - _settings.BackboneLevels,
            })
            : new ResNet<T>(options: new ResNetBackboneOptions { Variant = _settings.ResNet ?? ResNetVariant.ResNet50 });
        _transformer = new DinoDetectionTransformer<T>(_settings,
            Backbone.OutputChannels.Skip(BackboneStages - _settings.BackboneLevels).ToArray(), options.NumClasses);
        if (options.ClassNames is null && options.NumClasses == CocoCategoryIds)
            ClassNames = new[] { "N/A" }.Concat(RCNN.FasterRCNN<T>.CocoNamesByCategoryId()).ToArray();
        _denoisingRandom = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();
        SetHeadTrainingMode(false);
    }

    private const int BackboneStages = 4;

    /// <summary>
    /// The authors' optimizer (config/DINO, param_dict_type "default"): AdamW with the backbone at its own rate, weight decay on
    /// every weight and the gradient norm over all parameters limited. The drop of the rate after 11 of 12 epochs belongs to a
    /// schedule and is not applied to single steps.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
    {
        EnsureDeferredShapesResolved();
        var backbone = TensorModelTrainer<T>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<T>)EnsureBackbone).ToList();
        var transformer = TensorModelTrainer<T>.TrainableTensors(_transformer).ToList();
        var backboneRate = NumOps.FromDouble(_settings.BackboneLearningRate / _settings.LearningRate);
        var rates = backbone.SelectMany(p => Enumerable.Repeat(backboneRate, p.Length))
            .Concat(transformer.SelectMany(p => Enumerable.Repeat(NumOps.One, p.Length))).ToArray();
        return new AiDotNet.Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _settings.LearningRate,
                WeightDecay = _settings.WeightDecay,
                UseAMSGrad = false,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = _settings.MaxGradientNorm > 0,
                MaxGradientNorm = _settings.MaxGradientNorm > 0 ? _settings.MaxGradientNorm : 1.0,
                LearningRateMask = new Vector<T>(rates),
                MaskParameters = backbone.Concat(transformer).ToList(),
            });
    }

    /// <inheritdoc/>
    private protected override DetectionArchitecture PublishedArchitecture => DetectionArchitecture.DINO;

    /// <inheritdoc/>
    private protected override DetectorDefaults Published => DetectorDefaults.Dino;

    /// <inheritdoc/>
    private protected override bool MapsBoxesThroughTransform => true;

    /// <inheritdoc/>
    private protected override (int Height, int Width)? ProbeSize => (64, 64);

    /// <inheritdoc/>
    private protected override bool SupportsTrainableBackboneLayers => true;

    private bool FreezesBackboneNorms => _settings.FreezeBackboneNorms ?? _publishedBackbone;

    /// <inheritdoc/>
    private protected override bool KeepsBackboneStatistics
        => _settings.BackboneLearningRate == 0 || (_settings.Swin is null && FreezesBackboneNorms);

    /// <inheritdoc/>
    private protected override void SetHeadTrainingMode(bool training) => _transformer.SetTrainingMode(training);

    /// <inheritdoc/>
    /// <remarks>
    /// From published weights the last three stages of a ResNet train and its batch norms stay fixed
    /// (<c>models/dino/backbone.py</c>); a Swin transformer trains completely, as does any backbone from random weights.
    /// A backbone learning rate of 0 fixes all of it.
    /// </remarks>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
    {
        if (Options.FreezeBackbone) return base.FrozenTensors();
        const int layers = RCNN.TorchvisionRcnnCheckpoint.BackboneLayers;
        int trainable = _settings.BackboneLearningRate == 0 ? 0 : TrainableBackboneLayers
            ?? (_publishedBackbone && _settings.Swin is null ? RCNN.TorchvisionRcnnCheckpoint.PublishedTrainableLayers : layers);
        return EnsureBackbone is SwinTransformer<T> swin
            ? swin.FirstLayers(layers - trainable)
            : RCNN.TorchvisionRcnnCheckpoint.FrozenTensors(((ResNet<T>)EnsureBackbone).Trunk, trainable, FreezesBackboneNorms);
    }

    /// <summary>Whether <see cref="TrainDetections"/> keeps its outputs in <see cref="LastTrainingRecord"/>, for tests.</summary>
    internal bool KeepsTrainingRecord { get; set; }

    /// <summary>The outputs, denoising plan and loss of the last <see cref="TrainDetections"/> step.</summary>
    internal DetrTrainingRecord<T>? LastTrainingRecord { get; private set; }

    /// <summary>The transformer and heads, for tests that configure controlled weights.</summary>
    /// <remarks>A method, not a property: the parameter registry names components after the members that hold them.</remarks>
    internal DinoDetectionTransformer<T> GetTransformer() => _transformer;

    /// <inheritdoc/>
    /// <remarks>
    /// One step of the reference objective: the Hungarian set loss of the final layer, of every intermediate
    /// layer and of the encoder proposals, plus the fixed-assignment denoising loss of every layer. Inputs are
    /// model-ready NCHW tensors, as for Predict, and targets are normalized against that input.
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] <= 0 || input.Shape[1] != 3 || input.Shape[2] <= 0 || input.Shape[3] <= 0)
            throw new ArgumentException("DINO training requires a nonempty NCHW three-channel image batch.", nameof(input));
        targets.ValidateForModel(input.Shape[0], Options.NumClasses, _settings.Queries);

        var forward = PrepareTrainingForward(targets);
        DetrPass<T>? pass = null;
        TrainWithTargets(input, targets,
            x =>
            {
                pass = forward(x);
                return pass.All();
            },
            (heads, batch) =>
            {
                var current = pass ?? throw new InvalidOperationException("DINO's training forward did not run.");
                var loss = Objective(current, batch);
                if (KeepsTrainingRecord) LastTrainingRecord = DetrTrainingRecord<T>.Capture(current, NumOps.ToDouble(loss.ToArray()[0]));
                return loss;
            });
    }

    /// <summary>
    /// The forward pass of one training step: its denoising queries are drawn here, so that running it again repeats them.
    /// </summary>
    internal Func<Tensor<T>, DetrPass<T>> PrepareTrainingForward(DetectionTrainingBatch<T> targets)
    {
        var plan = ContrastiveDenoising<T>.Plan(targets, Options.NumClasses, _settings.DenoisingQueries,
            _settings.LabelNoiseRatio, _settings.BoxNoiseScale, _denoisingRandom);
        return input => _transformer.Forward(BackboneLevels(input), plan, _settings.AuxiliaryLosses);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The generic tensor objective covers the same outputs as <see cref="TrainDetections"/>, each layer
    /// weighted equally as in the reference: the encoder proposals and every decoder layer, each in Predict's
    /// [class logits, box logits] format, scored by mean squared error against the target. There are no
    /// targets to noise here, so no denoising queries run.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        DetrPass<T>? pass = null;
        TrainWithTargets(input, expectedOutput,
            x =>
            {
                pass = _transformer.Forward(BackboneLevels(x), null, everyLayer: true);
                return pass.All();
            },
            (heads, target) =>
            {
                var current = pass ?? throw new InvalidOperationException("DINO's training forward did not run.");
                var total = TensorModelTrainer<T>.MeanSquaredError(
                    CvTensorOps<T>.ConcatenateOutputs(new List<Tensor<T>> { current.EncoderClasses, current.EncoderBoxLogits }), target);
                for (int layer = 0; layer < current.Classes.Count; layer++)
                    total = Engine.TensorAdd(total, TensorModelTrainer<T>.MeanSquaredError(
                        CvTensorOps<T>.ConcatenateOutputs(new List<Tensor<T>> { current.Classes[layer], current.BoxLogits[layer] }), target));
                return total;
            });
    }

    /// <summary>The training objective of <see cref="TrainDetections"/> for one forward pass.</summary>
    internal Tensor<T> Objective(DetrPass<T> pass, DetectionTrainingBatch<T> targets)
    {
        var total = Engine.TensorMultiplyScalar(_detectionLoss.ComputeTapeLoss(pass.EncoderClasses, pass.EncoderBoxes, targets),
            NumOps.FromDouble(_settings.EncoderLossWeight));
        for (int layer = 0; layer < pass.Classes.Count; layer++)
            total = Engine.TensorAdd(total, _detectionLoss.ComputeTapeLoss(pass.Classes[layer], pass.Boxes[layer], targets));
        if (pass.Denoising is { } plan)
        {
            for (int layer = 0; layer < pass.DenoisingClasses.Count; layer++)
                total = Engine.TensorAdd(total, _detectionLoss.ComputeTapeLoss(
                    pass.DenoisingClasses[layer], pass.DenoisingBoxes[layer], plan.Targets, plan.Assignments));
        }
        return total;
    }

    private List<Tensor<T>> BackboneLevels(Tensor<T> input)
    {
        var features = EnsureBackbone.ExtractFeatures(input);
        return features.Skip(features.Count - _settings.BackboneLevels).ToList();
    }

    /// <inheritdoc/>
    public override DetectionResult<T> Detect(Tensor<T> image, double confidenceThreshold, double nmsThreshold)
    {
        var startTime = DateTime.UtcNow;
        int originalHeight = image.Shape[2];
        int originalWidth = image.Shape[3];
        var input = Preprocess(image);
        var outputs = Forward(input);
        var detections = PostProcess(outputs, originalWidth, originalHeight, confidenceThreshold, nmsThreshold);
        return new DetectionResult<T>
        {
            Detections = detections,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = originalWidth,
            ImageHeight = originalHeight
        };
    }

    /// <inheritdoc/>
    /// <remarks>The final decoder layer's class logits <c>[N, K, C]</c> and box logits <c>[N, K, 4]</c> (pre-sigmoid).</remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var pass = _transformer.Forward(BackboneLevels(input), null, everyLayer: false);
        return new List<Tensor<T>> { pass.Classes[pass.Classes.Count - 1], pass.FinalBoxLogits };
    }

    /// <inheritdoc/>
    protected override List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold)
    {
        // The authors' PostProcess: sigmoid scores over every (query, class) pair and the best MaxDetections of them.
        var detections = DetrHeads<T>.TopKSigmoid(outputs[0], outputs[1], TransformFor(imageHeight, imageWidth), confidenceThreshold, MaxDetections, ClassNames);
        return Options.NmsThreshold is null ? detections : ApplyNms(detections, nmsThreshold);
    }

    /// <inheritdoc/>
    /// <remarks>DINO has no suppression of its own: it applies the threshold only when the options set one.</remarks>
    public override double EffectiveNmsThreshold(double requested) => Options.NmsThreshold is null ? 1.0 : requested;

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _transformer.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the authors' checkpoints (checkpoint0011_4scale.pth and the others of their list). Those
    /// number the classes by COCO category id and need <see cref="ObjectDetectionOptions{T}.NumClasses"/> = 91.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await ResolveWeightsFileAsync(pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            DetectorCheckpoint.Load(path, Name, "transformer.enc_out_class_embed.weight", LoadTorchWeights,
                name => _transformer.Repeats(name) || name.EndsWith("num_batches_tracked", StringComparison.Ordinal)
                    || name.EndsWith("relative_position_index", StringComparison.Ordinal)
                    || (_settings.DenoisingQueries == 0 && name == "label_enc.weight")
                    || (_settings.EncoderLayers == 0 && name == "transformer.level_embed"));
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic)
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw DetectorCheckpoint.UnsupportedVersion("DINO", version, WeightFileVersion, (1, "0.233.0 or earlier"), (2, "0.234.0 or later"));
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("DINO", StringComparison.Ordinal))
            throw new InvalidDataException($"Weight file is for {modelName}, not DINO.");
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds a DINO with {shape}, but this model has {WeightFileShape}.");
        bool published = reader.ReadBoolean();
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _transformer.ReadState(reader);
        _publishedBackbone = published;
    }

    // Everything that decides the shape or the meaning of the weights.
    private string WeightFileShape => FormattableString.Invariant(
        $"{(_settings.Swin is { } swin ? $"{swin}, window {_settings.WindowSize}" : $"{_settings.ResNet}")}, {_settings.BackboneLevels} backbone levels, {_settings.Levels} levels, width {_settings.Hidden}/{_settings.FeedForward}, {_settings.Heads} heads, encoder {_settings.EncoderLayers} layers of {_settings.EncoderPoints} points, decoder {_settings.DecoderLayers} layers of {_settings.DecoderPoints} points, {_settings.Queries} queries, shared heads {_settings.SharedHeads}, denoising {_settings.DenoisingQueries > 0}, {Options.NumClasses} classes");

    /// <summary>Loads the authors' state dict.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (source.ShapeOf("transformer.enc_out_class_embed.weight") is { Length: 2 } shape && shape[0] != Options.NumClasses)
            throw new InvalidDataException($"The checkpoint predicts {shape[0]} classes and this model {Options.NumClasses}; "
                + $"build the model with NumClasses = {shape[0]}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        if (EnsureBackbone is SwinTransformer<T> swin) swin.LoadTorchWeights(source.WithPrefix("backbone.0."));
        else ((ResNet<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("backbone.0.body."));
        _transformer.LoadTorchWeights(source);
        _publishedBackbone = true;
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        EnsureDeferredShapesResolved();
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write(WeightFileMagic);
        writer.Write(WeightFileVersion);
        writer.Write(Name);
        writer.Write(WeightFileShape);
        writer.Write(_publishedBackbone);
        EnsureBackbone.WriteParameters(writer);
        _transformer.WriteState(writer);
    }
}

/// <summary>Host copies of one DINO or RT-DETR training step's head outputs and its recorded loss.</summary>
internal sealed class DetrTrainingRecord<T>
{
    private DetrTrainingRecord(double loss, int queries, int classes, double[][] classes2, double[][] boxes,
        double[][] denoisingClasses, double[][] denoisingBoxes, double[] encoderClasses, double[] encoderBoxes, ContrastiveDenoisingPlan<T>? plan)
    {
        Loss = loss;
        Queries = queries;
        Classes = classes;
        LayerClasses = classes2;
        LayerBoxes = boxes;
        DenoisingClasses = denoisingClasses;
        DenoisingBoxes = denoisingBoxes;
        EncoderClasses = encoderClasses;
        EncoderBoxes = encoderBoxes;
        Denoising = plan;
    }

    public double Loss { get; }
    public int Queries { get; }
    public int Classes { get; }
    public double[][] LayerClasses { get; }
    public double[][] LayerBoxes { get; }
    public double[][] DenoisingClasses { get; }
    public double[][] DenoisingBoxes { get; }
    public double[] EncoderClasses { get; }
    public double[] EncoderBoxes { get; }
    public ContrastiveDenoisingPlan<T>? Denoising { get; }

    internal static DetrTrainingRecord<T> Capture(DetrPass<T> pass, double loss)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        double[] Host(Tensor<T> t) => t.ToArray().Select(v => ops.ToDouble(v)).ToArray();
        return new DetrTrainingRecord<T>(loss, pass.Classes[0].Shape[1], pass.Classes[0].Shape[2],
            pass.Classes.Select(Host).ToArray(), pass.Boxes.Select(Host).ToArray(),
            pass.DenoisingClasses.Select(Host).ToArray(), pass.DenoisingBoxes.Select(Host).ToArray(),
            Host(pass.EncoderClasses), Host(pass.EncoderBoxes), pass.Denoising);
    }
}
