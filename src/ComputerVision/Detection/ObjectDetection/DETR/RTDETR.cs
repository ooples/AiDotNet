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
/// RT-DETR (Real-Time DEtection TRansformer) - the first real-time end-to-end object detector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> RT-DETR predicts a fixed set of boxes end to end, like DETR, but at YOLO
/// speed. It gets there two ways. A hybrid encoder runs full attention only on the coarsest feature map and
/// fuses the scales with convolutions. The decoder starts from the encoder's highest-scoring positions
/// instead of learned queries. No NMS is needed.</para>
/// <para>
/// The architecture follows the reference implementation (lyuwenyu/RT-DETR, rtdetr_pytorch):
/// <list type="bullet">
/// <item>ResNet C3-C5.</item>
/// <item>The hybrid encoder: a ConvNorm projection, AIFI on S5 with a 2-D sin-cos encoding, and a CCFM
/// FPN + PAN of CSPRep blocks.</item>
/// <item>IoU-aware query selection of the top 300 encoder tokens, whose detached features become the
/// content queries.</item>
/// <item>Decoder layers with <see cref="MultiScaleDeformableAttention{T}"/> (3 levels x 4 points) and
/// per-layer heads with iterative refinement.</item>
/// <item>Contrastive denoising.</item>
/// </list>
/// The training objective is the reference's: varifocal + L1 + GIoU with Hungarian matching on every
/// decoder layer and on the encoder's selected queries, plus the fixed-assignment denoising loss of every
/// layer.
/// </para>
/// <para>Reference: Zhao et al., "DETRs Beat YOLOs on Real-time Object Detection", CVPR 2024</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DETRs Beat YOLOs on Real-time Object Detection",
    "https://arxiv.org/abs/2304.08069",
    Year = 2024,
    Authors = "Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, Qingqing Dang, Yi Liu, Jie Chen")]
public partial class RTDETR<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>
{
    private const int WeightFileMagic = 0x52544452; // "RTDR"
    private const int WeightFileVersion = 3;

    private readonly RtdetrSettings _settings;
    private readonly RtdetrHybridEncoder<T> _encoder;
    private readonly RtdetrDecoderTransformer<T> _decoder;
    private readonly AiDotNet.ComputerVision.Detection.Losses.DETRSetLoss<T> _detectionLoss;

    // Draws the training sizes and the denoising queries.
    private readonly Random _trainingRandom;

    // Set once published weights are loaded and saved with the model: the authors start ResNet-50 and ResNet-101 from
    // pretrained weights whose stem and batch norms stay fixed.
    private bool _publishedBackbone;

    private static readonly int[] BackboneTaps = { 1, 2, 3 };

    /// <inheritdoc/>
    public override string Name => $"RT-DETR-{Options.Size}";

    /// <summary>
    /// Creates RT-DETR. Pass an <see cref="RTDETROptions{T}"/> to change the network or its training; plain
    /// <see cref="ObjectDetectionOptions{T}"/> use the published values of the size.
    /// </summary>
    /// <exception cref="ArgumentException">The size has no published model, or a setting is invalid.</exception>
    public RTDETR(ObjectDetectionOptions<T> options) : base(options)
    {
        _settings = RtdetrSettings.Create(options);
        var lossOptions = options.SetPredictionLoss ?? AiDotNet.ComputerVision.Detection.Losses.DetrSetLossOptions.ForRtDetr();
        if (lossOptions.ClassificationLoss == SetPredictionClassificationLoss.SoftmaxCrossEntropy)
            throw new ArgumentException("RT-DETR's class head has independent sigmoid classes and no no-object class; use a varifocal or sigmoid focal set loss.", nameof(options));
        _detectionLoss = new AiDotNet.ComputerVision.Detection.Losses.DETRSetLoss<T>(options.NumClasses, lossOptions);
        Backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = _settings.Backbone, DeepStem = true });
        _encoder = new RtdetrHybridEncoder<T>(BackboneTaps.Select(tap => Backbone.OutputChannels[tap]).ToArray(), _settings);
        _decoder = new RtdetrDecoderTransformer<T>(_settings, options.NumClasses);
        _trainingRandom = AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom();

        // BatchNorm layers start in training mode. A detector starts in inference mode, as YOLO's blocks do,
        // so Predict and Detect normalize with the running statistics rather than with the batch's.
        SetHeadTrainingMode(false);
    }

    /// <summary>
    /// The authors' optimizer (configs/rtdetr/include/optimizer.yml and the file of each size): AdamW with the backbone at its own
    /// rate and the gradient norm over all parameters limited. Biases and norm weights after the backbone are not decayed, except
    /// the scales of the norms their name patterns miss; the norms of ResNet-18 and ResNet-34 are not decayed either.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
    {
        EnsureDeferredShapesResolved();
        var backbone = TensorModelTrainer<T>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<T>)EnsureBackbone);
        var rest = TensorModelTrainer<T>.TrainableTensors(_encoder).Concat(TensorModelTrainer<T>.TrainableTensors(_decoder)).ToArray();
        var missed = new HashSet<Tensor<T>>(_encoder.UnnamedNormScales().Concat(new[] { _decoder.UnnamedNormScale }),
            AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var rates = Spread(backbone, _ => _settings.BackboneLearningRate / _settings.LearningRate).Concat(Spread(rest, _ => 1.0));
        var decays = Spread(backbone, p => p.Rank == 1 && !_settings.DecaysBackboneNorms ? 0.0 : 1.0)
            .Concat(Spread(rest, p => p.Rank == 1 && !_settings.DecaysEverything && !missed.Contains(p) ? 0.0 : 1.0));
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
                LearningRateMask = new Vector<T>(rates.ToArray()),
                WeightDecayMask = new Vector<T>(decays.ToArray()),
                MaskParameters = backbone.Concat(rest).ToList(),
            });

        IEnumerable<T> Spread(IEnumerable<Tensor<T>> parameters, Func<Tensor<T>, double> value)
            => parameters.SelectMany(p => Enumerable.Repeat(NumOps.FromDouble(value(p)), p.Length));
    }

    /// <inheritdoc/>
    private protected override DetectionArchitecture PublishedArchitecture => DetectionArchitecture.RTDETR;

    /// <inheritdoc/>
    private protected override DetectorDefaults Published => DetectorDefaults.RtDetr;

    /// <inheritdoc/>
    private protected override bool MapsBoxesThroughTransform => true;

    /// <inheritdoc/>
    private protected override (int Height, int Width)? ProbeSize => _settings.LearnedQueries ? null : (64, 64);

    /// <inheritdoc/>
    private protected override bool SupportsTrainableBackboneLayers => true;

    private bool FreezesBackboneNorms => _settings.FreezeBackboneNorms ?? (_publishedBackbone && _settings.PublishedFreezesStem);

    /// <inheritdoc/>
    private protected override bool KeepsBackboneStatistics => FreezesBackboneNorms || _settings.BackboneLearningRate == 0;

    /// <inheritdoc/>
    private protected override void SetHeadTrainingMode(bool training)
    {
        _encoder.SetTrainingMode(training);
        _decoder.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// From published weights the stem of ResNet-50 and ResNet-101 stays fixed, and so do their batch norms (PResNet's
    /// <c>freeze_at: 0</c> and <c>freeze_norm: True</c>); ResNet-18 and ResNet-34 train completely, as does any backbone from
    /// random weights. A backbone learning rate of 0 fixes all of it.
    /// </remarks>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
    {
        if (Options.FreezeBackbone) return base.FrozenTensors();
        int layers = RCNN.TorchvisionRcnnCheckpoint.BackboneLayers;
        int trainable = _settings.BackboneLearningRate == 0 ? 0 : TrainableBackboneLayers
            ?? (_publishedBackbone && _settings.PublishedFreezesStem ? layers - 1 : layers);
        return RCNN.TorchvisionRcnnCheckpoint.FrozenTensors(((ResNet<T>)EnsureBackbone).Trunk, trainable, FreezesBackboneNorms);
    }

    /// <summary>The decoder, for tests that configure controlled weights.</summary>
    /// <remarks>A method, not a property: the parameter registry names components after the members that hold them.</remarks>
    internal RtdetrDecoderTransformer<T> GetDecoder() => _decoder;

    /// <summary>The full inference-shaped forward with every head output, for tests that differentiate it.</summary>
    internal DetrPass<T> ForwardPass(Tensor<T> input) => Run(input, null, everyLayer: true);

    private DetrPass<T> Run(Tensor<T> input, ContrastiveDenoisingPlan<T>? denoising, bool everyLayer)
        => _decoder.Forward(_encoder.Forward(BackboneLevels(input)), denoising, everyLayer);

    /// <summary>Whether <see cref="TrainDetections"/> keeps its outputs in <see cref="LastTrainingRecord"/>, for tests.</summary>
    internal bool KeepsTrainingRecord { get; set; }

    /// <summary>The outputs, denoising plan and loss of the last <see cref="TrainDetections"/> step.</summary>
    internal DetrTrainingRecord<T>? LastTrainingRecord { get; private set; }

    /// <inheritdoc/>
    /// <remarks>
    /// One step of the reference objective: the Hungarian varifocal + L1 + GIoU loss of every decoder layer and
    /// of the encoder's selected queries, plus the fixed-assignment denoising loss of every layer. Inputs are
    /// model-ready NCHW tensors, as for Predict, and targets are normalized against that input. As published, the images are
    /// first resized to a square drawn from <see cref="RTDETROptions{T}.TrainingSizes"/>.
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] <= 0 || input.Shape[1] != 3 || input.Shape[2] <= 0 || input.Shape[3] <= 0)
            throw new ArgumentException("RT-DETR training requires a nonempty NCHW three-channel image batch.", nameof(input));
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
                var current = pass ?? throw new InvalidOperationException("RT-DETR's training forward did not run.");
                var loss = Objective(current, batch);
                if (KeepsTrainingRecord) LastTrainingRecord = DetrTrainingRecord<T>.Capture(current, NumOps.ToDouble(loss.ToArray()[0]));
                return loss;
            });
    }

    /// <summary>
    /// The forward pass of one training step: its random size and denoising queries are drawn here, so that running it again
    /// repeats them.
    /// </summary>
    internal Func<Tensor<T>, DetrPass<T>> PrepareTrainingForward(DetectionTrainingBatch<T> targets)
    {
        var sides = _settings.TrainingSizes;
        int side = sides.Length == 0 ? 0 : sides[_trainingRandom.Next(sides.Length)];
        // The denoising queries only matter to the losses AuxiliaryLosses turns off.
        var plan = _settings.AuxiliaryLosses
            ? ContrastiveDenoising<T>.Plan(targets, Options.NumClasses, _settings.DenoisingQueries,
                _settings.LabelNoiseRatio, _settings.BoxNoiseScale, _trainingRandom, rtDetr: true)
            : null;
        return input => Run(side == 0 ? input : CvTensorOps<T>.ResizeNearest(input, side, side), plan, everyLayer: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The generic tensor objective covers the same outputs as <see cref="TrainDetections"/>, each weighted
    /// equally as in the reference: the encoder's selected queries and every decoder layer, each in Predict's
    /// [class logits, box logits] format, scored by mean squared error against the target.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        DetrPass<T>? pass = null;
        TrainWithTargets(input, expectedOutput,
            x =>
            {
                pass = Run(x, null, everyLayer: true);
                return pass.All();
            },
            (heads, target) =>
            {
                var current = pass ?? throw new InvalidOperationException("RT-DETR's training forward did not run.");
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
        if (!_settings.AuxiliaryLosses)
            return _detectionLoss.ComputeTapeLoss(pass.Classes[pass.Classes.Count - 1], pass.Boxes[pass.Boxes.Count - 1], targets);
        var total = _detectionLoss.ComputeTapeLoss(pass.EncoderClasses, pass.EncoderBoxes, targets);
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
        return BackboneTaps.Select(tap => features[tap]).ToList();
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
    /// <remarks>The class logits <c>[N, K, C]</c> of <see cref="RTDETROptions{T}.EvaluationDecoderLayer"/> and box logits <c>[N, K, 4]</c> (pre-sigmoid).</remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var pass = Run(input, null, everyLayer: false);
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
        // RTDETRPostProcessor: sigmoid scores over every (query, class) pair, the best MaxDetections of them, no NMS.
        var detections = DetrHeads<T>.TopKSigmoid(outputs[0], outputs[1], TransformFor(imageHeight, imageWidth), confidenceThreshold, MaxDetections, ClassNames);
        return Options.NmsThreshold is null ? detections : ApplyNms(detections, nmsThreshold);
    }

    /// <inheritdoc/>
    /// <remarks>RT-DETR has no suppression of its own: it applies the threshold only when the options set one.</remarks>
    public override double EffectiveNmsThreshold(double requested) => Options.NmsThreshold is null ? 1.0 : requested;

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _encoder.ParameterCount + _decoder.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>Reads this library's own files and the authors' checkpoints (rtdetr_r18vd to rtdetr_r101vd, 80 COCO classes).</remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await ResolveWeightsFileAsync(pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            DetectorCheckpoint.Load(path, Name, "decoder.enc_score_head.weight", LoadTorchWeights,
                name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal)
                    || (_settings.DenoisingQueries == 0 && name == "decoder.denoising_class_embed.weight"));
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic)
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw new InvalidDataException($"Unsupported RT-DETR weight file version: {version}; this build reads version {WeightFileVersion}. "
                + "Version 2 files hold a network with another backbone and position code; train again or load the published weights.");
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("RT-DETR", StringComparison.Ordinal))
            throw new InvalidDataException($"Weight file is for {modelName}, not RT-DETR.");
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds an RT-DETR with {shape}, but this model has {WeightFileShape}.");
        bool published = reader.ReadBoolean();
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _encoder.ReadState(reader);
        _decoder.ReadState(reader);
        _publishedBackbone = published;
    }

    // Everything that decides the shape or the meaning of the weights.
    private string WeightFileShape => FormattableString.Invariant(
        $"{_settings.Backbone}, encoder {_settings.EncoderLayers}x{_settings.EncoderHidden}/{_settings.EncoderFeedForward}, expansion {_settings.EncoderExpansion}, {_settings.EncoderBlocks} blocks, decoder {_settings.DecoderLayers}x{_settings.DecoderHidden}/{_settings.DecoderFeedForward}, {_settings.Heads} heads, {_settings.Levels} levels, {_settings.SamplingPoints} points, {_settings.Queries} queries (learned {_settings.LearnedQueries}), denoising {_settings.DenoisingQueries > 0}, {Options.NumClasses} classes");

    /// <summary>Loads the authors' state dict.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (source.ShapeOf("decoder.enc_score_head.weight") is { Length: 2 } shape && shape[0] != Options.NumClasses)
            throw new InvalidDataException($"The checkpoint predicts {shape[0]} classes and this model {Options.NumClasses}; "
                + $"build the model with NumClasses = {shape[0]}.");
        RestartWeightAveraging();
        EnsureDeferredShapesResolved();
        ((ResNet<T>)EnsureBackbone).LoadTorchWeights(source.WithNames(BackboneName));
        _encoder.LoadTorchWeights(source.WithPrefix("encoder."));
        _decoder.LoadTorchWeights(source.WithPrefix("decoder."));
        _publishedBackbone = true;
    }

    /// <summary>The authors' name (PResNet) of a tensor of the trunk, whose own names are torchvision's.</summary>
    private static string BackboneName(string name)
    {
        // "conv1.weight", "stem2.bn1.bias", "layer1.0.conv2.weight", "layer2.0.downsample.1.running_mean"
        var parts = name.Split('.');
        string value = parts[parts.Length - 1], module = parts[parts.Length - 2];
        string kind = module.StartsWith("bn", StringComparison.Ordinal) || module == "1" ? "norm" : "conv";
        if (!parts[0].StartsWith("layer", StringComparison.Ordinal))
            return $"backbone.conv1.conv1_{(parts.Length == 2 ? "1" : parts[0].Substring(4))}.{kind}.{value}";
        int stage = int.Parse(parts[0].Substring(5), System.Globalization.CultureInfo.InvariantCulture) - 1;
        string block = $"backbone.res_layers.{stage}.blocks.{parts[1]}.";
        return parts[2] == "downsample"
            ? $"{block}short.{(stage > 0 ? "conv." : string.Empty)}{kind}.{value}" // a pooled shortcut wraps its projection
            : $"{block}branch2{(char)('a' + module[module.Length - 1] - '1')}.{kind}.{value}";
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
        _encoder.WriteState(writer);
        _decoder.WriteState(writer);
    }
}
