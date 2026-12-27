using System.IO;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;

/// <summary>
/// Faster R-CNN - Two-stage object detection with region proposal network.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Faster R-CNN is a foundational object detection model that
/// works in two stages: first proposing regions that might contain objects (RPN),
/// then classifying and refining those proposals. It's highly accurate but slower
/// than single-stage detectors like YOLO.</para>
///
/// <para>Key features:
/// - Two-stage detection: RPN + Fast R-CNN
/// - End-to-end trainable
/// - High accuracy through refined proposals
/// - RoI pooling/align for fixed-size feature extraction
/// </para>
///
/// <para>Reference: Ren et al., "Faster R-CNN: Towards Real-Time Object Detection with
/// Region Proposal Networks", NeurIPS 2015. The architecture, defaults and training objective are torchvision 0.29's
/// <c>fasterrcnn_resnet50_fpn</c>, whose published weights load.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks",
    "https://arxiv.org/abs/1506.01497",
    Year = 2015,
    Authors = "Shaoqing Ren, Kaiming He, Ross Girshick, Jian Sun")]
public partial class FasterRCNN<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>, IHostProposalVisionModel
{
    /// <summary>
    /// torchvision's recipe (references/detection/train.py): SGD with momentum 0.9 and weight decay 0.0001 on every
    /// parameter, at the learning rate 0.02 it states for 16 images scaled to one image. The warm-up and the decay over
    /// epochs belong to a training schedule and are not applied to single steps.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceSgdOptimizer<T>(this, 0.02 / 16, 0.9, 0.0001);

    /// <summary>
    /// The paper's mini-batch (Ren et al. 2015, Sec. 3.1.3: "each mini-batch arises from a single image"), the batch
    /// <see cref="CreateTrainingOptimizer"/> scales the learning rate to.
    /// </summary>
    private protected override int SampleBatchSize => 1;

    [AiDotNet.Attributes.Scratch]
    private Random? _trainingRandom;
    private readonly TwoStageDetectionLossOptions _lossOptions;
    private readonly RcnnSettings _settings;
    private readonly ProposalNetwork<T> _rpn;
    private readonly RcnnBoxHead<T> _boxHead;

    // Set once published weights are loaded and saved with the model: torchvision then keeps the backbone's batch
    // statistics and trains only its last three stages.
    private bool _publishedBackbone;

    /// <inheritdoc/>
    public override string Name => $"Faster-RCNN-{Options.Size}";

    /// <summary>
    /// Creates a new Faster R-CNN detector with default options derived from the architecture.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="size">Model size variant (default: Medium, ResNet-50).</param>
    /// <param name="numClasses">Number of detection classes (default: 80 for COCO).</param>
    public FasterRCNN(
        NeuralNetworkArchitecture<T> architecture,
        ModelSize size = ModelSize.Medium,
        int numClasses = 80)
        : this(new ObjectDetectionOptions<T>
        {
            Size = size,
            NumClasses = numClasses,
            InputSize = architecture.InputHeight > 0 && architecture.InputWidth > 0
                ? new[] { architecture.InputHeight, architecture.InputWidth }
                : null,
        })
    {
    }

    /// <summary>
    /// Creates a new Faster R-CNN detector.
    /// </summary>
    /// <param name="options">
    /// Detection options. <see cref="ObjectDetectionOptions{T}.Size"/> selects the ResNet's depth (18, 34, 50, 101 or 152
    /// layers) unless <see cref="ObjectDetectionOptions{T}.Backbone"/> does; Medium, ResNet-50, is the published model.
    /// </param>
    [Newtonsoft.Json.JsonConstructor]
    public FasterRCNN(ObjectDetectionOptions<T> options) : base(options)
    {
        _settings = RcnnSettings.Create(options.Rcnn);
        Backbone = _settings.Backbone<T>(
            ResNetBackboneSelection.ResolveOptional(options.Backbone, "Faster R-CNN", ResNetBackboneSelection.ForSize(options.Size)), options.Rcnn);
        Neck = new FPN<T>(Backbone.OutputChannels.ToArray(), PyramidChannels, weightGain: 3.0);
        _rpn = new ProposalNetwork<T>(PyramidChannels, _settings);
        _boxHead = new RcnnBoxHead<T>(PyramidChannels, options.NumClasses, _settings);
        var initial = TorchvisionRcnnCheckpoint.InitialWeights(AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextRandom(), _settings.Preset);
        if (_settings.Preset == RcnnPreset.MMDetection) ((FPN<T>)Neck).LoadTorchWeights(initial.WithPrefix("backbone.fpn."));
        _rpn.LoadTorchWeights(initial);
        _boxHead.LoadTorchWeights(initial);
        _lossOptions = (options.TwoStageLoss ?? new TwoStageDetectionLossOptions()).TorchvisionSnapshot();
        if (options.ClassNames is null && options.NumClasses == CocoCategoryIds && _settings.Preset == RcnnPreset.Torchvision) ClassNames = CocoNamesByCategoryId();
    }

    private const int PyramidChannels = 256;

    /// <summary>The width of the two fully connected layers of the box head (Lin et al. 2017, Sec. 4.2).</summary>
    internal const int BoxHeadWidth = RcnnBoxHead<T>.Width;

    // torchvision's COCO models number the classes by COCO's category id, 1 to 90, ten of which name nothing.
    private const int CocoCategoryIds = 90;

    internal static string[] CocoNamesByCategoryId()
    {
        var unused = new HashSet<int> { 12, 26, 29, 30, 45, 66, 68, 69, 71, 83 };
        var names = new Queue<string>(GetCocoClassNames());
        return Enumerable.Range(1, CocoCategoryIds).Select(id => unused.Contains(id) ? "N/A" : names.Dequeue()).ToArray();
    }

    /// <inheritdoc/>
    private protected override DetectionArchitecture PublishedArchitecture => DetectionArchitecture.FasterRCNN;

    // During base construction the settings may still be uninitialized. Once built, the
    // network's preset controls both preprocessing and checkpoint selection.
    private RcnnPreset EffectivePreset => _settings?.Preset ?? Options.Rcnn?.Preset ?? RcnnPreset.Torchvision;

    /// <inheritdoc/>
    private protected override RcnnPreset? PretrainedRcnnPreset => EffectivePreset;

    /// <inheritdoc/>
    private protected override DetectorDefaults Published => RcnnSettings.Defaults(EffectivePreset);

    /// <inheritdoc/>
    private protected override bool MapsBoxesThroughTransform => true;

    /// <inheritdoc/>
    private protected override (int Height, int Width)? ProbeSize => (64, 64);

    /// <inheritdoc/>
    private protected override bool SupportsRcnnOptions => true;

    /// <inheritdoc/>
    private protected override bool SupportsTrainableBackboneLayers => true;

    /// <inheritdoc/>
    private protected override bool KeepsBackboneStatistics => _publishedBackbone;

    /// <inheritdoc/>
    /// <remarks>
    /// From published weights torchvision trains the last three backbone stages only and holds every backbone batch norm
    /// fixed (<c>trainable_backbone_layers=3</c>, <c>FrozenBatchNorm2d</c>); from random weights it trains everything.
    /// <see cref="RcnnOptions.TrainBackboneNormWeights"/> decides about the norms' scale and shift.
    /// <see cref="ObjectDetectionOptions{T}.TrainableBackboneLayers"/> overrides the number of stages.
    /// </remarks>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
    {
        if (Options.FreezeBackbone) return base.FrozenTensors();
        int trainable = TrainableBackboneLayers
            ?? (_publishedBackbone ? TorchvisionRcnnCheckpoint.PublishedTrainableLayers : TorchvisionRcnnCheckpoint.BackboneLayers);
        return TorchvisionRcnnCheckpoint.FrozenTensors(((ResNet<T>)EnsureBackbone).Trunk, trainable,
            normsFixed: _publishedBackbone && !_settings.TrainBackboneNormWeights);
    }

    /// <inheritdoc/>
    public override DetectionResult<T> Detect(Tensor<T> image, double confidenceThreshold, double nmsThreshold)
        => DetectBatch(image, confidenceThreshold, nmsThreshold).Results[0];

    /// <inheritdoc/>
    public override BatchDetectionResult<T> DetectBatch(Tensor<T> images, double confidenceThreshold, double nmsThreshold)
    {
        var startTime = DateTime.UtcNow;
        int height = images.Shape[2], width = images.Shape[3];
        var input = Preprocess(images);
        var frame = FrameOf(height, width);
        var (pyramid, regions) = Propose(input);
        var proposals = _rpn.Proposals(regions, frame, _settings.InferenceProposals, _settings.InferenceProposals);
        var (boxes, owners) = RcnnBoxHead<T>.Join(proposals);
        var (logits, deltas) = _boxHead.Forward(pyramid, EnsureBackbone.Strides, boxes, owners);
        var logitValues = logits.Contiguous().Cast<double>().ToArray();
        var deltaValues = deltas.Contiguous().Cast<double>().ToArray();

        var results = new List<DetectionResult<T>>();
        int row = 0, outputs = Options.NumClasses + 1, deltaWidth = deltas.Shape[1];
        foreach (var own in proposals)
        {
            int count = own.Length / 4;
            var imageLogits = new double[count * outputs];
            var imageDeltas = new double[count * deltaWidth];
            Array.Copy(logitValues, row * outputs, imageLogits, 0, imageLogits.Length);
            Array.Copy(deltaValues, row * deltaWidth, imageDeltas, 0, imageDeltas.Length);
            row += count;
            results.Add(new DetectionResult<T>
            {
                Detections = Decode(imageLogits, imageDeltas, own, width, height, confidenceThreshold, nmsThreshold),
                InferenceTime = DateTime.UtcNow - startTime,
                ImageWidth = width,
                ImageHeight = height
            });
        }
        return new BatchDetectionResult<T> { Results = results, TotalInferenceTime = DateTime.UtcNow - startTime };
    }

    // The part of the network input the image covers; torchvision clips boxes to it, not to the padding.
    private RcnnBoxes.Frame FrameOf(int imageHeight, int imageWidth)
    {
        var transform = TransformFor(imageHeight, imageWidth);
        return new RcnnBoxes.Frame(0, 0, transform.ResizedWidth, transform.ResizedHeight);
    }

    private List<Detection<T>> Decode(double[] logits, double[] deltas, double[] proposals, int imageWidth, int imageHeight,
        double confidenceThreshold, double nmsThreshold)
    {
        var candidates = _boxHead.Candidates(logits, deltas, proposals, _lossOptions.BoxRegressionWeights(0),
            FrameOf(imageHeight, imageWidth), confidenceThreshold);
        var detections = SuppressAndMap(candidates.Select(c => DetectionImageTransform.CreateDetection<T>(
                c.X1, c.Y1, c.X2, c.Y2, c.Class, c.Score, c.Class < ClassNames.Length ? ClassNames[c.Class] : null)).ToList(),
            imageWidth, imageHeight, nmsThreshold);
        // Detectron2's detector_postprocess drops the boxes left empty.
        return _settings.Preset == RcnnPreset.Detectron2
            ? detections.Where(d => d.Box.ToXYXY() is var (x1, y1, x2, y2) && x2 > x1 && y2 > y1).ToList()
            : detections;
    }

    private (List<Tensor<T>> Pyramid, ProposalNetwork<T>.Output Regions) Propose(Tensor<T> input)
    {
        var pyramid = EnsureNeck.Forward(EnsureBackbone.ExtractFeatures(_settings.Channels(input)));
        return (pyramid, _rpn.Forward(pyramid, input.Shape[2], input.Shape[3]));
    }

    /// <summary>Output 2, the proposal boxes the detection head classified, is data: training cannot change it.</summary>
    protected override IReadOnlyCollection<int> DataOutputIndices => ProposalBoxesOutput;

    private static readonly int[] ProposalBoxesOutput = { 2 };

    /// <summary>The published number of proposals kept at inference; Cascade R-CNN keeps the same.</summary>
    internal const int PostNmsTopK = 1000;

    /// <summary>The raw prediction holds one image's regions, so Predict runs the forward per image (#2988).</summary>
    internal override bool ForwardHandlesOneImage => true;

    /// <inheritdoc/>
    /// <remarks>
    /// The per-region heads (logits, deltas and proposals) are padded with zero rows to the number of proposals kept at inference, so
    /// the raw prediction's layout depends on the input size alone. How many proposals NMS keeps depends on the
    /// scores, which batch statistics change in training mode: without the padding a training forward and
    /// <c>Predict</c> on the same image disagreed on the output's length. A padding row's proposal is empty, so it
    /// decodes to an empty box that <see cref="PostProcess"/> drops. The last two outputs are the proposal network's
    /// logit and four deltas per anchor.
    /// </remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var outputs = ForwardDetection(input);
        for (int head = 0; head < 3; head++)
            outputs[head] = CvTensorOps<T>.PadRows(outputs[head], _settings.InferenceProposals);
        return outputs;
    }

    /// <summary>One image's class logits, deltas and proposals, and the proposal network's outputs.</summary>
    private List<Tensor<T>> ForwardDetection(Tensor<T> input)
    {
        var (pyramid, regions) = Propose(input);
        var (boxes, owners) = RcnnBoxHead<T>.Join(_rpn.Proposals(
            regions, new RcnnBoxes.Frame(0, 0, input.Shape[3], input.Shape[2]), _settings.InferenceProposals, _settings.InferenceProposals));
        var (logits, deltas) = _boxHead.Forward(pyramid, EnsureBackbone.Strides, boxes, owners);
        return new List<Tensor<T>>
        {
            logits, deltas, new Tensor<double>(boxes, new[] { owners.Length, 4 }).Cast<T>(), regions.Objectness, regions.Deltas
        };
    }

    /// <summary>
    /// Raw-output regression over the RoIs the network actually scored: mean squared error against
    /// <paramref name="expectedOutput"/>, laid out like <see cref="Forward"/>'s padded prediction.
    /// </summary>
    /// <remarks>
    /// The zero rows <see cref="Forward"/> pads the per-RoI heads with are layout, not predictions: no weight
    /// produces them. Counting them in the mean made the loss depend on how many proposals NMS kept, so a step that
    /// lowered every scored RoI's error still raised the loss when more proposals survived it (measured 185, 221 and
    /// 246 kept RoIs over three steps). Ren et al. 2015 (Eq. 1) normalize the detection loss by the RoIs the head
    /// classified; this step does the same. The proposal boxes (output 2) are data and stay out of the loss, as in
    /// <see cref="DataOutputIndices"/>. A target not laid out like the padded prediction is the caller's raw
    /// layout and goes to the base step unchanged.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        // The base step, like Predict, runs the padded heads one image at a time. A joined batch can
        // have more proposals than fit in the single-image layout PaddedPredictionLength probes.
        if ((input.Rank == 4 && input.Shape[0] > 1) || expectedOutput.Length != PaddedPredictionLength(input))
        {
            base.Train(input, expectedOutput);
            return;
        }

        var target = expectedOutput.ToArray();
        TrainWithTargets(input, expectedOutput, ForwardDetection, (heads, _) => ScoredRoiSquaredError(heads, target));
    }

    /// <summary>The element count of <see cref="Forward"/>'s padded prediction for an input of this shape.</summary>
    private int PaddedPredictionLength(Tensor<T> input)
    {
        if (_paddedLengthShape is not null && _paddedLengthShape.SequenceEqual(input.Shape.ToArray()))
            return _paddedLength;

        int length;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            bool wasTraining = IsTrainingMode;
            try
            {
                SetTrainingMode(false);
                length = Forward(input).Sum(head => head.Length);
            }
            finally
            {
                SetTrainingMode(wasTraining);
            }
        }

        _paddedLengthShape = input.Shape.ToArray();
        _paddedLength = length;
        return length;
    }

    [AiDotNet.Attributes.Scratch]
    private int[]? _paddedLengthShape;

    [AiDotNet.Attributes.Scratch]
    private int _paddedLength;

    /// <summary>
    /// Mean squared error of the scored RoI rows and the RPN maps against the matching elements of the padded target.
    /// </summary>
    private Tensor<T> ScoredRoiSquaredError(List<Tensor<T>> heads, T[] target)
    {
        var predicted = new List<Tensor<T>>(heads.Count);
        var expected = new List<Tensor<T>>(heads.Count);
        int offset = 0;
        for (int head = 0; head < heads.Count; head++)
        {
            var output = heads[head];
            bool perRoi = head < 3;
            int rowWidth = 1;
            for (int axis = 1; axis < output.Shape.Length; axis++) rowWidth *= output.Shape[axis];
            int padded = perRoi ? _settings.InferenceProposals * rowWidth : output.Length;
            if (head != ProposalBoxesOutput[0] && output.Length > 0)
            {
                predicted.Add(Engine.Reshape(output, new[] { 1, output.Length }));
                var slice = new T[output.Length];
                Array.Copy(target, offset, slice, 0, output.Length);
                expected.Add(new Tensor<T>(new[] { 1, output.Length }, new Vector<T>(slice)));
            }

            offset += padded;
        }

        return AiDotNet.ComputerVision.TensorModelTrainer<T>.MeanSquaredError(
            CvTensorOps<T>.ConcatenateOutputs(predicted), CvTensorOps<T>.ConcatenateOutputs(expected));
    }

    /// <summary>Trains the proposal network and the detection head with torchvision's Faster R-CNN objectives.</summary>
    /// <remarks>
    /// <para>
    /// One update sums four terms. Of each image 256 anchors are sampled, at most half of them positive (IoU of at least
    /// 0.7 with an object, or an object's best anchors), the rest below an IoU of 0.3; their binary cross-entropy is
    /// averaged and the positives' smooth-L1 box loss is divided by the same number. Then 512 of each image's proposals and
    /// object boxes are sampled, at most a quarter with an IoU of at least 0.5; their cross-entropy is averaged and the
    /// foreground's smooth-L1 box loss is divided by the same number. Override the settings with
    /// <see cref="ObjectDetectionOptions{T}.TwoStageLoss"/> and <see cref="ObjectDetectionOptions{T}.Rcnn"/>.
    /// </para>
    /// <para>
    /// Inputs are model-ready NCHW tensors, as for Predict, and targets are normalized against that input size.
    /// </para>
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] <= 0 || input.Shape[1] != 3 || input.Shape[2] <= 0 || input.Shape[3] <= 0)
            throw new ArgumentException("Faster R-CNN training requires a three-channel NCHW image batch.", nameof(input));
        targets.ValidateForModel(input.Shape[0], Options.NumClasses, int.MaxValue);
        var random = EvaluationRandom ?? (_trainingRandom ??= Options.Seed is int seed
            ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed)
            : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom());
        TrainWithTargets(input, targets, image => image, (image, batch) => DetectionLoss(image, batch, random));
    }

    /// <summary>The training objective of a batch, for the network's current weights and mode.</summary>
    internal Tensor<T> DetectionLoss(Tensor<T> input, DetectionTrainingBatch<T> targets, Random random)
    {
        int height = input.Shape[2], width = input.Shape[3];
        var gold = new List<IReadOnlyList<double[]>>();
        var classes = new List<IReadOnlyList<int>>();
        for (int b = 0; b < targets.ImageCount; b++)
        {
            gold.Add(targets[b].Select(target => TwoStageTargets.PixelCorners(target, width, height)).ToList());
            classes.Add(targets[b].Select(target => target.ClassId).ToList());
        }

        var (pyramid, regions) = Propose(input);
        var frame = new RcnnBoxes.Frame(0, 0, width, height);
        var proposalLoss = _rpn.Loss(regions, gold, frame, _lossOptions, random);
        var samples = _rpn.Proposals(regions, frame, _settings.TrainingCandidates, _settings.TrainingProposals)
            .Select((proposals, b) => SampleRegions(proposals, gold[b], classes[b], random)).ToList();
        var (boxes, owners) = RcnnBoxHead<T>.Join(samples.Select(sample => sample.Boxes).ToList());
        var (logits, deltas) = _boxHead.Forward(pyramid, EnsureBackbone.Strides, boxes, owners);
        return Engine.TensorAdd(proposalLoss, _boxHead.Loss(logits, deltas, samples, gold, _lossOptions));
    }

    /// <summary>
    /// Samples the proposals of one image with the preset's policy for matching ground-truth regions. MMDetection's Faster R-CNN has
    /// <c>match_low_quality=False</c> here, unlike its Mask R-CNN.
    /// </summary>
    internal RcnnBoxHead<T>.Regions SampleRegions(double[] proposals, IReadOnlyList<double[]> gold, IReadOnlyList<int> classes, Random random)
        => RcnnBoxHead<T>.Sample(proposals, gold, classes, _lossOptions, random, matchLowQuality: _settings.AssignsBestToItsObject ? false : null);

    /// <inheritdoc/>
    protected override List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold)
        => outputs.Count < 3 || outputs[0].Shape[0] == 0
            ? new List<Detection<T>>()
            : Decode(outputs[0].Contiguous().Cast<double>().ToArray(), outputs[1].Contiguous().Cast<double>().ToArray(),
                outputs[2].Contiguous().Cast<double>().ToArray(), imageWidth, imageHeight, confidenceThreshold, nmsThreshold);

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _rpn.ParameterCount + _boxHead.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the ResNet-FPN checkpoints of the project <see cref="RcnnOptions.Preset"/> names:
    /// torchvision's and MMDetection's (.pth or .safetensors) and Detectron2's (.pkl or .pth). torchvision's COCO weights need
    /// <see cref="ObjectDetectionOptions{T}.NumClasses"/> = 90, because it numbers the classes by COCO category id; the others 80.
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await ResolveWeightsFileAsync(pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            RcnnCheckpointNames.Load(path, Name, _settings.Preset, LoadTorchWeights);
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic)
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        // Version 3 has one objectness logit per anchor and 7x7 regions at every size; earlier heads cannot be converted.
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw new InvalidDataException($"Unsupported weight file version: {version}; this build reads version {WeightFileVersion}.");
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("Faster-RCNN", StringComparison.Ordinal))
            throw new InvalidDataException($"Weight file is for {modelName}, not Faster-RCNN.");
        _settings.RequirePreset(reader.ReadInt32());
        bool published = reader.ReadBoolean();
        EnsureBackbone.ReadParameters(reader);
        EnsureNeck.ReadParameters(reader);
        _rpn.ReadParameters(reader);
        _boxHead.ReadParameters(reader);
        _publishedBackbone = published;
    }

    /// <summary>Loads a <c>FasterRCNN</c> state dict of the preset's project with a ResNet-FPN backbone.</summary>
    /// <param name="source">The state dict.</param>
    /// <param name="batchNormEpsilon">The epsilon the checkpoint's batch norms run with.</param>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source, double batchNormEpsilon = TorchvisionRcnnCheckpoint.LayerEpsilon)
    {
        source = RcnnCheckpointNames.AsTorchvision(source, _settings.Preset);
        TorchvisionRcnnCheckpoint.RequireClasses(source, Options.NumClasses);
        TorchvisionRcnnCheckpoint.LoadBackbone(source, (ResNet<T>)EnsureBackbone, (FPN<T>)EnsureNeck, batchNormEpsilon);
        _rpn.LoadTorchWeights(source);
        _boxHead.LoadTorchWeights(source);
        _publishedBackbone = true;
    }

    private const int WeightFileMagic = 0x52434E4E; // "RCNN" in ASCII
    private const int WeightFileVersion = 3;

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);
        writer.Write(WeightFileMagic);
        writer.Write(WeightFileVersion);
        writer.Write(Name);
        writer.Write((int)_settings.Preset);
        writer.Write(_publishedBackbone);
        EnsureBackbone.WriteParameters(writer);
        EnsureNeck.WriteParameters(writer);
        _rpn.WriteParameters(writer);
        _boxHead.WriteParameters(writer);
    }
}
