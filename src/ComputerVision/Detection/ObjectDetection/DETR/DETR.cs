using System.IO;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;

/// <summary>
/// DETR (DEtection TRansformer) - End-to-end object detection with transformers.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> DETR is a revolutionary approach to object detection that uses
/// a transformer architecture instead of traditional anchor-based methods. It treats detection
/// as a set prediction problem, eliminating the need for NMS post-processing.</para>
///
/// <para>Key features:
/// - No anchors needed
/// - No NMS required (uses Hungarian matching for training)
/// - Global reasoning via self-attention
/// - Simple end-to-end architecture
/// </para>
///
/// <para>Reference: Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("End-to-End Object Detection with Transformers",
    "https://arxiv.org/abs/2005.12872",
    Year = 2020,
    Authors = "Nicolas Carion, Francisco Massa, Gabriel Synnaeve, Nicolas Usunier, Alexander Kirillov, Sergey Zagoruyko")]
public partial class DETR<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>
{
    private const int WeightFileMagic = 0x44455452; // "DETR" in ASCII
    private const int WeightFileVersion = 2;

    // The width of COCO's category ids, 0 to 90, which the published models predict.
    private const int CocoCategoryIds = 91;

    private readonly DetrSettings _settings;
    private readonly DetrNetwork<T> _network;
    private readonly DETRSetLoss<T> _detectionLoss;

    // Set once published weights are loaded and saved with the model: the authors start from a pretrained ResNet whose stem,
    // first stage and batch norms stay fixed.
    private bool _publishedBackbone;

    /// <inheritdoc/>
    public override string Name => $"DETR-{Options.Size}";

    /// <summary>Creates a new DETR detector.</summary>
    /// <param name="options">
    /// Detection options. <see cref="ModelSize.Medium"/> is the published ResNet-50 model and <see cref="ModelSize.Large"/> the
    /// ResNet-101 one; other sizes need the dimensions in <see cref="ObjectDetectionOptions{T}.Detr"/>.
    /// </param>
    public DETR(ObjectDetectionOptions<T> options) : base(options)
    {
        _settings = DetrSettings.Create(options);
        var lossOptions = options.SetPredictionLoss ?? DetrSetLossOptions.ForDetr();
        if (lossOptions.ClassificationLoss != SetPredictionClassificationLoss.SoftmaxCrossEntropy)
            throw new ArgumentException("DETR's class head is a softmax with a no-object class; use a softmax cross-entropy set loss.", nameof(options));
        _detectionLoss = new DETRSetLoss<T>(checked(options.NumClasses + 1), lossOptions);
        Backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = _settings.Backbone });
        _network = new DetrNetwork<T>(_settings, Backbone.OutputChannels[^1], options.NumClasses);
        if (options.ClassNames is null && options.NumClasses == CocoCategoryIds)
            ClassNames = new[] { "N/A" }.Concat(RCNN.FasterRCNN<T>.CocoNamesByCategoryId()).ToArray();
    }

    /// <summary>
    /// The authors' optimizer (main.py): AdamW at learning rate 1e-4 and weight decay 1e-4, the backbone at its own rate, with
    /// the gradient norm over all parameters limited to 0.1. The decay of the rate after 200 epochs belongs to a schedule and
    /// is not applied to single steps.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
    {
        const double learningRate = 1e-4;
        EnsureDeferredShapesResolved();
        var backbone = TensorModelTrainer<T>.TrainableTensors((AiDotNet.Models.Parameters.IParameterChunkSource<T>)EnsureBackbone).ToList();
        var transformer = TensorModelTrainer<T>.TrainableTensors(_network).ToList();
        double backboneRate = _settings.BackboneLearningRate / learningRate;
        var rates = backbone.SelectMany(p => Enumerable.Repeat(NumOps.FromDouble(backboneRate), p.Length))
            .Concat(transformer.SelectMany(p => Enumerable.Repeat(NumOps.One, p.Length))).ToArray();
        return new AiDotNet.Optimizers.AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = learningRate,
                WeightDecay = 1e-4,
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
    private protected override DetectionArchitecture PublishedArchitecture => DetectionArchitecture.DETR;

    /// <inheritdoc/>
    private protected override DetectorDefaults Published => DetectorDefaults.Detr;

    /// <inheritdoc/>
    private protected override bool MapsBoxesThroughTransform => true;

    /// <inheritdoc/>
    private protected override (int Height, int Width)? ProbeSize => (64, 64);

    /// <inheritdoc/>
    private protected override bool SupportsDetrOptions => true;

    /// <inheritdoc/>
    private protected override bool SupportsTrainableBackboneLayers => true;

    /// <inheritdoc/>
    private protected override bool KeepsBackboneStatistics => _publishedBackbone || _settings.BackboneLearningRate == 0;

    /// <inheritdoc/>
    private protected override void SetHeadTrainingMode(bool training) => _network.SetTrainingMode(training);

    /// <inheritdoc/>
    /// <remarks>
    /// From published weights the last three stages of the backbone train and its batch norms stay fixed
    /// (<c>models/backbone.py</c>); from random weights everything trains. A backbone learning rate of 0 fixes all of it.
    /// </remarks>
    internal override IEnumerable<Tensor<T>> FrozenTensors()
    {
        if (Options.FreezeBackbone) return base.FrozenTensors();
        int trainable = _settings.BackboneLearningRate == 0 ? 0 : TrainableBackboneLayers
            ?? (_publishedBackbone ? RCNN.TorchvisionRcnnCheckpoint.PublishedTrainableLayers : RCNN.TorchvisionRcnnCheckpoint.BackboneLayers);
        return RCNN.TorchvisionRcnnCheckpoint.FrozenTensors(((ResNet<T>)EnsureBackbone).Trunk, trainable, normsFixed: _publishedBackbone);
    }

    /// <summary>
    /// One GPU's share of the paper's batch, because the model trains on one device (Carion et al. 2020, Sec. 4, Technical
    /// details: 4 images per GPU on 16 GPUs). The released code's default is 2 (main.py: <c>--batch_size</c>).
    /// </summary>
    private protected override int SampleBatchSize => 4;

    /// <summary>Trains with the set loss of Carion et al. on the output of every decoder layer.</summary>
    /// <remarks>
    /// Each layer's queries are matched to the objects on their own and take the no-object cross-entropy, L1 and GIoU losses;
    /// the losses are summed (<see cref="DetrOptions.AuxiliaryLosses"/> leaves only the last layer's). Inputs are model-ready
    /// NCHW tensors, as for Predict. Targets use normalized center-format boxes. An image with more targets than the model has
    /// queries is rejected before any update.
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (input.Rank != 4 || input.Shape[0] <= 0 || input.Shape[1] != 3 || input.Shape[2] <= 0 || input.Shape[3] <= 0)
            throw new ArgumentException("DETR training requires a nonempty NCHW three-channel image batch.", nameof(input));
        targets.ValidateForModel(input.Shape[0], Options.NumClasses, _settings.Queries);
        TrainWithTargets(input, targets, ForwardTrainingLayers, DetectionLoss);
    }

    /// <summary>The class logits and raw boxes of every decoder layer the loss reads, the last layer first.</summary>
    internal virtual List<Tensor<T>> ForwardTrainingLayers(Tensor<T> input)
        => _network.Forward(EnsureBackbone.ExtractFeatures(input)[^1], everyLayer: _settings.AuxiliaryLosses);

    /// <summary>The training objective of <see cref="ForwardTrainingLayers"/>'s outputs.</summary>
    internal Tensor<T> DetectionLoss(List<Tensor<T>> heads, DetectionTrainingBatch<T> targets)
    {
        Tensor<T>? total = null;
        for (int i = 0; i < heads.Count; i += 2)
        {
            var loss = _detectionLoss.ComputeTapeLoss(heads[i], Engine.Sigmoid(heads[i + 1]), targets);
            total = total is null ? loss : Engine.TensorAdd(total, loss);
        }
        return total ?? throw new InvalidOperationException("DETR training needs the output of at least one decoder layer.");
    }

    /// <inheritdoc/>
    public override DetectionResult<T> Detect(Tensor<T> image, double confidenceThreshold, double nmsThreshold)
    {
        var startTime = DateTime.UtcNow;
        int height = image.Shape[2], width = image.Shape[3];
        var detections = PostProcess(Forward(Preprocess(image)), width, height, confidenceThreshold, nmsThreshold);
        return new DetectionResult<T>
        {
            Detections = detections,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = width,
            ImageHeight = height
        };
    }

    /// <inheritdoc/>
    /// <remarks>Class logits <c>[batch, queries, classes + 1]</c>, no-object last, and the boxes before their sigmoid.</remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
        => _network.Forward(EnsureBackbone.ExtractFeatures(input)[^1], everyLayer: false);

    /// <inheritdoc/>
    /// <remarks>
    /// Every query gives its best class other than no-object, best score first. As in the authors' <c>PostProcess</c> the boxes
    /// are not clipped to the image. Overlapping boxes are suppressed only when
    /// <see cref="ObjectDetectionOptions{T}.NmsThreshold"/> is set.
    /// </remarks>
    protected override List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold)
    {
        if (outputs[0].Shape[0] != 1)
            throw new ArgumentException($"PostProcess expects one image, got {outputs[0].Shape[0]}. Use DetectBatch for more.");
        int queries = outputs[0].Shape[1], classes = outputs[0].Shape[2];
        var probabilities = Engine.Softmax(outputs[0], -1).Contiguous().Cast<double>().ToArray();
        var boxes = Engine.Sigmoid(outputs[1]).Contiguous().Cast<double>().ToArray();
        var transform = TransformFor(imageHeight, imageWidth);
        double inputWidth = transform.ResizedWidth + transform.Right;
        double inputHeight = transform.ResizedHeight + transform.Bottom;
        double scaleX = (double)imageWidth / transform.ResizedWidth, scaleY = (double)imageHeight / transform.ResizedHeight;

        var candidates = new List<(double Score, int ClassId, double X1, double Y1, double X2, double Y2)>();
        for (int q = 0; q < queries; q++)
        {
            int best = 0;
            for (int c = 1; c < classes - 1; c++)
                if (probabilities[(q * classes) + c] > probabilities[(q * classes) + best]) best = c;
            double score = probabilities[(q * classes) + best];
            if (score < confidenceThreshold) continue;
            double centerX = boxes[4 * q] * inputWidth * scaleX, width = boxes[(4 * q) + 2] * inputWidth * scaleX;
            double centerY = boxes[(4 * q) + 1] * inputHeight * scaleY, height = boxes[(4 * q) + 3] * inputHeight * scaleY;
            candidates.Add((score, best, centerX - (width / 2), centerY - (height / 2), centerX + (width / 2), centerY + (height / 2)));
        }

        candidates.Sort((a, b) => b.Score.CompareTo(a.Score));
        var detections = new List<Detection<T>>(candidates.Count);
        if (candidates.Count > 0)
        {
            var packed = new double[candidates.Count * 5];
            for (int i = 0; i < candidates.Count; i++)
            {
                var c = candidates[i];
                int o = i * 5;
                packed[o] = c.X1;
                packed[o + 1] = c.Y1;
                packed[o + 2] = c.X2;
                packed[o + 3] = c.Y2;
                packed[o + 4] = c.Score;
            }
            var converted = CvTensorOps<T>.FromDoubles(packed, new[] { candidates.Count, 5 }).AsSpan();
            for (int i = 0; i < candidates.Count; i++)
            {
                int o = i * 5;
                int cls = candidates[i].ClassId;
                var box = new BoundingBox<T>(converted[o], converted[o + 1], converted[o + 2], converted[o + 3]);
                detections.Add(new Detection<T>(box, cls, converted[o + 4], cls < ClassNames.Length ? ClassNames[cls] : null));
            }
        }
        if (Options.NmsThreshold is not null) detections = ApplyNms(detections, nmsThreshold);
        return detections.Take(MaxDetections).ToList();
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount() => _network.ParameterCount;

    /// <inheritdoc/>
    /// <remarks>
    /// Reads this library's own files and the authors' checkpoints (detr-r50, detr-r101). Those number the classes by COCO
    /// category id and need <see cref="ObjectDetectionOptions{T}.NumClasses"/> = 91. The authors release DETR and its model zoo
    /// under the Apache License 2.0. This library doesn't ship the weights: <c>LoadPretrainedWeightsAsync</c> downloads them from
    /// the authors' server (167 MB for Medium, 243 MB for Large).
    /// </remarks>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        string path = await ResolveWeightsFileAsync(pathOrUrl, cancellationToken).ConfigureAwait(false);
        if (DetectorCheckpoint.IsTorch(path))
        {
            DetectorCheckpoint.Load(path, Name, "query_embed.weight", LoadTorchWeights,
                name => name.EndsWith("num_batches_tracked", StringComparison.Ordinal));
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        if (reader.ReadInt32() != WeightFileMagic)
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        // Version 1 held a network with other positions, heads and layers, whose weights cannot be converted.
        int version = reader.ReadInt32();
        if (version != WeightFileVersion)
            throw new InvalidDataException($"Unsupported DETR weight file version: {version}; this build reads version {WeightFileVersion}. "
                + "Version 1 files hold a different network; train again or load the published weights.");
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("DETR-", StringComparison.Ordinal))
            throw new InvalidDataException($"Weight file is for {modelName}, not DETR.");
        string shape = reader.ReadString();
        if (shape != WeightFileShape)
            throw new InvalidDataException($"The weight file holds a DETR with {shape}, but this model has {WeightFileShape}.");
        bool published = reader.ReadBoolean();
        EnsureDeferredShapesResolved();
        EnsureBackbone.ReadParameters(reader);
        _network.Read(reader);
        _publishedBackbone = published;
    }

    // Everything that decides the shape or the meaning of the weights.
    private string WeightFileShape => FormattableString.Invariant(
        $"{_settings.Backbone}, width {_settings.HiddenDimension}, {_settings.AttentionHeads} heads, {_settings.EncoderLayers}+{_settings.DecoderLayers} layers, feed-forward {_settings.FeedForwardDimension}, {_settings.Queries} queries, {Options.NumClasses} classes, pre-norm {_settings.PreNorm}, learned positions {_settings.LearnedPositionEmbedding}");

    /// <summary>Loads the authors' state dict.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        if (source.ShapeOf("class_embed.weight") is { Length: 2 } shape && shape[0] != Options.NumClasses + 1)
            throw new InvalidDataException($"The checkpoint predicts {shape[0] - 1} classes and this model {Options.NumClasses}; "
                + $"build the model with NumClasses = {shape[0] - 1}.");
        EnsureDeferredShapesResolved();
        ((ResNet<T>)EnsureBackbone).LoadTorchWeights(source.WithPrefix("backbone.0.body."));
        _network.LoadTorchWeights(source);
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
        _network.Write(writer);
    }

    /// <inheritdoc />
    /// <remarks>DETR has no suppression of its own: it applies the threshold only when the options set one.</remarks>
    public override double EffectiveNmsThreshold(double requested) => Options.NmsThreshold is null ? 1.0 : requested;
}
