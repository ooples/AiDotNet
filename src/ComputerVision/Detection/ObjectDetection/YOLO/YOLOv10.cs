using System.IO;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;

/// <summary>
/// YOLOv10 object detector with NMS-free training and consistent dual assignments.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> YOLOv10 eliminates the need for Non-Maximum Suppression (NMS)
/// during inference by using consistent dual assignments during training. This makes
/// inference faster and simpler while maintaining accuracy.</para>
///
/// <para>Key features:
/// - NMS-free inference via consistent dual assignments
/// - One-to-one matching during inference (no duplicate predictions)
/// - One-to-many matching for auxiliary training
/// - Reduced post-processing latency
/// </para>
///
/// <para>Reference: Wang et al., "YOLOv10: Real-Time End-to-End Object Detection", 2024</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("YOLOv10: Real-Time End-to-End Object Detection",
    "https://arxiv.org/abs/2405.14458",
    Year = 2024,
    Authors = "Ao Wang, Hui Chen, Lihao Liu, Kai Chen, Zijia Lin, Jungong Han, Guiguang Ding")]
public partial class YOLOv10<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>
{
    private readonly YOLOv8Head<T> _head; // One-to-one head: the only head used at inference.
    private readonly YOLOv8Head<T> _auxHead; // One-to-many head: trained jointly, dropped at inference.
    private readonly AiDotNet.ComputerVision.Detection.Losses.TaskAlignedDetectionLoss<T> _detectionLoss;

    /// <summary>
    /// The paper's optimizer (Wang et al. 2024, training hyper-parameters in the appendix): SGD with momentum 0.937 at initial learning rate 0.01,
    /// with the reference trainer's gradient-norm clipping at 10. Its weight decay (0.0005) is not applied.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => YoloSgdMomentum(0.01, 0.937);

    [AiDotNet.Attributes.Scratch]
    private bool _auxHeadShapesResolved;
    private readonly int[] _strides;
    // Saved under the constructor parameter's name: a reopened result rebuilds the model from its constructor's arguments.
    [Newtonsoft.Json.JsonProperty("useNmsFree")]
    private readonly bool _useNmsFree;

    /// <inheritdoc/>
    public override string Name => $"YOLOv10-{Options.Size}";

    /// <summary>
    /// Creates a new YOLOv10 detector.
    /// </summary>
    /// <param name="options">Detection options.</param>
    /// <param name="useNmsFree">Whether to use NMS-free inference (default true).</param>
    public YOLOv10(ObjectDetectionOptions<T> options, bool useNmsFree = true) : base(options)
    {
        if (options.Backbone is { } backboneType && backboneType != BackboneType.CSPDarknet)
            throw new ArgumentException($"YOLOv10 is defined with its own CSP backbone and cannot be built on {backboneType}.", nameof(options));

        _useNmsFree = useNmsFree;
        // YOLOv10 builds on YOLOv8's architecture (Wang et al. 2024, section 3); its own contributions are
        // the NMS-free dual assignment below. It ran a YOLOv4/v5 CSPDarknet with a generic PANet.
        Backbone = new YOLOv8Backbone<T>(new YoloBackboneOptions { Size = options.Size });
        Neck = new YOLOv8Neck<T>(options.Size);

        // Main detection head (one-to-one assignment), reading each level at its own width.
        var neckChannels = Neck.LevelChannels.ToArray();
        _head = new YOLOv8Head<T>(neckChannels, options.NumClasses, depthwiseClassBranch: true);

        // One-to-many head (Wang et al. 2024, dual label assignments): it supplies the rich supervision
        // during training and is discarded at inference. It must exist whenever the model can be trained;
        // it used to be built only when training mode was already on at construction, which it never is.
        _auxHead = new YOLOv8Head<T>(neckChannels, options.NumClasses, depthwiseClassBranch: true);

        _strides = Backbone.Strides.ToArray();
        _detectionLoss = new AiDotNet.ComputerVision.Detection.Losses.TaskAlignedDetectionLoss<T>(options.NumClasses,
            _head.RegMax, options.TaskAlignedLoss ?? new AiDotNet.ComputerVision.Detection.Losses.TaskAlignedLossOptions());
    }

    /// <summary>
    /// One GPU's share of the authors' batch (THU-MIG/yolov10 README: <c>batch=256</c> on eight GPUs), because the model trains
    /// on one device. The paper names the eight GPUs but no batch (appendix, Table 14).
    /// </summary>
    private protected override int SampleBatchSize => 32;

    /// <summary>Trains both heads with YOLOv10's consistent dual assignments.</summary>
    /// <remarks>
    /// <para>
    /// The one-to-many head uses task-aligned top-k assignment and the one-to-one head uses top-1 selection,
    /// both with the same metric exponents (alpha 0.5, beta 6), so the one-to-one head is supervised
    /// consistently with the one-to-many head (Wang et al. 2024, Sec. 3.1). Each head is assigned from its own
    /// predictions and trained with BCE, CIoU and distribution focal loss (gains 7.5/0.5/1.5, Table 14); the
    /// two losses are summed. Override the settings with <see cref="ObjectDetectionOptions{T}.TaskAlignedLoss"/>.
    /// </para>
    /// <para>Inputs are model-ready NCHW tensors, as for Predict, and targets are normalized against that input size.</para>
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        YoloDetectionTraining.Validate(input, targets, Options.NumClasses, "YOLOv10");
        int height = input.Shape[2];
        int width = input.Shape[3];
        int levels = _strides.Length;
        TrainWithTargets(input, targets, ForwardTrainingHeads, (heads, batch) => Engine.TensorAdd(
            YoloDetectionTraining.HeadLoss(_detectionLoss, heads, 0, levels, _strides, height, width, batch, _detectionLoss.OneToOneTopK),
            YoloDetectionTraining.HeadLoss(_detectionLoss, heads, 2 * levels, levels, _strides, height, width, batch, _detectionLoss.TopK)));
    }

    /// <summary>
    /// Regresses both heads onto a raw output-shaped target and sums the two losses.
    /// </summary>
    /// <remarks>
    /// The base path fits only Predict's output, which is the one-to-one head, so the one-to-many head's
    /// registered weights never received a gradient. Both heads emit the same layout, and the paper supervises
    /// them jointly with summed losses (Wang et al. 2024, Sec. 3.1), as <see cref="TrainDetections"/> does.
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null) throw new ArgumentNullException(nameof(expectedOutput));
        TrainWithTargets(input, expectedOutput, ForwardTrainingHeads, (heads, target) =>
        {
            int half = heads.Count / 2;
            return Engine.TensorAdd(
                TensorModelTrainer<T>.MeanSquaredError(CvTensorOps<T>.ConcatenateOutputs(heads.GetRange(0, half)), target),
                TensorModelTrainer<T>.MeanSquaredError(CvTensorOps<T>.ConcatenateOutputs(heads.GetRange(half, half)), target));
        });
    }
    /// <summary>
    /// Runs the shared backbone and neck once and returns the one-to-one head's class and distribution levels,
    /// followed by the one-to-many head's.
    /// </summary>
    internal List<Tensor<T>> ForwardTrainingHeads(Tensor<T> input)
    {
        var neckFeatures = EnsureNeck.Forward(EnsureBackbone.ExtractFeatures(input));
        var (oneToOneClasses, oneToOneDistributions) = _head.Forward(neckFeatures);
        EnsureAuxHeadInitializedFromMainHead(neckFeatures);
        var (oneToManyClasses, oneToManyDistributions) = _auxHead.Forward(neckFeatures);
        var outputs = new List<Tensor<T>>();
        outputs.AddRange(oneToOneClasses);
        outputs.AddRange(oneToOneDistributions);
        outputs.AddRange(oneToManyClasses);
        outputs.AddRange(oneToManyDistributions);
        return outputs;
    }

    private void EnsureAuxHeadInitializedFromMainHead(List<Tensor<T>> neckFeatures)
    {
        if (_auxHeadShapesResolved) return;
        bool wasUnresolved = !_auxHead.HasAnyResolvedLayers;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            _ = _auxHead.Forward(neckFeatures);
            if (wasUnresolved)
            {
                // Wang et al. 2024, Sec. 3.1 (ultralytics v10Detect.__init__): initialize both heads with identical
                // values so one-to-many neck supervision reinforces rather than opposes the one-to-one head.
                _auxHead.CopyParametersInPlaceFrom(_head);
            }
        }
        _auxHeadShapesResolved = true;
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
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        // Backbone feature extraction
        var backboneFeatures = EnsureBackbone.ExtractFeatures(input);

        // Neck feature fusion
        var neckFeatures = EnsureNeck.Forward(backboneFeatures);

        // Main detection head
        var (clsOutputs, regOutputs) = _head.Forward(neckFeatures);

        // The one-to-many head runs only in training, but its lazily sized convolutions must exist
        // whenever the parameters are enumerated, saved or cloned. Size and harmonize them on the first forward.
        EnsureAuxHeadInitializedFromMainHead(neckFeatures);

        var outputs = new List<Tensor<T>>();
        outputs.AddRange(clsOutputs);
        outputs.AddRange(regOutputs);

        return outputs;
    }

    /// <inheritdoc/>
    protected override List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold)
    {
        int numLevels = outputs.Count / 2;
        var clsOutputs = outputs.Take(numLevels).ToList();
        var regOutputs = outputs.Skip(numLevels).ToList();

        var decoded = _head.DecodeOutputs(clsOutputs, regOutputs, _strides, imageHeight, imageWidth);

        float[] boxes = decoded[0].boxes;
        float[] scores = decoded[0].scores;
        int[] classIds = decoded[0].classIds;

        // Build detection list with confidence filtering
        var keptIndices = new List<int>();
        for (int i = 0; i < scores.Length; i++)
        {
            if (scores[i] >= confidenceThreshold)
            {
                keptIndices.Add(i);
            }
        }

        int keptCount = keptIndices.Count;
        var candidateDetections = new List<Detection<T>>(keptCount);
        if (keptCount > 0)
        {
            var values = new double[keptCount * 5];
            for (int k = 0; k < keptCount; k++)
            {
                int i = keptIndices[k];
                int dst = k * 5;
                int src = i * 4;
                values[dst] = boxes[src];
                values[dst + 1] = boxes[src + 1];
                values[dst + 2] = boxes[src + 2];
                values[dst + 3] = boxes[src + 3];
                values[dst + 4] = scores[i];
            }

            var converted = ConversionsHelper.FromDoubles<T>(values);
            for (int k = 0; k < keptCount; k++)
            {
                int i = keptIndices[k];
                int src = k * 5;
                var box = new BoundingBox<T>(
                    converted[src],
                    converted[src + 1],
                    converted[src + 2],
                    converted[src + 3]);

                int classId = classIds[i];
                candidateDetections.Add(new Detection<T>(
                    box,
                    classId,
                    converted[src + 4],
                    classId < ClassNames.Length ? ClassNames[classId] : null));
            }
        }

        List<Detection<T>> results;

        if (_useNmsFree)
        {
            // NMS-free: select top-K detections per class directly
            results = SelectGlobalTopK(candidateDetections, MaxDetections);
        }
        else
        {
            // Fall back to standard NMS
            results = ApplyNms(candidateDetections, nmsThreshold);
        }

        // Limit to max detections
        if (results.Count > MaxDetections)
        {
            return results.Take(MaxDetections).ToList();
        }

        return results;
    }

    /// <summary>
    /// NMS-free selection: the global top-<paramref name="maxTotal"/> candidates by score over every anchor and class,
    /// as YOLOv10's <c>v10postprocess</c> does. No per-class quota is applied, so a crowd of one class is not cut
    /// short by a few stray detections of other classes.
    /// </summary>
    internal List<Detection<T>> SelectGlobalTopK(List<Detection<T>> detections, int maxTotal)
    {
        if (detections.Count == 0 || maxTotal <= 0) return new List<Detection<T>>();

        // One conversion pass for every score, then a stable descending sort (ties keep anchor order).
        var scores = new Tensor<T>(detections.Select(d => d.Confidence).ToArray(), [detections.Count])
            .Cast<double>().ToArray();
        return Enumerable.Range(0, detections.Count)
            .OrderByDescending(i => scores[i])
            .Take(maxTotal)
            .Select(i => detections[i])
            .ToList();
    }

    /// <inheritdoc/>
    private protected override void SetHeadTrainingMode(bool training)
    {
        _head.SetTrainingMode(training);
        _auxHead.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount()
    {
        return _head.GetParameterCount() + _auxHead.GetParameterCount();
    }

    /// <inheritdoc/>
    public override Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        // A fresh instance sizes its shape-deferred head/neck weights on the probe first, as Deserialize does,
        // so the values read below land in the layers the first prediction uses.
        EnsureDeferredShapesResolved();

        using var stream = File.OpenRead(pathOrUrl);
        using var reader = new BinaryReader(stream);

        // Read and verify magic number and version
        int magic = reader.ReadInt32();
        if (magic != 0x594F4C4F) // "YOLO" in ASCII
        {
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        }

        int version = reader.ReadInt32();
        if (version != 3)
        {
            throw new InvalidDataException($"Unsupported weight file version: {version}. Version 1 files use the pre-YOLOv8Backbone (CSPDarknet/PANet) layout, which cannot be read as the current one; re-save or re-export the weights with this version.");
        }

        // Read model configuration
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("YOLOv10"))
        {
            throw new InvalidDataException($"Weight file is for {modelName}, not YOLOv10.");
        }

        // Read backbone parameters
        EnsureBackbone.ReadParameters(reader);

        // Read neck parameters
        EnsureNeck.ReadParameters(reader);

        // Read head parameters
        _head.ReadParameters(reader);

        // Read auxiliary head parameters if present
        bool hasAuxHead = reader.ReadBoolean();
        if (hasAuxHead)
        {
            _auxHead.ReadParameters(reader);
            _auxHeadShapesResolved = true;
        }

        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        // Write magic number and version for identification
        writer.Write(0x594F4C4F); // "YOLO" in ASCII
        writer.Write(3); // Version 3: the ultralytics Detect head (Conv+BN+SiLU branches); version 2 stored a bias-only 256-wide head

        // Write model configuration
        writer.Write(Name);

        // Write backbone parameters
        EnsureBackbone.WriteParameters(writer);

        // Write neck parameters
        EnsureNeck.WriteParameters(writer);

        // Write head parameters
        _head.WriteParameters(writer);

        // Write auxiliary head parameters if present
        writer.Write(true);
        _auxHead.WriteParameters(writer);
    }

    /// <inheritdoc />
    /// <remarks>
    /// In NMS-free mode (the default) the one-to-one head is trained to emit one box per object and
    /// detections are selected top-K per class with no suppression at all - an IoU threshold of 1,
    /// whatever the caller requests. With <c>useNmsFree: false</c> the requested threshold applies.
    /// </remarks>
    public override double EffectiveNmsThreshold(double requested) => _useNmsFree ? 1.0 : requested;
}
