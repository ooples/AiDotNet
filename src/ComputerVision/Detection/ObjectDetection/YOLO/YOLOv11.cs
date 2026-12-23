using AiDotNet.Tensors.Engines;
using System.IO;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.ComputerVision.Detection.PostProcessing;
using AiDotNet.Extensions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;

/// <summary>
/// YOLOv11 object detector with enhanced feature extraction and attention mechanisms.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> YOLOv11 is the latest YOLO version with improved
/// feature extraction using attention mechanisms and more efficient architecture.
/// It builds upon YOLOv8-v10 innovations while adding new enhancements.</para>
///
/// <para>Key features:
/// - C3k2 blocks with attention for enhanced feature extraction
/// - Spatial Pyramid Pooling Fast (SPPF) with larger kernel
/// - Multi-head self-attention in neck
/// - Improved small object detection
/// </para>
///
/// <para>Reference: Ultralytics, "YOLOv11" 2024</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("YOLO11",
    "https://github.com/ultralytics/ultralytics",
    Year = 2024,
    Authors = "Glenn Jocher, Jing Qiu")]
public partial class YOLOv11<T> : ObjectDetectorBase<T>, IDetectionTrainingModel<T>
{
    private readonly AiDotNet.ComputerVision.Detection.Losses.TaskAlignedDetectionLoss<T> _detectionLoss;

    /// <summary>
    /// The published recipe (ultralytics default.yaml, YOLOv9's hyp.scratch-high.yaml, YOLOv10's appendix): Nesterov SGD at
    /// learning rate 0.01 with momentum 0.937, weight decay 0.0005 on the convolution kernels only and the gradient norm
    /// clipped at 10. The warm-up and the decay over epochs belong to a training schedule and are not applied to single steps.
    /// </summary>
    protected override AiDotNet.Interfaces.IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? CreateTrainingOptimizer()
        => new ReferenceSgdOptimizer<T>(this, 0.01, 0.937, 0.0005, nesterov: true, decayKernelsOnly: true, maxGradientNorm: 10.0);
    private readonly YOLOv8Head<T> _head;
    private readonly int[] _strides;


    /// <inheritdoc/>
    public override string Name => $"YOLOv11-{Options.Size}";

    /// <summary>
    /// Creates a new YOLOv11 detector.
    /// </summary>
    /// <param name="options">Detection options.</param>
    public YOLOv11(ObjectDetectionOptions<T> options) : base(options)
    {
        if (options.Backbone is { } backboneType && backboneType != BackboneType.CSPDarknet)
            throw new ArgumentException($"YOLOv11 is defined with its own CSP backbone and cannot be built on {backboneType}.", nameof(options));

        // YOLO11's own architecture (yolo11.yaml): C3k2 stages, SPPF and C2PSA attention in the backbone,
        // C3k2 in the PAN neck. This was the YOLOv4/v5 CSPDarknet with an SPPF and a generic attention
        // block bolted onto every neck output, neither of which is YOLO11's design.
        Backbone = new YOLOv11Backbone<T>(new YoloBackboneOptions { Size = options.Size });
        Neck = new YOLOv11Neck<T>(options.Size);
        _head = new YOLOv8Head<T>(Neck.LevelChannels.ToArray(), options.NumClasses, depthwiseClassBranch: true);

        _strides = Backbone.Strides.ToArray();
        _detectionLoss = new AiDotNet.ComputerVision.Detection.Losses.TaskAlignedDetectionLoss<T>(options.NumClasses,
            _head.RegMax, options.TaskAlignedLoss ?? new AiDotNet.ComputerVision.Detection.Losses.TaskAlignedLossOptions());
    }

    /// <summary>Trains the head with task-aligned assignment, BCE classification, CIoU and distribution focal loss.</summary>
    /// <remarks>
    /// Uses the YOLOv8-family objective (alpha 0.5, beta 6, top-10; box/class/DFL gains 7.5/0.5/1.5); override it
    /// with <see cref="ObjectDetectionOptions{T}.TaskAlignedLoss"/>. Inputs are model-ready NCHW tensors, as for
    /// Predict, and targets are normalized against that input size.
    /// </remarks>
    public void TrainDetections(Tensor<T> input, DetectionTrainingBatch<T> targets)
    {
        YoloDetectionTraining.Validate(input, targets, Options.NumClasses, "YOLOv11");
        int height = input.Shape[2];
        int width = input.Shape[3];
        TrainWithTargets(input, targets, (heads, batch) => YoloDetectionTraining.HeadLoss(
            _detectionLoss, heads, 0, _strides.Length, _strides, height, width, batch, _detectionLoss.TopK));
    }

    /// <inheritdoc/>
    public override DetectionResult<T> Detect(Tensor<T> image, double confidenceThreshold, double nmsThreshold)
    {
        var startTime = DateTime.UtcNow;

        int originalHeight = image.Shape[2];
        int originalWidth = image.Shape[3];

        var input = Preprocess(image);
        var detections = Options.UseMultiScale
            ? SuppressAndMap(YoloDetections.MultiScale(input, Forward, _strides, confidenceThreshold, ClassNames),
                originalWidth, originalHeight, nmsThreshold)
            : PostProcess(Forward(input), originalWidth, originalHeight, confidenceThreshold, nmsThreshold);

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

        // Neck feature fusion, then the decoupled head.
        var (clsOutputs, regOutputs) = _head.Forward(EnsureNeck.Forward(backboneFeatures));

        var outputs = new List<Tensor<T>>();
        outputs.AddRange(clsOutputs);
        outputs.AddRange(regOutputs);

        return outputs;
    }

    /// <inheritdoc/>
    private protected override DetectorDefaults Published => DetectorDefaults.Yolo;

    /// <inheritdoc/>
    private protected override bool MapsBoxesThroughTransform => true;

    /// <inheritdoc/>
    private protected override bool SupportsMultiScale => true;

    /// <inheritdoc/>
    protected override List<Detection<T>> PostProcess(
        List<Tensor<T>> outputs,
        int imageWidth,
        int imageHeight,
        double confidenceThreshold,
        double nmsThreshold)
    {
        var candidates = YoloDetections.BestClassPerAnchor(outputs, _strides, confidenceThreshold, ClassNames);
        return SuppressAndMap(candidates, imageWidth, imageHeight, nmsThreshold);
    }

    /// <inheritdoc/>
    private protected override void SetHeadTrainingMode(bool training)
    {
        _head.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    protected override long GetHeadParameterCount()
    {
        return _head.GetParameterCount();

    }

    /// <inheritdoc/>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        RestartWeightAveraging();
        string path = await ResolveWeightsFileAsync(pathOrUrl, cancellationToken).ConfigureAwait(false);
        // A fresh instance sizes its shape-deferred head/neck weights on the probe first, as Deserialize does,
        // so the values read below land in the layers the first prediction uses.
        EnsureDeferredShapesResolved();
        if (DetectorCheckpoint.IsTorch(path))
        {
            YoloDetections.LoadCheckpoint(path, Name, LoadTorchWeights);
            return;
        }

        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);

        // Read and verify magic number and version
        int magic = reader.ReadInt32();
        if (magic != 0x594F4C4F) // "YOLO" in ASCII
        {
            throw new InvalidDataException("Invalid weight file format: incorrect magic number.");
        }

        int version = reader.ReadInt32();
        // Version 2: YOLO11's own backbone and neck; version 1 carried the old bolt-on SPPF and attention.
        if (version != 3)

        {
            throw new InvalidDataException($"Unsupported weight file version: {version}.");
        }

        // Read model configuration
        string modelName = reader.ReadString();
        if (!modelName.StartsWith("YOLOv11"))
        {
            throw new InvalidDataException($"Weight file is for {modelName}, not YOLOv11.");
        }

        // Read backbone parameters
        if (Backbone is null)
        {
            throw new InvalidOperationException("YOLOv11 backbone must be initialized before loading weights.");
        }
        Backbone.ReadParameters(reader);


        // Read neck parameters
        if (Neck is null)
        {
            throw new InvalidOperationException("YOLOv11 neck must be initialized before loading weights.");
        }
        Neck.ReadParameters(reader);


        // Read head parameters
        _head.ReadParameters(reader);
    }

    /// <summary>Loads an ultralytics state dict (yolo11n/s/m/l/x).</summary>
    internal void LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        EnsureDeferredShapesResolved();
        int last = ((YoloStagedBackboneBase<T>)EnsureBackbone).LoadTorchWeights(source);
        int head = ((YoloPanNeckBase<T>)EnsureNeck).LoadTorchWeights(source, last);
        _head.LoadTorchWeights(source, $"model.{head}");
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
    }
}
