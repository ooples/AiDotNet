using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Augmentation.Image;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.Necks;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Tensors;

namespace AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;

/// <summary>
/// SOLOv2 (Segmenting Objects by Locations v2) for instance segmentation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> SOLOv2 is an anchor-free, box-free instance segmentation
/// method. It directly predicts instance masks by location, dividing the image into a grid
/// and predicting masks for each cell. This eliminates the need for ROI operations.</para>
///
/// <para>Key features:
/// - Direct mask prediction without boxes
/// - Dynamic convolution for mask generation
/// - Grid-based location encoding
/// - More efficient than two-stage methods
/// </para>
///
/// <para>Reference: Wang et al., "SOLOv2: Dynamic and Fast Instance Segmentation", NeurIPS 2020</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Segmentation)]
[ModelTask(ModelTask.Detection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SOLOv2: Dynamic and Fast Instance Segmentation", "https://arxiv.org/abs/2003.10152", Year = 2020, Authors = "Wang et al.")]
public partial class SOLOv2<T> : InstanceSegmenterBase<T>
{
    private readonly ResNet<T> _backbone;
    private readonly FPN<T> _fpn;
    private readonly Conv2D<T> _categoryHead;
    private readonly Conv2D<T> _kernelHead;
    private readonly Conv2D<T> _maskBranch;
    private readonly int[] _gridSizes;
    private readonly int _kernelDim;

    /// <inheritdoc/>
    public override string Name => "SOLOv2";

    /// <summary>
    /// Creates a new SOLOv2 model.
    /// </summary>
    public SOLOv2(InstanceSegmentationOptions<T> options) : base(options)
    {
        _gridSizes = new[] { 40, 36, 24, 16, 12 }; // Multi-scale grids
        _kernelDim = 256; // Dynamic kernel dimension

        // Backbone
        _backbone = new ResNet<T>(options: new ResNetBackboneOptions { Variant = ResNetVariant.ResNet50 });

        // FPN
        _fpn = new FPN<T>(new[] { 256, 512, 1024, 2048 }, 256);

        // Category prediction head
        _categoryHead = new Conv2D<T>(256, options.NumClasses, kernelSize: 3, padding: 1);

        // Kernel prediction head (predicts dynamic conv weights)
        _kernelHead = new Conv2D<T>(256, _kernelDim, kernelSize: 3, padding: 1);

        // Mask feature branch
        _maskBranch = new Conv2D<T>(256, _kernelDim, kernelSize: 3, padding: 1);
    }

    private protected override void SetTrainingModeCore(bool training)
    {
        base.SetTrainingModeCore(training);
        _backbone.SetTrainingMode(training);
        _fpn.SetTrainingMode(training);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Heads, in order: the mask features from P2, then each pyramid level's category predictions,
    /// then each level's kernel predictions.
    /// </remarks>
    protected override List<Tensor<T>> Forward(Tensor<T> input)
    {
        var fpnFeatures = _fpn.Forward(_backbone.ExtractFeatures(input));
        var heads = new List<Tensor<T>> { _maskBranch.Forward(fpnFeatures[0]) };
        heads.AddRange(fpnFeatures.Select((level, i) => _categoryHead.Forward(ToGrid(level, i))));
        heads.AddRange(fpnFeatures.Select((level, i) => _kernelHead.Forward(ToGrid(level, i))));
        return heads;
    }

    /// <inheritdoc/>
    public override InstanceSegmentationResult<T> Segment(Tensor<T> image)
    {
        var startTime = DateTime.UtcNow;

        int imageHeight = image.Shape[2];
        int imageWidth = image.Shape[3];

        // Extract backbone features
        var backboneFeatures = _backbone.ExtractFeatures(image);

        // Apply FPN
        var fpnFeatures = _fpn.Forward(backboneFeatures);

        // Generate mask features from P2 (highest resolution)
        var maskFeatures = _maskBranch.Forward(fpnFeatures[0]);
        int maskH = maskFeatures.Shape[2];
        int maskW = maskFeatures.Shape[3];

        var instances = new List<InstanceMask<T>>();

        // Process each FPN level
        for (int levelIdx = 0; levelIdx < fpnFeatures.Count; levelIdx++)
        {
            // Categories and kernels are predicted on the level's S x S grid, not at the feature resolution.
            var levelFeatures = ToGrid(fpnFeatures[levelIdx], levelIdx);

            // Predict categories and kernels for this level
            var categoryPreds = _categoryHead.Forward(levelFeatures);
            var kernelPreds = _kernelHead.Forward(levelFeatures);

            int featH = categoryPreds.Shape[2];
            int featW = categoryPreds.Shape[3];
            var categoryProbs = Engine.Sigmoid(categoryPreds).Cast<double>().ToArray();
            int hw = featH * featW;
            double confThreshold = NumOps.ToDouble(Options.ConfidenceThreshold);

            // Process each grid cell
            for (int y = 0; y < featH; y++)
            {
                for (int x = 0; x < featW; x++)
                {
                    // Find best category
                    int bestClass = 0;
                    double bestScore = 0;
                    int spatialIdx = y * featW + x;

                    for (int c = 0; c < Options.NumClasses; c++)
                    {
                        double score = categoryProbs[c * hw + spatialIdx];
                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestClass = c;
                        }
                    }

                    if (bestScore < confThreshold)
                        continue;

                    // Extract kernel weights for this instance
                    var kernel = Engine.TensorSlice(kernelPreds, new[] { 0, 0, y, x }, new[] { 1, _kernelDim, 1, 1 });

                    // Generate mask using dynamic convolution
                    var mask = GenerateMask(maskFeatures, kernel, maskH, maskW);

                    // Resize mask to image size
                    var fullMask = ResizeMask(mask, imageHeight, imageWidth);

                    // Binarize
                    var binaryMask = BinarizeMask(fullMask, Options.MaskThreshold);

                    // Compute bounding box from mask
                    var box = ComputeBoundingBox(binaryMask);

                    if (box != null)
                    {
                        instances.Add(new InstanceMask<T>(box, binaryMask, bestClass, NumOps.FromDouble(bestScore)));
                    }
                }
            }
        }

        // Matrix NMS (SOLOv2 Sec. 4): overlapping masks have their scores decayed (gaussian, sigma 2) instead of being
        // deleted; scores under 0.05 are dropped and the rest cut to the detection limit. Hard mask NMS deleted every
        // mask overlapping a higher-scored one.
        instances = ApplyMatrixNMS(instances, sigma: 2.0, updateThreshold: 0.05, maxPerImage: Options.MaxDetections);

        return new InstanceSegmentationResult<T>
        {
            Instances = instances,
            InferenceTime = DateTime.UtcNow - startTime,
            ImageWidth = imageWidth,
            ImageHeight = imageHeight
        };
    }

    /// <summary>
    /// The level's features resized (bilinear, align_corners=False) to its S x S grid, S from {40, 36, 24, 16, 12}
    /// (Wang et al. 2020, Sec. 3): each grid cell predicts one instance's category and kernel.
    /// </summary>
    private Tensor<T> ToGrid(Tensor<T> levelFeatures, int levelIdx)
    {
        int gridSize = _gridSizes[Math.Min(levelIdx, _gridSizes.Length - 1)];
        return SpatialResampling.Resize(Engine, levelFeatures, gridSize, gridSize);
    }

    private Tensor<T> GenerateMask(Tensor<T> maskFeatures, Tensor<T> kernel, int height, int width)
    {
        // Dynamic convolution: convolve mask features with instance-specific kernel
        int channels = maskFeatures.Shape[1];
        var batch0 = maskFeatures.Shape[0] == 1
            ? maskFeatures
            : Engine.TensorSlice(maskFeatures, new[] { 0, 0, 0, 0 }, new[] { 1, channels, height, width });
        var flatFeat = Engine.Reshape(batch0.IsContiguous ? batch0 : batch0.Contiguous(), new[] { channels, height * width });
        var flatKernel = Engine.Reshape(kernel.IsContiguous ? kernel : kernel.Contiguous(), new[] { 1, channels });
        var linear = Engine.TensorMatMul(flatKernel, flatFeat);
        var activated = Engine.Sigmoid(linear);
        return Engine.Reshape(activated, new[] { height, width });
    }

    private BoundingBox<T>? ComputeBoundingBox(Tensor<T> mask)
    {
        int height = mask.Shape[0];
        int width = mask.Shape[1];

        double[] rowHasFg;
        double[] colHasFg;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var fg = Engine.TensorGreaterThan(mask, NumOps.FromDouble(0.5));
            var rowSum = Engine.ReduceSum(fg, new[] { 1 }, keepDims: false);
            var colSum = Engine.ReduceSum(fg, new[] { 0 }, keepDims: false);
            rowHasFg = ConversionsHelper.ToDoubles<T>((rowSum.IsContiguous ? rowSum : rowSum.Contiguous()).AsSpan());
            colHasFg = ConversionsHelper.ToDoubles<T>((colSum.IsContiguous ? colSum : colSum.Contiguous()).AsSpan());
        }

        int minY = -1, maxY = -1;
        for (int y = 0; y < height; y++)
        {
            if (rowHasFg[y] > 0.0)
            {
                if (minY < 0) minY = y;
                maxY = y;
            }
        }

        int minX = -1, maxX = -1;
        for (int x = 0; x < width; x++)
        {
            if (colHasFg[x] > 0.0)
            {
                if (minX < 0) minX = x;
                maxX = x;
            }
        }

        if (minX < 0 || minY < 0 || maxX <= minX || maxY <= minY)
            return null;

        return new BoundingBox<T>(
            NumOps.FromDouble(minX), NumOps.FromDouble(minY),
            NumOps.FromDouble(maxX + 1), NumOps.FromDouble(maxY + 1),
            BoundingBoxFormat.XYXY);
    }

    private static double Sigmoid(double x)
    {
        return 1.0 / (1.0 + Math.Exp(-x));
    }

    /// <inheritdoc/>
    public override long GetParameterCount()
    {
        return _backbone.GetParameterCount() +
               _fpn.GetParameterCount() +
               _categoryHead.GetParameterCount() +
               _kernelHead.GetParameterCount() +
               _maskBranch.GetParameterCount();
    }

    /// <inheritdoc/>
    public override async Task LoadWeightsAsync(string pathOrUrl, CancellationToken cancellationToken = default)
    {
        byte[] data;
        if (pathOrUrl.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
            pathOrUrl.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
        {
            using var download = AiDotNet.Helpers.SharedHttp.WithTimeout(AiDotNet.Helpers.SharedHttp.DefaultTimeout, cancellationToken);
            data = await SharedHttp.Downloads.GetByteArrayWithCancellationAsync(pathOrUrl, download.Token).ConfigureAwait(false);
        }
        else
        {
            // Use Task.Run for net471 compatibility (ReadAllBytesAsync not available)
            data = await Task.Run(() => File.ReadAllBytes(pathOrUrl), cancellationToken).ConfigureAwait(false);
        }

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream);

        // Read and verify header
        int magic = reader.ReadInt32();
        if (magic != 0x534F4C32) // "SOL2" in ASCII
        {
            throw new InvalidDataException($"Invalid SOLOv2 model file. Expected magic 0x534F4C32, got 0x{magic:X8}");
        }

        int version = reader.ReadInt32();
        if (version != 1)
        {
            throw new InvalidDataException($"Unsupported SOLOv2 model version: {version}");
        }

        string name = reader.ReadString();
        int kernelDim = reader.ReadInt32();

        if (name != Name)
        {
            throw new InvalidOperationException(
                $"SOLOv2 configuration mismatch. Expected name={Name}, got name={name}");
        }

        if (kernelDim != _kernelDim)
        {
            throw new InvalidOperationException(
                $"SOLOv2 configuration mismatch. Expected kernelDim={_kernelDim}, got {kernelDim}");
        }

        // Read component weights
        _backbone.ReadParameters(reader);
        _fpn.ReadParameters(reader);
        _categoryHead.ReadParameters(reader);
        _kernelHead.ReadParameters(reader);
        _maskBranch.ReadParameters(reader);
    }

    /// <inheritdoc/>
    public override void SaveWeights(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        // Write header
        writer.Write(0x534F4C32); // "SOL2" in ASCII
        writer.Write(1); // Version 1
        writer.Write(Name);
        writer.Write(_kernelDim);

        // Write component weights
        _backbone.WriteParameters(writer);
        _fpn.WriteParameters(writer);
        _categoryHead.WriteParameters(writer);
        _kernelHead.WriteParameters(writer);
        _maskBranch.WriteParameters(writer);
    }
}
