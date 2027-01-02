using AiDotNet.Tensors.Engines;
using System.IO;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;

/// <summary>
/// Detection head used in YOLO family detectors.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The detection head takes features from the neck and
/// produces the final predictions: bounding box coordinates, objectness score, and
/// class probabilities for each grid cell and anchor.</para>
///
/// <para>Each output tensor has shape [batch, num_anchors * (5 + num_classes), height, width]
/// where 5 = (x, y, w, h, objectness).</para>
/// </remarks>
internal class YOLOHead<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _numClasses;
    private readonly int _numAnchors;
    private readonly List<Conv2D<T>> _convLayers;
    private readonly int[] _inputChannels;
    private readonly int _outputPerAnchor;
    private readonly double[][]? _anchors;

    /// <summary>
    /// The YOLOv3 COCO anchor priors in pixels (Redmon &amp; Farhadi 2018, Sec. 2.3), as (width, height) pairs for the
    /// stride-8, stride-16 and stride-32 levels.
    /// </summary>
    internal static readonly double[][] DefaultAnchors =
    {
        new[] { 10.0, 13, 16, 30, 33, 23 },
        new[] { 30.0, 61, 62, 45, 59, 119 },
        new[] { 116.0, 90, 156, 198, 373, 326 },
    };

    /// <summary>
    /// Creates a new YOLO detection head.
    /// </summary>
    /// <param name="inputChannels">Input channels for each feature level.</param>
    /// <param name="numClasses">Number of detection classes.</param>
    /// <param name="numAnchors">Number of anchors per grid cell.</param>
    /// <param name="anchors">
    /// Anchor priors in pixels per level, <c>2 * numAnchors</c> values (w0, h0, w1, h1, ...) each. Null uses the
    /// YOLOv3 COCO anchors when the head has 3 anchors on at most 3 levels; otherwise each prior is a square of the
    /// level's stride.
    /// </param>
    public YOLOHead(int[] inputChannels, int numClasses, int numAnchors = 3, double[][]? anchors = null)
    {
        if (anchors is not null)
        {
            if (anchors.Length < inputChannels.Length || anchors.Any(level => level is null || level.Length != 2 * numAnchors))
                throw new ArgumentException($"One array of {2 * numAnchors} anchor values per level is required.", nameof(anchors));
            _anchors = anchors;
        }
        else if (numAnchors == 3 && inputChannels.Length <= DefaultAnchors.Length)
        {
            _anchors = DefaultAnchors;
        }

        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _numClasses = numClasses;
        _numAnchors = numAnchors;
        _inputChannels = inputChannels;
        _outputPerAnchor = 5 + numClasses; // (x, y, w, h, obj) + classes

        _convLayers = new List<Conv2D<T>>();

        // Create output convolutions for each feature level
        int outputChannels = numAnchors * _outputPerAnchor;
        for (int i = 0; i < inputChannels.Length; i++)
        {
            _convLayers.Add(new Conv2D<T>(
                inChannels: inputChannels[i],
                outChannels: outputChannels,
                kernelSize: 1,
                stride: 1,
                padding: 0
            ));
        }
    }

    /// <summary>
    /// Forward pass through the detection head.
    /// </summary>
    /// <param name="features">Multi-scale features from the neck.</param>
    /// <returns>Raw detection outputs for each scale.</returns>
    public List<Tensor<T>> Forward(List<Tensor<T>> features)
    {
        if (features is null)
        {
            throw new ArgumentNullException(nameof(features));
        }

        if (features.Count > _convLayers.Count)
        {
            throw new ArgumentException(
                $"Feature count ({features.Count}) exceeds number of configured layers ({_convLayers.Count}). " +
                $"YOLOHead was initialized with inputChannels for {_inputChannels.Length} levels.",
                nameof(features));
        }

        if (features.Count == 0)
        {
            return new List<Tensor<T>>();
        }

        var outputs = new List<Tensor<T>>();

        for (int i = 0; i < features.Count; i++)
        {
            var output = _convLayers[i].Forward(features[i]);
            outputs.Add(output);
        }

        return outputs;
    }

    /// <summary>
    /// Decodes raw network outputs into detection boxes and scores.
    /// </summary>
    /// <param name="outputs">Raw outputs from Forward pass.</param>
    /// <param name="strides">Stride for each feature level.</param>
    /// <param name="imageHeight">Original image height.</param>
    /// <param name="imageWidth">Original image width.</param>
    /// <returns>Decoded detections (boxes, scores, class IDs).</returns>
    public List<(float[] boxes, float[] scores, int[] classIds)> DecodeOutputs(
        List<Tensor<T>> outputs,
        int[] strides,
        int imageHeight,
        int imageWidth)
    {
        if (outputs is null)
        {
            throw new ArgumentNullException(nameof(outputs));
        }

        if (strides is null)
        {
            throw new ArgumentNullException(nameof(strides));
        }

        if (outputs.Count == 0)
        {
            return new List<(float[] boxes, float[] scores, int[] classIds)>();
        }

        // Validate strides array length matches output count
        if (strides.Length < outputs.Count)
        {
            throw new ArgumentException(
                $"Strides array length ({strides.Length}) is less than outputs count ({outputs.Count}). " +
                $"Each feature level requires a corresponding stride value.",
                nameof(strides));
        }

        // Determine batch size from first output tensor
        int batchSize = outputs[0].Shape[0];

        // Initialize per-batch collections
        var batchBoxes = new List<float>[batchSize];
        var batchScores = new List<float>[batchSize];
        var batchClassIds = new List<int>[batchSize];
        for (int bi = 0; bi < batchSize; bi++)
        {
            batchBoxes[bi] = new List<float>();
            batchScores[bi] = new List<float>();
            batchClassIds[bi] = new List<int>();
        }


        for (int levelIdx = 0; levelIdx < outputs.Count; levelIdx++)
        {
            var output = outputs[levelIdx];
            int stride = strides[levelIdx];

            int batch = output.Shape[0];
            int channels = output.Shape[1];
            int featH = output.Shape[2];
            int featW = output.Shape[3];
            int spatialSize = featH * featW;
            int batchStride = channels * spatialSize;
            double[] outData = ConversionsHelper.ToDoubles<T>((output.IsContiguous ? output : output.Contiguous()).AsSpan());
            double scaleX = imageWidth / ((double)featW * stride);
            double scaleY = imageHeight / ((double)featH * stride);

            for (int b = 0; b < batch; b++)
            {
                int bBase = b * batchStride;
                for (int h = 0; h < featH; h++)
                {
                    int hwOffset = h * featW;
                    for (int w = 0; w < featW; w++)
                    {
                        int cellOffset = bBase + hwOffset + w;
                        for (int a = 0; a < _numAnchors; a++)
                        {
                            int offset = a * _outputPerAnchor;

                            // Get box predictions
                            double tx = outData[cellOffset + (offset + 0) * spatialSize];
                            double ty = outData[cellOffset + (offset + 1) * spatialSize];
                            double tw = outData[cellOffset + (offset + 2) * spatialSize];
                            double th = outData[cellOffset + (offset + 3) * spatialSize];
                            double objScore = Sigmoid(outData[cellOffset + (offset + 4) * spatialSize]);

                            // Get class predictions
                            double maxClassScore = 0;
                            int maxClassId = 0;
                            for (int c = 0; c < _numClasses; c++)
                            {
                                double classScore = Sigmoid(outData[cellOffset + (offset + 5 + c) * spatialSize]);
                                if (classScore > maxClassScore)
                                {
                                    maxClassScore = classScore;
                                    maxClassId = c;
                                }
                            }

                            // Combined score
                            double score = objScore * maxClassScore;

                            // Decode box coordinates
                            double cx = (Sigmoid(tx) + w) * stride;
                            double cy = (Sigmoid(ty) + h) * stride;
                            // Clamp exponential inputs to prevent overflow (exp(88) ≈ 1.65e38, near double.MaxValue)
                            // b_w = p_w * exp(t_w) (YOLOv3, Sec. 2.1) with this anchor's prior p_w, p_h.
                            double priorW = _anchors is null ? stride : _anchors[levelIdx][2 * a];
                            double priorH = _anchors is null ? stride : _anchors[levelIdx][2 * a + 1];
                            double bw = Math.Exp(MathHelper.Clamp(tw, -88.0, 88.0)) * priorW;
                            double bh = Math.Exp(MathHelper.Clamp(th, -88.0, 88.0)) * priorH;

                            // Convert to xyxy format
                            // Map from the network-input frame to the source image before clipping.
                            float x1 = (float)Math.Max(0, (cx - bw / 2) * scaleX);
                            float y1 = (float)Math.Max(0, (cy - bh / 2) * scaleY);
                            float x2 = (float)Math.Min(imageWidth, (cx + bw / 2) * scaleX);
                            float y2 = (float)Math.Min(imageHeight, (cy + bh / 2) * scaleY);
                            if (x2 <= x1 || y2 <= y1)
                            {
                                continue;
                            }

                            // Add to this batch's collections
                            batchBoxes[b].AddRange(new[] { x1, y1, x2, y2 });
                            batchScores[b].Add((float)score);
                            batchClassIds[b].Add(maxClassId);
                        }
                    }
                }
            }
        }

        // Return one result per batch item
        var results = new List<(float[] boxes, float[] scores, int[] classIds)>();
        for (int b = 0; b < batchSize; b++)
        {
            results.Add((batchBoxes[b].ToArray(), batchScores[b].ToArray(), batchClassIds[b].ToArray()));
        }
        return results;
    }

    /// <summary>
    /// Gets the total parameter count for the head.
    /// </summary>
    public long GetParameterCount()
    {
        long count = 0;
        for (int i = 0; i < _inputChannels.Length; i++)
        {
            int outputChannels = _numAnchors * _outputPerAnchor;
            count += _inputChannels[i] * outputChannels + outputChannels; // 1x1 conv + bias
        }
        return count;
    }

    /// <summary>
    /// Writes the head parameters to a binary stream.
    /// </summary>
    public void WriteParameters(BinaryWriter writer)
    {
        // Write configuration for verification
        writer.Write(_numClasses);
        writer.Write(_numAnchors);
        writer.Write(_inputChannels.Length);
        foreach (int ic in _inputChannels)
        {
            writer.Write(ic);
        }

        // Write conv layer parameters
        writer.Write(_convLayers.Count);
        foreach (var conv in _convLayers)
        {
            conv.WriteParameters(writer);
        }
    }

    /// <summary>
    /// Reads the head parameters from a binary stream.
    /// </summary>
    public void ReadParameters(BinaryReader reader)
    {
        // Read and verify configuration
        int numClasses = reader.ReadInt32();
        int numAnchors = reader.ReadInt32();
        int numChannels = reader.ReadInt32();

        if (numClasses != _numClasses)
        {
            throw new InvalidOperationException($"YOLOHead numClasses mismatch: expected {_numClasses}, got {numClasses}.");
        }

        if (numAnchors != _numAnchors)
        {
            throw new InvalidOperationException($"YOLOHead numAnchors mismatch: expected {_numAnchors}, got {numAnchors}.");
        }

        if (numChannels != _inputChannels.Length)
        {
            throw new InvalidOperationException($"YOLOHead inputChannels length mismatch: expected {_inputChannels.Length}, got {numChannels}.");
        }

        for (int i = 0; i < numChannels; i++)
        {
            int ic = reader.ReadInt32();
            if (ic != _inputChannels[i])
            {
                throw new InvalidOperationException($"YOLOHead inputChannels[{i}] mismatch: expected {_inputChannels[i]}, got {ic}.");
            }
        }

        // Read conv layer parameters
        int convCount = reader.ReadInt32();
        if (convCount != _convLayers.Count)
        {
            throw new InvalidOperationException($"YOLOHead convLayers count mismatch: expected {_convLayers.Count}, got {convCount}.");
        }

        foreach (var conv in _convLayers)
        {
            conv.ReadParameters(reader);
        }
    }

    private static double Sigmoid(double x)
    {
        return 1.0 / (1.0 + Math.Exp(-x));
    }

    /// <inheritdoc />
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        foreach (var child in _convLayers) yield return child;
    }
}

/// <summary>
/// Anchor-free detection head used in YOLOv8+: the ultralytics <c>Detect</c> head.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Unlike earlier YOLO versions that use predefined anchor boxes,
/// YOLOv8+ uses an anchor-free approach where the network directly predicts box sizes
/// relative to each grid cell. This simplifies the architecture and often improves accuracy.</para>
/// <para>
/// Per level with <c>x</c> input channels (ultralytics/nn/modules/head.py, <c>Detect.__init__</c>):
/// <c>cv2 = Conv(x, c2, 3), Conv(c2, c2, 3), Conv2d(c2, 4 * reg_max, 1)</c> for the box distribution and
/// <c>cv3 = Conv(x, c3, 3), Conv(c3, c3, 3), Conv2d(c3, nc, 1)</c> for the classes, where Conv is a bias-free
/// convolution, batch norm and SiLU, <c>c2 = max(16, ch[0] / 4, 4 * reg_max)</c> and
/// <c>c3 = max(ch[0], min(nc, 100))</c>. YOLOv10 and YOLO11 build the class branch from depthwise pairs instead:
/// <c>DWConv(x, x, 3), Conv(x, c3, 1), DWConv(c3, c3, 3), Conv(c3, c3, 1), Conv2d(c3, nc, 1)</c>.
/// </para>
/// </remarks>
internal class YOLOv8Head<T> : CvParameterModule<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly int _numClasses;
    private readonly int _regMax;
    private readonly bool _depthwiseClassBranch;
    private readonly int _boxChannels;
    private readonly int _classChannels;
    private readonly List<List<YoloConv<T>>> _clsConvs;
    private readonly List<List<YoloConv<T>>> _regConvs;
    private readonly List<Conv2D<T>> _clsHeads;
    private readonly List<Conv2D<T>> _regHeads;
    private readonly int[] _inputChannels;

    /// <summary>Distribution bins predicted per box side.</summary>
    internal int RegMax => _regMax;

    internal bool HasAnyResolvedLayers =>
        _clsConvs.Any(level => level.Any(c => c.IsShapeResolved))
        || _clsHeads.Any(c => c.Layer.IsShapeResolved)
        || _regConvs.Any(level => level.Any(c => c.IsShapeResolved))
        || _regHeads.Any(c => c.Layer.IsShapeResolved);

    /// <summary>
    /// Harmonizes a freshly resolved dual head with <paramref name="source"/> in place (Wang et al. 2024, Sec. 3.1:
    /// <c>one2one_cv2 = deepcopy(cv2)</c>, <c>one2one_cv3 = deepcopy(cv3)</c>).
    /// </summary>
    internal void CopyParametersInPlaceFrom(YOLOv8Head<T> source)
    {
        for (int i = 0; i < _clsConvs.Count; i++)
        {
            for (int j = 0; j < _clsConvs[i].Count; j++)
                _clsConvs[i][j].SetParameters(source._clsConvs[i][j].GetParameters());
            _clsHeads[i].SetParameters(source._clsHeads[i].GetParameters());
        }
        for (int i = 0; i < _regConvs.Count; i++)
        {
            for (int j = 0; j < _regConvs[i].Count; j++)
                _regConvs[i][j].SetParameters(source._regConvs[i][j].GetParameters());
            _regHeads[i].SetParameters(source._regHeads[i].GetParameters());
        }
    }

    /// <summary>
    /// Creates a new YOLOv8 anchor-free detection head.
    /// </summary>
    /// <param name="inputChannels">Input channels for each feature level.</param>
    /// <param name="numClasses">Number of detection classes.</param>
    /// <param name="regMax">Maximum value for regression distribution (default 16).</param>
    /// <param name="strides">Stride of each level (default 8, 16, 32, ...).</param>
    /// <param name="depthwiseClassBranch">
    /// True for the YOLOv10 / YOLO11 class branch built from depthwise pairs; false for the YOLOv8 / YOLOv9 one.
    /// </param>
    public YOLOv8Head(int[] inputChannels, int numClasses, int regMax = 16, int[]? strides = null,
        bool depthwiseClassBranch = false)
    {
        if (inputChannels is null || inputChannels.Length == 0)
            throw new ArgumentException("At least one feature level is required.", nameof(inputChannels));
        // P3-P5 at strides 8, 16, 32 unless stated: the levels every YOLO in this library feeds the head.
        strides ??= Enumerable.Range(0, inputChannels.Length).Select(level => 8 << level).ToArray();
        if (strides.Length != inputChannels.Length)
            throw new ArgumentException(
                $"One stride per feature level is required: {inputChannels.Length} levels, {strides.Length} strides.",
                nameof(strides));
        _numOps = Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        _numClasses = numClasses;
        _regMax = regMax;
        _inputChannels = inputChannels;
        _depthwiseClassBranch = depthwiseClassBranch;
        _boxChannels = Math.Max(Math.Max(16, inputChannels[0] / 4), 4 * regMax);
        _classChannels = Math.Max(inputChannels[0], Math.Min(numClasses, 100));

        _clsConvs = new List<List<YoloConv<T>>>();
        _regConvs = new List<List<YoloConv<T>>>();
        _clsHeads = new List<Conv2D<T>>();
        _regHeads = new List<Conv2D<T>>();

        for (int i = 0; i < inputChannels.Length; i++)
        {
            int x = inputChannels[i];

            // Classification branch (cv3)
            _clsConvs.Add(depthwiseClassBranch
                ? new List<YoloConv<T>>
                {
                    new YoloConv<T>(x, kernelSize: 3, groups: x),
                    new YoloConv<T>(_classChannels, kernelSize: 1),
                    new YoloConv<T>(_classChannels, kernelSize: 3, groups: _classChannels),
                    new YoloConv<T>(_classChannels, kernelSize: 1),
                }
                : new List<YoloConv<T>>
                {
                    new YoloConv<T>(_classChannels, kernelSize: 3),
                    new YoloConv<T>(_classChannels, kernelSize: 3),
                });
            _clsHeads.Add(new Conv2D<T>(_classChannels, numClasses, kernelSize: 1));

            // Regression branch (cv2): a distribution over regMax values for each of the 4 box sides
            _regConvs.Add(new List<YoloConv<T>>
            {
                new YoloConv<T>(_boxChannels, kernelSize: 3),
                new YoloConv<T>(_boxChannels, kernelSize: 3),
            });
            _regHeads.Add(new Conv2D<T>(_boxChannels, 4 * regMax, kernelSize: 1));

            // Detect.bias_init (ultralytics/nn/modules/head.py; YOLOv9's DDetect is the same): box bias 1.0, class
            // bias log(5 / nc / (640 / s)^2), the prior of ~5 objects per 640-pixel image spread over the level's
            // cells. Without it every class score starts near 0.5, the background BCE over every anchor swamps the
            // few positives, and training drives all scores to zero before the boxes have learned to overlap their
            // objects: on one 64x64 image of two objects, YOLOv8/9/10/11 trained to a near-zero loss at mAP 0 (#2170).
            _regHeads[i].InitializeBias(1.0);
            _clsHeads[i].InitializeBias(Math.Log(5.0 / numClasses / Math.Pow(640.0 / strides[i], 2)));
        }

        SetTrainingMode(false);
    }

    /// <summary>Switches the batch norms of every Conv block between batch and running statistics.</summary>
    internal void SetTrainingMode(bool training)
    {
        foreach (var conv in _clsConvs.SelectMany(level => level)) conv.SetTrainingMode(training);
        foreach (var conv in _regConvs.SelectMany(level => level)) conv.SetTrainingMode(training);
    }

    /// <summary>
    /// Forward pass through the detection head.
    /// </summary>
    /// <param name="features">Multi-scale features from the neck.</param>
    /// <returns>Classification and regression outputs for each scale.</returns>
    public (List<Tensor<T>> clsOutputs, List<Tensor<T>> regOutputs) Forward(List<Tensor<T>> features)
    {
        if (features is null)
        {
            throw new ArgumentNullException(nameof(features));
        }

        if (features.Count > _clsConvs.Count)
        {
            throw new ArgumentException(
                $"Feature count ({features.Count}) exceeds number of configured layers ({_clsConvs.Count}). " +
                $"YOLOv8Head was initialized with inputChannels for {_inputChannels.Length} levels.",
                nameof(features));
        }

        if (features.Count == 0)
        {
            return (new List<Tensor<T>>(), new List<Tensor<T>>());
        }

        var clsOutputs = new List<Tensor<T>>();
        var regOutputs = new List<Tensor<T>>();

        for (int i = 0; i < features.Count; i++)
        {
            // Classification branch
            var clsFeat = features[i];
            foreach (var conv in _clsConvs[i]) clsFeat = conv.Forward(clsFeat);
            clsOutputs.Add(_clsHeads[i].Forward(clsFeat));

            // Regression branch
            var regFeat = features[i];
            foreach (var conv in _regConvs[i]) regFeat = conv.Forward(regFeat);
            regOutputs.Add(_regHeads[i].Forward(regFeat));
        }

        return (clsOutputs, regOutputs);
    }

    /// <summary>
    /// Decodes outputs into detection boxes and scores.
    /// </summary>
    public List<(float[] boxes, float[] scores, int[] classIds)> DecodeOutputs(
        List<Tensor<T>> clsOutputs,
        List<Tensor<T>> regOutputs,
        int[] strides,
        int imageHeight,
        int imageWidth)
    {
        if (clsOutputs is null)
        {
            throw new ArgumentNullException(nameof(clsOutputs));
        }

        if (regOutputs is null)
        {
            throw new ArgumentNullException(nameof(regOutputs));
        }

        if (strides is null)
        {
            throw new ArgumentNullException(nameof(strides));
        }

        if (clsOutputs.Count == 0)
        {
            return new List<(float[] boxes, float[] scores, int[] classIds)>();
        }

        // Validate that classification and regression outputs have matching count
        if (clsOutputs.Count != regOutputs.Count)
        {
            throw new ArgumentException(
                $"Classification outputs count ({clsOutputs.Count}) must match " +
                $"regression outputs count ({regOutputs.Count}).",
                nameof(regOutputs));
        }

        // Validate strides array length matches output count
        if (strides.Length < clsOutputs.Count)
        {
            throw new ArgumentException(
                $"Strides array length ({strides.Length}) is less than outputs count ({clsOutputs.Count}). " +
                $"Each feature level requires a corresponding stride value.",
                nameof(strides));
        }

        // Determine batch size from first output tensor
        int batchSize = clsOutputs[0].Shape[0];

        // Initialize per-batch collections
        var batchBoxes = new List<float>[batchSize];
        var batchScores = new List<float>[batchSize];
        var batchClassIds = new List<int>[batchSize];
        for (int bi = 0; bi < batchSize; bi++)
        {
            batchBoxes[bi] = new List<float>();
            batchScores[bi] = new List<float>();
            batchClassIds[bi] = new List<int>();
        }


        for (int levelIdx = 0; levelIdx < clsOutputs.Count; levelIdx++)
        {
            var clsOutput = clsOutputs[levelIdx];
            var regOutput = regOutputs[levelIdx];
            int stride = strides[levelIdx];

            int batch = clsOutput.Shape[0];
            int clsChannels = clsOutput.Shape[1];
            int regChannels = regOutput.Shape[1];
            int featH = clsOutput.Shape[2];
            int featW = clsOutput.Shape[3];
            int spatialSize = featH * featW;
            int clsBatchStride = clsChannels * spatialSize;
            int regBatchStride = regChannels * spatialSize;
            double[] clsData = ConversionsHelper.ToDoubles<T>((clsOutput.IsContiguous ? clsOutput : clsOutput.Contiguous()).AsSpan());
            double[] regData = ConversionsHelper.ToDoubles<T>((regOutput.IsContiguous ? regOutput : regOutput.Contiguous()).AsSpan());
            double scaleX = imageWidth / ((double)featW * stride);
            double scaleY = imageHeight / ((double)featH * stride);

            for (int b = 0; b < batch; b++)
            {
                int clsBBase = b * clsBatchStride;
                int regBBase = b * regBatchStride;
                for (int h = 0; h < featH; h++)
                {
                    int hwOffset = h * featW;
                    for (int w = 0; w < featW; w++)
                    {
                        int clsCell = clsBBase + hwOffset + w;
                        int regCell = regBBase + hwOffset + w;

                        // Get max class score
                        double maxScore = 0;
                        int maxClassId = 0;
                        for (int c = 0; c < _numClasses; c++)
                        {
                            double score = Sigmoid(clsData[clsCell + c * spatialSize]);
                            if (score > maxScore)
                            {
                                maxScore = score;
                                maxClassId = c;
                            }
                        }

                        // Decode box using DFL (Distribution Focal Loss) approach
                        // Each side of the box has regMax distribution values
                        double left = DecodeDistribution(regData, regCell, 0, spatialSize);
                        double top = DecodeDistribution(regData, regCell, 1, spatialSize);
                        double right = DecodeDistribution(regData, regCell, 2, spatialSize);
                        double bottom = DecodeDistribution(regData, regCell, 3, spatialSize);

                        // Convert to xyxy format
                        double cx = (w + 0.5) * stride;
                        double cy = (h + 0.5) * stride;

                        // Decoded in network-input coordinates (the feature grid times its stride);
                        // map to the source image before clipping, or a source image smaller than the
                        // input size yields inverted boxes.
                        float x1 = (float)Math.Max(0, (cx - left * stride) * scaleX);
                        float y1 = (float)Math.Max(0, (cy - top * stride) * scaleY);
                        float x2 = (float)Math.Min(imageWidth, (cx + right * stride) * scaleX);
                        float y2 = (float)Math.Min(imageHeight, (cy + bottom * stride) * scaleY);
                        if (x2 <= x1 || y2 <= y1)
                        {
                            continue; // Entirely outside the image once mapped.
                        }

                        // Add to this batch's collections
                        batchBoxes[b].AddRange(new[] { x1, y1, x2, y2 });
                        batchScores[b].Add((float)maxScore);
                        batchClassIds[b].Add(maxClassId);
                    }
                }
            }
        }

        // Return one result per batch item
        var results = new List<(float[] boxes, float[] scores, int[] classIds)>();
        for (int b = 0; b < batchSize; b++)
        {
            results.Add((batchBoxes[b].ToArray(), batchScores[b].ToArray(), batchClassIds[b].ToArray()));
        }
        return results;
    }

    private double DecodeDistribution(double[] regData, int regCell, int side, int spatialSize)
    {
        // Apply softmax over regMax values and compute weighted sum
        double[] probs = new double[_regMax];
        double maxVal = double.NegativeInfinity;
        int sideBase = regCell + side * _regMax * spatialSize;

        for (int i = 0; i < _regMax; i++)
        {
            double val = regData[sideBase + i * spatialSize];
            maxVal = Math.Max(maxVal, val);
        }

        double sumExp = 0;
        for (int i = 0; i < _regMax; i++)
        {
            double val = regData[sideBase + i * spatialSize];
            probs[i] = Math.Exp(val - maxVal);
            sumExp += probs[i];
        }

        // Weighted sum (expectation)
        double result = 0;
        for (int i = 0; i < _regMax; i++)
        {
            probs[i] /= sumExp;
            result += probs[i] * i;
        }

        return result;
    }

    /// <summary>
    /// Gets the total parameter count for the head.
    /// </summary>
    /// <remarks>Counts batch-norm scale and shift, as <c>sum(p.numel() for p in Detect.parameters())</c> does.</remarks>
    public long GetParameterCount()
    {
        long c2 = _boxChannels;
        long c3 = _classChannels;
        long count = 0;

        for (int i = 0; i < _inputChannels.Length; i++)
        {
            long x = _inputChannels[i];

            // cv2: Conv(x, c2, 3), Conv(c2, c2, 3), Conv2d(c2, 4 * reg_max, 1)
            count += 9 * x * c2 + 2 * c2;
            count += 9 * c2 * c2 + 2 * c2;
            count += c2 * (4L * _regMax) + 4L * _regMax;

            // cv3
            if (_depthwiseClassBranch)
            {
                count += 9 * x + 2 * x;           // DWConv(x, x, 3)
                count += x * c3 + 2 * c3;         // Conv(x, c3, 1)
                count += 9 * c3 + 2 * c3;         // DWConv(c3, c3, 3)
                count += c3 * c3 + 2 * c3;        // Conv(c3, c3, 1)
            }
            else
            {
                count += 9 * x * c3 + 2 * c3;     // Conv(x, c3, 3)
                count += 9 * c3 * c3 + 2 * c3;    // Conv(c3, c3, 3)
            }

            count += c3 * _numClasses + _numClasses; // Conv2d(c3, nc, 1)
        }

        return count;
    }

    /// <summary>
    /// Writes the head parameters to a binary stream.
    /// </summary>
    public void WriteParameters(BinaryWriter writer)
    {
        // Write configuration for verification
        writer.Write(_numClasses);
        writer.Write(_regMax);
        writer.Write(_inputChannels.Length);
        foreach (int ic in _inputChannels)
        {
            writer.Write(ic);
        }

        writer.Write(_depthwiseClassBranch);

        // Write classification branch parameters
        writer.Write(_clsConvs.Count);
        for (int i = 0; i < _clsConvs.Count; i++)
        {
            foreach (var conv in _clsConvs[i]) BackboneSerialization.WriteLayerParameters(writer, conv);
            _clsHeads[i].WriteParameters(writer);
        }

        // Write regression branch parameters
        writer.Write(_regConvs.Count);
        for (int i = 0; i < _regConvs.Count; i++)
        {
            foreach (var conv in _regConvs[i]) BackboneSerialization.WriteLayerParameters(writer, conv);
            _regHeads[i].WriteParameters(writer);
        }
    }

    /// <summary>
    /// Reads the head parameters from a binary stream.
    /// </summary>
    public void ReadParameters(BinaryReader reader)
    {
        // Read and verify configuration
        int numClasses = reader.ReadInt32();
        int regMax = reader.ReadInt32();
        int numChannels = reader.ReadInt32();

        if (numClasses != _numClasses)
        {
            throw new InvalidOperationException($"YOLOv8Head numClasses mismatch: expected {_numClasses}, got {numClasses}.");
        }

        if (regMax != _regMax)
        {
            throw new InvalidOperationException($"YOLOv8Head regMax mismatch: expected {_regMax}, got {regMax}.");
        }

        if (numChannels != _inputChannels.Length)
        {
            throw new InvalidOperationException($"YOLOv8Head inputChannels length mismatch: expected {_inputChannels.Length}, got {numChannels}.");
        }

        for (int i = 0; i < numChannels; i++)
        {
            int ic = reader.ReadInt32();
            if (ic != _inputChannels[i])
            {
                throw new InvalidOperationException($"YOLOv8Head inputChannels[{i}] mismatch: expected {_inputChannels[i]}, got {ic}.");
            }
        }

        bool depthwise = reader.ReadBoolean();
        if (depthwise != _depthwiseClassBranch)
        {
            throw new InvalidOperationException(
                $"YOLOv8Head class-branch mismatch: expected depthwise={_depthwiseClassBranch}, got {depthwise}.");
        }

        // Read classification branch parameters
        int clsCount = reader.ReadInt32();
        if (clsCount != _clsConvs.Count)
        {
            throw new InvalidOperationException($"YOLOv8Head clsConvs count mismatch: expected {_clsConvs.Count}, got {clsCount}.");
        }

        for (int i = 0; i < _clsConvs.Count; i++)
        {
            foreach (var conv in _clsConvs[i]) BackboneSerialization.ReadLayerParameters(reader, conv);
            _clsHeads[i].ReadParameters(reader);
        }

        // Read regression branch parameters
        int regCount = reader.ReadInt32();
        if (regCount != _regConvs.Count)
        {
            throw new InvalidOperationException($"YOLOv8Head regConvs count mismatch: expected {_regConvs.Count}, got {regCount}.");
        }

        for (int i = 0; i < _regConvs.Count; i++)
        {
            foreach (var conv in _regConvs[i]) BackboneSerialization.ReadLayerParameters(reader, conv);
            _regHeads[i].ReadParameters(reader);
        }
    }

    private static double Sigmoid(double x)
    {
        return 1.0 / (1.0 + Math.Exp(-x));
    }

    /// <inheritdoc />
    /// <remarks>
    /// Exposes every child layer of each Conv block, including its <see cref="AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer{T}"/>.
    /// BatchNorm registers <c>gamma</c>/<c>beta</c> as <see cref="AiDotNet.Models.Parameters.ParameterSlotRole.Trainable"/> and
    /// <c>running_mean</c>/<c>running_variance</c> as <see cref="AiDotNet.Models.Parameters.ParameterSlotRole.Buffer"/>, so the
    /// optimizer updates only the trainable parameters while <c>Serialize</c>/<c>Deserialize</c> and <c>DeepCopy</c> persist
    /// and restore the running statistics for exact inference parity after training.
    /// </remarks>
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren()
    {
        foreach (var block in _clsConvs.SelectMany(level => level).Concat(_regConvs.SelectMany(level => level)))
        {
            foreach (var child in block.Children())
            {
                yield return child;
            }
        }
        foreach (var child in _clsHeads) yield return child;
        foreach (var child in _regHeads) yield return child;
    }
}
