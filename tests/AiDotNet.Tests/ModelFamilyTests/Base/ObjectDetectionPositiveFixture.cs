using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Shared numerical pipeline fixture. Every result comes from the actual model forward with live
/// trainable weights, not a substituted forward or hand-built detection list. Controlled heads
/// establish decoder contracts; they do not claim learned object-recognition accuracy.
/// </summary>
internal static class ObjectDetectionPositiveFixture<T> where T : struct
{
    internal readonly struct ExpectedDetection
    {
        public ExpectedDetection(double score, double left, double top, double right, double bottom)
            => (Score, Left, Top, Right, Bottom) = (score, left, top, right, bottom);
        public double Score { get; }
        public double Left { get; }
        public double Top { get; }
        public double Right { get; }
        public double Bottom { get; }
    }

    private enum HeadProfile { Yolo, Detr, RtDetr, Dino, FasterRcnn, CascadeRcnn }

    internal static ObjectDetectionOptions<T> CreateOptions() => new()
    {
        InputSize = new[] { 64, 64 }, Size = ModelSize.Nano, NumClasses = 2
    };

    internal static void Verify(ObjectDetectorBase<T> detector)
    {
        var profile = ProfileOf(detector);
        VerifyOne(detector, profile, suppressionDisabled: detector is YOLOv10<T> or DINO<T> or RTDETR<T>);
        if (detector is YOLOv10<T>)
        {
            // YOLOv10 intentionally defaults to NMS-free. Test that public default separately
            // from its explicitly supported NMS mode; neither is a per-model scaffold edit.
            using var withSuppression = new YOLOv10<T>(CreateOptions(), useNmsFree: false);
            Assert.Equal(1.0, detector.EffectiveNmsThreshold(0.45));
            Assert.Equal(0.45, withSuppression.EffectiveNmsThreshold(0.45));
            VerifyOne(withSuppression, HeadProfile.Yolo, suppressionDisabled: false);
        }
    }

    private static HeadProfile ProfileOf(ObjectDetectorBase<T> detector) => detector switch
    {
        YOLOv8<T> or YOLOv9<T> or YOLOv10<T> or YOLOv11<T> => HeadProfile.Yolo,
        DETR<T> => HeadProfile.Detr,
        RTDETR<T> => HeadProfile.RtDetr,
        DINO<T> => HeadProfile.Dino,
        FasterRCNN<T> => HeadProfile.FasterRcnn,
        CascadeRCNN<T> => HeadProfile.CascadeRcnn,
        _ => throw new InvalidOperationException("This object detector needs an explicit typed positive-fixture oracle.")
    };

    private static void VerifyOne(ObjectDetectorBase<T> detector, HeadProfile profile, bool suppressionDisabled)
    {
        detector.SetTrainingMode(false);
        Assert.Equal(2, detector.NumClasses);
        // Only Faster R-CNN's published cap, 100, hides candidates in these profiles.
        Assert.True(detector.MaxDetections >= (profile == HeadProfile.FasterRcnn ? 100 : 300));
        var image = new Tensor<T>(new[] { 1, 3, 64, 64 });
        var normalized = new Tensor<T>(new[] { 1, 3, 64, 64 });
        for (int channel = 0; channel < 3; channel++)
            for (int y = 16; y < 48; y++)
                for (int x = 12; x < 52; x++)
                {
                    image[0, channel, y, x] = ToT(255);
                    normalized[0, channel, y, x] = ToT(1);
                }
        if (profile == HeadProfile.FasterRcnn)
        {
            // torchvision's detectors subtract ImageNet's mean and divide by its standard deviation.
            double[] mean = { 0.485, 0.456, 0.406 }, std = { 0.229, 0.224, 0.225 };
            for (int channel = 0; channel < 3; channel++)
                for (int y = 0; y < 64; y++)
                    for (int x = 0; x < 64; x++)
                        normalized[0, channel, y, x] = ToT((ToD(normalized[0, channel, y, x]) - mean[channel]) / std[channel]);
        }
        // Predict expects network input, whereas Detect normalizes [0,255] pixels. The two
        // tensors above represent exactly the same image at those respective public boundaries.
        detector.Predict(normalized);
        var trainable = detector.GetParameterStateChunks()
            .Where(chunk => chunk.Role == ParameterSlotRole.Trainable).ToArray();
        Assert.NotEmpty(trainable);
        Assert.All(trainable, chunk => Assert.True(chunk.IsWritableInPlace, chunk.StableId));
        foreach (var chunk in trainable) chunk.Tensor.Fill(ToT(0));
        ConfigureHead(detector, trainable, profile);

        var raw = detector.Predict(normalized);
        var expected = ExpectedCandidates(raw, profile);
        AssertCandidatePreconditions(expected);
        AssertMatches(detector.Detect(image, 0.05, 1.0), Capped(expected, detector));

        var suppressed = SuppressIndependently(expected, 0.45);
        Assert.Equal(profile switch { HeadProfile.FasterRcnn => 36, HeadProfile.CascadeRcnn => 39, _ => 1 }, suppressed.Count);
        Assert.True(suppressed.Count < expected.Count, "The controlled candidates must actually exercise NMS.");
        AssertMatches(detector.Detect(image, 0.05, 0.45), suppressionDisabled ? Capped(expected, detector) : suppressed);

        // Same live model and image: the threshold must reject these known scores, not merely
        // happen to produce fewer detections on another random initialization.
        Assert.All(expected, candidate => Assert.True(candidate.Score < 0.99));
        Assert.Empty(detector.Detect(image, 0.99, 0.45).Detections);
    }

    private static List<ExpectedDetection> Capped(List<ExpectedDetection> ordered, ObjectDetectorBase<T> detector)
        => ordered.Take(detector.MaxDetections).ToList();

    private static void ConfigureHead(ObjectDetectorBase<T> detector, ParameterChunk<T>[] trainable, HeadProfile profile)
    {
        if (profile == HeadProfile.Yolo)
        {
            // YOLOv10's one-to-many head is trained jointly but never runs at inference, so only the head
            // Predict and Detect decode (the one-to-one head) is configured.
            var biases = trainable.Where(chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 2
                && !chunk.StableId.Contains("::_auxHead/")).ToArray();
            Assert.Equal(3, biases.Length);
            double[] odds = { 1, 3, 7 };
            for (int level = 0; level < biases.Length; level++)
            {
                biases[level].Tensor[0] = ToT(Math.Log(odds[level]));
                biases[level].Tensor[1] = ToT(-10);
            }
            return;
        }
        if (profile == HeadProfile.Dino)
        {
            // Every weight is zero except: LayerNorm gammas (1), two content queries, the class head's
            // [0, 0] weight and bias, and the box MLP's last-layer bias D = (0, 0, 1, 1). Zero features and
            // zero attention make every decoder sub-layer LayerNorm(its input), so a query's hidden state is
            // 19 LayerNorms of its content row. Its box is its encoder proposal refined by D in each of the
            // six layers, then predicted with D once more (see ExpectedDino).
            var transformer = Assert.IsType<DINO<T>>(detector).GetTransformer();
            foreach (var gamma in transformer.LayerNormGammas()) gamma.Fill(ToT(1));
            var content = transformer.ContentQueries;
            foreach (var (row, column, value) in DinoContent) content[row, column] = ToT(value);
            transformer.ClassHead.Weight[0, 0] = ToT(1); // [input, output] storage.
            transformer.ClassHead.Bias[0] = ToT(ForegroundBias(profile));
            transformer.ClassHead.Bias[1] = ToT(-20);
            var boxBias = transformer.BoxHead.Layers[transformer.BoxHead.Layers.Count - 1].Bias;
            for (int c = 0; c < 4; c++) boxBias[c] = ToT(DinoBoxDelta[c]);
            return;
        }
        if (profile == HeadProfile.RtDetr)
        {
            // Every weight is zero except the levers below. RT-DETR's content queries are the (zero) encoder
            // features, so the per-query signal comes through the positional path of the LAST decoder layer
            // (see ExpectedRtdetr for the derivation).
            // - query_pos channel 0 = 4 w + cx + 0.04 cy of the query's reference box (the cy term breaks the tie
            //   between the two mirror-image candidates).
            // - Head 0 of the deformable cross-attention puts weight on level 2 as a steep function of it.
            // - Level 2's memory is 1 in channel 0 (decoder input-projection BN shift), the other levels 0.
            // - The output projection carries that sample to channel 0 and adds a constant 1 to channel 1, so
            //   the LayerNorms keep the magnitude.
            // - Every layer's box MLP adds D = (0, 0, 2, 2) in logit space.
            var decoder = Assert.IsType<RTDETR<T>>(detector).GetDecoder();
            foreach (var gamma in decoder.LayerNormGammas()) gamma.Fill(ToT(1));
            decoder.InputProjectionBetas().Last()[0] = ToT(1);
            decoder.QueryPosHead.Layers[0].Weight[2, 0] = ToT(4);
            decoder.QueryPosHead.Layers[0].Weight[0, 0] = ToT(1);
            decoder.QueryPosHead.Layers[0].Weight[1, 0] = ToT(RtdetrCyWeight);
            decoder.QueryPosHead.Layers[1].Weight[0, 0] = ToT(1);
            var cross = decoder.Layers[decoder.Layers.Count - 1].CrossAttention;
            cross.ValueWeight[0, 0] = ToT(1);
            for (int point = 0; point < 4; point++)
            {
                cross.AttentionWeight[0, 8 + point] = ToT(RtdetrAttentionScale); // head 0, level 2
                cross.AttentionBias[8 + point] = ToT(-RtdetrAttentionScale * RtdetrAttentionCenter);
            }
            cross.OutputWeight[0, 0] = ToT(1);
            cross.OutputBias[1] = ToT(1);
            var score = decoder.ScoreHeads[decoder.ScoreHeads.Count - 1];
            score.Weight[0, 0] = ToT(1);
            score.Bias[0] = ToT(RtdetrForegroundBias);
            score.Bias[1] = ToT(-20);
            foreach (var box in decoder.BoxHeads)
                for (int c = 0; c < 4; c++) box.Layers[box.Layers.Count - 1].Bias[c] = ToT(RtdetrBoxDelta[c]);
            return;
        }
        if (profile is HeadProfile.Detr)
        {
            const int hidden = 128;
            int queries = profile == HeadProfile.Detr ? 50 : 100;
            foreach (var chunk in trainable.Where(chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == hidden))
                chunk.Tensor.Fill(ToT(1));
            var embeddings = trainable.Where(chunk => HasMatrixShape(chunk.Tensor, queries, hidden)).ToArray();
            Assert.Single(embeddings);
            foreach (var embedding in embeddings)
            {
                // Two different zero-mean query directions survive the actual normalization
                // layers. Class logits differ; all-zero tied queries cannot prove ordering.
                embedding.Tensor[0, 0] = ToT(1);
                embedding.Tensor[0, 1] = ToT(1);
                embedding.Tensor[0, 2] = ToT(-1);
                embedding.Tensor[0, 3] = ToT(-1);
                embedding.Tensor[1, 0] = ToT(1);
                embedding.Tensor[1, 1] = ToT(-1);
            }
            int classes = ClassColumns(profile);
            var weights = Assert.Single(trainable, chunk => HasMatrixShape(chunk.Tensor, hidden, classes)).Tensor;
            weights[0, 0] = ToT(1); // Actual Dense storage is [input,output], not [output,input].
            var bias = Assert.Single(trainable, chunk => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == classes).Tensor;
            bias[0] = ToT(ForegroundBias(profile));
            bias[1] = ToT(-20);
            if (classes == 3) bias[2] = ToT(2); // DETR background is the last class.
            return;
        }

        int stageCount = profile == HeadProfile.CascadeRcnn ? 3 : 1;
        // Each classifier reads the second of its head's two 1024-wide fc layers (the FPN box head, for Faster R-CNN and
        // every Cascade R-CNN stage); both fc matrices take the [0, 0] route and the unit biases below.
        int headInput = FasterRCNN<T>.BoxHeadWidth;
        Assert.Equal(stageCount, trainable.Count(chunk => HasMatrixShape(chunk.Tensor, headInput, 3)));
        // Faster R-CNN's proposal head has three biases of its own, one logit per anchor; they stay zero.
        bool IsClassBias(ParameterChunk<T> chunk)
            => chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 3 && !chunk.StableId.Contains("::_rpn");
        Assert.Equal(stageCount, trainable.Count(IsClassBias));
        foreach (var chunk in trainable)
        {
            var tensor = chunk.Tensor;
            // A single real spatial channel passes through backbone, FPN, ROIAlign and the
            // classifier. Positive affine offsets keep ReLU paths live. RPN score/delta heads
            // and every ROI box-regression head remain zero, giving fixed anchor proposals.
            if (tensor.Rank == 1 && tensor.Length >= 64)
                tensor.Fill(ToT(1));
            else if (tensor.Rank == 4 && tensor.Shape[0] >= 64)
                tensor[0, 0, tensor.Shape[2] / 2, tensor.Shape[3] / 2] = ToT(1);
            else if (tensor.Rank == 2 && tensor.Shape[0] >= 64 && tensor.Shape[1] >= 64)
                tensor[0, 0] = ToT(1);
            else if (HasMatrixShape(tensor, headInput, 3))
            {
                // Inference normalizes with the running statistics (zero mean, unit variance at construction), so
                // every backbone batch norm adds its unit shift and the feature unit reaches about 3.4e5-4.1e5 across
                // the proposals. Unit 1 of the fc layer has zero weights and a unit bias, so it is exactly 1 after its
                // ReLU: it carries a constant 3.5, and the feature adds a proposal-dependent 0.67-0.82 that orders them.
                tensor[1, 1] = ToT(3.5);
                tensor[0, 1] = ToT(2e-6);
            }
            else if (IsClassBias(chunk))
                tensor[2] = ToT(-20); // R-CNN background is the first class, unlike DETR.
        }
    }

    private static List<ExpectedDetection> ExpectedCandidates(Tensor<T> raw, HeadProfile profile)
        => profile switch
        {
            HeadProfile.Yolo => ExpectedYolo(raw),
            HeadProfile.Dino => ExpectedDino(raw),
            HeadProfile.RtDetr => ExpectedRtdetr(raw),
            HeadProfile.Detr => ExpectedDetr(raw, profile),
            HeadProfile.FasterRcnn or HeadProfile.CascadeRcnn => ExpectedRcnn(raw, profile),
            _ => throw new ArgumentOutOfRangeException(nameof(profile))
        };

    private static List<ExpectedDetection> ExpectedYolo(Tensor<T> raw)
    {
        int[] cells = { 64, 16, 4 };
        double[] odds = { 1, 3, 7 };
        Assert.Equal(new[] { 1, (2 + 4 * 16) * 84 }, raw.Shape.ToArray());
        int offset = 0;
        var expected = new List<ExpectedDetection>();
        for (int level = 0; level < cells.Length; level++)
        {
            for (int cell = 0; cell < cells[level]; cell++)
            {
                AssertClose(Math.Log(odds[level]), ToD(raw[0, offset + cell]));
                AssertClose(-10, ToD(raw[0, offset + cells[level] + cell]));
                // Zero 16-bin DFL logits give mean distance 7.5. At strides 8,16,32 every
                // cell's box covers the whole 64x64 image after the actual decoder clips it.
                expected.Add(new ExpectedDetection(odds[level] / (1 + odds[level]), 0, 0, 64, 64));
            }
            offset += 2 * cells[level];
        }
        for (int index = offset; index < raw.Length; index++) AssertClose(0, ToD(raw[0, index]));
        return expected.OrderByDescending(candidate => candidate.Score).ToList();
    }

    private static readonly (int Row, int Column, double Value)[] DinoContent =
    {
        (0, 0, 1), (0, 1, 1), (0, 2, -1), (0, 3, -1),
        (1, 0, 1), (1, 1, 1), (1, 2, 1), (1, 3, -1), (1, 4, -1), (1, 5, -1)
    };

    private static readonly double[] DinoBoxDelta = { 0, 0, 1, 1 };

    /// <summary>
    /// DINO's controlled outputs, re-derived on the host. Nano's ResNet-50 C3-C5 at 64x64 are 8x8, 4x4 and
    /// 2x2, and the extra stride-2 level is 1x1: 85 tokens, all selected, in token order (every encoder score
    /// ties at zero). Query q's anchor is token q's proposal ((x + 0.5) / side, (y + 0.5) / side,
    /// 0.05 * 2^level). Its final box logits are 6 D + inverse_sigmoid(anchor): five refinements before the
    /// last layer plus the last layer's own prediction.
    /// </summary>
    private static List<ExpectedDetection> ExpectedDino(Tensor<T> raw)
    {
        const int queries = 85, classes = 2;
        Assert.Equal(new[] { 1, queries * (classes + 4) }, raw.Shape.ToArray());
        var anchors = new List<double[]>();
        int[] sides = { 8, 4, 2, 1 };
        for (int level = 0; level < sides.Length; level++)
            for (int y = 0; y < sides[level]; y++)
                for (int x = 0; x < sides[level]; x++)
                    anchors.Add(new[] { (x + 0.5) / sides[level], (y + 0.5) / sides[level], 0.05 * Math.Pow(2, level), 0.05 * Math.Pow(2, level) });
        Assert.Equal(queries, anchors.Count);

        static double InverseSigmoid(double x) => Math.Log(Math.Max(x, 1e-5) / Math.Max(1 - x, 1e-5));
        static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
        var expected = new List<ExpectedDetection>();
        for (int query = 0; query < queries; query++)
        {
            double classLogit = DinoHiddenFirstCoordinate(query) + ForegroundBias(HeadProfile.Dino);
            AssertClose(classLogit, ToD(raw[0, query * classes]));
            AssertClose(-20, ToD(raw[0, query * classes + 1]));
            var box = new double[4];
            for (int c = 0; c < 4; c++)
            {
                double logit = (6 * DinoBoxDelta[c]) + InverseSigmoid(anchors[query][c]);
                AssertClose(logit, ToD(raw[0, queries * classes + query * 4 + c]));
                box[c] = Sigmoid(logit) * 64;
            }

            double score = (float)Sigmoid(classLogit);
            if (query < 2)
            {
                Assert.True(score > 0.05);
                expected.Add(new ExpectedDetection(score, (float)Math.Max(0, box[0] - box[2] / 2), (float)Math.Max(0, box[1] - box[3] / 2),
                    (float)Math.Min(64, box[0] + box[2] / 2), (float)Math.Min(64, box[1] + box[3] / 2))); // float corners, like the score
            }
            else Assert.True(score < 0.05);
        }
        return expected.OrderByDescending(candidate => candidate.Score).ToList();
    }

    /// <summary>First coordinate of 19 successive LayerNorms (gamma 1, beta 0, eps 1e-5) of a content query.</summary>
    private static double DinoHiddenFirstCoordinate(int query)
    {
        var values = new double[256];
        foreach (var (row, column, value) in DinoContent)
            if (row == query) values[column] = value;
        for (int normalization = 0; normalization < 19; normalization++)
        {
            double mean = values.Average();
            double variance = values.Sum(value => (value - mean) * (value - mean)) / values.Length;
            double scale = Math.Sqrt(variance + 1e-5);
            for (int index = 0; index < values.Length; index++) values[index] = (values[index] - mean) / scale;
        }
        return values[0];
    }
    private const double RtdetrAttentionScale = 40, RtdetrAttentionCenter = 4.39, RtdetrForegroundBias = -9, RtdetrCyWeight = 0.04;
    private static readonly double[] RtdetrBoxDelta = { 0, 0, 2, 2 };

    /// <summary>
    /// RT-DETR's controlled outputs, re-derived on the host:
    /// <list type="bullet">
    /// <item>Tokens: Nano's R18 C3-C5 at 64x64 give hybrid-encoder levels 8x8, 4x4 and 2x2, so 84 tokens, all
    /// selected in token order (every encoder score ties).</item>
    /// <item>Anchors: token-centered, 0.05 * 2^level.</item>
    /// <item>References: each of the three layers adds D, so the last layer sees anchor + 2 D (in logit space),
    /// and the final box logits are 3 D + inverse_sigmoid(anchor).</item>
    /// <item>Class logit: the last layer's hidden state is LN(LN((w2 * v, 1, 0, ...))), where w2 is head 0's
    /// softmax weight on level 2 and v is the zero-padded bilinear sample of the level-2 map (1 inside) at the
    /// reference point.</item>
    /// </list>
    /// </summary>
    private static List<ExpectedDetection> ExpectedRtdetr(Tensor<T> raw)
    {
        const int queries = 84, classes = 2;
        Assert.Equal(new[] { 1, queries * (classes + 4) }, raw.Shape.ToArray());
        static double Sigmoid(double x) => 1 / (1 + Math.Exp(-x));
        static double InverseSigmoid(double x) => Math.Log(Math.Max(x, 1e-5) / Math.Max(1 - x, 1e-5));
        static double Coverage(double normalized, int size)
        {
            // Share of a bilinear sample that falls inside [0, size) with zero padding, align_corners = false.
            double p = normalized * size - 0.5;
            return p < -1 || p > size ? 0 : p < 0 ? p + 1 : p > size - 1 ? size - p : 1;
        }
        static double[] LayerNorm(double[] values)
        {
            double mean = values.Average();
            double variance = values.Sum(v => (v - mean) * (v - mean)) / values.Length;
            return values.Select(v => (v - mean) / Math.Sqrt(variance + 1e-5)).ToArray();
        }

        var anchors = new List<double[]>();
        int[] sides = { 8, 4, 2 };
        for (int level = 0; level < sides.Length; level++)
            for (int y = 0; y < sides[level]; y++)
                for (int x = 0; x < sides[level]; x++)
                    anchors.Add(new[] { (x + 0.5) / sides[level], (y + 0.5) / sides[level], 0.05 * Math.Pow(2, level), 0.05 * Math.Pow(2, level) });
        Assert.Equal(queries, anchors.Count);

        var expected = new List<ExpectedDetection>();
        for (int query = 0; query < queries; query++)
        {
            var reference = anchors[query].Select((a, c) => Sigmoid(InverseSigmoid(a) + 2 * RtdetrBoxDelta[c])).ToArray();
            double position = 4 * reference[2] + reference[0] + RtdetrCyWeight * reference[1];
            double z = RtdetrAttentionScale * (position - RtdetrAttentionCenter);
            double levelTwoWeight = 4 * Math.Exp(z) / (4 * Math.Exp(z) + 8);
            double sample = Coverage(reference[0], 2) * Coverage(reference[1], 2);
            var hidden = new double[256];
            hidden[0] = levelTwoWeight * sample;
            hidden[1] = 1;
            double classLogit = LayerNorm(LayerNorm(hidden))[0] + RtdetrForegroundBias;
            AssertClose(classLogit, ToD(raw[0, query * classes]));
            AssertClose(-20, ToD(raw[0, query * classes + 1]));

            var box = new double[4];
            for (int c = 0; c < 4; c++)
            {
                double logit = 3 * RtdetrBoxDelta[c] + InverseSigmoid(anchors[query][c]);
                AssertClose(logit, ToD(raw[0, queries * classes + query * 4 + c]));
                box[c] = Sigmoid(logit) * 64;
            }

            double score = (float)Sigmoid(classLogit);
            if (score > 0.05)
                expected.Add(new ExpectedDetection(score, (float)Math.Max(0, box[0] - box[2] / 2), (float)Math.Max(0, box[1] - box[3] / 2),
                    (float)Math.Min(64, box[0] + box[2] / 2), (float)Math.Min(64, box[1] + box[3] / 2))); // float corners, like the score
        }

        Assert.Equal(2, expected.Count); // the two right-hand level-2 tokens
        return expected.OrderByDescending(candidate => candidate.Score).ToList();
    }
    private static List<ExpectedDetection> ExpectedDetr(Tensor<T> raw, HeadProfile profile)
    {
        int queries = profile == HeadProfile.Detr ? 50 : 100;
        int classes = ClassColumns(profile);
        Assert.Equal(new[] { 1, queries * (classes + 4) }, raw.Shape.ToArray());
        var expected = new List<ExpectedDetection>();
        for (int query = 0; query < queries; query++)
        {
            double classLogit = NormalizedQueryFirstCoordinate(query, 1) + ForegroundBias(profile);
            AssertClose(classLogit, ToD(raw[0, query * classes]));
            AssertClose(-20, ToD(raw[0, query * classes + 1]));
            if (classes == 3) AssertClose(2, ToD(raw[0, query * classes + 2]));
            // The decoder's public score storage is float. DETR's softmax includes the actual
            // background probability; DINO and RT-DETR score each class with its own sigmoid.
            double score = classes == 3
                ? (float)(1 / (1 + Math.Exp(-20 - classLogit) + Math.Exp(2 - classLogit)))
                : (float)(1 / (1 + Math.Exp(-classLogit)));
            if (query < 2)
            {
                Assert.True(score > 0.05);
                expected.Add(new ExpectedDetection(score, 16, 16, 48, 48));
            }
            else Assert.True(score < 0.05);
        }
        for (int index = queries * classes; index < raw.Length; index++) AssertClose(0, ToD(raw[0, index]));
        return expected.OrderByDescending(candidate => candidate.Score).ToList();
    }

    /// <summary>DETR's softmax head has a trailing no-object column; DINO and RT-DETR use per-class sigmoids.</summary>
    private static int ClassColumns(HeadProfile profile) => profile == HeadProfile.Detr ? 3 : 2;

    /// <summary>
    /// Class-0 bias. A sigmoid score is not diluted by a background column, so the sigmoid profiles use
    /// a lower bias to keep the two controlled queries strictly between the 0.05 and 0.99 thresholds.
    /// </summary>
    private static double ForegroundBias(HeadProfile profile) => profile == HeadProfile.Detr ? -4 : -6;

    private static double NormalizedQueryFirstCoordinate(int query, int embeddingCount)
    {
        var values = new double[128];
        if (query == 0)
            (values[0], values[1], values[2], values[3]) = (embeddingCount, embeddingCount, -embeddingCount, -embeddingCount);
        else if (query == 1)
            (values[0], values[1]) = (embeddingCount, -embeddingCount);
        // Nano has three decoder layers, each with three real residual + affine layer norms.
        // Projection weights are zero and projection bias, gamma, beta are one.
        for (int normalization = 0; normalization < 9; normalization++)
        {
            for (int index = 0; index < values.Length; index++) values[index] += 1;
            double mean = values.Average();
            double variance = values.Sum(value => (value - mean) * (value - mean)) / values.Length;
            double scale = Math.Sqrt(variance + 1e-6);
            for (int index = 0; index < values.Length; index++) values[index] = (values[index] - mean) / scale + 1;
        }
        return values[0];
    }

    private static List<ExpectedDetection> ExpectedRcnn(Tensor<T> raw, HeadProfile profile)
    {
        // Five real RPN grids contain 3*(16^2+8^2+4^2+2^2+1)=1023 anchors.
        // Zero RPN logits/deltas and per-level NMS leave 275 fixed proposals. Public Predict
        // concatenates final [N,3] logits, the deltas ([N,12] per class for Faster R-CNN, class-agnostic
        // [N,4] for Cascade R-CNN's stages), [N,4] proposals, optional earlier cascade heads, then
        // 1023*2 objectness and 1023*4 RPN regression values. N is the fixed proposal cap: the 275 real
        // rows come first and the rest are all-zero padding, so the layout never depends on the scores.
        // Faster R-CNN follows torchvision: one objectness logit per anchor, and anchors rounded to whole pixels around
        // the cells' corners, of which 252 stay (counted with torchvision's own anchors, clipping and IoU).
        bool torchvision = profile == HeadProfile.FasterRcnn;
        int proposals = torchvision ? 252 : 275;
        int rpnValues = 1023 * (torchvision ? 5 : 6);
        int rows = FasterRCNN<T>.PostNmsTopK;
        int stageCount = profile == HeadProfile.CascadeRcnn ? 3 : 1;
        int deltaWidth = profile == HeadProfile.CascadeRcnn ? 4 : 12;
        int stageWidth = 3 + deltaWidth;
        Assert.Equal(new[] { 1, rows * (4 + stageCount * stageWidth) + rpnValues }, raw.Shape.ToArray());
        var expected = new List<ExpectedDetection>();
        var foregroundLogits = Enumerable.Range(0, proposals).Select(proposal => ToD(raw[0, proposal * 3 + 1])).ToArray();
        Assert.True(foregroundLogits.Min() >= 3 && foregroundLogits.Max() <= 5,
            $"Foreground logits span [{foregroundLogits.Min():R}, {foregroundLogits.Max():R}]; the controlled head targets [3, 5].");
        for (int proposal = 0; proposal < proposals; proposal++)
        {
            AssertClose(0, ToD(raw[0, proposal * 3]));
            double foregroundLogit = foregroundLogits[proposal];
            AssertClose(-20, ToD(raw[0, proposal * 3 + 2]));
            double score = 1 / (1 + Math.Exp(-foregroundLogit) + Math.Exp(-20 - foregroundLogit));
            int box = rows * stageWidth + proposal * 4;
            expected.Add(new ExpectedDetection(score, ToD(raw[0, box]), ToD(raw[0, box + 1]),
                ToD(raw[0, box + 2]), ToD(raw[0, box + 3])));
        }
        // Padding logits, every delta, and the padding proposals are zero.
        for (int index = proposals * 3; index < rows * stageWidth; index++) AssertClose(0, ToD(raw[0, index]));
        for (int index = rows * stageWidth + proposals * 4; index < rows * (stageWidth + 4); index++)
            AssertClose(0, ToD(raw[0, index]));
        for (int stage = 0; stage < stageCount - 1; stage++)
        {
            int offset = rows * (stageWidth + 4 + stage * stageWidth);
            for (int proposal = 0; proposal < proposals; proposal++)
            {
                AssertClose(0, ToD(raw[0, offset + proposal * 3]));
                Assert.InRange(ToD(raw[0, offset + proposal * 3 + 1]), 3, 5);
                AssertClose(-20, ToD(raw[0, offset + proposal * 3 + 2]));
            }
            for (int index = offset + proposals * 3; index < offset + rows * stageWidth; index++)
                AssertClose(0, ToD(raw[0, index]));
        }
        for (int index = raw.Length - rpnValues; index < raw.Length; index++) AssertClose(0, ToD(raw[0, index]));
        var sorted = expected.OrderByDescending(candidate => candidate.Score).ToList();
        if (torchvision)
        {
            // The first of the best-scored anchors: the stride-4, ratio-1/2 one at (56, 44), 46 by 22 pixels, clipped.
            AssertClose(33, sorted[0].Left);
            AssertClose(33, sorted[0].Top);
            AssertClose(64, sorted[0].Right);
            AssertClose(55, sorted[0].Bottom);
            return sorted;
        }
        // Highest-score actual proposal is the stride-4, ratio-1/2 anchor centered at (62,46),
        // with width 32*sqrt(2), height 32/sqrt(2), and right edge clipped to the image.
        AssertClose(62 - 16 * Math.Sqrt(2), sorted[0].Left);
        AssertClose(46 - 16 / Math.Sqrt(2), sorted[0].Top);
        AssertClose(64, sorted[0].Right);
        AssertClose(46 + 16 / Math.Sqrt(2), sorted[0].Bottom);
        return sorted;
    }

    internal static void AssertCandidatePreconditions(IReadOnlyList<ExpectedDetection> expected)
    {
        Assert.True(expected.Count >= 2, "Ordering and NMS require at least two eligible same-class candidates.");
        Assert.True(expected.Max(candidate => candidate.Score) - expected.Min(candidate => candidate.Score) > 1e-5,
            "All-tied scores cannot prove confidence ordering.");
        Assert.True(expected.Where((candidate, index) => expected.Skip(index + 1)
            .Any(other => IntersectionOverUnion(candidate, other) > 0.45)).Any(),
            "At least one same-class overlap must require actual suppression.");
    }

    internal static List<ExpectedDetection> SuppressIndependently(IReadOnlyList<ExpectedDetection> ordered, double threshold)
    {
        // Independent greedy reference: no production NMS/BoundingBox.IoU/decoder calls.
        var kept = new List<ExpectedDetection>();
        foreach (var candidate in ordered)
            if (kept.All(winner => IntersectionOverUnion(winner, candidate) <= threshold)) kept.Add(candidate);
        return kept;
    }

    internal static void AssertMatches(DetectionResult<T> actual, IReadOnlyList<ExpectedDetection> expected)
    {
        Assert.NotNull(actual);
        Assert.NotNull(actual.Detections);
        Assert.NotEmpty(expected);
        Assert.NotEmpty(actual.Detections);
        Assert.Equal(expected.Count, actual.Detections.Count);
        Assert.Equal(64, actual.ImageWidth);
        Assert.Equal(64, actual.ImageHeight);
        for (int index = 0; index < expected.Count; index++)
        {
            var detection = actual.Detections[index];
            Assert.NotNull(detection.Box);
            Assert.Equal(0, detection.ClassId);
            double score = ToD(detection.Confidence);
            Assert.InRange(score, 0.05, 1.0);
            AssertClose(expected[index].Score, score);
            if (index > 0) Assert.True(ToD(actual.Detections[index - 1].Confidence) >= score);
            var (left, top, right, bottom) = detection.Box.ToXYXY();
            foreach (double coordinate in new[] { left, top, right, bottom }) Assert.InRange(coordinate, 0, 64);
            Assert.True(right > left && bottom > top, "Positive detections must enclose nonzero area.");
            AssertClose(expected[index].Left, left);
            AssertClose(expected[index].Top, top);
            AssertClose(expected[index].Right, right);
            AssertClose(expected[index].Bottom, bottom);
        }
    }

    private static double IntersectionOverUnion(ExpectedDetection a, ExpectedDetection b)
    {
        double intersection = Math.Max(0, Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left))
            * Math.Max(0, Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top));
        double union = (a.Right - a.Left) * (a.Bottom - a.Top) + (b.Right - b.Left) * (b.Bottom - b.Top) - intersection;
        return intersection / union;
    }

    private static bool HasMatrixShape(Tensor<T> tensor, int rows, int columns)
        => tensor.Rank == 2 && tensor.Shape[0] == rows && tensor.Shape[1] == columns;
    private static void AssertClose(double expected, double actual) => Assert.InRange(Math.Abs(expected - actual), 0, 1e-6);
    private static T ToT(double value) => AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().FromDouble(value);
    private static double ToD(T value) => AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>().ToDouble(value);
}
