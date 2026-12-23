using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.Losses;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The YOLO detectors against ultralytics 8.4.253 (tools/reference-data/yolo_detect_reference.py). Both sides fill every
/// state-dict tensor from the same formula by name; the raw head outputs, the detections of a non-square image, the
/// multi-scale detections, the training loss and its gradients must then agree.
/// </summary>
public class YoloDetectionReferenceTests
{
    private const double RawTolerance = 1e-8;

    // ultralytics' end-to-end path holds boxes in single precision.
    private const double DetectionTolerance = 1e-4;

    private static string DataFile(string name)
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), relative);
    }

    private static readonly Lazy<JsonElement> Data = new(() =>
        JsonDocument.Parse(File.ReadAllText(DataFile("yolo_detect_reference.json"))).RootElement);

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static int Int(string name) => Data.Value.GetProperty(name).GetInt32();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static ObjectDetectionOptions<double> Options(string name) => new()
    {
        Size = (ModelSize)Enum.Parse(typeof(ModelSize), name.Substring(name.IndexOf('-') + 1)),
        NumClasses = Int("num_classes"),
        InputSize = new[] { Int("input_size"), Int("input_size") },
        MaxDetections = Int("max_detections"),
    };

    private static ObjectDetectorBase<double> Create(string name, ObjectDetectionOptions<double> options)
        => name.Substring(0, name.IndexOf('-')) switch
        {
            "YOLOv8" => new YOLOv8<double>(options),
            "YOLOv9" => new YOLOv9<double>(options),
            "YOLOv10" => new YOLOv10<double>(options),
            "YOLOv11" => new YOLOv11<double>(options),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Not a YOLO detector."),
        };

    private static void Load(ObjectDetectorBase<double> model, TorchTensorSource source)
    {
        switch (model)
        {
            case YOLOv8<double> v8: v8.LoadTorchWeights(source); break;
            case YOLOv9<double> v9: v9.LoadTorchWeights(source); break;
            case YOLOv10<double> v10: v10.LoadTorchWeights(source); break;
            case YOLOv11<double> v11: v11.LoadTorchWeights(source); break;
            default: throw new ArgumentOutOfRangeException(nameof(model));
        }
        model.SetTrainingMode(false);
    }

    private static ObjectDetectorBase<double> Loaded(string name, bool loss = false, Action<ObjectDetectionOptions<double>>? configure = null)
    {
        var options = Options(name);
        configure?.Invoke(options);
        return LoadReference(name, Create(name, options), loss);
    }

    private static ObjectDetectorBase<double> LoadReference(string name, ObjectDetectorBase<double> model, bool loss)
    {
        double gain = Model(name).GetProperty("gain").GetDouble();
        Load(model, TorchTensorSource.From((key, shape) => YoloSegmentationReferenceTests.Weights(key, shape, gain, loss)));
        return model;
    }

    private static Tensor<double> Wave(int height, int width, double scale = 1.0, params double[] phases)
    {
        if (phases.Length == 0) phases = new[] { 0.3 };
        var image = new Tensor<double>(new[] { phases.Length, 3, height, width });
        int size = 3 * height * width;
        for (int b = 0; b < phases.Length; b++)
            for (int i = 0; i < size; i++)
                image[(b * size) + i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + phases[b])));
        return image;
    }

    private static Tensor<double> Image()
    {
        int[] size = Ints(Data.Value.GetProperty("image"));
        return Pixels(size[0], size[1]);
    }

    // Whole pixel values, as an 8-bit image holds them.
    private static Tensor<double> Pixels(int height, int width)
    {
        var image = Wave(height, width, 255.0);
        for (int i = 0; i < image.Length; i++) image[i] = Math.Round(image[i]);
        return image;
    }

    private static TResult Invoke<TResult>(ObjectDetectorBase<double> model, string method, Tensor<double> input)
    {
        var found = typeof(ObjectDetectorBase<double>).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic, null,
            new[] { typeof(Tensor<double>) }, null) ?? throw new MissingMethodException(method);
        return (TResult)(found.Invoke(model, new object[] { input }) ?? throw new InvalidOperationException($"{method} returned null."));
    }

    private static List<Tensor<double>> Heads(ObjectDetectorBase<double> model, Tensor<double> input)
        => model is YOLOv10<double> v10 ? v10.ForwardTrainingHeads(input) : Invoke<List<Tensor<double>>>(model, "Forward", input);

    private static void AssertClose(double expected, double actual, double tolerance, string what)
        => Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1.0, Math.Abs(expected)),
            $"{what}: ultralytics {expected:R}, AiDotNet {actual:R}.");

    private static void AssertDetections(JsonElement expected, IReadOnlyList<Detection<double>> actual, string what)
    {
        var rows = expected.EnumerateArray().Select(Doubles).ToArray();
        Assert.Equal(rows.Length, actual.Count);
        for (int i = 0; i < rows.Length; i++)
        {
            var (x1, y1, x2, y2) = actual[i].Box.ToXYXY();
            double[] values = { x1, y1, x2, y2, actual[i].Confidence };
            Assert.Equal((int)rows[i][5], actual[i].ClassId);
            for (int k = 0; k < values.Length; k++) AssertClose(rows[i][k], values[k], DetectionTolerance, $"{what} detection {i} value {k}");
        }
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv9-XLarge")]
    [InlineData("YOLOv10-Nano")]
    [InlineData("YOLOv10-Small")]
    [InlineData("YOLOv10-Balanced")]
    [InlineData("YOLOv10-XLarge")]
    [InlineData("YOLOv11-Nano")]
    public void ForwardAndDetect_WithUltralyticsWeights_MatchUltralytics(string name)
    {
        var expected = Model(name);
        using var model = Loaded(name);
        if (model is not YOLOv9<double>) // whose auxiliary training branch ultralytics leaves out
            Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), (long)model.GetParameters().Length);

        var raw = RawOutputs(model);
        Assert.Equal(Ints(expected.GetProperty("raw_shape")).Aggregate(1, (a, b) => a * b), raw.Count);
        var samples = Doubles(expected.GetProperty("raw"));
        int stride = Int("stride");
        for (int k = 0; k < samples.Length; k++) AssertClose(samples[k], raw[k * stride], RawTolerance, $"{name} raw output {k * stride}");
        AssertClose(expected.GetProperty("raw_abs_sum").GetDouble(), raw.Sum(v => Math.Abs(v)), RawTolerance, $"{name} raw |sum|");

        // The published defaults: confidence 0.25, IoU 0.5 and a minimum-rectangle letterbox.
        AssertDetections(expected.GetProperty("detections"), model.Detect(Image()).Detections, name);
        AssertDetections(expected.GetProperty("detections"), model.DetectBatch(Image()).Results[0].Detections, name + " batch");
    }

    // Per head: every class logit, then every distribution logit, each over all levels, as ultralytics concatenates them.
    private static List<double> RawOutputs(ObjectDetectorBase<double> model)
    {
        int[] size = Ints(Data.Value.GetProperty("input"));
        var heads = Heads(model, Wave(size[0], size[1]));
        const int Levels = 3;
        var raw = new List<double>();
        for (int part = 0; part < heads.Count; part += Levels)
        {
            var levels = heads.GetRange(part, Levels);
            for (int c = 0; c < levels[0].Shape[1]; c++)
                foreach (var level in levels)
                {
                    int cells = level.Shape[2] * level.Shape[3];
                    for (int i = 0; i < cells; i++) raw.Add(level[(c * cells) + i]);
                }
        }
        return raw;
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv11-Nano")]
    public void Detect_WithMultiScale_MatchesUltralyticsAugment(string name)
    {
        using var model = Loaded(name, configure: o => o.UseMultiScale = true);
        var expected = Model(name).GetProperty("multi_scale");
        AssertDetections(expected, model.Detect(Image()).Detections, name);
        AssertDetections(expected, model.DetectBatch(Image()).Results[0].Detections, name + " batch");
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv10-Nano")]
    [InlineData("YOLOv11-Nano")]
    public void LossAndGradients_OnAFixedBatch_MatchUltralytics(string name)
    {
        var expected = Model(name);
        using var model = Loaded(name, loss: true);
        int[] size = Ints(Data.Value.GetProperty("input"));
        var targets = Targets(size[0], size[1]);
        var loss = new TaskAlignedDetectionLoss<double>(Int("num_classes"), 16, new TaskAlignedLossOptions());
        int[] strides = { 8, 16, 32 };
        model.SetTrainingMode(true);

        using var tape = new GradientTape<double>();
        var heads = Heads(model, Wave(size[0], size[1], 1.0, 0.3, 1.1));
        var total = YoloDetectionTraining.HeadLoss(loss, heads, 0, 3, strides, size[0], size[1], targets,
            heads.Count > 6 ? loss.OneToOneTopK : loss.TopK);
        if (heads.Count > 6)
            total = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorAdd(total,
                YoloDetectionTraining.HeadLoss(loss, heads, 6, 3, strides, size[0], size[1], targets, loss.TopK));
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var gradients = tape.ComputeGradients(total, parameters);

        AssertClose(expected.GetProperty("loss").GetDouble(), total[0], 1e-9, $"{name} loss");
        double absolute = 0, squares = 0, weighted = 0;
        foreach (var parameter in parameters)
        {
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            for (int i = 0; i < parameter.Length; i++)
            {
                absolute += Math.Abs(gradient[i]);
                squares += gradient[i] * gradient[i];
                weighted += gradient[i] * parameter[i];
            }
        }
        AssertClose(expected.GetProperty("gradient_abs_sum").GetDouble(), absolute, 1e-6, $"{name} sum |gradient|");
        AssertClose(expected.GetProperty("gradient_square_sum").GetDouble(), squares, 1e-6, $"{name} sum gradient^2");
        AssertClose(expected.GetProperty("gradient_weight_sum").GetDouble(), weighted, 1e-6, $"{name} sum gradient * weight");
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv10-Nano")]
    [InlineData("YOLOv11-Nano")]
    public void TwoTrainingSteps_UpdateTheWeightsAsUltralyticsDoes(string name)
    {
        var expected = Model(name);
        double[] losses = Doubles(expected.GetProperty("trained_losses"));
        // The reference values are the trained weights themselves, not their moving average.
        var options = Configured(name, o => o.WeightAveraging = new WeightAveragingOptions { Enabled = false });
        using var model = LoadReference(name,
            name.StartsWith("YOLOv9-", StringComparison.Ordinal) ? new MainHeadYoloV9(options) : Create(name, options), loss: true);
        int[] size = Ints(Data.Value.GetProperty("input"));
        var input = Wave(size[0], size[1], 1.0, 0.3, 1.1);
        var targets = Targets(size[0], size[1]);
        RawOutputs(model); // sizes every lazily built layer
        var parameters = TensorModelTrainer<double>.LiveTrainableTensors(model);
        var before = parameters.Select(p => p.ToArray()).ToArray();

        foreach (double loss in losses)
        {
            // ultralytics trains YOLOv9 without the auxiliary branch, which YOLOv9 here adds to its loss.
            if (model is MainHeadYoloV9 v9) v9.TrainMainHead(input, targets);
            else ((AiDotNet.Interfaces.IDetectionTrainingModel<double>)model).TrainDetections(input, targets);
            AssertClose(loss, model.GetLastLoss(), 1e-7, $"{name} step loss");
        }

        double absolute = 0, squares = 0;
        for (int p = 0; p < parameters.Length; p++)
        {
            var after = parameters[p].ToArray();
            for (int i = 0; i < after.Length; i++)
            {
                absolute += Math.Abs(after[i] - before[p][i]);
                squares += (after[i] - before[p][i]) * (after[i] - before[p][i]);
            }
        }
        double expectedSquares = expected.GetProperty("update_square_sum").GetDouble();
        AssertClose(expected.GetProperty("update_abs_sum").GetDouble(), absolute, 1e-6, $"{name} sum |update|");
        AssertClose(1.0, squares / expectedSquares, 1e-6, $"{name} sum update^2");

        // The outputs in evaluation mode depend on every updated weight and on the running statistics.
        model.SetTrainingMode(false);
        var raw = RawOutputs(model);
        var samples = Doubles(expected.GetProperty("trained_raw"));
        int stride = Int("trained_stride");
        Assert.Equal((raw.Count + stride - 1) / stride, samples.Length);
        for (int k = 0; k < samples.Length; k++) AssertClose(samples[k], raw[k * stride], 1e-6, $"{name} trained output {k * stride}");
    }

    private sealed class MainHeadYoloV9 : YOLOv9<double>
    {
        private readonly TaskAlignedDetectionLoss<double> _loss;
        private readonly int[] _levelStrides = { 8, 16, 32 };

        public MainHeadYoloV9(ObjectDetectionOptions<double> options) : base(options)
            => _loss = new TaskAlignedDetectionLoss<double>(options.NumClasses, 16, new TaskAlignedLossOptions());

        public void TrainMainHead(Tensor<double> input, DetectionTrainingBatch<double> targets)
            => TrainWithTargets(input, targets, Forward, (heads, batch) => YoloDetectionTraining.HeadLoss(
                _loss, heads, 0, 3, _levelStrides, input.Shape[2], input.Shape[3], batch, _loss.TopK));
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv10-Nano")]
    [InlineData("YOLOv11-Nano")]
    public void LoadedWeights_SurviveCopyingAndTheBuilder(string name)
    {
        using var model = Loaded(name);
        var expected = model.Detect(Image()).Detections;
        Assert.NotEmpty(expected);

        AssertSame(expected, model.DeepCopy(), name + " DeepCopy");
        AssertSame(expected, model.Clone(), name + " Clone");

        int[] size = Ints(Data.Value.GetProperty("input"));
        var input = Wave(size[0], size[1]);
        var prediction = model.Predict(input).ToArray();
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model).BuildForInference();
        Assert.Equal(prediction, result.Predict(input).ToArray());

        var restored = new AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(prediction, restored.Predict(input).ToArray());

        // Training through the builder changes the copy exactly as training the model itself does.
        using var direct = Loaded(name, loss: true);
        using var built = Loaded(name, loss: true);
        ((AiDotNet.Interfaces.IDetectionTrainingModel<double>)direct).TrainDetections(input, SingleImage(size));
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(built).TrainDetections(input, SingleImage(size));
        Assert.Equal(direct.GetParameters().ToArray(), built.GetParameters().ToArray());
    }

    private static DetectionTrainingBatch<double> SingleImage(int[] size)
        => new(new IReadOnlyList<DetectionTrainingTarget<double>>[] { Targets(size[0], size[1])[0] });

    private static void AssertSame(List<Detection<double>> expected, object copy, string what)
    {
        using var detector = Assert.IsAssignableFrom<ObjectDetectorBase<double>>(copy);
        var actual = detector.Detect(Image()).Detections;
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i].ClassId, actual[i].ClassId);
            Assert.True(expected[i].Confidence == actual[i].Confidence, $"{what}: confidence {i}");
            Assert.Equal(expected[i].Box.ToXYXY(), actual[i].Box.ToXYXY());
        }
    }

    [Fact]
    public void ResizePixels_MatchesOpenCv()
    {
        foreach (var sample in Data.Value.GetProperty("resized").EnumerateArray())
        {
            int[] from = Ints(sample.GetProperty("from")), to = Ints(sample.GetProperty("to"));
            var actual = CvTensorOps<double>.ResizePixels(Pixels(from[0], from[1]), to[0], to[1]);
            Assert.Equal(new[] { 1, 3, to[0], to[1] }, actual.Shape.ToArray());
            Assert.Equal(Doubles(sample.GetProperty("pixels")), actual.ToArray());
        }

        // Values an 8-bit image cannot hold are interpolated exactly.
        var fractions = Wave(20, 30, 255.0);
        Assert.Equal(CvTensorOps<double>.ResizeBilinearHalfPixel(fractions, 40, 60).ToArray(),
            CvTensorOps<double>.ResizePixels(fractions, 40, 60).ToArray());
    }

    private static DetectionTrainingBatch<double> Targets(int height, int width)
        => new(Data.Value.GetProperty("objects").EnumerateArray().Select(image => image.EnumerateArray().Select(Doubles).Select(o =>
            new DetectionTrainingTarget<double>((int)o[0], (o[1] + o[3]) / 2 / width, (o[2] + o[4]) / 2 / height,
                (o[3] - o[1]) / width, (o[4] - o[2]) / height)).ToArray()).ToArray());

    [Fact]
    public void Letterbox_MatchesUltralyticsGeometry()
    {
        foreach (var row in Data.Value.GetProperty("letterbox").EnumerateArray().Select(Ints))
        {
            var mode = row[3] == 1 ? ImageResizeMode.LetterboxMinimumRectangle : ImageResizeMode.Letterbox;
            var transform = DetectionImageTransform.Create(mode, row[0], row[1], row[2], row[2]);
            var image = new Tensor<double>(new[] { 1, 1, row[0], row[1] });
            for (int i = 0; i < image.Length; i++) image[i] = 200.0;

            var result = transform.Apply(image, 114.0);

            Assert.Equal(new[] { 1, 1, row[4], row[5] }, result.Shape.ToArray());
            Assert.Equal(row.Skip(6).ToArray(), new[]
            {
                transform.Top, transform.Left, transform.Top + transform.ResizedHeight, transform.Left + transform.ResizedWidth,
            });
            var (x1, y1, x2, y2) = transform.ToImage(row[7], row[6], row[9], row[8]);
            Assert.Equal(0.0, x1, 9);
            Assert.Equal(0.0, y1, 9);
            Assert.Equal(row[1], x2, 9);
            Assert.Equal(row[0], y2, 9);
            for (int y = 0; y < row[4]; y++)
                for (int x = 0; x < row[5]; x++)
                    Assert.Equal(y >= row[6] && y < row[8] && x >= row[7] && x < row[9] ? 200.0 : 114.0, result[0, 0, y, x], 9);
        }
    }

    [Theory]
    [InlineData(ImageResizeMode.Stretch, 64, 96)]
    [InlineData(ImageResizeMode.Letterbox, 64, 96)]
    [InlineData(ImageResizeMode.LetterboxMinimumRectangle, 64, 96)]
    [InlineData(ImageResizeMode.ShortestEdge, 64, 96)]
    public void PreprocessingOptions_ShapeTheNetworkInput(ImageResizeMode mode, int height, int width)
    {
        var options = Options("YOLOv8-Nano");
        options.InputSize = new[] { height, width };
        options.ResizeMode = mode;
        options.PaddingValue = 51.0;
        options.ImageMean = new[] { 0.1, 0.2, 0.3 };
        options.ImageStd = new[] { 0.5, 0.25, 2.0 };
        using var model = new YOLOv8<double>(options);
        var image = new Tensor<double>(new[] { 1, 3, 40, 90 });
        for (int i = 0; i < image.Length; i++) image[i] = 255.0;

        var input = Invoke<Tensor<double>>(model, "Preprocess", image);

        // 40x90 at the scale 96/90 is 43x96: 21 padded rows in all, which is also the minimum rectangle's padding.
        Assert.Equal(new[] { 1, 3, 64, 96 }, input.Shape.ToArray());
        bool padded = mode != ImageResizeMode.Stretch;
        for (int c = 0; c < 3; c++)
        {
            double border = (0.2 - options.ImageMean[c]) / options.ImageStd[c], inside = (1.0 - options.ImageMean[c]) / options.ImageStd[c];
            Assert.Equal(inside, input[0, c, 32, 48], 9);
            Assert.Equal(padded ? border : inside, input[0, c, 63, 48], 9);
            Assert.Equal(padded && mode != ImageResizeMode.ShortestEdge ? border : inside, input[0, c, 0, 48], 9);
        }
    }

    [Fact]
    public void OptionsAModelCannotHonour_Throw()
    {
        var image = Image();
        using var v10 = Create("YOLOv10-Nano", Configured("YOLOv10-Nano", o => o.UseMultiScale = true));
        Assert.Throws<NotSupportedException>(() => v10.Detect(image));
        Assert.Throws<ArgumentException>(() => Create("YOLOv8-Nano", Configured("YOLOv8-Nano", o => o.Backbone = BackboneType.ResNet50)));
        Assert.Throws<ArgumentException>(() => Create("YOLOv8-Balanced", Options("YOLOv8-Balanced")));
        using var std = Create("YOLOv8-Nano", Configured("YOLOv8-Nano", o => o.ImageStd = new[] { 1.0, 0.0, 1.0 }));
        Assert.Throws<ArgumentException>(() => std.Detect(image));
    }

    private static ObjectDetectionOptions<double> Configured(string name, Action<ObjectDetectionOptions<double>> configure)
    {
        var options = Options(name);
        configure(options);
        return options;
    }

    [Fact]
    public void Defaults_AreUltralyticsPredictionDefaults()
    {
        using var model = new YOLOv8<double>(new ObjectDetectionOptions<double> { Size = ModelSize.Nano });
        Assert.Equal(0.25, model.ConfidenceThreshold);
        Assert.Equal(0.5, model.NmsThreshold);
        Assert.Equal(1000, model.MaxDetections);
        Assert.Equal(new[] { 1, 3, 480, 640 },
            Invoke<Tensor<double>>(model, "Preprocess", new Tensor<double>(new[] { 1, 3, 48, 64 })).Shape.ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FreezeBackbone_KeepsTheBackboneWhileTheHeadTrains(bool freeze)
    {
        var model = (YOLOv8<double>)Loaded("YOLOv8-Nano", loss: true, configure: o => o.FreezeBackbone = freeze);
        using (model)
        {
            var backbone = (AiDotNet.Models.Parameters.IParameterChunkSource<double>)(typeof(ObjectDetectorBase<double>)
                .GetProperty("Backbone", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)
                ?? throw new InvalidOperationException("The detector has no backbone."));
            double[] State() => backbone.GetParameterStateChunks().SelectMany(c => c.Tensor.ToArray()).ToArray();
            var before = State();
            var all = model.GetParameters().ToArray();
            int[] size = Ints(Data.Value.GetProperty("input"));

            model.TrainDetections(Wave(size[0], size[1], 1.0, 0.3, 1.1), Targets(size[0], size[1]));

            Assert.Equal(freeze, before.SequenceEqual(State()));
            Assert.False(all.SequenceEqual(model.GetParameters().ToArray()));
        }
    }

    [Theory]
    [InlineData("YOLOv8-Nano")]
    [InlineData("YOLOv9-Nano")]
    [InlineData("YOLOv10-Nano")]
    [InlineData("YOLOv11-Nano")]
    public async Task PublishedAndOwnWeightFiles_LoadThroughLoadWeightsAsync(string name)
    {
        string directory = Path.Combine(Path.GetTempPath(), "yolo-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            // A state dict with ultralytics' names and shapes, as a safetensors file.
            var tensors = new Dictionary<string, (int[] Shape, double[] Values)>();
            double gain = Model(name).GetProperty("gain").GetDouble();
            using (var probe = Create(name, Options(name)))
                Load(probe, TorchTensorSource.From((key, shape) =>
                {
                    var values = YoloSegmentationReferenceTests.Weights(key, shape, gain);
                    tensors[key] = (shape, values);
                    return values;
                }));
            string published = Path.Combine(directory, "model.safetensors");
            WriteSafetensors(published, tensors);

            using var model = Create(name, Options(name));
            await model.LoadWeightsAsync(published);
            model.SetTrainingMode(false);
            AssertDetections(Model(name).GetProperty("detections"), model.Detect(Image()).Detections, name);

            string own = Path.Combine(directory, "model.weights");
            model.SaveWeights(own);
            using var reloaded = Create(name, Options(name));
            await reloaded.LoadWeightsAsync(own);
            reloaded.SetTrainingMode(false);
            AssertDetections(Model(name).GetProperty("detections"), reloaded.Detect(Image()).Detections, name + " reloaded");

            tensors["model.99.extra.weight"] = (new[] { 1 }, new[] { 1.0 });
            string foreign = Path.Combine(directory, "foreign.safetensors");
            WriteSafetensors(foreign, tensors);
            await Assert.ThrowsAsync<InvalidDataException>(() => model.LoadWeightsAsync(foreign));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static void WriteSafetensors(string path, Dictionary<string, (int[] Shape, double[] Values)> tensors)
    {
        var header = new StringBuilder("{");
        long offset = 0;
        foreach (var pair in tensors)
        {
            long end = offset + (8L * pair.Value.Values.Length);
            if (header.Length > 1) header.Append(',');
            header.Append($"\"{pair.Key}\":{{\"dtype\":\"F64\",\"shape\":[{string.Join(",", pair.Value.Shape)}],\"data_offsets\":[{offset},{end}]}}");
            offset = end;
        }
        var text = Encoding.UTF8.GetBytes(header.Append('}').ToString());
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write((long)text.Length);
        writer.Write(text);
        foreach (var pair in tensors)
            foreach (double value in pair.Value.Values) writer.Write(value);
    }

    [Fact]
    public void WeightLoader_ReadsAPickledModule()
    {
        var tensors = new WeightLoader().LoadWeights(DataFile("pickled_module.pt"));

        // {"model": None, "ema": module} as ultralytics saves it: the names state_dict() gives, under the entry's key.
        Assert.Equal(new[] { 3, 2, 1, 1 }, tensors["ema.model.0.weight"].Shape.ToArray());
        // The generator's values: 0.25 * index + the length of the state-dict name.
        Assert.Equal(new[] { 14f, 14.25f, 14.5f, 14.75f, 15f, 15.25f }, tensors["ema.model.0.weight"].ToArray());
        Assert.Equal(new[] { 20f, 20.25f, 20.5f }, tensors["ema.model.1.running_mean"].ToArray());
        Assert.Contains("ema.model.1.weight", tensors.Keys);
        Assert.Contains("ema.model.1.bias", tensors.Keys);
        Assert.Contains("ema.model.1.running_var", tensors.Keys);
    }
}
