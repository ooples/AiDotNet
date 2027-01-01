using System.Reflection;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.ComputerVision.OCR;
using AiDotNet.ComputerVision.OCR.Recognition;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Models.Results;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

public sealed class DetrSemanticTrainingModelTests
{
    public DetrSemanticTrainingModelTests() => TestModuleInitializer.EnsureInitialized();

    public enum StepMutation { NoUpdate, DoubleUpdate, RawMse }

    [Theory(Timeout = 180000)]
    [InlineData(false, 0.0)]
    [InlineData(true, 0.0)]
    [InlineData(false, 0.7)]
    [InlineData(true, 0.7)]
    public async Task ActualDetr_UsesOneSharedUpdateAndRestoresTrainingMode(bool emptyTargets, double boxLogit)
    {
        await Task.Yield();
        using var model = new ObservedDetr();
        ObjectDetectionTestBase<double>.VerifyDetrSemanticStep(model, emptyTargets, boxLogit: boxLogit);
        Assert.Equal(new[] { false, false, true, true }, model.ForwardModes);
        Assert.False(model.TrainingMode);
        int previous = model.ForwardModes.Count;
        model.TrainDetections(new Tensor<double>(new[] { 1, 3, 64, 64 }), EmptyBatch());
        Assert.Equal(previous + 1, model.ForwardModes.Count); // Successful warmup is cached.
        Assert.False(model.TrainingMode);
    }

    [Fact(Timeout = 180000)]
    public async Task ActualFloatDetr_UpdatesBothHeadsWithTheSameObjective()
    {
        await Task.Yield();
        using var model = new DETR<float>(ObjectDetectionPositiveFixture<float>.CreateDetrOptions());
        ObjectDetectionTestBase<float>.VerifyDetrSemanticStep(model, emptyTargets: false);
    }

    [Fact(Timeout = 180000)]
    public async Task Facade_UsesTheCallerSelectedModelAndTypedTargets()
    {
        await Task.Yield();
        using var first = new ObservedDetr();
        using var selected = new ObservedDetr();
        IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder =
            new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(first).ConfigureModel(selected);
        ObjectDetectionTestBase<double>.VerifyDetrSemanticStep(selected, emptyTargets: false,
            (input, targets) => Assert.Same(builder, builder.TrainDetections(input, targets)));
        Assert.Empty(first.ForwardModes);
        Assert.Equal(0, first.GetLastLoss());
        Assert.Equal(4, selected.ForwardModes.Count);
    }

    [Fact(Timeout = 180000)]
    public async Task Facade_CocoAdapterConvertsToTheSameSemanticUpdate()
    {
        await Task.Yield();
        using var model = new ObservedDetr();
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model);
        ObjectDetectionTestBase<double>.VerifyDetrSemanticStep(model, emptyTargets: false, (input, targets) =>
        {
            var target = Assert.Single(targets[0]);
            var coco = new Tensor<double>(new[]
            {
                (double)target.ClassId, target.CenterX - target.Width / 2,
                target.CenterY - target.Height / 2, target.Width, target.Height,
                0.0, 0, 0, 0, 0
            }, new[] { 1, 2, 5 });
            Assert.Same(builder, builder.TrainCocoDetections(input, coco));
        });
    }

    [Theory(Timeout = 180000)]
    [InlineData(StepMutation.NoUpdate)]
    [InlineData(StepMutation.DoubleUpdate)]
    [InlineData(StepMutation.RawMse)]
    public async Task SharedInvariant_RejectsWrongActualTrainingRoutes(StepMutation mutation)
    {
        await Task.Yield();
        using var model = new ObservedDetr();
        bool mutationApplied = false;
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() =>
            ObjectDetectionTestBase<double>.VerifyDetrSemanticStep(model, emptyTargets: false, (input, targets) =>
            {
                mutationApplied = true;
                switch (mutation)
                {
                    case StepMutation.NoUpdate: break;
                    case StepMutation.DoubleUpdate:
                        model.TrainDetections(input, targets);
                        model.TrainDetections(input, targets);
                        break;
                    case StepMutation.RawMse:
                        model.Train(input, model.Predict(input));
                        break;
                    default: throw new ArgumentOutOfRangeException(nameof(mutation));
                }
            }));
        Assert.True(mutationApplied); // Construction/registry failures cannot count as mutant proof.
    }

    [Fact]
    public void InvalidBatchAndExcessTargets_FailBeforeForwardOrTrainingMutation()
    {
        using var model = new ObservedDetr();
        var input = new Tensor<double>(new[] { 1, 3, 64, 64 });
        var tooMany = new DetectionTrainingBatch<double>(new[]
        {
            Enumerable.Range(0, 51).Select(_ => new DetectionTrainingTarget<double>(0, 0.5, 0.5, 0.2, 0.2))
        });
        Assert.Throws<ArgumentException>(() => model.TrainDetections(input, tooMany));
        Assert.Throws<ArgumentException>(() => model.TrainDetections(input,
            new DetectionTrainingBatch<double>(new[] { Array.Empty<DetectionTrainingTarget<double>>(), Array.Empty<DetectionTrainingTarget<double>>() })));
        Assert.Throws<ArgumentException>(() => model.TrainDetections(input,
            new DetectionTrainingBatch<double>(new[] { new[] { new DetectionTrainingTarget<double>(2, 0.5, 0.5, 0.2, 0.2) } })));
        Assert.Empty(model.ForwardModes);
        Assert.False(model.TrainingMode);
        Assert.Equal(0, model.GetLastLoss());
    }

    [Fact]
    public void EveryDetectorFamilyImplementsItsPublishedDetectionObjective()
    {
        foreach (Type family in new[]
                 {
                     typeof(DETR<double>), typeof(RTDETR<double>), typeof(DINO<double>),
                     typeof(YOLOv8<double>), typeof(YOLOv9<double>), typeof(YOLOv10<double>), typeof(YOLOv11<double>),
                     typeof(FasterRCNN<double>), typeof(CascadeRCNN<double>)
                 })
            Assert.True(typeof(IDetectionTrainingModel<double>).IsAssignableFrom(family), family.Name);
    }

    [Fact(Timeout = 180000)]
    public async Task FacadeRejectsANonDetectionModelBeforeAnyParameterMutation()
    {
        await Task.Yield();
        // Semantic detection training never falls back to raw regression: a model without the capability is refused.
        var architecture = new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 4,
            outputSize: 2);
        using var model = new AiDotNet.NeuralNetworks.FeedForwardNeuralNetwork<double>(architecture);
        Assert.False(model is IDetectionTrainingModel<double>);
        using (model.Predict(new Tensor<double>(new[] { 1, 4 }))) { }
        var before = model.GetParameters().ToArray();
        Assert.NotEmpty(before);

        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model);
        using var input = new Tensor<double>(new[] { 1, 3, 64, 64 });
        using var coco = new Tensor<double>(new[] { 1, 1, 5 });
        Assert.Throws<NotSupportedException>(() => builder.TrainDetections(input, EmptyBatch()));
        Assert.Throws<NotSupportedException>(() => builder.TrainCocoDetections(input, coco));
        Assert.Equal(before, model.GetParameters().ToArray());
    }

    [Fact(Timeout = 180000)]
    public async Task RawTrain_PreservesMseAndItsUnambiguousNullContract()
    {
        await Task.Yield();
        using var model = new ObservedDetr();
        var input = new Tensor<double>(new[] { 1, 3, 64, 64 });
        Action<Tensor<double>, Tensor<double>> rawTrain = model.Train;
        var exception = Assert.Throws<TargetInvocationException>(() => rawTrain.DynamicInvoke(input, null));
        Assert.Equal("expectedOutput", Assert.IsType<ArgumentNullException>(exception.InnerException).ParamName);
        Assert.Empty(model.ForwardModes);
        model.Predict(input);
        foreach (var chunk in model.GetParameterStateChunks().Where(chunk => chunk.Role == ParameterSlotRole.Trainable))
            chunk.Tensor.Fill(0);
        Assert.Single(model.GetParameterStateChunks(), chunk => chunk.Role == ParameterSlotRole.Trainable
            && chunk.Tensor.Rank == 1 && chunk.Tensor.Length == 4).Tensor.Fill(0.5);
        rawTrain(input, new Tensor<double>(new[] { 1, 350 }));
        Assert.Equal(1.0 / 7, model.GetLastLoss(), 12); // 200 RAW box outputs at .5, 150 logits at0.
        Assert.False(model.TrainingMode);
    }

    // One filled square per picture, class 0 red and class 1 green, on a dark background; none when size is 0.
    private static (Tensor<float> Image, IReadOnlyList<DetectionTrainingTarget<float>> Objects) Picture(int classId, int left, int top, int size)
    {
        var image = new Tensor<float>(new[] { 3, 64, 64 });
        for (int y = top; y < top + size; y++)
            for (int x = left; x < left + size; x++)
                image[classId, y, x] = 255;
        return (image, size == 0
            ? Array.Empty<DetectionTrainingTarget<float>>()
            : new[] { DetectionTrainingTarget<float>.FromPixelXywh(classId, left, top, size, size, 64, 64) });
    }

    private static List<(Tensor<float> Image, IReadOnlyList<DetectionTrainingTarget<float>> Objects)> Pictures(int count, int seed, bool someEmpty)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        return Enumerable.Range(0, count).Select(i =>
        {
            int size = someEmpty && i % 8 == 7 ? 0 : 20 + random.Next(13);
            return Picture(i % 2, random.Next(65 - size), random.Next(65 - size), size);
        }).ToList();
    }

    private static AiDotNet.Augmentation.Image.BoundingBox<float> Truth(DetectionTrainingTarget<float> target) => new(
        (target.CenterX - (target.Width / 2)) * 64, (target.CenterY - (target.Height / 2)) * 64,
        (target.CenterX + (target.Width / 2)) * 64, (target.CenterY + (target.Height / 2)) * 64);

    private static ObjectDetectorBase<float> CreateDetector(Type definition)
        => Assert.IsAssignableFrom<ObjectDetectorBase<float>>(CreateModel(definition));

    // The smallest variant on 64 x 64 pictures with two classes; setting is the constructor's argument after the options.
    private static IFullModel<float, Tensor<float>, Tensor<float>> CreateModel(Type definition, object? setting = null)
    {
        object options;
        if (definition == typeof(MaskRCNN<>))
            options = new InstanceSegmentationOptions<float> { InputSize = new[] { 64, 64 }, NumClasses = 2, ConfidenceThreshold = 0, MaxDetections = 5 };
        else if (definition == typeof(CRNN<>))
            options = new OCROptions<float>();
        else if (definition == typeof(CRAFT<>) || definition == typeof(DBNet<>) || definition == typeof(EAST<>))
            options = new TextDetectionOptions<float> { InputSize = new[] { 64, 64 }, Size = ModelSize.Nano, BinaryThreshold = 0 };
        else
            options = definition == typeof(DETR<>)
                ? ObjectDetectionPositiveFixture<float>.CreateDetrOptions()
                : ObjectDetectionPositiveFixture<float>.CreateOptions();

        var constructor = definition.MakeGenericType(typeof(float)).GetConstructors()
            .Single(candidate => candidate.GetParameters()[0].ParameterType == options.GetType());
        var arguments = constructor.GetParameters().Select((parameter, i) => i == 0 ? options : setting ?? parameter.DefaultValue).ToArray();
        return Assert.IsAssignableFrom<IFullModel<float, Tensor<float>, Tensor<float>>>(constructor.Invoke(arguments));
    }

    // One training step on one picture, through the builder, with the sample the model learns from.
    private static AiModelResult<float, Tensor<float>, Tensor<float>> TrainOneStep(
        IFullModel<float, Tensor<float>, Tensor<float>> model, Tensor<float> picture)
    {
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1, ValidationFraction = 0 });
        var box = DetectionTrainingTarget<float>.FromPixelXywh(0, 6, 8, 48, 40, 64, 64);
        switch (model)
        {
            case ObjectDetectorBase<float>:
                IReadOnlyList<DetectionTrainingTarget<float>> objects = new[] { box };
                return builder.Build(new[] { (Image: picture, Objects: objects) });
            case MaskRCNN<float>:
                var mask = new Tensor<float>(new[] { 64, 64 });
                for (int y = 8; y < 48; y++)
                    for (int x = 6; x < 54; x++)
                        mask[y, x] = 1;
                IReadOnlyList<InstanceSegmentationTrainingTarget<float>> instances = new[] { new InstanceSegmentationTrainingTarget<float>(box, mask) };
                return builder.Build(new[] { (Image: picture, Objects: instances) });
            case TextDetectorBase<float>:
                IReadOnlyList<TextPolygonTarget> texts = new[] { TextPolygonTarget.FromBox(6, 8, 54, 48, "HI") };
                return builder.Build(new[] { (Image: picture, Texts: texts) });
            case OCRBase<float>:
                return builder.Build(new[] { (Image: picture, Text: "HI") });
            default:
                throw new ArgumentException($"No sample for {model.GetType().Name}.", nameof(model));
        }
    }

    // What the model finds in a picture: classes, confidences and boxes, with the masks or the text where it has them.
    private static object[] Findings(IFullModel<float, Tensor<float>, Tensor<float>> model, Tensor<float> picture) => model switch
    {
        ObjectDetectorBase<float> detector => detector.Detect(picture, 0.0, 0.45).Detections
            .Select(found => (object)(found.ClassId, found.Confidence, found.Box.ToXYXY())).ToArray(),
        MaskRCNN<float> segmenter => segmenter.Segment(picture).Instances
            .Select(found => (object)(found.ClassId, found.Confidence, found.Box.ToXYXY(), string.Join(" ", found.Mask.ToArray()))).ToArray(),
        TextDetectorBase<float> detector => detector.Detect(picture, 0.0).TextRegions
            .Select(found => (object)(found.Confidence, found.RotationAngle, string.Join(" ", found.Polygon))).ToArray(),
        OCRBase<float> recognizer => new object[] { recognizer.RecognizeText(picture) },
        _ => throw new ArgumentException($"No findings for {model.GetType().Name}.", nameof(model)),
    };

    /// <summary>
    /// Members reach the detectors through <c>Build(samples)</c> only: the loss falls, the boxes on pictures the model never saw
    /// overlap the truth better than always answering the average training box, and a reopened model finds the same boxes.
    /// </summary>
    [Fact(Timeout = 900000)]
    public async Task BuildSamples_YoloFindsObjectsInUnseenPictures_AndReopensTheSame()
    {
        await Task.Yield();
        var training = Pictures(56, seed: 3, someEmpty: true);
        var unseen = Pictures(8, seed: 4, someEmpty: false);
        using var model = new YOLOv8<float>(ObjectDetectionPositiveFixture<float>.CreateOptions());

        var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 60, EarlyStoppingPatience = 0 })
            .Build(training);

        var history = result.GetTrainingMetricsHistory();
        Assert.NotNull(history);
        var losses = history["train_loss"];
        Assert.Equal(60, losses.Count);
        Assert.Equal(60, history["validation_loss"].Count);
        Assert.True(losses[59] < losses[0] * 0.5, $"The loss did not halve: {losses[0]} -> {losses[59]}.");

        var objects = training.SelectMany(picture => picture.Objects).ToList();
        var average = Truth(new DetectionTrainingTarget<float>(0, objects.Average(o => o.CenterX), objects.Average(o => o.CenterY),
            objects.Average(o => o.Width), objects.Average(o => o.Height)));
        using var reopened = new YOLOv8<float>(ObjectDetectionPositiveFixture<float>.CreateOptions());
        reopened.Deserialize(model.Serialize());
        double found = 0, guessed = 0;
        foreach (var (image, truths) in unseen)
        {
            var truth = Truth(Assert.Single(truths));
            var picture = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.Reshape(image, new[] { 1, 3, 64, 64 });
            var detections = model.Detect(picture, 0.001, 0.45).Detections;
            var best = detections.OrderByDescending(detection => detection.Confidence).FirstOrDefault();
            found += best is null ? 0 : best.Box.IoU(truth);
            guessed += average.IoU(truth);

            var again = reopened.Detect(picture, 0.001, 0.45).Detections;
            Assert.Equal(detections.Select(d => (d.ClassId, d.Confidence, d.Box.ToXYXY())), again.Select(d => (d.ClassId, d.Confidence, d.Box.ToXYXY())));
        }

        Assert.True(found > guessed, $"Mean overlap {found / unseen.Count:F3} against {guessed / unseen.Count:F3} for the average box.");
    }

    /// <summary>
    /// Every detector trains through the same path with a picture without objects among the samples, and measuring its objective
    /// changes neither the model nor the next measurement.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData(typeof(YOLOv8<>))]
    [InlineData(typeof(YOLOv9<>))]
    [InlineData(typeof(YOLOv10<>))]
    [InlineData(typeof(YOLOv11<>))]
    [InlineData(typeof(DETR<>))]
    [InlineData(typeof(DINO<>))]
    [InlineData(typeof(RTDETR<>))]
    [InlineData(typeof(FasterRCNN<>))]
    [InlineData(typeof(CascadeRCNN<>))]
    public async Task BuildSamples_TrainsEveryDetector_AndEvaluatingLeavesItAlone(Type definition)
    {
        await Task.Yield();
        using var model = CreateDetector(definition);
        var samples = new List<(Tensor<float> Image, IReadOnlyList<DetectionTrainingTarget<float>> Objects)>
        {
            Picture(0, 6, 8, 24), Picture(1, 30, 28, 30), Picture(0, 0, 0, 0),
        };
        var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1, ValidationFraction = 0 })
            .Build(samples);

        double loss = Assert.Single(result.GetTrainingMetricsHistory()?["train_loss"] ?? new List<double>());
        Assert.True(loss > 0 && !double.IsNaN(loss) && !double.IsInfinity(loss), $"loss {loss}");

        var objective = Assert.IsAssignableFrom<ISampleObjectiveModel<float,
            (Tensor<float> Image, IReadOnlyList<DetectionTrainingTarget<float>> Objects)>>(model);
        float lastLoss = model.GetLastLoss();
        float first = objective.EvaluateTrainingObjective(samples[0]);
        Assert.Equal(first, objective.EvaluateTrainingObjective(samples[0]));
        Assert.Equal(lastLoss, model.GetLastLoss());
    }

    /// <summary>
    /// Every model that trains on pictures through the builder is saved with its result and reopened from the file alone: it
    /// finds the same boxes, masks or text, and so does a copy. A constructor setting other than the default comes back too.
    /// </summary>
    [Theory(Timeout = 600000)]
    [InlineData(typeof(YOLOv8<>), null)]
    [InlineData(typeof(YOLOv9<>), null)]
    [InlineData(typeof(YOLOv10<>), null)]
    [InlineData(typeof(YOLOv10<>), false)]
    [InlineData(typeof(YOLOv11<>), null)]
    [InlineData(typeof(DETR<>), null)]
    [InlineData(typeof(DINO<>), null)]
    [InlineData(typeof(RTDETR<>), null)]
    [InlineData(typeof(FasterRCNN<>), null)]
    [InlineData(typeof(CascadeRCNN<>), null)]
    [InlineData(typeof(CascadeRCNN<>), 2)]
    [InlineData(typeof(MaskRCNN<>), null)]
    [InlineData(typeof(CRAFT<>), null)]
    [InlineData(typeof(DBNet<>), null)]
    [InlineData(typeof(DBNet<>), 40.0)]
    [InlineData(typeof(EAST<>), null)]
    [InlineData(typeof(EAST<>), false)]
    [InlineData(typeof(CRNN<>), null)]
    public async Task BuildSamples_EveryModelReopensAndFindsTheSame(Type definition, object? setting)
    {
        await Task.Yield();
        var model = CreateModel(definition, setting);
        var picture = new Tensor<float>(new[] { 1, 3, 64, 64 });
        SyntheticTextImages.Draw(picture, 0, "HI", 6, 8, 4, 255);
        var untrained = model.Predict(picture).ToArray();

        var result = TrainOneStep(model, picture);
        var reopened = new AiModelResult<float, Tensor<float>, Tensor<float>>();
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
            reopened.Deserialize(result.Serialize());

        Assert.NotNull(reopened.Model);
        Assert.NotSame(model, reopened.Model);
        Assert.IsType(model.GetType(), reopened.Model);
        var trained = model.Predict(picture).ToArray();
        Assert.NotEqual(untrained, trained);
        // NaN equals NaN here, so a diverged step would compare nothing.
        Assert.DoesNotContain(trained, float.IsNaN);
        Assert.Equal(trained, reopened.Model.Predict(picture).ToArray());
        var copy = model.DeepCopy();
        Assert.NotSame(model, copy);
        Assert.Equal(trained, copy.Predict(picture).ToArray());

        // One step need not find anything: CRAFT's decoder has fixed score thresholds, and the proposal networks of Cascade
        // and Mask R-CNN can move every box off the picture. Their raw outputs are compared above.
        var findings = Findings(model, picture);
        if (model is not (CRAFT<float> or CascadeRCNN<float> or MaskRCNN<float>)) Assert.NotEmpty(findings);
        Assert.Equal(findings, Findings(reopened.Model, picture));
        Assert.Equal(findings, Findings(copy, picture));
        (copy as IDisposable)?.Dispose();
        (reopened.Model as IDisposable)?.Dispose();
        (model as IDisposable)?.Dispose();
    }

    /// <summary>
    /// A YOLO file from before the running statistics of its head were saved is refused: it used to open and answer with the
    /// statistics of a new head.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData(typeof(YOLOv8<>))]
    [InlineData(typeof(YOLOv9<>))]
    [InlineData(typeof(YOLOv10<>))]
    [InlineData(typeof(YOLOv11<>))]
    public async Task Deserialize_RefusesAYoloSavedWithoutItsHeadStatistics(Type definition)
    {
        await Task.Yield();
        using var model = CreateDetector(definition);
        var picture = new Tensor<float>(new[] { 1, 3, 64, 64 });
        SyntheticTextImages.Draw(picture, 0, "HI", 6, 8, 4, 255);
        model.Predict(picture);

        using var older = CreateDetector(definition);
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            var saved = model.Serialize();
            older.Deserialize(saved);
            var refused = Assert.Throws<System.IO.InvalidDataException>(() => older.Deserialize(EarlierPayload.WithoutStatistics(
                saved, model.GetParameterStateChunks(), chunk => chunk.StableId.IndexOf("head", StringComparison.OrdinalIgnoreCase) >= 0)));
            Assert.Contains("Train the model again", refused.Message);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task BuildSamples_StopsBeforeTheNextStep()
    {
        await Task.Yield();
        using var model = new ObservedDetr();
        using var stop = new CancellationTokenSource();
        int forwards = 0;
        model.OnTrainingForward = () =>
        {
            // The first step runs a warm-up forward and a training forward; the third is the second of an epoch's four steps.
            if (++forwards == 3) stop.Cancel();
        };
        var samples = Enumerable.Range(0, 16).Select(_ => (Image: new Tensor<double>(new[] { 3, 64, 64 }),
            Objects: (IReadOnlyList<DetectionTrainingTarget<double>>)Array.Empty<DetectionTrainingTarget<double>>())).ToList();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 5, ValidationFraction = 0 })
            .BuildAsync(samples, stop.Token);

        Assert.Equal(3, forwards);
        Assert.Contains("cancelled during epoch 1", result.StopReason);
        Assert.Same(model, result.Model);
    }

    [Fact(Timeout = 600000)]
    public async Task BuildSamples_TheSeedDecidesTheRun()
    {
        await Task.Yield();
        double[] Losses(int seed)
        {
            using var model = CreateDetector(typeof(DETR<>));
            return new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 2, ValidationFraction = 0, Seed = seed })
                .Build(Pictures(6, seed: 5, someEmpty: false)).GetTrainingMetricsHistory()?["train_loss"].ToArray() ?? Array.Empty<double>();
        }

        var first = Losses(1);
        Assert.Equal(2, first.Length);
        Assert.Equal(first, Losses(1));
        Assert.NotEqual(first, Losses(2));
    }

    [Fact]
    public void BuildSamples_MapsObjectsOntoThePaddedInput()
    {
        // 48 x 64 keeps its size and gets 16 rows below it, so heights shrink to 48/64 and widths stay.
        var transform = DetectionImageTransform.Create(ImageResizeMode.ShortestEdge, 48, 64, 64, 64);
        var target = Assert.Single(DetectionImageTransform.PadTargets(transform,
            new[] { new DetectionTrainingTarget<double>(1, 0.5, 0.5, 0.25, 0.5) }));
        Assert.Equal((1, 0.5, 0.375, 0.25, 0.375), (target.ClassId, target.CenterX, target.CenterY, target.Width, target.Height));
    }

    private static DetectionTrainingBatch<double> EmptyBatch() => new(new[] { Array.Empty<DetectionTrainingTarget<double>>() });

    private sealed class ObservedDetr : DETR<double>
    {
        internal ObservedDetr() : base(ObjectDetectionPositiveFixture<double>.CreateDetrOptions()) { }
        internal List<bool> ForwardModes { get; } = new();
        internal Action? OnTrainingForward { get; set; }
        internal bool TrainingMode => IsTrainingMode;
        protected override List<Tensor<double>> Forward(Tensor<double> input)
        {
            ForwardModes.Add(IsTrainingMode);
            return base.Forward(input); // Observe the real numerical path; do not replace its outputs.
        }
        internal override List<Tensor<double>> ForwardTrainingLayers(Tensor<double> input)
        {
            ForwardModes.Add(IsTrainingMode);
            OnTrainingForward?.Invoke();
            return base.ForwardTrainingLayers(input);
        }
    }
}

/// <summary>A model payload as it was written before some running statistics were part of the parameter vector.</summary>
internal static class EarlierPayload
{
    internal static byte[] WithoutStatistics<T>(byte[] saved, IEnumerable<ParameterChunk<T>> chunks, Func<ParameterChunk<T>, bool> where)
    {
        using var reader = new System.IO.BinaryReader(new System.IO.MemoryStream(saved));
        using var older = new System.IO.MemoryStream();
        using var writer = new System.IO.BinaryWriter(older);
        writer.Write(reader.ReadInt32());
        writer.Write(reader.ReadString());
        int count = reader.ReadInt32(), removed = 0;
        var kept = new List<byte[]>();
        foreach (var chunk in chunks)
        {
            var values = reader.ReadBytes(chunk.Tensor.Length * sizeof(double));
            count -= chunk.Tensor.Length;
            if (chunk.Role == ParameterSlotRole.Buffer && where(chunk)) removed += chunk.Tensor.Length;
            else kept.Add(values);
        }

        Assert.Equal(0, count);
        Assert.True(removed > 0, "The model has no such statistics.");
        writer.Write(kept.Sum(values => values.Length / sizeof(double)));
        foreach (var values in kept) writer.Write(values);
        writer.Write(reader.ReadBytes((int)(reader.BaseStream.Length - reader.BaseStream.Position)));
        writer.Flush();
        return older.ToArray();
    }
}
