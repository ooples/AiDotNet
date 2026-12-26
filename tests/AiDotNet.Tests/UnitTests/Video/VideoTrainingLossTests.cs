using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.FrameInterpolation;
using AiDotNet.Video.Inpainting;
using AiDotNet.Video.Options;
using AiDotNet.Video.Restoration;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>
/// The training losses of the video models against the formulas of their official code (or, for VideoGigaGAN, which has
/// none, of its paper), worked out here on plain numbers.
/// </summary>
public class VideoTrainingLossTests
{
    private const int Size = 16;

    private static IEngine Engine => AiDotNetEngine.Current;

    private static NeuralNetworkArchitecture<double> Arch() => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 3);

    private static Tensor<double> Noise(int seed, double low, double high, params int[] shape)
    {
        var random = new Random(seed);
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = low + (high - low) * random.NextDouble();
        return tensor;
    }

    private static RIFE<double> SmallRife() => new(Arch(), new RIFEOptions { NumFeatures = 8, NumFlowBlocks = 1 });

    private static E2FGVI<double> SmallE2fgvi() => new(Arch(), new E2FGVIOptions { NumFeatures = 8 });

    private static ProPainter<double> SmallProPainter()
        => new(Arch(), new ProPainterOptions { NumFeatures = 8, NumTransformerBlocks = 1, NumHeads = 2 });

    private static STTN<double> SmallSttn()
        => new(Arch(), new STTNOptions { NumFeatures = 8, NumTransformerLayers = 1, NumHeads = 2 });

    private static FuseFormer<double> SmallFuseFormer()
        => new(Arch(), new FuseFormerOptions { NumFeatures = 8, NumTransformerLayers = 1, NumHeads = 2 });

    private static FlowLens<double> SmallFlowLens()
        => new(Arch(), new FlowLensOptions { NumFeatures = 8, NumLevels = 1, NumResBlocks = 1 });

    private static VideoInpaintingBase<double> SmallInpainting(string name) => name switch
    {
        "E2FGVI" => SmallE2fgvi(),
        "ProPainter" => SmallProPainter(),
        "STTN" => SmallSttn(),
        "FuseFormer" => SmallFuseFormer(),
        "FlowLens" => SmallFlowLens(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static InpaintingAdversary<double> AdversaryOf(VideoInpaintingBase<double> model)
        => model.Adversary ?? throw new InvalidOperationException($"{model.GetType().Name} has no discriminator.");

    private static List<string> WarningsOf(Action action)
    {
        var listener = new WarningCollector();
        Trace.Listeners.Add(listener);
        try { action(); }
        finally { Trace.Listeners.Remove(listener); }
        lock (listener.Messages) return listener.Messages.ToList();
    }

    private sealed class WarningCollector : TraceListener
    {
        public List<string> Messages { get; } = new();

        public override void Write(string? message) => Add(message);

        public override void WriteLine(string? message) => Add(message);

        private void Add(string? message)
        {
            if (message is null) return;
            lock (Messages) Messages.Add(message);
        }
    }

    private static VideoGigaGAN<double> SmallVideoGigaGan() => new(Arch(), new VideoGigaGANOptions
        { ScaleFactor = 2, NumFeatures = 8, NumResBlocks = 1, NumStyleLayers = 1, FlowPyramidLevels = 1 });

    private static double[] Values(IEnumerable<Tensor<double>> tensors) => tensors.SelectMany(t => t.ToArray()).ToArray();

    [Fact]
    public void VrtAndMiaVsr_SmoothTheirLossAsTheReleasesDo()
    {
        // KAIR models/loss.py: sqrt(d^2 + 1e-9). BasicSR losses/basic_loss.py: sqrt(d^2 + 1e-12). Both used to add 1e-6.
        var equal = new Vector<double>(new[] { 0.25, 0.5 });
        using var vrt = new VRT<double>(Arch(), new VRTOptions { EmbedDim = 8, NumFrames = 2, NumBlocks = 4, ScaleFactor = 2 });
        using var mia = new MIAVSR<double>(Arch(), new MIAVSROptions
        {
            NumFeatures = 8, NumHeads = 2, WindowSize = 4, FeedForwardRatio = 2, NumPropagationBranches = 2,
            BlocksPerBranch = 1, ScaleFactor = 2, ReconstructionChannels = 8, Seed = 1234,
        });

        Assert.Equal(Math.Sqrt(1e-9), vrt.DefaultLossFunction.CalculateLoss(equal, equal), 12);
        Assert.Equal(Math.Sqrt(1e-12), mia.DefaultLossFunction.CalculateLoss(equal, equal), 12);
    }

    [Fact]
    public void InpaintingReconstruction_WeighsTheHoleAndTheRestByTheirOwnArea()
    {
        // core/trainer.py of E2FGVI and ProPainter: L1(pred m, gt m) / mean(m) + L1(pred (1-m), gt (1-m)) / mean(1-m).
        var prediction = Noise(1, -1, 1, 2, 3, 8, 8);
        var target = Noise(2, -1, 1, 2, 3, 8, 8);
        var mask = new Tensor<double>(new[] { 2, 1, 8, 8 });
        for (int i = 0; i < 5; i++) mask[70 + i] = 1.0;
        double hole = 0, valid = 0;
        for (int i = 0; i < prediction.Length; i++)
        {
            double difference = Math.Abs(prediction[i] - target[i]);
            if (mask[i / 192 * 64 + i % 64] > 0.5) hole += difference;
            else valid += difference;
        }

        double loss = InpaintingAdversary<double>.ReconstructionLoss(prediction, target, mask)[0];

        Assert.Equal(hole / (3 * 5) + valid / (3 * 123), loss, 10);
    }

    [Fact]
    public void InpaintingDiscriminatorLoss_IsHalfTheSumOfBothHinges()
    {
        var real = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 2.0, 0.5, -1.0 }));
        var fake = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { -2.0, 0.5, 1.0 }));

        // relu(1 - real) = 0, 0.5, 2 and relu(1 + fake) = 0, 1.5, 2.
        Assert.Equal((2.5 / 3 + 3.5 / 3) / 2, InpaintingAdversary<double>.DiscriminatorHinge(real, fake)[0], 12);
    }

    [Theory]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    public void InpaintingStep_TrainsTheNetworkAndItsDiscriminator(string name)
    {
        using var model = SmallInpainting(name);
        var adversary = AdversaryOf(model);
        var clip = Noise(3, 0, 255, 2, 3, Size, Size);
        model.Train(clip, clip);
        var weights = model.GetParameters().ToArray();
        var judge = Values(adversary.DiscriminatorParameters);

        model.Train(clip, clip);

        Assert.NotEqual(weights, model.GetParameters().ToArray());
        Assert.NotEqual(judge, Values(adversary.DiscriminatorParameters));
        Assert.InRange(Convert.ToDouble(model.GetLastLoss()), 0.0, 4.0);
        // The discriminator is no part of the model's parameters.
        Assert.Equal(weights.Length, model.GetParameters().Length);
    }

    [Theory]
    [InlineData("E2FGVI")]
    [InlineData("ProPainter")]
    [InlineData("STTN")]
    [InlineData("FuseFormer")]
    [InlineData("FlowLens")]
    [InlineData("RIFE")]
    public void TrainingOnlyNetwork_SurvivesSavingAndLoading(string name)
    {
        NeuralNetworkBase<double> New() => name == "RIFE" ? SmallRife() : SmallInpainting(name);
        double[] TrainingOnly(NeuralNetworkBase<double> model) => model switch
        {
            VideoInpaintingBase<double> v => Values(AdversaryOf(v).DiscriminatorParameters),
            RIFE<double> r => Values(r.Teacher.Trained),
            _ => Array.Empty<double>(),
        };
        using var model = New();
        using var restored = New();
        var clip = Noise(4, 0, 255, 2, 3, Size, Size);
        if (name == "RIFE") model.Train(clip.Reshape(new[] { 6, Size, Size }), Noise(5, 0, 255, 3, Size, Size));
        else model.Train(clip, clip);

        restored.Deserialize(model.Serialize());

        Assert.Equal(TrainingOnly(model), TrainingOnly(restored));
    }

    // A file holds no training-only network when its model never trained, or (the files of master) when it predates them.
    [Theory]
    [InlineData("RIFE", false)]
    [InlineData("RIFE", true)]
    [InlineData("E2FGVI", false)]
    [InlineData("E2FGVI", true)]
    [InlineData("STTN", false)]
    [InlineData("STTN", true)]
    [InlineData("VideoGigaGAN", false)]
    [InlineData("VideoGigaGAN", true)]
    public void AFileWithoutTrainingOnlyNetworks_DropsThoseOfATrainedModel(string name, bool predatesThem)
    {
        const int Seed = 31;
        using var trained = SavedVideoModels.Create(name, Seed);
        using var fresh = SavedVideoModels.Create(name, Seed);
        byte[] file;
        if (predatesThem)
        {
            file = File.ReadAllBytes(Path.Combine(
                AppContext.BaseDirectory, "UnitTests", "Video", "ReferenceData", "saved-a3bc4b64974", name + ".bin"));
        }
        else
        {
            using var untrained = SavedVideoModels.Create(name, Seed);
            file = untrained.Serialize();
        }
        var (input, target) = SavedVideoModels.Batch(name);
        var released = TorchTensorSource.From((string _, int[] shape) =>
            Enumerable.Repeat(0.01, shape.Aggregate(1, (a, b) => a * b)).ToArray());
        if (trained is E2FGVI<float> inpainter) inpainter.LoadFlowTeacher(released);
        if (trained is VideoGigaGAN<float> upscaler) upscaler.LoadPerceptualNetwork(released);
        trained.Train(input, target);
        trained.Train(input, target);
        string[] trainingOnly = name switch
        {
            "RIFE" => new[] { "_teacher" },
            "E2FGVI" => new[] { "_adversary", "_discriminatorOptimizer", "_flowTeacher" },
            "STTN" => new[] { "_adversary", "_discriminatorOptimizer" },
            _ => new[] { "_losses", "_discriminatorOptimizer", "_lpipsNetwork" },
        };
        Assert.All(trainingOnly, field => Assert.NotNull(FieldOf(trained, field)));

        trained.Deserialize(file);
        fresh.Deserialize(file);

        Assert.All(trainingOnly, field => Assert.Null(FieldOf(trained, field)));
        // The network's own optimizer keeps its history when a file is loaded, in every model of the library.
        trained.ResetBaseTrainOptimizerState();
        trained.Train(input, target);
        fresh.Train(input, target);
        var afterOneStep = trained.GetParameters().ToArray();
        trained.Train(input, target);
        fresh.Train(input, target);
        // The steps reach the weights of the loaded layers, not those of layers that the load replaced.
        Assert.NotEqual(afterOneStep, trained.GetParameters().ToArray());
        Assert.Equal(fresh.GetLastLoss(), trained.GetLastLoss());
        Assert.Equal(fresh.GetParameters().ToArray(), trained.GetParameters().ToArray());
        Assert.Equal(TrainingOnly(fresh), TrainingOnly(trained));
        using var reloaded = SavedVideoModels.Create(name, Seed);
        reloaded.Deserialize(trained.Serialize());
        Assert.Equal(trained.GetParameters().ToArray(), reloaded.GetParameters().ToArray());

        static float[] TrainingOnly(NeuralNetworkBase<float> model) => (model switch
        {
            VideoInpaintingBase<float> v => v.Adversary?.DiscriminatorParameters,
            RIFE<float> r => r.Teacher.Trained,
            VideoGigaGAN<float> g => g.Losses.DiscriminatorParameters,
            _ => null,
        } ?? throw new ArgumentOutOfRangeException(nameof(model))).SelectMany(tensor => tensor.ToArray()).ToArray();
    }

    [Fact]
    public void E2fgvi_WithAnEarlierFilesFlowNetwork_SaysWhyTheFlowLossCannotUseIt()
    {
        using var model = (E2FGVI<float>)SavedVideoModels.Create("E2FGVI");
        model.Deserialize(File.ReadAllBytes(Path.Combine(
            AppContext.BaseDirectory, "UnitTests", "Video", "ReferenceData", "saved-a3bc4b64974", "E2FGVI.bin")));
        model.LoadFlowTeacher(TorchTensorSource.From((string _, int[] shape) => new double[shape.Aggregate(1, (a, b) => a * b)]));
        var (input, target) = SavedVideoModels.Batch("E2FGVI");

        var error = Assert.Throws<InvalidOperationException>(() => model.Train(input, target));

        Assert.Contains("reads 4 channels", error.Message);
        Assert.Contains("FlowTeacherWeightsPath", error.Message);
        Assert.Contains("Train a new model", error.Message);
    }

    private static object? FieldOf(object owner, string name)
    {
        for (Type? type = owner.GetType(); type is not null; type = type.BaseType)
            if (type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly) is { } field)
                return field.GetValue(owner);
        throw new MissingFieldException(owner.GetType().Name, name);
    }

    [Fact]
    public void CharbonnierLoss_KeepsItsSmoothingInHalf()
    {
        // The released epsilon is 1e-6. Its square, 1e-12, is zero in Half; the loss of equal frames is still epsilon.
        var loss = new AiDotNet.LossFunctions.CharbonnierLoss<Half>(1e-6);
        var target = new Tensor<Half>(new[] { 1, 4 }, new Vector<Half>(new[] { (Half)0.5, (Half)0.25, (Half)0, (Half)1 }));
        Assert.Equal((Half)1e-6, loss.ComputeTapeLoss(target, target)[0]);
        Assert.Equal((Half)1e-6, loss.CalculateLoss(target.ToVector(), target.ToVector()));

        // d / sqrt(d^2 + 1e-12) / 4: zero without a difference, a quarter up or down with one.
        var predicted = new Tensor<Half>(new[] { 1, 4 }, new Vector<Half>(new[] { (Half)0.5, (Half)0.75, (Half)0, (Half)0.5 }));
        using var tape = new GradientTape<Half>();
        var value = loss.ComputeTapeLoss(predicted, target);
        Assert.Equal(0.25, (double)value[0], 3);
        var gradients = tape.ComputeGradients(value, new[] { predicted, target });
        Assert.Equal(new[] { 0.0, 0.25, 0.0, -0.25 }, gradients[predicted].ToArray().Select(g => (double)g));
        Assert.Equal(new[] { 0.0, -0.25, 0.0, 0.25 }, gradients[target].ToArray().Select(g => (double)g));
    }

    [Fact]
    public void RifeLaplacianLoss_IsZeroForEqualFramesAndIgnoresAConstantOffset()
    {
        // A level is the image minus its blurred self, so a constant offset cancels. 64 needs no padding; 48 is padded.
        var frame = Noise(6, 0, 1, 1, 3, 64, 64);
        var shifted = frame.Clone();
        for (int i = 0; i < shifted.Length; i++) shifted[i] += 0.1;

        Assert.Equal(0.0, RifeLosses.Laplacian(Engine, frame, frame)[0], 12);
        Assert.Equal(0.0, RifeLosses.Laplacian(Engine, shifted, frame)[0], 10);

        var small = Noise(7, 0, 1, 1, 3, 48, 48);
        Assert.Equal(0.0, RifeLosses.Laplacian(Engine, small, small)[0], 12);
        Assert.True(RifeLosses.Laplacian(Engine, Noise(8, 0, 1, 1, 3, 48, 48), small)[0] > 0.1);
    }

    [Fact]
    public void RifeDistillation_FollowsTheTeacherOnlyWhereItIsBetterByTheMargin()
    {
        // model/IFNet.py: mean(sqrt(mean((flow_tea - flow)^2, 1)) * (|merged - gt| > |merged_tea - gt| + 0.01)).
        var target = new Tensor<double>(new[] { 1, 3, 1, 3 });
        var student = new Tensor<double>(new[] { 1, 3, 1, 3 });
        var teacher = new Tensor<double>(new[] { 1, 3, 1, 3 });
        var flow = new Tensor<double>(new[] { 1, 4, 1, 3 });
        var teacherFlow = new Tensor<double>(new[] { 1, 4, 1, 3 });
        double[] error = { 0.5, 0.205, 0.0 };
        for (int x = 0; x < 3; x++)
        {
            for (int c = 0; c < 3; c++)
            {
                student[c * 3 + x] = error[x];
                teacher[c * 3 + x] = 0.2;
            }
            for (int c = 0; c < 4; c++) teacherFlow[c * 3 + x] = 1.0 + x + c;
        }

        // Only the first pixel counts: its student is worse by 0.3, the second one's only by 0.005.
        double expected = Math.Sqrt((1 + 4 + 9 + 16) / 4.0) / 3;
        Assert.Equal(expected, RifeLosses.Distillation(Engine, flow, teacherFlow, student, teacher, target)[0], 8);
    }

    [Fact]
    public void RifeStep_TrainsTheTeacherWithTheNetwork()
    {
        using var model = SmallRife();
        var pair = Noise(9, 0, 255, 6, Size, Size);
        var middle = Noise(10, 0, 255, 3, Size, Size);
        model.Train(pair, middle);
        var weights = model.GetParameters().ToArray();
        var teacher = Values(model.Teacher.Trained);

        model.Train(pair, middle);

        Assert.NotEqual(weights, model.GetParameters().ToArray());
        Assert.NotEqual(teacher, Values(model.Teacher.Trained));
        Assert.Equal(weights.Length, model.GetParameters().Length);
    }

    [Fact]
    public void VideoGigaGanReconstruction_WeighsTheCharbonnierLossByTen()
    {
        var output = Noise(11, 0, 1, 2, 3, Size, Size);
        var target = Noise(12, 0, 1, 2, 3, Size, Size);
        double sum = 0;
        for (int i = 0; i < output.Length; i++) sum += Math.Sqrt(Math.Pow(output[i] - target[i], 2) + 1e-12);

        var losses = new VideoGigaGanLosses<double>(3);
        double plain = losses.Reconstruction(output, target, null, 5.0)[0];
        var lpips = new LpipsVgg16<double>();
        double perceptual = lpips.Loss(Signed(output), Signed(target))[0];

        Assert.Equal(10 * sum / output.Length, plain, 9);
        Assert.True(perceptual > 0);
        Assert.Equal(plain + 5 * perceptual, losses.Reconstruction(output, target, lpips, 5.0)[0], 9);

        static Tensor<double> Signed(Tensor<double> unit)
        {
            var result = unit.Clone();
            for (int i = 0; i < result.Length; i++) result[i] = 2 * result[i] - 1;
            return result;
        }
    }

    [Fact]
    public void VideoGigaGanStep_TrainsTheGeneratorAndTheDiscriminator()
    {
        using var model = SmallVideoGigaGan();
        var low = Noise(13, 0, 255, 2, 3, Size, Size);
        var high = Noise(14, 0, 255, 2, 3, 2 * Size, 2 * Size);
        model.Train(low, high);
        var weights = model.GetParameters().ToArray();
        var judge = Values(model.Losses.DiscriminatorParameters);

        model.Train(low, high);

        double loss = Convert.ToDouble(model.GetLastLoss());
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        Assert.NotEqual(weights, model.GetParameters().ToArray());
        Assert.NotEqual(judge, Values(model.Losses.DiscriminatorParameters));
        Assert.DoesNotContain(Values(model.Losses.DiscriminatorParameters), double.IsNaN);
    }

    [Theory]
    [InlineData("STTN", 64, 1e-4)]
    [InlineData("FuseFormer", 32, 1e-4)]
    [InlineData("E2FGVI", 32, 1e-4)]
    [InlineData("FlowLens", 32, 2.5e-5)]
    [InlineData("ProPainter", 32, 1e-4)]
    public void InpaintingRelease_SetsTheDiscriminatorWidthAndTheRate(string name, int width, double rate)
    {
        // nf in the Discriminator class and "lr" in the configuration file of each release.
        using var model = SmallInpainting(name);
        var clip = Noise(15, 0, 255, 2, 3, Size, Size);
        model.Train(clip, clip);
        var adversary = AdversaryOf(model);

        Assert.Contains(adversary.DiscriminatorParameters, t => t.Rank == 5 && t.Shape[0] == width && t.Shape[1] == 3);
        Assert.Contains(adversary.DiscriminatorParameters, t => t.Rank == 5 && t.Shape[0] == 4 * width);
        Assert.Equal(rate, adversary.ReleaseAdam(model).GetCurrentLearningRate(), 12);
    }

    [Fact]
    public void E2fgvi_WithoutASpyNet_SaysOnceThatItLeavesTheFlowLossOut()
    {
        using var model = SmallE2fgvi();
        var clip = Noise(16, 0, 255, 2, 3, Size, Size);

        var warnings = WarningsOf(() =>
        {
            model.Train(clip, clip);
            model.Train(clip, clip);
        });

        Assert.Single(warnings, m => m.Contains("E2FGVI trains without the flow completion loss"));
    }

    [Fact]
    public void E2fgvi_WithASpyNet_ComparesItsFlowsWithIt()
    {
        // A SPyNet of zero weights and a constant last bias: the flow doubles and gains the bias at each of its six levels.
        const double Bias = 0.01;
        var source = TorchTensorSource.From((string name, int[] shape) =>
        {
            var values = new double[shape.Aggregate(1, (a, b) => a * b)];
            if (name.EndsWith(".basic_module.4.conv.bias")) for (int i = 0; i < values.Length; i++) values[i] = Bias;
            return values;
        });
        var teacher = new SpyNetTeacher<double>();
        teacher.Load(source);
        var frames = Noise(17, 0, 1, 1, 3, 32, 32);
        var flow = teacher.Flow(frames, frames);
        for (int i = 0; i < flow.Length; i++) Assert.Equal(63 * Bias, flow[i], 10);

        using var model = SmallE2fgvi();
        var clip = Noise(18, 0, 255, 2, 3, Size, Size);
        model.Train(clip, clip);
        model.LoadFlowTeacher(source);
        var warnings = WarningsOf(() => model.Train(clip, clip));
        Assert.DoesNotContain(warnings, m => m.Contains("flow completion loss"));

        using var restored = SmallE2fgvi();
        restored.Deserialize(model.Serialize());
        warnings = WarningsOf(() => restored.Train(clip, clip));
        Assert.DoesNotContain(warnings, m => m.Contains("flow completion loss"));
    }

    [Fact]
    public void VideoGigaGan_WithoutLpipsWeights_LeavesTheTermOutAndSaysSoOnce()
    {
        using var model = SmallVideoGigaGan();
        var low = Noise(19, 0, 255, 2, 3, Size, Size);
        var high = Noise(20, 0, 255, 2, 3, 2 * Size, 2 * Size);

        var warnings = WarningsOf(() =>
        {
            model.Train(low, high);
            model.Train(low, high);
        });

        Assert.Single(warnings, m => m.Contains("VideoGigaGAN") && m.Contains("trains without the LPIPS term"));
    }

    [Fact]
    public void LpipsWeights_AreReadByTheirReleasedNames()
    {
        var asked = new List<string>();
        var lpips = new LpipsVgg16<double>();
        lpips.Load(TorchTensorSource.From((string name, int[] shape) =>
        {
            asked.Add(name);
            return new double[shape.Aggregate(1, (a, b) => a * b)];
        }));

        Assert.Equal(13 * 2 + 5, asked.Count);
        Assert.Contains("features.28.weight", asked);
        Assert.Contains("lin4.model.1.weight", asked);
        Assert.Equal(0.0, lpips.Loss(Noise(21, -1, 1, 1, 3, 16, 16), Noise(22, -1, 1, 1, 3, 16, 16))[0], 12);
    }

    [Fact]
    public void RifeTeacher_LearnsUnderGradientAccumulationToo()
    {
        using var model = SmallRife();
        var pairs = Noise(23, 0, 255, 2, 6, Size, Size);
        var middles = Noise(24, 0, 255, 2, 3, Size, Size);
        model.Train(pairs, middles);
        var weights = model.GetParameters().ToArray();
        var teacher = Values(model.Teacher.Trained);

        model.TrainWithGradientAccumulation(pairs, middles, 1);

        Assert.NotEqual(weights, model.GetParameters().ToArray());
        Assert.NotEqual(teacher, Values(model.Teacher.Trained));
    }

    [Fact]
    public void AccumulationOnAnInpaintingModel_SaysThatItsOwnObjectiveIsLeftOut()
    {
        using var model = SmallSttn();
        var clip = Noise(25, 0, 255, 2, 3, Size, Size);

        var warnings = WarningsOf(() => model.TrainWithGradientAccumulation(clip, clip, 1));

        Assert.Single(warnings, m => m.Contains("STTN") && m.Contains("gradient accumulation cannot take"));
    }

    [Fact]
    public void WeightPaths_AreReadAtTheFirstTrainingStep()
    {
        string folder = Path.Combine(Path.GetTempPath(), "aidotnet-video-weights-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            var clip = Noise(27, 0, 255, 2, 3, Size, Size);
            var large = Noise(28, 0, 255, 2, 3, 2 * Size, 2 * Size);
            var gan = new VideoGigaGANOptions
            {
                ScaleFactor = 2, NumFeatures = 8, NumResBlocks = 1, NumStyleLayers = 1, FlowPyramidLevels = 1, LpipsWeightsPath = folder,
            };
            // Half of the two published files is an error that names both.
            WriteSafetensors(Path.Combine(folder, "linear.safetensors"),
                new[] { 64, 128, 256, 512, 512 }.Select((n, k) => ($"lin{k}.model.1.weight", new[] { 1, n, 1, 1 })));
            using var upscaler = new VideoGigaGAN<double>(Arch(), gan);
            var error = Assert.Throws<InvalidDataException>(() => upscaler.Train(clip, large));
            Assert.Contains("vgg16-397923af.pth", error.Message);

            int[] places = { 0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28 };
            int[] widths = { 3, 64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512 };
            WriteSafetensors(Path.Combine(folder, "classifier.safetensors"), places.SelectMany((place, i) => new[]
            {
                ($"features.{place}.weight", new[] { widths[i + 1], widths[i], 3, 3 }), ($"features.{place}.bias", new[] { widths[i + 1] }),
            }));
            Assert.DoesNotContain(WarningsOf(() => upscaler.Train(clip, large)), m => m.Contains("LPIPS"));

            string spyNet = Path.Combine(folder, "spynet.safetensors");
            var options = new E2FGVIOptions { NumFeatures = 8, FlowTeacherWeightsPath = spyNet };
            using var inpainter = new E2FGVI<double>(Arch(), options);
            Assert.Throws<FileNotFoundException>(() => inpainter.Train(clip, clip));

            int[] flow = { 8, 32, 64, 32, 16, 2 };
            WriteSafetensors(spyNet, Enumerable.Range(0, 30).SelectMany(i => new[]
            {
                ($"basic_module.{i / 5}.basic_module.{i % 5}.conv.weight", new[] { flow[i % 5 + 1], flow[i % 5], 7, 7 }),
                ($"basic_module.{i / 5}.basic_module.{i % 5}.conv.bias", new[] { flow[i % 5 + 1] }),
            }));
            Assert.DoesNotContain(WarningsOf(() => inpainter.Train(clip, clip)), m => m.Contains("flow completion loss"));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    // Tensors of 0.01, which is enough to read them by name and shape.
    private static void WriteSafetensors(string path, IEnumerable<(string Name, int[] Shape)> tensors)
    {
        var entries = tensors.Select(t => (t.Name, t.Shape, Count: t.Shape.Aggregate(1, (a, b) => a * b))).ToArray();
        long offset = 0;
        var header = new List<string>();
        foreach (var (name, shape, count) in entries)
        {
            header.Add($"\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{string.Join(",", shape)}],\"data_offsets\":[{offset},{offset + 4L * count}]}}");
            offset += 4L * count;
        }
        byte[] json = System.Text.Encoding.UTF8.GetBytes("{" + string.Join(",", header) + "}");
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write((long)json.Length);
        writer.Write(json);
        foreach (var entry in entries)
            for (int i = 0; i < entry.Count; i++) writer.Write(0.01f);
    }

    // One model of each group, saved by master at a3bc4b64974 after one training step, before any of them had a network that
    // exists only for training. The text file beside each holds the sum and the number of its parameters.
    [Theory]
    [InlineData("RIFE")]
    [InlineData("E2FGVI")]
    [InlineData("STTN")]
    [InlineData("VideoGigaGAN")]
    [InlineData("VRT")]
    public void AModelSavedByMaster_LoadsAndTrainsOn(string name)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "UnitTests", "Video", "ReferenceData", "saved-a3bc4b64974", name);
        var expected = File.ReadAllText(path + ".txt").Split(' ');
        using NeuralNetworkBase<float> model = SavedVideoModels.Create(name);

        model.Deserialize(File.ReadAllBytes(path + ".bin"));

        var weights = model.GetParameters().ToArray();
        Assert.Equal(int.Parse(expected[1]), weights.Length);
        Assert.Equal(double.Parse(expected[0], System.Globalization.CultureInfo.InvariantCulture), weights.Sum(w => (double)w), 6);
        var (input, target) = SavedVideoModels.Batch(name);
        model.Train(input, target);
        Assert.NotEqual(weights, model.GetParameters().ToArray());
        Assert.False(float.IsNaN(model.GetLastLoss()));
    }
}
