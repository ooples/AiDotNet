using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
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
    public void InpaintingStep_TrainsTheNetworkAndItsDiscriminator(string name)
    {
        using NeuralNetworkBase<double> model = name == "E2FGVI" ? SmallE2fgvi() : SmallProPainter();
        var adversary = model is E2FGVI<double> e2fgvi ? e2fgvi.Adversary : ((ProPainter<double>)model).Adversary;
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
    [InlineData("RIFE")]
    public void TrainingOnlyNetwork_SurvivesSavingAndLoading(string name)
    {
        NeuralNetworkBase<double> New() => name switch
        {
            "E2FGVI" => SmallE2fgvi(),
            "ProPainter" => SmallProPainter(),
            _ => SmallRife(),
        };
        double[] TrainingOnly(NeuralNetworkBase<double> model) => model switch
        {
            E2FGVI<double> e => Values(e.Adversary.DiscriminatorParameters),
            ProPainter<double> p => Values(p.Adversary.DiscriminatorParameters),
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
}
