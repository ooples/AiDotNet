using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.ComputerVision.Segmentation.Semantic;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.ReinforcementLearning.Agents.A2C;
using AiDotNet.ReinforcementLearning.Agents.MADDPG;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The norm a model's own optimizer clips at is the one of its paper or of the authors' training code. Each model names its
/// source beside the value.
/// </summary>
public class PaperGradientClipNormTests
{
    [Theory]
    [InlineData("YOLOv8Seg", 10.0)]
    [InlineData("YOLO11Seg", 10.0)]
    [InlineData("YOLO26Seg", 10.0)]
    [InlineData("FastSAM", 10.0)]
    [InlineData("BiomedParse", 5.0)]
    [InlineData("Sonata", 3.0)]
    [InlineData("Concerto", 3.0)]
    [InlineData("CUPS", 1.0)]
    [InlineData("U2Seg", 1.0)]
    [InlineData("OMGLLaVA", 1.0)]
    [InlineData("PromptNER", 1.0)]
    [InlineData("EoMT", 0.01)]
    [InlineData("EdgeSAM", 0.01)]
    [InlineData("PointTransformerV3", 0.0)]
    [InlineData("ViTAdapter", 0.0)]
    [InlineData("VMamba", 0.0)]
    [InlineData("MobileSAM", 1.0)] // no source gives a norm: the library's default
    public void AModelsOwnOptimizer_ClipsAtTheNormOfItsSource(string model, double norm)
    {
        // The model at the size its family test trains it at.
        var fixture = Assert.Single(typeof(PaperGradientClipNormTests).Assembly.GetTypes(),
            type => type.Name == model + "Tests" && !type.IsAbstract && Factory(type) is not null);
        var network = Factory(fixture)!.Invoke(Activator.CreateInstance(fixture), null);
        using (network as IDisposable)
        {
            double actual = network switch
            {
                NeuralNetworkBase<float> single => OptimizerNorm(single),
                NeuralNetworkBase<double> real => OptimizerNorm(real),
                _ => throw new InvalidOperationException($"{fixture} creates {network?.GetType()}."),
            };
            Assert.Equal(norm, actual);
        }
    }

    [Theory]
    [InlineData(InternImageModelSize.Tiny, 0.0)]
    [InlineData(InternImageModelSize.Base, 0.0)]
    [InlineData(InternImageModelSize.XL, 0.1)]
    [InlineData(InternImageModelSize.Huge, 0.1)]
    public void InternImage_ClipsOnlyAtTheSizesItsConfigurationsClip(InternImageModelSize size, double norm)
    {
        var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3);
        using var model = InternImage<float>.WithWidths(architecture, new InternImageOptions { NumClasses = 3, ModelSize = size },
            new[] { 16, 32, 64, 128 }, new[] { 1, 1, 1, 1 }, 16);
        Assert.Equal(norm, OptimizerNorm(model));
    }

    [Fact]
    public void A2C_ClipsItsValueNetworkAtOneHalf()
    {
        var agent = new A2CAgent<double>(new A2COptions<double>
        {
            StateSize = 3, ActionSize = 2, PolicyHiddenLayers = new List<int> { 4 }, ValueHiddenLayers = new List<int> { 4 },
        });
        var value = typeof(A2CAgent<double>).GetField("_valueNetwork", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(agent);
        Assert.Equal(0.5, OptimizerNorm(Assert.IsAssignableFrom<NeuralNetworkBase<double>>(value)));
    }

    [Fact]
    public void MADDPG_ClipsEveryActorAndCriticAtOneHalf()
    {
        var agent = new MADDPGAgent<double>(new MADDPGOptions<double>
        {
            NumAgents = 2, StateSize = 3, ActionSize = 2,
            ActorHiddenLayers = new List<int> { 4 }, CriticHiddenLayers = new List<int> { 4 },
        });
        foreach (string field in new[] { "_actorNetworks", "_criticNetworks" })
        {
            var networks = Assert.IsAssignableFrom<System.Collections.IEnumerable>(
                typeof(MADDPGAgent<double>).GetField(field, BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(agent));
            var norms = networks.Cast<NeuralNetworkBase<double>>().Select(OptimizerNorm).ToArray();
            Assert.Equal(new[] { 0.5, 0.5 }, norms);
        }
    }

    /// <summary>openai/maddpg clips the gradient of each weight and bias tensor on its own, not all of them together.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MADDPG_ClipsTheGradientOfEachTensorOnItsOwn(bool copied)
    {
        var agent = new MADDPGAgent<double>(new MADDPGOptions<double>
        {
            NumAgents = 2, StateSize = 3, ActionSize = 2,
            ActorHiddenLayers = new List<int> { 4 }, CriticHiddenLayers = new List<int> { 4 },
        });
        var critic = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(
            agent.GetNetworks()[2]); // Actor, target actor, critic, target critic.
        if (copied) critic = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(critic.DeepCopy());
        var input = new Tensor<double>(new[] { 2, 10 }, new Vector<double>(Enumerable.Range(1, 20).Select(i => Math.Sin(i) * 3).ToArray()));
        critic.Train(input, new Tensor<double>(new[] { 2, 1 }, new Vector<double>(new[] { 1e4, 1e4 })));

        var gradients = critic.GetParameterGradients().ToArray();
        // Weights and biases of both dense layers: 10 x 4, 4, 4 x 1, 1.
        Assert.Equal(49, gradients.Length);
        int start = 0;
        var norms = new[] { 40, 4, 4, 1 }.Select(length =>
        {
            var part = gradients.Skip(start).Take(length);
            start += length;
            return Math.Sqrt(part.Sum(value => value * value));
        }).ToArray();
        Assert.All(norms, norm => Assert.InRange(norm, 0.5 - 1e-6, 0.5 + 1e-6));
    }

    /// <summary>A norm the caller assigns holds, also when it equals the library's default.</summary>
    [Theory]
    [InlineData(null, 10.0)]
    [InlineData(1.0, 0.0)] // The network clips, and the optimizer not at the paper's norm.
    [InlineData(2.0, 0.0)]
    public void AnAssignedNorm_IsNotReplacedByThePapers(double? assigned, double optimizerNorm)
    {
        var options = new YOLO11SegOptions { NumClasses = 3 };
        if (assigned is { } norm) options.MaxGradNorm = norm;
        using var model = new YOLO11Seg<float>(new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 3), options: options);

        Assert.Equal(optimizerNorm, OptimizerNorm(model));
        Assert.Equal(assigned ?? 10.0, model.StepMaxGradNorm(model.ResolveTrainingOptimizer()));
    }

    /// <summary>Pretraining clips at the norm the caller assigned, like training.</summary>
    [Fact]
    public void ConcertoPretraining_ClipsAtTheAssignedNorm()
    {
        // Adam divides by its epsilon of 1e-8 once the gradient is far below it, so the weights hardly move.
        Assert.InRange(LargestPretrainingChange(1e-14), 0.0, 1e-5);
        Assert.True(LargestPretrainingChange(null) > 1e-3);
    }

    private static double LargestPretrainingChange(double? norm)
    {
        var options = AiDotNet.Tests.ComputerVision.PointCloud.PointCloudTestOptions.SmallConcerto(4);
        options.PretrainingEpochs = 1;
        options.ImagesPerPointCloud = 1;
        options.IntraModalUpcastLevel = options.CrossModalUpcastLevel = 1;
        options.VisibilityDepthToleranceMeters = 10.0;
        options.LearningRate = 0.01;
        if (norm is { } assigned) options.MaxGradNorm = assigned;
        using var model = new Concerto<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 0, 0, 9, 0), options: options);

        // A 4 x 4 grid of points one metre before the camera, each on the pixel of its own image patch.
        const int grid = 4;
        var random = new Random(3);
        var points = new Tensor<double>(new[] { grid * grid, 3 });
        var input = new Tensor<double>(new[] { grid * grid, 9 });
        for (int i = 0; i < input.Length; i++) input.SetFlat(i, (random.NextDouble() * 2) - 1);
        for (int p = 0; p < grid * grid; p++)
        {
            points[p, 0] = input[p, 0] = p % grid;
            points[p, 1] = input[p, 1] = p / grid;
            points[p, 2] = input[p, 2] = 1.0;
        }

        Tensor<double> Identity(int size)
        {
            var matrix = new Tensor<double>(new[] { size, size });
            for (int i = 0; i < size; i++) matrix[i, i] = 1.0;
            return matrix;
        }

        var features = new Tensor<double>(new[] { grid * grid, 24 }); // The up-cast width of the small backbone.
        for (int i = 0; i < features.Length; i++) features.SetFlat(i, (random.NextDouble() * 2) - 1);
        var depth = new Tensor<double>(new[] { grid, grid });
        for (int i = 0; i < depth.Length; i++) depth.SetFlat(i, 1.0);
        var sample = new ConcertoPretrainingSample<double>
        {
            Input = input,
            PointCoordinates = points,
            Views = new[]
            {
                new ConcertoPairedView<double>
                {
                    ImagePatchFeatures = features, Intrinsics = Identity(3), Extrinsics = Identity(4), DepthMap = depth, PatchGridSize = grid,
                },
            },
        };
        model.Predict(input);
        var before = model.GetParameters().ToArray();
        model.Pretrain(new[] { sample });
        return before.Zip(model.GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max();
    }

    private static MethodInfo? Factory(Type fixture)
        => fixture.GetMethod("CreateNetwork", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public, null, Type.EmptyTypes, null);

    private static double OptimizerNorm<T>(NeuralNetworkBase<T> network)
        => Assert.IsAssignableFrom<GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>>(network.ResolveTrainingOptimizer())
            .TapeStepGradientClipNorm;
}
