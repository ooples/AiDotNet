using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Exceptions;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The 3D U-Net (Cicek et al. 2016) against a PyTorch network with the paper's parameter count
/// (tools/reference-data/unet3d_reference.py). Both sides fill the weights and volumes from the same hash.
/// </summary>
public class UNet3DPaperTests
{
    private const int Stride = 5;   // the generator's STRIDE

    private static readonly Lazy<JsonElement> Data = new(() => SegmentationReferenceData.Load("unet3d_reference.json").Root);

    private sealed record Case(int Inputs, int Classes, int Steps, bool Padding, int[] Size, double[]? Weights, int? Ignored);

    private static Case Settings(string name) => name switch
    {
        "weighted" => new(2, 3, 3, true, new[] { 8, 8, 16 }, new[] { 1.0, 2.0, 0.3 }, 3),
        "unpadded" => new(1, 2, 2, false, new[] { 18, 18, 20 }, null, null),
        _ => new(1, 1, 2, true, new[] { 4, 6, 8 }, null, null),
    };

    private static NeuralNetworkArchitecture<T> Architecture<T>(int[] size, int classes, NeuralNetworkTaskType task) =>
        new(inputType: InputType.ThreeDimensional, taskType: task, inputDepth: size[0], inputHeight: size[1], inputWidth: size[2], outputSize: classes);

    private static UNet3D<double> Build(Case c, bool ownStatistics = true, ILossFunction<double>? loss = null,
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null) => new(
        Architecture<double>(c.Size, c.Classes, c.Classes > 1 ? NeuralNetworkTaskType.MultiClassClassification : NeuralNetworkTaskType.BinaryClassification),
        optimizer, loss,
        new UNet3DOptions
        {
            VoxelResolution = c.Padding ? 8 : 18, NumEncoderBlocks = c.Steps, BaseFilters = 2, InputChannels = c.Inputs, LearningRate = 0.01,
            UsePadding = c.Padding, NormalizeWithCurrentStatistics = ownStatistics, ClassWeights = c.Weights, IgnoredLabel = c.Ignored
        });

    private static UNet3D<double> Filled(Case c, bool ownStatistics = true, ILossFunction<double>? loss = null,
        IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null)
    {
        var network = Build(c, ownStatistics, loss, optimizer);
        network.LoadTorchWeights(TorchTensorSource.From(Values));
        return network;
    }

    // The generator's values().
    private static double[] Values(string name, int[] shape)
    {
        uint seed = SegmentationReferenceData.NameHash(name);
        var values = new double[shape.Aggregate(1, (a, b) => a * b)];
        double scale = shape.Length > 1 ? Math.Sqrt(6.0 / shape.Skip(1).Aggregate(1, (a, b) => a * b)) : 0;
        for (int i = 0; i < values.Length; i++)
        {
            double u = SegmentationReferenceData.Uniform(seed, i);
            values[i] = shape.Length > 1 ? scale * u
                : name.EndsWith("running_var", StringComparison.Ordinal) ? 1 + 0.5 * u
                : name.EndsWith("weight", StringComparison.Ordinal) ? 1 + 0.2 * u
                : 0.1 * u;
        }
        return values;
    }

    private static Tensor<double> Volumes(Case c)
    {
        var x = new Tensor<double>(new[] { 2, c.Inputs }.Concat(c.Size).ToArray());
        uint seed = SegmentationReferenceData.NameHash("volume");
        for (int i = 0; i < x.Length; i++) x[i] = SegmentationReferenceData.Uniform(seed, i);
        return x;
    }

    private static Tensor<double> Labels(Case c)
    {
        var labels = new Tensor<double>(new[] { 2 }.Concat(c.Size).ToArray());
        int kinds = c.Classes == 1 ? 2 : c.Classes + (c.Ignored is null ? 0 : 1);
        for (int i = 0; i < labels.Length; i++) labels[i] = i * 7 / 5 % kinds;
        return labels;
    }

    private static Tensor<double> OneHot(Tensor<double> labels, int classes)
    {
        int voxels = labels.Length / labels.Shape[0];
        var target = new Tensor<double>(new[] { labels.Shape[0], classes, labels.Shape[1], labels.Shape[2], labels.Shape[3] });
        for (int b = 0; b < labels.Shape[0]; b++)
            for (int v = 0; v < voxels; v++)
                if (labels[b * voxels + v] < classes) target[(b * classes + (int)labels[b * voxels + v]) * voxels + v] = 1;
        return target;
    }

    private static void Close(double expected, double actual, double tolerance, string what) =>
        Assert.True(Math.Abs(expected - actual) <= tolerance * Math.Max(1, Math.Abs(expected)), $"{what}: {expected:R} expected, {actual:R} found");

    private static void Close(JsonElement expected, IReadOnlyList<double> actual, double tolerance, string what)
    {
        var values = SegmentationReferenceData.Values(expected);
        Assert.Equal(values.Length, actual.Count);
        for (int i = 0; i < values.Length; i++) Close(values[i], actual[i], tolerance, $"{what}[{i}]");
    }

    private static double[] Sampled(Tensor<double> x) => x.ToArray().Where((_, i) => i % Stride == 0).ToArray();

    // The loss of a training step: the center of the labels when the network doesn't pad.
    private static Tensor<double> Loss(UNet3D<double> network, Case c, Tensor<double> scores)
    {
        var target = Labels(c);
        if (!c.Padding)
            target = AiDotNetEngine.Current.TensorSlice(target, new[] { 0, 8, 8, 8 }, new[] { 2, scores.Shape[2], scores.Shape[3], scores.Shape[4] });
        if (c.Classes == 1) target = target.Reshape(scores.Shape.ToArray());
        return ((LossFunctionBase<double>)network.DefaultLossFunction).ComputeTapeLoss(scores, target);
    }

    private static void TrainingMode(UNet3D<double> network)
    {
        network.SetTrainingMode(true);
        foreach (var layer in network.Layers) layer.SetTrainingMode(true);
    }

    [Theory(Timeout = 300000)]
    [InlineData("weighted")]
    [InlineData("unpadded")]
    [InlineData("binary")]
    public async Task OutputLossGradientsAndSteps_MatchPyTorch(string name)
    {
        await Task.Yield();
        var c = Settings(name);
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        var x = Volumes(c);

        var network = Filled(c);
        Close(expected.GetProperty("prediction"), Sampled(network.Predict(x)), 1e-9, "prediction");
        Close(expected.GetProperty("prediction_running"), Sampled(Filled(c, ownStatistics: false).Predict(x)), 1e-9, "prediction with running averages");

        TrainingMode(network);
        var parameters = network.CollectModelTrainableTensors();
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var scores = network.ForwardForTraining(x);
            var loss = Loss(network, c, scores);
            gradients = tape.ComputeGradients(loss, sources: parameters);
            Close(expected.GetProperty("scores"), Sampled(scores), 1e-9, "scores");
            Close(expected.GetProperty("loss").GetDouble(), loss[0], 1e-9, "loss");
        }
        var norms = network.Layers.OfType<BatchNormalizationLayer<double>>().ToList();
        Close(expected.GetProperty("running"), new[] { norms[0], norms[^1] }
            .SelectMany(n => n.GetRunningMean().ToArray().Concat(n.GetRunningVariance().ToArray())).ToArray(), 1e-10, "running statistics");

        // The two sides list the parameters in different orders, so the norms are compared in order of size.
        var wanted = expected.GetProperty("gradient_norms").EnumerateObject().OrderBy(p => p.Value.GetDouble()).ToList();
        var found = parameters.Select(p => Math.Sqrt(gradients[p].ToArray().Sum(v => v * v))).OrderBy(v => v).ToList();
        Assert.Equal(wanted.Count, found.Count);
        for (int i = 0; i < found.Count; i++) Close(wanted[i].Value.GetDouble(), found[i], 1e-8, "gradient of " + wanted[i].Name);

        // Two steps of stochastic gradient descent with momentum.
        var trained = Filled(c, optimizer: new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01, InitialMomentum = 0.99, EnableGradientClipping = false }));
        trained.Train(x, Labels(c));
        trained.Train(x, Labels(c));
        TrainingMode(trained);
        using var _ = new NoGradScope<double>();
        Close(expected.GetProperty("loss_after_two_steps").GetDouble(), Loss(trained, c, trained.ForwardForTraining(x))[0], 1e-7, "loss after two steps");
    }

    [Fact(Timeout = 600000)]
    public async Task PublishedSizes_GiveThePapersParameters()
    {
        await Task.Yield();
        var defaults = new UNet3DOptions();
        Assert.Equal((4, 32, 1, true, 0.0, 1e-3), (defaults.NumEncoderBlocks, defaults.BaseFilters, defaults.InputChannels, defaults.UsePadding, defaults.MaxGradNorm, defaults.LearningRate));
        var network = new UNet3D<float>(Architecture<float>(new[] { 16, 16, 16 }, 3, NeuralNetworkTaskType.MultiClassClassification),
            options: new UNet3DOptions { VoxelResolution = 16, InputChannels = 3 });
        Assert.Equal(new[] { 3, 16, 16, 16 }, network.Predict(new Tensor<float>(new[] { 3, 16, 16, 16 })).Shape.ToArray());
        long count = network.CollectModelTrainableTensors().Sum(p => (long)p.Length);
        Assert.Equal(Data.Value.GetProperty("published_parameters").GetInt64(), count);
        // Section 2 states 19,069,955, without the scales and shifts of batch normalization.
        Assert.Equal(19_069_955, count - network.Layers.OfType<BatchNormalizationLayer<float>>().Sum(n => 2L * n.GetGamma().Length));

        var adam = Assert.IsType<AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>>(
            Assert.IsType<AdamOptimizer<float, Tensor<float>, Tensor<float>>>(network.TrainingOptimizer).GetOptions());
        Assert.Equal((1e-3, false), (adam.InitialLearningRate, adam.EnableGradientClipping));

        // The published input, 132x132x116, gives 44x44x28.
        var unpadded = new UNet3DOptions { UsePadding = false, VoxelResolution = 132 };
        unpadded.Validate();
        Assert.Equal((44, 28), (unpadded.OutputSide(132), unpadded.OutputSide(116)));
        Assert.Null(unpadded.OutputSide(130));
    }

    [Fact(Timeout = 120000)]
    public async Task StartingWeights_HaveTwoOverTheIncomingConnectionsAsVariance()
    {
        await Task.Yield();
        var network = new UNet3D<double>(Architecture<double>(new[] { 8, 8, 8 }, 3, NeuralNetworkTaskType.MultiClassClassification),
            options: new UNet3DOptions { VoxelResolution = 8, NumEncoderBlocks = 2, BaseFilters = 16, Seed = 7 });
        network.Predict(new Tensor<double>(new[] { 1, 8, 8, 8 }));
        var convolution = (Conv3DLayer<double>)network.Layers[3];   // 16 -> 32
        Close(2.0 / (16 * 27), convolution.GetFilters().ToArray().Average(w => w * w) , 2e-4, "variance");
        var up = network.Layers.OfType<Conv3DTransposeLayer<double>>().Single();   // 64 -> 64
        Close(2.0 / 64, up.GetKernelTensor().ToArray().Average(w => w * w), 1e-3, "variance of the up-convolution");
        Assert.Equal(0, up.GetBiasTensor().Length);
    }

    [Fact(Timeout = 120000)]
    public async Task Prediction_DoesNotDependOnTheOtherVolumes()
    {
        await Task.Yield();
        var c = Settings("weighted");
        var network = Filled(c);
        var x = Volumes(c);
        var both = network.Predict(x).ToArray();
        int half = x.Length / 2;
        for (int n = 0; n < 2; n++)
        {
            var one = new Tensor<double>(x.ToArray().Skip(n * half).Take(half).ToArray(), new[] { c.Inputs }.Concat(c.Size).ToArray());
            var alone = network.Predict(one);
            Assert.Equal(new[] { c.Classes }.Concat(c.Size), alone.Shape.ToArray());
            for (int i = 0; i < alone.Length; i++) Close(both[n * alone.Length + i], alone[i], 1e-12, "volume " + n);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ALossThatReadsTheLastAxis_ReadsTheClasses(bool probabilities)
    {
        await Task.Yield();
        var c = Settings("unpadded") with { Padding = true, Size = new[] { 8, 8, 8 } };
        ILossFunction<double> given = probabilities ? new CategoricalCrossEntropyLoss<double>() : new CrossEntropyWithLogitsLoss<double>();
        var own = Filled(c);
        var other = Filled(c, loss: given);
        var x = Volumes(c);
        own.Train(x, Labels(c));
        other.Train(x, OneHot(Labels(c), c.Classes));
        var expected = own.Predict(x).ToArray();
        var actual = other.Predict(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Close(expected[i], actual[i], 1e-6, "prediction");
    }

    [Fact(Timeout = 120000)]
    public async Task UnlabeledVoxels_DoNotChangeTheStep()
    {
        await Task.Yield();
        var c = Settings("weighted");
        var x = Volumes(c);
        var labels = Labels(c);
        var sparse = Filled(c);
        sparse.Train(x, labels);
        // One-hot targets leave a voxel out where every class is 0.
        var oneHot = Filled(c);
        oneHot.Train(x, OneHot(labels, c.Classes));
        Assert.Equal(sparse.GetParameters().ToArray(), oneHot.GetParameters().ToArray());

        var nothing = Filled(c);
        var before = nothing.CollectModelTrainableTensors().SelectMany(p => p.ToArray()).ToArray();
        for (int i = 0; i < labels.Length; i++) labels[i] = 3;
        nothing.Train(x, labels);
        Assert.Equal(before, nothing.CollectModelTrainableTensors().SelectMany(p => p.ToArray()).ToArray());
        labels[0] = 4;
        Assert.ThrowsAny<ArgumentException>(() => nothing.Train(x, labels));
    }

    [Fact]
    public void WrongSettings_AreRefused()
    {
        static UNet3D<double> With(UNet3DOptions options, NeuralNetworkTaskType task = NeuralNetworkTaskType.MultiClassClassification, ILossFunction<double>? loss = null)
        {
            options.VoxelResolution = 8;
            options.NumEncoderBlocks = 2;
            options.BaseFilters = 2;
            return new(Architecture<double>(new[] { 8, 8, 8 }, 3, task), lossFunction: loss, options: options);
        }
        Assert.Throws<ArgumentException>(() => With(new UNet3DOptions { ClassWeights = new[] { 1.0, 2 } }));
        Assert.Throws<ArgumentException>(() => With(new UNet3DOptions { ClassWeights = new[] { 0.0, 0, 0 } }));
        Assert.Throws<ArgumentException>(() => With(new UNet3DOptions { IgnoredLabel = 3 }, NeuralNetworkTaskType.Regression));
        Assert.Throws<ArgumentException>(() => With(new UNet3DOptions { ClassWeights = new[] { 1.0, 2, 3 } }, loss: new DiceLoss<double>()));
        Assert.Throws<ArgumentException>(() => With(new UNet3DOptions { InputChannels = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => With(new UNet3DOptions { UsePadding = false }));

        var network = With(new UNet3DOptions());
        Assert.Throws<TensorShapeMismatchException>(() => network.Forward(new Tensor<double>(new[] { 1, 1, 8, 8, 7 })));
        Assert.Throws<TensorShapeMismatchException>(() => network.Forward(new Tensor<double>(new[] { 1, 2, 8, 8, 8 })));
        Assert.Equal(new[] { 1, 3, 4, 6, 8 }, network.Forward(new Tensor<double>(new[] { 1, 1, 4, 6, 8 })).Shape.ToArray());

        var copy = new UNet3DOptions(new UNet3DOptions
        {
            LearningRate = 0.5, InputChannels = 2, UsePadding = false, NormalizeWithCurrentStatistics = false, ClassWeights = new[] { 1.0, 2 },
            IgnoredLabel = 9, MaxGradNorm = 3, VoxelResolution = 92
        });
        Assert.Equal((0.5, 2, false, false, 9, 3.0, 92), (copy.LearningRate, copy.InputChannels, copy.UsePadding, copy.NormalizeWithCurrentStatistics,
            copy.IgnoredLabel, copy.MaxGradNorm, copy.VoxelResolution));
        Assert.Equal(new[] { 1.0, 2 }, copy.ClassWeights);
        Assert.Equal(0.5, new VoxelCNNOptions(new VoxelCNNOptions { LearningRate = 0.5 }).LearningRate);
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TrainsThroughTheBuilder_AndIsTheSameAfterSavingAndCopying(bool padding)
    {
        var c = Settings(padding ? "weighted" : "unpadded");
        var model = Build(c, ownStatistics: padding);
        var x = Volumes(c);
        model.Predict(x);
        var before = model.GetParameters().ToArray();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new AiDotNet.Data.Loaders.InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, Labels(c)))
            .BuildAsync();
        var trained = Assert.IsType<UNet3D<double>>(result.Model);
        Assert.NotEqual(before, trained.GetParameters().ToArray());
        var expected = trained.Predict(x).ToArray();
        Assert.All(expected, v => Assert.InRange(v, 0, 1));
        var copy = (UNet3D<double>)trained.Clone();
        Assert.Equal(expected, copy.Predict(x).ToArray());
        var restored = Build(c, ownStatistics: padding);
        restored.Deserialize(trained.Serialize());
        Assert.Equal(expected, restored.Predict(x).ToArray());

        // The copy goes on training as the original does, with its loss, options and optimizer.
        copy.Train(x, Labels(c));
        Assert.NotEqual(expected, copy.Predict(x).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData("binary", NeuralNetworkTaskType.BinaryClassification, 1)]
    [InlineData("regression", NeuralNetworkTaskType.Regression, 2)]
    public async Task FileOfRelease0236_KeepsItsNetwork(string name, NeuralNetworkTaskType task, int outputs)
    {
        await Task.Yield();
        var (network, stored) = OldFile(name, task, outputs);
        network.Deserialize(stored.File);
        var x = new Tensor<double>(new[] { 1, 1, 8, 8, 8 });
        for (int i = 0; i < x.Length; i++) x[i] = Math.Sin(0.7 * i);
        var output = network.Predict(x);
        Close(stored.Output, output.ToArray(), 1e-12, "prediction");

        network.Train(x, new Tensor<double>(new[] { 1, outputs, 8, 8, 8 }));
        var trained = network.Predict(x).ToArray();
        Assert.All(trained, v => Assert.False(double.IsNaN(v)));
        Assert.Equal(trained, network.Clone().Predict(x).ToArray());
    }

    // Release 0.236.1 normalized the scores of several classes over the width of the volume.
    [Fact]
    public void FileOfRelease0236_WithSeveralClasses_IsRefusedWithTheReason()
    {
        var (network, stored) = OldFile("classes", NeuralNetworkTaskType.MultiClassClassification, 3);
        var refusal = Assert.Throws<NotSupportedException>(() => network.Deserialize(stored.File));
        Assert.Contains("over the width", refusal.Message);
        Assert.Throws<NotSupportedException>(() => network.Forward(new Tensor<double>(new[] { 1, 1, 8, 8, 8 })));
    }

    private static (UNet3D<double> Network, (JsonElement Output, byte[] File) Stored) OldFile(string name, NeuralNetworkTaskType task, int outputs)
    {
        var stored = SegmentationReferenceData.Load("unet3d_0.236.1.json").Root.GetProperty(name);
        using var packed = new MemoryStream(Convert.FromBase64String(stored.GetProperty("file").GetString() ?? throw new InvalidDataException(name)));
        using var zip = new System.IO.Compression.GZipStream(packed, System.IO.Compression.CompressionMode.Decompress);
        using var bytes = new MemoryStream();
        zip.CopyTo(bytes);
        return (new UNet3D<double>(Architecture<double>(new[] { 8, 8, 8 }, outputs, task),
            options: new UNet3DOptions { VoxelResolution = 8, NumEncoderBlocks = 2, BaseFilters = 2 }), (stored.GetProperty("output"), bytes.ToArray()));
    }

    [Fact]
    public void UpConvolutionWithoutBias_HasOnlyAKernel()
    {
        var layer = new Conv3DTransposeLayer<double>(3, useBias: false);
        var x = new Tensor<double>(new[] { 1, 2, 2, 2, 2 });
        for (int i = 0; i < x.Length; i++) x[i] = i;
        Assert.Equal(new[] { 1, 3, 4, 4, 4 }, layer.Forward(x).Shape.ToArray());
        Assert.Equal(2 * 3 * 8, layer.ParameterCount);
        Assert.All(layer.Forward(new Tensor<double>(new[] { 1, 2, 2, 2, 2 })).ToArray(), v => Assert.Equal(0.0, v));
        Assert.Equal(3 * 8 * (2 + 1), Count(new Conv3DTransposeLayer<double>(3)));

        static long Count(Conv3DTransposeLayer<double> layer)
        {
            layer.Forward(new Tensor<double>(new[] { 1, 2, 2, 2, 2 }));
            return layer.ParameterCount;
        }
    }
}
