using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The weight average that <see cref="ModelOptions.EmaDecay"/> keeps on every network, and the predictions
/// <see cref="ModelOptions.EvalWithEmaWeights"/> takes from it.
/// </summary>
public class WeightEmaTests
{
    private const int Rows = 8;

    private static (Tensor<double> X, Tensor<double> Y) Data()
    {
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            double a = Math.Sin(i), b = Math.Cos(2.3 * i);
            (x[i, 0], x[i, 1], y[i, 0]) = (a, b, (2.0 * a) - b + 0.5);
        }

        return (x, y);
    }

    private static FeedForwardNeuralNetwork<double> Network(double decay, bool evalWithAverage)
    {
        var network = new FeedForwardNeuralNetwork<double>(
            new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
                layers: new List<ILayer<double>>
                {
                    new InputLayer<double>(2),
                    new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
                }),
            options: new FeedForwardNeuralNetworkOptions { EmaDecay = decay, EvalWithEmaWeights = evalWithAverage });
        network.Predict(Data().X);
        var weights = new Vector<double>(network.GetParameters().Length);
        for (int i = 0; i < weights.Length; i++) weights[i] = 0.4 * Math.Sin(i + 1);
        network.SetParameters(weights);
        return network;
    }

    private static double[] Parameters(NeuralNetworkBase<double>? network)
        => (network ?? throw new InvalidOperationException("No weight average was kept.")).GetParameters().ToArray();

    [Fact(Timeout = 120000)]
    public async Task EachStep_MovesTheAverageByTheDecay()
    {
        await Task.Yield();
        const double decay = 0.9;
        var (x, y) = Data();
        var network = Network(decay, evalWithAverage: false);
        var expected = network.GetParameters().ToArray();
        for (int step = 0; step < 3; step++)
        {
            network.Train(x, y);
            var weights = network.GetParameters().ToArray();
            for (int i = 0; i < expected.Length; i++) expected[i] = (decay * expected[i]) + ((1 - decay) * weights[i]);
            var average = Parameters(network.GetCurrentWeightAverage());
            Assert.Equal(expected.Length, average.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - average[i]) < 1e-12, $"Step {step}, parameter {i}: {average[i]:R}, expected {expected[i]:R}.");
            Assert.NotEqual(weights, average);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ZeroDecay_KeepsNoCopy()
    {
        await Task.Yield();
        var (x, y) = Data();
        var network = Network(0.0, evalWithAverage: true);
        network.Train(x, y);
        Assert.Null(network.GetCurrentWeightAverage());
    }

    [Fact(Timeout = 120000)]
    public async Task EvalWithEmaWeights_PredictsWithTheAverage()
    {
        await Task.Yield();
        var (x, y) = Data();
        var network = Network(0.8, evalWithAverage: true);
        for (int step = 0; step < 4; step++) network.Train(x, y);

        var averaged = network.Predict(x).ToArray();
        var fromAverage = (network.GetCurrentWeightAverage() ?? throw new InvalidOperationException("No average.")).Predict(x).ToArray();
        network.GetOptions().EvalWithEmaWeights = false;
        var live = network.Predict(x).ToArray();
        network.GetOptions().EvalWithEmaWeights = true;

        Assert.Equal(fromAverage, averaged);
        Assert.True(averaged.Zip(live, (a, b) => Math.Abs(a - b)).Max() > 1e-6,
            "Predictions with the averaged weights equal those of the latest weights.");
    }

    [Fact(Timeout = 120000)]
    public async Task TheAverage_IsSavedAndLoaded()
    {
        await Task.Yield();
        var (x, y) = Data();
        var network = Network(0.8, evalWithAverage: true);
        for (int step = 0; step < 3; step++) network.Train(x, y);
        var saved = network.Serialize();

        var restored = Network(0.8, evalWithAverage: true);
        restored.Deserialize(saved);

        Assert.Equal(network.Predict(x).ToArray(), restored.Predict(x).ToArray());
        Assert.Equal(Parameters(network.GetCurrentWeightAverage()), Parameters(restored.GetCurrentWeightAverage()));
        Assert.Equal(network.GetParameters().ToArray(), restored.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task TheAverage_IsCloned()
    {
        await Task.Yield();
        var (x, y) = Data();
        var network = Network(0.8, evalWithAverage: true);
        for (int step = 0; step < 3; step++) network.Train(x, y);

        var copy = (NeuralNetworkBase<double>)network.DeepCopy();

        Assert.Equal(network.Predict(x).ToArray(), copy.Predict(x).ToArray());
        Assert.Equal(Parameters(network.GetCurrentWeightAverage()), Parameters(copy.GetCurrentWeightAverage()));
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_InMemoryTraining_KeepsTheAverage()
    {
        var (x, y) = Data();
        var network = Network(0.8, evalWithAverage: true);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                network, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.05, MaxIterations = 5, BatchSize = 4, Seed = 5,
                }))
            .BuildAsync(x, y);

        AssertTrainedWithAverage(result.Model, x);
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_StreamingTraining_KeepsTheAverage()
    {
        var (x, y) = Data();
        var inputs = Enumerable.Range(0, Rows).Select(i => new Tensor<double>(new[] { x[i, 0], x[i, 1] }, new[] { 2 })).ToArray();
        var targets = Enumerable.Range(0, Rows).Select(i => new Tensor<double>(new[] { y[i, 0] }, new[] { 1 })).ToArray();
        var network = Network(0.8, evalWithAverage: true);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, MaxIterations = 3 }))
            .ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(
                sampleCount: Rows,
                sampleReader: (index, _) => Task.FromResult((inputs[index], targets[index])),
                batchSize: 4,
                prefetchCount: 1,
                numWorkers: 1))
            .BuildAsync();

        AssertTrainedWithAverage(result.Model, x);
    }

    private static void AssertTrainedWithAverage(IFullModel<double, Tensor<double>, Tensor<double>>? model, Tensor<double> x)
    {
        var trained = Assert.IsAssignableFrom<NeuralNetworkBase<double>>(model);
        var average = trained.GetCurrentWeightAverage();
        Assert.NotNull(average);
        Assert.NotEqual(trained.GetParameters().ToArray(), Parameters(average));
        Assert.Equal(Parameters(average).Length, trained.GetParameters().Length);
        Assert.Equal(average?.Predict(x).ToArray(), trained.Predict(x).ToArray());
    }
}

/// <summary>
/// DINOv3's self-distillation (Simeoni et al. 2025): a student trained against the exponential moving average of
/// itself with the DINO, iBOT and KoLeo terms, and Gram anchoring in the later phase.
/// </summary>
public class DINOv3PaperTests
{
    private const int Batch = 4;
    private const int Size = 32;

    private static DINOv3<double> Network(double learningRate = 0.0)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 4);
        var options = new DINOv3Options { NumLayers = 1, EmbeddingDim = 16, NumHeads = 2, PatchSize = 8, DINOHeadDim = 32, Seed = 7 };
        if (learningRate <= 0) return new DINOv3<double>(architecture, options);
        // The paper's 100,000-step warmup would leave a few test steps at a rate near zero.
        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(
            null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = learningRate, WeightDecay = 0.04 });
        return new DINOv3<double>(architecture, options, optimizer);
    }

    private static Tensor<double> Images(int seed)
    {
        var random = new Random(seed);
        var images = new Tensor<double>(new[] { Batch, 3, Size, Size });
        for (int i = 0; i < images.Length; i++) images[i] = random.NextDouble();
        return images;
    }

    private static Tensor<double> Target() => new(new[] { Batch, 4 });

    [Fact(Timeout = 300000)]
    public async Task Defaults_KeepThePapersTeacherAverage()
    {
        await Task.Yield();
        var options = new DINOv3Options();
        Assert.Equal(0.999, options.EmaDecay);
        Assert.True(options.EvalWithEmaWeights);
        Assert.Equal(262144, options.DINOHeadDim);
        Assert.Equal(0.5, options.IBOTMaskRatio);
    }

    [Fact(Timeout = 300000)]
    public async Task Schedules_FollowTheOfficialConfiguration()
    {
        await Task.Yield();
        Assert.Equal(0.04, DINOv3<double>.TeacherTemperatureAt(0), 12);
        Assert.Equal(0.055, DINOv3<double>.TeacherTemperatureAt(50_000), 12);
        Assert.Equal(0.07, DINOv3<double>.TeacherTemperatureAt(100_000), 12);
        Assert.Equal(0.07, DINOv3<double>.TeacherTemperatureAt(2_000_000), 12);
        Assert.Equal(0.0, DINOv3<double>.GramWeightAt(999_999));
        Assert.Equal(1.0, DINOv3<double>.GramWeightAt(1_000_500), 12);
        Assert.Equal(2.0, DINOv3<double>.GramWeightAt(1_001_000));
    }

    [Fact(Timeout = 300000)]
    public async Task TheTeacher_IsTheWeightAverage_AtEveryStep()
    {
        await Task.Yield();
        const double decay = 0.9;
        var network = Network(learningRate: 1e-3);
        network.GetOptions().EmaDecay = decay;
        var images = Images(1);
        double[]? expected = null;
        for (int step = 0; step < 3; step++)
        {
            network.Train(images, Target());
            var teacher = network.GetLastTeacher();
            Assert.NotNull(teacher);
            Assert.NotSame(network, teacher);
            Assert.Same(network.GetCurrentWeightAverage(), teacher);

            // The teacher's weights follow the average of the student's, not the student's own.
            var student = network.GetParameters().ToArray();
            var teacherWeights = (teacher ?? throw new InvalidOperationException()).GetParameters().ToArray();
            Assert.Equal(student.Length, teacherWeights.Length);
            Assert.True(student.Zip(teacherWeights, (a, b) => Math.Abs(a - b)).Max() > 1e-9, "The teacher holds the student's weights.");
            if (expected is not null)
            {
                for (int i = 0; i < expected.Length; i++) expected[i] = (decay * expected[i]) + ((1 - decay) * student[i]);
                Assert.True(expected.Zip(teacherWeights, (a, b) => Math.Abs(a - b)).Max() < 1e-9, "The teacher is not the EMA of the student.");
            }

            expected = teacherWeights;
        }

        Assert.Equal(3, network.GetSelfDistillationStep());
    }

    [Fact(Timeout = 600000)]
    public async Task TheSelfDistillationLoss_Decreases()
    {
        await Task.Yield();
        var network = Network(learningRate: 2e-3);
        var images = Images(2);
        var losses = new double[40];
        for (int step = 0; step < losses.Length; step++)
        {
            network.Train(images, Target());
            losses[step] = network.GetLastLoss();
            Assert.False(double.IsNaN(losses[step]) || double.IsInfinity(losses[step]), $"Step {step}: loss {losses[step]}.");
        }

        double first = losses.Take(8).Average(), last = losses.Skip(losses.Length - 8).Average();
        Assert.True(last < first, $"The DINOv3 loss did not decrease: {first:R} over the first steps, {last:R} over the last.");
    }

    [Fact(Timeout = 300000)]
    public async Task GramAnchoring_TrainsInTheLaterPhase()
    {
        await Task.Yield();
        var network = Network(learningRate: 1e-3);
        var images = Images(3);
        network.Train(images, Target());
        double before = network.GetLastLoss();
        network.SetSelfDistillationStep(1_001_000);
        network.Train(images, Target());
        double withGram = network.GetLastLoss();
        Assert.False(double.IsNaN(withGram) || double.IsInfinity(withGram));
        Assert.True(before > 0 && withGram > 0);
    }

    [Fact(Timeout = 300000)]
    public async Task TheTeacherAndSchedule_AreSavedAndLoaded()
    {
        await Task.Yield();
        var network = Network(learningRate: 1e-3);
        var images = Images(4);
        for (int step = 0; step < 2; step++) network.Train(images, Target());
        var saved = network.Serialize();

        var restored = Network(learningRate: 1e-3);
        restored.Deserialize(saved);

        Assert.Equal(network.GetSelfDistillationStep(), restored.GetSelfDistillationStep());
        Assert.Equal(network.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(network.EncodeImage(images).ToArray(), restored.EncodeImage(images).ToArray());
        Assert.Equal(
            (network.GetCurrentWeightAverage() ?? throw new InvalidOperationException()).GetParameters().ToArray(),
            (restored.GetCurrentWeightAverage() ?? throw new InvalidOperationException()).GetParameters().ToArray());
    }
}
