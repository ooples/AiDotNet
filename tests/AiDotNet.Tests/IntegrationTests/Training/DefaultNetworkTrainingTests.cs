using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LoRA;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Distillation = AiDotNet.Models.Options.KnowledgeDistillationOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// Building a neural network without <c>ConfigureOptimizer</c> trains that one network with its own optimizer, schedule,
/// epochs and batch size, in memory and streaming. It used to score up to 100 perturbed copies, each trained for one
/// step, and per-epoch schedules never advanced.
/// </summary>
public sealed class DefaultNetworkTrainingTests : IDisposable
{
    private const int Inputs = 4;
    private const int Rows = 40;
    private const int TrainRows = 28; // the builder keeps 70% for training
    private const int BatchSize = 7;
    private const int Epochs = 6;
    private const double Rate = 0.02;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "aidotnet-default-training-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
    }

    private static Adam Optimizer(int epochs = Epochs, double rate = Rate, bool halveEachEpoch = true, bool earlyStopping = false)
        => new(null, new AdamOptions
        {
            InitialLearningRate = rate,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = earlyStopping,
            LearningRateScheduler = halveEachEpoch ? new StepLRScheduler(rate, stepSize: 1, gamma: 0.5) : null,
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        });

    private static FeedForwardNeuralNetwork<float> Network(Adam own, int outputs = 1)
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: outputs,
            layers: new List<ILayer<float>>
            {
                new InputLayer<float>(Inputs),
                new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
                new DenseLayer<float>(outputs, activationFunction: new IdentityActivation<float>()),
            });
        var network = new FeedForwardNeuralNetwork<float>(architecture, optimizer: own, lossFunction: new MeanSquaredErrorLoss<float>());
        var weights = network.GetParameters();
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(random.NextDouble() * 0.6 - 0.3);
        network.SetParameters(weights);
        return network;
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int outputs = 1)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1);
        var x = new Tensor<float>(new[] { Rows, Inputs });
        var y = new Tensor<float>(new[] { Rows, outputs });
        for (int r = 0; r < Rows; r++)
        {
            float target = 0.05f;
            for (int d = 0; d < Inputs; d++)
            {
                x[r, d] = (float)(random.NextDouble() * 2 - 1);
                target += (d % 2 == 0 ? 0.5f : -0.3f) * x[r, d];
            }

            // One regression target, or a one-hot class.
            if (outputs == 1) y[r, 0] = target;
            else y[r, r % outputs] = 1f;
        }

        return (x, y);
    }

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Stream(int outputs)
    {
        var (x, y) = Data(outputs);
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Rows, (i, _) =>
        {
            var input = new Tensor<float>(new[] { Inputs });
            for (int d = 0; d < Inputs; d++) input[d] = x[i, d];
            var target = new Tensor<float>(new[] { outputs });
            for (int c = 0; c < outputs; c++) target[c] = y[i, c];
            return Task.FromResult((input, target));
        }, batchSize: 8);
    }

    private static double Loss(FeedForwardNeuralNetwork<float> network)
    {
        var (x, y) = Data();
        network.SetTrainingMode(false);
        var predictions = network.Predict(x).ToArray();
        return predictions.Zip(y.ToArray(), (p, t) => (double)(p - t) * (p - t)).Average();
    }

    private static Task Build(Builder builder, bool streaming, int outputs = 1)
    {
        if (streaming) return builder.ConfigureDataLoader(Stream(outputs)).BuildAsync();
        var (x, y) = Data(outputs);
        return builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
    }

    private static int StepsPerEpoch(bool streaming) => streaming ? Rows / 8 : TrainRows / BatchSize;

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task NoConfiguredOptimizer_TrainsThisNetworkWithItsOwnSetup(bool streaming)
    {
        var own = Optimizer();
        var network = Network(own);
        double before = Loss(network);
        var builder = new Builder().ConfigureModel(network);

        await Build((Builder)builder, streaming);

        Assert.Equal(Epochs * StepsPerEpoch(streaming), own.CurrentStep);
        Assert.Equal(Epochs, own.CurrentEpoch);
        Assert.Equal(Rate * Math.Pow(0.5, Epochs), own.GetCurrentLearningRate(), 12);
        double after = Loss(network);
        Assert.True(after < 0.7 * before, $"loss {before} -> {after}");
        Assert.Null(((IConfiguredView<float, Tensor<float>, Tensor<float>>)builder).ConfiguredOptimizer);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ConfiguredOptimizer_StillWins(bool streaming)
    {
        var own = Optimizer();
        var configured = Optimizer(epochs: 2);
        var network = Network(own);

        await Build((Builder)new Builder().ConfigureModel(network).ConfigureOptimizer(configured), streaming);

        Assert.Equal(0, own.CurrentStep);
        Assert.True(configured.CurrentStep >= 2 * StepsPerEpoch(streaming), $"{configured.CurrentStep} steps");
        Assert.True(configured.GetCurrentLearningRate() < Rate, "the configured schedule never advanced");
    }

    [Fact(Timeout = 120000)]
    public async Task EarlyStopping_UsesTheModelsOwnSettings()
    {
        // A rate too small to change a float weight: the validation score never improves.
        var own = Optimizer(epochs: 60, rate: 1e-20, halveEachEpoch: false, earlyStopping: true);

        await Build((Builder)new Builder().ConfigureModel(Network(own)), streaming: false);

        Assert.InRange(own.CurrentEpoch, 1, 30);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Regularization_IsAppliedByTheModelsOwnOptimizer(bool streaming)
    {
        async Task<double> WeightNorm(double strength)
        {
            var network = Network(Optimizer());
            var builder = new Builder().ConfigureModel(network);
            if (strength > 0)
                builder.ConfigureRegularization(new L2Regularization<float, Tensor<float>, Tensor<float>>(
                    new RegularizationOptions { Type = RegularizationType.L2, Strength = strength }));
            await Build((Builder)builder, streaming);
            return network.GetParameters().ToArray().Sum(w => (double)w * w);
        }

        double plain = await WeightNorm(0);
        double regularized = await WeightNorm(5.0);
        Assert.True(regularized < plain, $"{regularized} is not below {plain}");
    }

    [Fact(Timeout = 120000)]
    public async Task StreamingCheckpoints_AreWrittenWithoutAConfiguredOptimizer()
    {
        var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(_root);
        manager.ConfigureAutoCheckpointing(saveFrequency: 5, keepLast: 3, saveOnImprovement: false);

        await Build((Builder)new Builder().ConfigureModel(Network(Optimizer())).ConfigureCheckpointManager(manager), streaming: true);

        Assert.NotEmpty(manager.ListCheckpoints());
    }

    [Fact(Timeout = 120000)]
    public async Task LoRA_TrainsForTheModelsOwnEpochs()
    {
        var own = Optimizer();
        var network = Network(own);
        await Build((Builder)new Builder().ConfigureModel(network)
            .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 1, alpha: 1, freezeBaseLayer: true)), streaming: false);

        Assert.Equal(Epochs * StepsPerEpoch(false), own.CurrentStep);
        Assert.Equal(Epochs, own.CurrentEpoch);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Distillation_TrainsTheStudentWithItsOwnSetup_UnlessItsOptionsAreSet(bool streaming, bool setOptions)
    {
        const int classes = 3;
        var teacher = Network(Optimizer(), classes);
        var own = Optimizer();
        var student = Network(own, classes);
        student.SetParameters(student.GetParameters().Transform(w => 0.5f * w));
        var before = student.GetParameters();
        int epochs = 0;
        var distillation = new Distillation
        {
            TeacherModel = teacher,
            FreezeTeacher = true,
            UseEarlyStopping = false,
            OnEpochComplete = (_, _) => epochs++,
        };
        if (setOptions)
        {
            distillation.Epochs = 3;
            distillation.LearningRate = 0.005;
        }

        await Build((Builder)new Builder().ConfigureModel(student).ConfigureKnowledgeDistillation(distillation), streaming, classes);

        Assert.Equal(setOptions ? 3 : Epochs, epochs);
        Assert.True(own.CurrentStep >= epochs, $"{own.CurrentStep} steps of the student's own optimizer");
        Assert.True(before.ToArray().Zip(student.GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-4);
        // The distillation settings hold for this build only.
        Assert.Equal(Epochs, own.GetOptions().MaxIterations);
        Assert.Equal(Rate, own.GetOptions().InitialLearningRate, 12);
        if (!setOptions) Assert.Equal(Rate * Math.Pow(0.5, Epochs), own.GetCurrentLearningRate(), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task Federated_ClientsTrainTheNetworkForTheirLocalEpochs()
    {
        var own = Optimizer(halveEachEpoch: false);
        var network = Network(own);
        double before = Loss(network);
        var (x, y) = Data();

        var result = await new Builder()
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureModel(network)
            .ConfigureFederatedLearning(new FederatedLearningOptions
            {
                NumberOfClients = 2,
                MaxRounds = 4,
                LocalEpochs = 5,
                ClientSelectionFraction = 1.0,
                AggregationStrategy = FederatedAggregationStrategy.FedAvg,
                Seed = 3,
            })
            .BuildAsync();

        var predictions = result.Predict(x).ToArray();
        double after = predictions.Zip(y.ToArray(), (p, t) => (double)(p - t) * (p - t)).Average();
        Assert.True(after < 0.7 * before, $"loss {before} -> {after}");
        Assert.Equal(Epochs, own.GetOptions().MaxIterations);
        Assert.False(own.GetOptions().UseEarlyStopping);
    }
}
