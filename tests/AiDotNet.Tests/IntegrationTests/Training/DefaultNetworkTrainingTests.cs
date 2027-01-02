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
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Metrics.Regression;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LoRA;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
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

    private static Adam Optimizer(int epochs = Epochs, double rate = Rate, bool halveEachEpoch = true, bool earlyStopping = false, bool adaptive = false)
        => new(null, new AdamOptions
        {
            InitialLearningRate = rate,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = adaptive,
            UseEarlyStopping = earlyStopping,
            LearningRateScheduler = halveEachEpoch ? new StepLRScheduler(rate, stepSize: 1, gamma: 0.5) : null,
            SchedulerStepMode = SchedulerStepMode.StepPerEpoch,
        });

    private static FeedForwardNeuralNetwork<float> Network(Adam own, int outputs = 1, ILossFunction<float>? loss = null)
    {
        var architecture = new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: outputs,
            layers: new List<ILayer<float>>
            {
                new InputLayer<float>(Inputs),
                new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
                new DenseLayer<float>(outputs, activationFunction: new IdentityActivation<float>()),
            });
        var network = new FeedForwardNeuralNetwork<float>(architecture, optimizer: own, lossFunction: loss ?? new MeanSquaredErrorLoss<float>());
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

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LoRA_StepsTheConfiguredOptimizer(bool streaming)
    {
        var own = Optimizer();
        var configured = Optimizer(epochs: 3);
        // Putting the best epoch back also puts its schedule back, and the adapter's random start decides which one that is.
        configured.GetOptions().RestoreBestModel = false;
        await Build((Builder)new Builder().ConfigureModel(Network(own)).ConfigureOptimizer(configured)
            .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 1, alpha: 1, freezeBaseLayer: true)), streaming);

        Assert.Equal(0, own.CurrentStep);
        Assert.Equal(3 * StepsPerEpoch(streaming), configured.CurrentStep);
        Assert.Equal(Rate * Math.Pow(0.5, 3), configured.GetCurrentLearningRate(), 12);
    }

    [Fact(Timeout = 120000)]
    public async Task LoRA_RefusesAnOptimizerThatTakesNoGradients()
    {
        var error = await Assert.ThrowsAsync<NotSupportedException>(() => Build(
            (Builder)new Builder().ConfigureModel(Network(Optimizer()))
                .ConfigureOptimizer(new NormalOptimizer<float, Tensor<float>, Tensor<float>>(null))
                .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 1, alpha: 1, freezeBaseLayer: true)),
            streaming: false));
        Assert.Contains("ConfigureLoRA", error.Message, StringComparison.Ordinal);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Gan_AdvancesTheScheduleOfEveryOptimizerOncePerEpoch(bool streaming)
    {
        var generatorOptimizer = Optimizer(epochs: 3);
        var discriminatorOptimizer = Optimizer(epochs: 3, rate: 0.01);
        NeuralNetworkArchitecture<float> Side(int inputs, int outputs, NeuralNetworkTaskType task, IActivationFunction<float> last)
            => new(InputType.OneDimensional, task, inputSize: inputs, outputSize: outputs,
                layers: new List<ILayer<float>> { new DenseLayer<float>(outputs, activationFunction: last) });
        var gan = new GenerativeAdversarialNetwork<float>(
            Side(Inputs, 3, NeuralNetworkTaskType.Generative, new TanhActivation<float>()),
            Side(3, 1, NeuralNetworkTaskType.BinaryClassification, new SigmoidActivation<float>()),
            InputType.OneDimensional, generatorOptimizer, discriminatorOptimizer);
        int epochs = 0;

        await Build((Builder)new Builder().ConfigureModel(gan)
            .ConfigureTrainingCallback(_ => { epochs++; return true; }), streaming, outputs: 3);

        Assert.True(epochs > 0);
        Assert.True(generatorOptimizer.CurrentStep > 0 && discriminatorOptimizer.CurrentStep > 0);
        Assert.Equal(epochs, generatorOptimizer.CurrentEpoch);
        Assert.Equal(epochs, discriminatorOptimizer.CurrentEpoch);
        Assert.Equal(Rate * Math.Pow(0.5, epochs), generatorOptimizer.GetCurrentLearningRate(), 12);
        Assert.Equal(0.01 * Math.Pow(0.5, epochs), discriminatorOptimizer.GetCurrentLearningRate(), 12);
    }

    private static (Tensor<float> X, StreamingDataLoader<float, Tensor<float>, Tensor<float>> Stream) Images()
    {
        const int size = 3 * 8 * 8;
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var images = new Tensor<float>(new[] { 10, 3, 8, 8 },
            new Vector<float>(Enumerable.Range(0, 10 * size).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray()));
        var values = images.ToArray();
        return (images, new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(10, (i, _) =>
        {
            var image = new Tensor<float>(new[] { 3, 8, 8 }, new Vector<float>(values.Skip(i * size).Take(size).ToArray()));
            return Task.FromResult((image, image));
        }, batchSize: 5));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DiffusionModel_TrainsWithItsOwnOptimizerForItsEpochs(bool streaming)
    {
        var own = Optimizer(epochs: 2);
        var model = new DDPMModel<float>(
            options: new DiffusionModelOptions<float> { OptimizerFactory = () => own },
            unet: new UNetNoisePredictor<float>(inputChannels: 3, outputChannels: 3, baseChannels: 32,
                channelMultipliers: new[] { 1 }, numResBlocks: 1, attentionResolutions: Array.Empty<int>(),
                contextDim: 0, numHeads: 1, inputHeight: 8, seed: 1),
            seed: 2);
        await TrainsItself(model, own, streaming);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Vae_TrainsWithItsOwnOptimizerForItsEpochs(bool streaming)
    {
        var model = new StandardVAE<float>(null, 3, 4, 32, new[] { 1, 2 }, 1, seed: 3);
        var own = (Adam)((IOwnTrainingSetup<float>)model).ResolveTrainingOptimizer();
        own.GetOptions().MaxIterations = 2;
        await TrainsItself(model, own, streaming);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AccumulatedGradient_IsSteppedByTheModelsOwnOptimizer(bool vae)
    {
        Adam own;
        IFullModel<float, Tensor<float>, Tensor<float>> model;
        if (vae)
        {
            var standard = new StandardVAE<float>(null, 3, 4, 32, new[] { 1, 2 }, 1, seed: 3);
            own = (Adam)((IOwnTrainingSetup<float>)standard).ResolveTrainingOptimizer();
            own.GetOptions().MaxIterations = 1;
            model = standard;
        }
        else
        {
            own = Optimizer(epochs: 1, halveEachEpoch: false);
            model = new DDPMModel<float>(
                options: new DiffusionModelOptions<float> { OptimizerFactory = () => own },
                unet: new UNetNoisePredictor<float>(inputChannels: 3, outputChannels: 3, baseChannels: 32,
                    channelMultipliers: new[] { 1 }, numResBlocks: 1, attentionResolutions: Array.Empty<int>(),
                    contextDim: 0, numHeads: 1, inputHeight: 8, seed: 1),
                seed: 2);
        }

        var before = model.GetParameters().ToArray();
        var (_, stream) = Images();
        var result = await new Builder()
            .ConfigureModel(model)
            .ConfigureDataLoader(stream, new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { GradientAccumulationSteps = 2 })
            .BuildAsync();
        var after = Assert.IsAssignableFrom<IFullModel<float, Tensor<float>, Tensor<float>>>(result.Model).GetParameters().ToArray();

        // Two batches of five make the epoch's one update. Adam's first update moves every parameter that has a gradient
        // by its rate, whatever the gradient's size; a plain gradient step moves it by the rate times the gradient. Only a
        // gradient as small as Adam's epsilon moves a parameter by less, so most of those that moved are at the rate.
        double rate = own.GetOptions().InitialLearningRate;
        int moved = 0, atTheRate = 0;
        for (int i = 0; i < before.Length; i++)
        {
            double delta = Math.Abs((double)after[i] - before[i]);
            Assert.True(delta <= rate * 1.02, $"parameter {i} moved {delta:G6}; Adam's first step moves at most {rate:G6}");
            if (delta > 0) moved++;
            if (delta >= rate * 0.98) atTheRate++;
        }
        Assert.True(moved > 0, "no parameter moved");
        Assert.True(atTheRate > moved / 2, $"{atTheRate} of the {moved} parameters that moved did so by Adam's rate");
    }

    private static async Task TrainsItself(IFullModel<float, Tensor<float>, Tensor<float>> model, Adam own, bool streaming)
    {
        var (x, stream) = Images();
        var builder = new Builder().ConfigureModel(model);
        if (streaming) await builder.ConfigureDataLoader(stream).BuildAsync();
        else await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, x)).BuildAsync();

        Assert.True(own.CurrentStep >= 2, $"{own.CurrentStep} steps");
        Assert.Equal(2, own.CurrentEpoch);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Callbacks_SeeEveryEpochAndCanStopTraining(bool streaming)
    {
        var own = Optimizer();
        int all = 0;
        await Build((Builder)new Builder().ConfigureModel(Network(own))
            .ConfigureTrainingCallback(_ => { all++; return true; }), streaming);
        Assert.Equal(Epochs, all);

        var stopped = Optimizer();
        int seen = 0;
        await Build((Builder)new Builder().ConfigureModel(Network(stopped))
            .ConfigureTrainingCallback(_ => ++seen < 2), streaming);
        Assert.Equal(2, seen);
        Assert.Equal(2 * StepsPerEpoch(streaming), stopped.CurrentStep);
    }

    [Fact(Timeout = 120000)]
    public async Task ConfiguredMetric_IsComputed()
    {
        var (x, y) = Data();
        var result = await new Builder().ConfigureModel(Network(Optimizer()))
            .ConfigureRegressionMetric(new MAEMetric<float>())
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        var metric = Assert.Single(result.ConfiguredMetrics);
        Assert.InRange(Convert.ToDouble(metric.Value), 0.0, 1.0);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DistributedBackend_TrainsWithTheModelsOwnOptimizer(bool streaming)
    {
        var own = Optimizer();
        var network = Network(own);
        double before = Loss(network);
        var (x, y) = Data();
        var backend = new InMemoryCommunicationBackend<float>(0, 1, "default-training-" + Guid.NewGuid().ToString("N"));
        try
        {
            var builder = new Builder().ConfigureModel(network).ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
            var result = streaming
                ? await builder.ConfigureDataLoader(Stream(1)).BuildAsync()
                : await builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

            Assert.True(own.CurrentStep >= Epochs * StepsPerEpoch(streaming), $"{own.CurrentStep} steps");
            double after = result.Predict(x).ToArray().Zip(y.ToArray(), (p, t) => (double)(p - t) * (p - t)).Average();
            Assert.True(after < 0.7 * before, $"loss {before} -> {after}");
        }
        finally
        {
            backend.Shutdown();
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ATrainingThatReachesNoWeight_IsRefused()
    {
        // The loss never reads the prediction, so no weight gets a gradient.
        var (x, y) = Data();
        var model = Network(Optimizer(epochs: 1), loss: new LossOfTheTargetOnly());

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => new Builder().ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync());

        Assert.Contains("was not trained: none of its weights got a gradient", error.Message, StringComparison.Ordinal);
    }

    [Theory(Timeout = 120000)]
    [InlineData(2, false)]
    [InlineData(1, true)]
    public async Task ATrainingThatReachesNoWeight_IsRefused_WhenItAccumulatesOrStreamsItsWeights(int accumulation, bool streamWeights)
    {
        var model = Network(Optimizer(epochs: 1), loss: new LossOfTheTargetOnly());
        if (streamWeights) model.StreamingTraining = StreamingTrainingMode.ForceOn;

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => new Builder().ConfigureModel(model)
            .ConfigureDataLoader(Stream(1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxSteps = 2,
                GradientAccumulationSteps = accumulation,
            }).BuildAsync());

        Assert.Contains("was not trained: none of its weights got a gradient", error.Message, StringComparison.Ordinal);
    }

    private sealed class LossOfTheTargetOnly : MeanSquaredErrorLoss<float>
    {
        public override Tensor<float> ComputeTapeLoss(Tensor<float> predicted, Tensor<float> target)
        {
            var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
            return engine.ReduceSum(engine.TensorMultiply(target, target), null);
        }
    }

    [Fact]
    public void Restart_StartsTheAdaptiveScheduleAtThePresentRate()
    {
        var options = new AdamOptions { InitialLearningRate = 0.02, UseAdaptiveLearningRate = true };
        var adaptive = new Adam(null, options);
        ((AdamOptions)adaptive.GetOptions()).InitialLearningRate = 0.005;
        adaptive.RestartWithItsOptions();
        Assert.Equal(0.005, adaptive.GetCurrentLearningRate(), 12);

        // A schedule that the caller configured keeps its own rate.
        var configured = Optimizer(rate: 0.02);
        ((AdamOptions)configured.GetOptions()).InitialLearningRate = 0.005;
        configured.RestartWithItsOptions();
        Assert.Equal(0.02, configured.GetCurrentLearningRate(), 12);
    }

    [Fact]
    public void Reset_StartsTheAdaptiveScheduleAtThePresentRate()
    {
        var adaptive = new Adam(null, new AdamOptions { InitialLearningRate = 0.02, UseAdaptiveLearningRate = true });
        ((AdamOptions)adaptive.GetOptions()).InitialLearningRate = 0.005;
        adaptive.Reset();
        Assert.Equal(0.005, adaptive.GetCurrentLearningRate(), 12);

        var configured = Optimizer(rate: 0.02);
        ((AdamOptions)configured.GetOptions()).InitialLearningRate = 0.005;
        configured.Reset();
        Assert.Equal(0.02, configured.GetCurrentLearningRate(), 12);
    }

    /// <summary>What only the second rank saw survives the first rank's turn, also when its gradient is zero.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task StreamedGradients_KeepWhatALaterRankReached(bool reachesOnTheSecondRank)
    {
        string session = "rank-order-" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2).Select(r => new InMemoryCommunicationBackend<float>(r, 2, session)).ToArray();
        try
        {
            var sums = await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(() =>
            {
                backends[rank].Initialize();
                var evaluated = new[] { (new Vector<float>(3), rank + 1f) };
                return Builder.AddInRankOrder(backends[rank], evaluated, new Vector<float>(3), 0f, rank == 1 && reachesOnTheSecondRank);
            })));
            Assert.All(sums, sum =>
            {
                Assert.Equal(reachesOnTheSecondRank, sum.AnyGradient);
                Assert.Equal(3f, sum.LossSum);
                Assert.Equal(new float[3], sum.GradientSum.ToArray());
            });
        }
        finally
        {
            foreach (var backend in backends)
            {
                if (backend.IsInitialized) backend.Shutdown();
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task HyperparameterSearch_ReportsFailedCopiesWithoutAMonitor()
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learning_rate", 1e-3, 2e-2);
        var (x, y) = Data();
        using var network = new UncopyableNetwork();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => new Builder()
            .ConfigureModel(network)
            .ConfigureHyperparameterOptimizer(
                new RandomSearchOptimizer<float, Tensor<float>, Tensor<float>>(maximize: false, seed: 4), space, nTrials: 2)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync());

        Assert.Equal(2, network.CopyAttempts);
        Assert.Contains("No trials completed successfully", error.Message);
    }

    private sealed class UncopyableNetwork : FeedForwardNeuralNetwork<float>
    {
        internal int CopyAttempts { get; private set; }

        internal UncopyableNetwork()
            : base(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
                NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: 1),
                optimizer: DefaultNetworkTrainingTests.Optimizer(), lossFunction: new MeanSquaredErrorLoss<float>()) { }

        public override IFullModel<float, Tensor<float>, Tensor<float>> DeepCopy()
        {
            CopyAttempts++;
            throw new FormatException("The trial could not load the saved schedule.");
        }
    }

    [Fact]
    public void SchedulerCheckpoint_ReadsInvariantMetricAndRatesUnderAnotherCulture()
    {
        var saved = System.Globalization.CultureInfo.CurrentCulture;
        var local = (System.Globalization.CultureInfo)System.Globalization.CultureInfo.InvariantCulture.Clone();
        local.NumberFormat.NegativeInfinitySymbol = "-∞";
        local.NumberFormat.PositiveInfinitySymbol = "∞";
        local.NumberFormat.NumberDecimalSeparator = ",";
        local.NumberFormat.NumberGroupSeparator = ".";
        try
        {
            System.Globalization.CultureInfo.CurrentCulture = local;
            Check(new AdaptiveFitnessScheduler(Rate, higherIsBetter: true), "best_metric", double.NegativeInfinity);
            Check(new ReduceOnPlateauScheduler(Rate), "best_value", double.PositiveInfinity);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = saved;
        }

        static void Check(LearningRateSchedulerBase scheduler, string key, double sentinel)
        {
            var checkpoint = scheduler.GetState();
            checkpoint[key] = sentinel.ToString(System.Globalization.CultureInfo.InvariantCulture);
            checkpoint["current_lr"] = "0.125";
            scheduler.LoadState(checkpoint);
            var restored = scheduler.GetState();
            Assert.Equal(sentinel, Assert.IsType<double>(restored[key]));
            Assert.Equal(0.125, Assert.IsType<double>(restored["current_lr"]));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task HyperparameterSearch_TunesTheModelsOwnOptimizer(bool adaptive)
    {
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learning_rate", 1e-3, 2e-2);
        var own = Optimizer(halveEachEpoch: false, adaptive: adaptive);
        var (x, y) = Data();

        var result = await new Builder().ConfigureModel(Network(own))
            .ConfigureHyperparameterOptimizer(
                new RandomSearchOptimizer<float, Tensor<float>, Tensor<float>>(maximize: false, seed: 4), space, nTrials: 2)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        var search = result.GetHyperparameterOptimizationResult();
        Assert.NotNull(search);
        Assert.Equal(2, search.TotalTrials);
        double winner = Convert.ToDouble(search.BestParameters["learning_rate"]);
        Assert.InRange(winner, 1e-3, 2e-2);
        // The winning values are set on a new optimizer, which replaces the configured one in the returned network.
        var live = Assert.IsType<Adam>(Assert.IsAssignableFrom<IOwnTrainingSetup<float>>(result.Model).ResolveTrainingOptimizer());
        Assert.True(live.CurrentStep >= Epochs * StepsPerEpoch(false), $"{live.CurrentStep} steps after the search");

        // The returned network was trained as a build with the winning rate and no search trains it.
        var direct = await new Builder().ConfigureModel(Network(Optimizer(rate: winner, halveEachEpoch: false, adaptive: adaptive)))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
        var searched = Weights(result);
        Assert.True(MaxDifference(searched, Weights(direct)) < 1e-6, "the winning rate did not train the returned network");
        Assert.True(MaxDifference(searched, Network(Optimizer()).GetParameters().ToArray()) > 1e-3, "no training after the search");

        static float[] Weights(AiModelResult<float, Tensor<float>, Tensor<float>> built)
            => Assert.IsType<FeedForwardNeuralNetwork<float>>(built.Model).GetParameters().ToArray();
        static double MaxDifference(float[] a, float[] b) => a.Zip(b, (p, q) => Math.Abs((double)p - q)).Max();
    }
}
