using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

/// <summary>
/// A learning-rate scheduler that steps per epoch must advance during streaming training of a neural network
/// (<c>ConfigureDataLoader</c> with a streaming loader), as it does in the in-memory path.
/// </summary>
public class StreamingEpochSchedulerTests
{
    private const int InputDim = 4, OutputDim = 2, Samples = 16, BatchSize = 4;

    private static FeedForwardNeuralNetwork<float> CreateMlp()
    {
        var rng = RandomHelper.CreateSeededRandom(31);
        var layers = new List<ILayer<float>>
        {
            SeededDense(InputDim, 6, new TanhActivation<float>(), rng),
            SeededDense(6, OutputDim, new IdentityActivation<float>(), rng),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: OutputDim,
            layers: layers);
        return new FeedForwardNeuralNetwork<float>(
            arch, lossFunction: new MeanSquaredErrorLoss<float>(), options: new FeedForwardNeuralNetworkOptions());
    }

    private static DenseLayer<float> SeededDense(int inputSize, int outputSize, IActivationFunction<float> activation, Random rng)
    {
        var layer = new DenseLayer<float>(outputSize, activation, AiDotNet.Initialization.InitializationStrategies<float>.Eager);
        _ = layer.Forward(new Tensor<float>(new[] { 1, inputSize }));
        var p = layer.GetParameters();
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.5);
        layer.SetParameters(p);
        return layer;
    }

    private static (Tensor<float>[] X, Tensor<float>[] Y) CreateDataset()
    {
        var rng = RandomHelper.CreateSeededRandom(32);
        var xs = new Tensor<float>[Samples];
        var ys = new Tensor<float>[Samples];
        for (int i = 0; i < Samples; i++)
        {
            xs[i] = new Tensor<float>(new[] { InputDim });
            ys[i] = new Tensor<float>(new[] { OutputDim });
            for (int d = 0; d < InputDim; d++) xs[i][d] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int o = 0; o < OutputDim; o++) ys[i][o] = (float)Math.Sin(xs[i][o] + xs[i][o + 1]);
        }
        return (xs, ys);
    }

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> CreateAdam(int epochs) =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = epochs,
            BatchSize = BatchSize,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            EnableGradientClipping = false,
        });

    private static async Task<Vector<float>> TrainStreaming(int epochs, ILearningRateScheduler scheduler, Action<AdamOptimizer<float, Tensor<float>, Tensor<float>>>? inspect = null)
    {
        var (xs, ys) = CreateDataset();
        using var model = CreateMlp();
        var optimizer = CreateAdam(epochs);
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureLearningRateScheduler(scheduler)
            .ConfigureDataLoader(
                new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(Samples, (i, _) => Task.FromResult((xs[i], ys[i])), BatchSize),
                new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 7 })
            .ConfigureGpuAcceleration(new GpuAccelerationConfig { DeviceType = GpuDeviceType.CPU, UsageLevel = GpuUsageLevel.AlwaysCpu })
            .BuildAsync();
        inspect?.Invoke(optimizer);
        return model.GetParameters();
    }

    [Fact(Timeout = 120000)]
    public async Task PerEpochScheduler_AdvancesOncePerStreamedEpoch()
    {
        double rate = double.NaN;
        await TrainStreaming(3, new StepLRScheduler(0.01, stepSize: 1, gamma: 0.5), o => rate = o.GetCurrentLearningRate());

        // Three epochs end three times: 0.01 * 0.5^3. Before the fix a network's streamed epochs never reached the
        // scheduler and the rate stayed at 0.01.
        Assert.Equal(0.01 * 0.125, rate, 12);
    }

    [Fact(Timeout = 120000)]
    public async Task PerEpochScheduler_RateReachesTheUpdate()
    {
        // Epoch 0 trains at 0.01; every later epoch at 0. If the stepped rate reaches the update, three epochs end
        // at the weights one epoch reaches.
        static double Schedule(int epoch) => epoch == 0 ? 1.0 : 0.0;
        var oneEpoch = await TrainStreaming(1, new LambdaLRScheduler(0.01, Schedule));
        var threeEpochs = await TrainStreaming(3, new LambdaLRScheduler(0.01, Schedule));

        var initial = CreateMlp().GetParameters();
        double moved = 0, diff = 0;
        for (int i = 0; i < initial.Length; i++)
        {
            moved = Math.Max(moved, Math.Abs(oneEpoch[i] - initial[i]));
            diff = Math.Max(diff, Math.Abs(threeEpochs[i] - oneEpoch[i]));
        }

        Assert.True(moved > 1e-4, $"The first epoch did not train (max change {moved:G4}).");
        Assert.True(diff == 0.0, $"Epochs scheduled at rate 0 still moved the weights by up to {diff:G4}.");
    }
}
