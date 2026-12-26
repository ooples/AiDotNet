using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>
/// A build can train any network a second time on all rows for the epochs that did best, which only forecasters did, and
/// can end a training after a set time, which only AutoML and series models could.
/// </summary>
public sealed class TrainingBudgetBuildTests
{
    private const int Inputs = 3;
    private const int Rows = 40;
    private const int Epochs = 4;

    private static NeuralNetworkArchitecture<float> Architecture() => new NeuralNetworkArchitecture<float>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: 1,
        layers: new List<ILayer<float>>
        {
            new InputLayer<float>(Inputs),
            new DenseLayer<float>(6, activationFunction: new TanhActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        });

    private static FeedForwardNeuralNetwork<float> PlainNetwork()
        => new(Architecture(), optimizer: Optimizer(Epochs), lossFunction: new MeanSquaredErrorLoss<float>());

    /// <summary>Counts the rows and batches it is trained on.</summary>
    private sealed class CountingNetwork(Adam own, int batchMilliseconds = 0) : FeedForwardNeuralNetwork<float>(
        Architecture(),
        optimizer: own, lossFunction: new MeanSquaredErrorLoss<float>())
    {
        public int TrainedRows { get; private set; }

        public override void Train(Tensor<float> input, Tensor<float> expectedOutput)
        {
            TrainedRows += input.Shape[0];
            if (batchMilliseconds > 0) Thread.Sleep(batchMilliseconds);
            base.Train(input, expectedOutput);
        }
    }

    // Without the option the network never sees the held-out rows: 4 epochs of the training rows and nothing more.
    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    [InlineData(null)]
    public async Task RefitOnAllRows_TrainsAgainOnEveryRow_OnlyWhenAsked(bool? refit)
    {
        var network = new CountingNetwork(Optimizer(Epochs, options => options.RefitOnAllRows = refit));

        var result = await Build(new Builder().ConfigureModel(network));

        int passes = result.ReturnedEpoch ?? 0;
        Assert.InRange(passes, 1, Epochs);
        int trainingRows = result.OptimizationResult.TrainingResult.X.Shape[0];
        Assert.True(trainingRows < Rows);
        Assert.Equal(Epochs * trainingRows + (refit == true ? passes * Rows : 0), network.TrainedRows);
    }

    // The loop of a configured optimizer is another one than the network's own above.
    [Fact(Timeout = 120000)]
    public async Task RefitOnAllRows_WorksWithAConfiguredOptimizer()
    {
        int epochs = 0;
        var result = await Build(new Builder()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureModel(PlainNetwork())
            .ConfigureOptimizer(Optimizer(Epochs, options => options.RefitOnAllRows = true)));

        Assert.DoesNotContain(result.TrainingNotices, notice => notice.Contains("training rows only"));
        Assert.Equal(Epochs + (result.ReturnedEpoch ?? 0), epochs);
    }

    // One epoch of 28 batches takes at least 1.4 s; without the limit all of them are trained.
    [Fact(Timeout = 120000)]
    public async Task MaxTrainingTime_EndsAnEpochBetweenBatches_AndLeavesNoTimeForARefit()
    {
        var network = new CountingNetwork(Optimizer(1, options =>
        {
            options.BatchSize = 1;
            options.MaxTrainingTime = TimeSpan.FromMilliseconds(200);
            options.RefitOnAllRows = true;
        }), batchMilliseconds: 50);

        var result = await Build(new Builder().ConfigureModel(network));

        Assert.InRange(network.TrainedRows, 1, result.OptimizationResult.TrainingResult.X.Shape[0] - 1);
        AssertTimeLimit(result);
        Assert.Contains(result.TrainingNotices, notice => notice.Contains("MaxTrainingTime was used up"));
    }

    // Without the limit this trains for a million epochs and runs into the timeout.
    [Fact(Timeout = 120000)]
    public async Task MaxTrainingTime_EndsALongRunOfAConfiguredOptimizer()
    {
        var result = await Build(new Builder()
            .ConfigureModel(PlainNetwork())
            .ConfigureOptimizer(Optimizer(1_000_000, options => options.MaxTrainingTime = TimeSpan.FromSeconds(1))));

        AssertTimeLimit(result);
        Assert.InRange(result.ReturnedEpoch ?? 0, 1, 999_999);
    }

    [Fact]
    public void TheOptions_AreOffByDefault_Copied_AndChecked()
    {
        var options = new AdamOptions();
        Assert.Null(options.RefitOnAllRows);
        Assert.Null(options.MaxTrainingTime);
        Assert.Throws<ArgumentOutOfRangeException>(() => options.MaxTrainingTime = TimeSpan.Zero);

        var copy = new AdamOptions(new AdamOptions { RefitOnAllRows = false, MaxTrainingTime = TimeSpan.FromMinutes(2) });
        Assert.False(copy.RefitOnAllRows);
        Assert.Equal(TimeSpan.FromMinutes(2), copy.MaxTrainingTime);
    }

    private static void AssertTimeLimit(Result result)
    {
        Assert.True(result.EarlyStopTriggered);
        Assert.Contains("time limit", result.StopReason ?? string.Empty);
        Assert.All(result.Predict(Data().X).ToArray(), value => Assert.False(float.IsNaN(value)));
    }

    private static Adam Optimizer(int epochs, Action<AdamOptions>? configure = null)
    {
        var options = new AdamOptions
        {
            InitialLearningRate = 0.01, MaxIterations = epochs, BatchSize = 7, UseAdaptiveLearningRate = false, UseEarlyStopping = false,
        };
        configure?.Invoke(options);
        return new Adam(null, options);
    }

    private static (Tensor<float> X, Tensor<float> Y) Data()
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1);
        var x = new Tensor<float>(new[] { Rows, Inputs });
        var y = new Tensor<float>(new[] { Rows, 1 });
        for (int r = 0; r < Rows; r++)
        {
            for (int d = 0; d < Inputs; d++) x[r, d] = (float)(random.NextDouble() * 2 - 1);
            y[r, 0] = 0.5f * x[r, 0] - 0.3f * x[r, 1] + 0.1f;
        }

        return (x, y);
    }

    private static Task<Result> Build(IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder)
    {
        var (x, y) = Data();
        return builder.ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
    }
}
