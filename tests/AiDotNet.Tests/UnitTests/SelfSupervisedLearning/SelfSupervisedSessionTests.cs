using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.SelfSupervisedLearning;

/// <summary>Runs whole sessions: continued runs, several workers, evaluation, and the settings of a run.</summary>
public class SelfSupervisedSessionTests
{
    private static NeuralNetwork<double> Encoder(double seed = 1)
    {
        var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 5, outputSize: 8,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(10, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
            }));
        network.Predict(new Tensor<double>(new[] { 1, 5 }));
        var weights = network.GetParameters();
        network.UpdateParameters(new Vector<double>(Enumerable.Range(0, weights.Length).Select(i => 0.5 * Math.Sin((i + 1) * seed)).ToArray()));
        return network;
    }

    private static Tensor<double> Data(int samples, int seed = 4)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        return new Tensor<double>(Enumerable.Range(0, samples * 5).Select(_ => 2 * random.NextDouble() - 1).ToArray(), new[] { samples, 5 });
    }

    private static MLPProjector<double> PlainHead(int outputs = 6) => new(8, new ProjectionHeadOptions
    {
        Layers = 2, HiddenDimension = 7, OutputDimension = outputs, Seed = 2,
        HiddenNormalization = ProjectionHeadNormalization.None, OutputNormalization = ProjectionHeadNormalization.None,
    });

    private static double Difference(Vector<double> first, Vector<double> second)
    {
        Assert.Equal(first.Length, second.Length);
        return Enumerable.Range(0, first.Length).Max(i => Math.Abs(first[i] - second[i]));
    }

    private static SelfSupervisedLearningConfig<double> Config(int epochs) => new()
    {
        PretrainingEpochs = epochs, BatchSize = 4, LearningRate = 5, WarmupEpochs = 1, Seed = 9, EnableKNNEvaluation = false,
        EnableLinearEvaluation = false, ProjectorOutputDimension = 8, ProjectorHiddenDimension = 8, MoCo = new MoCoConfig { QueueSize = 8 },
    };

    [Theory]
    [InlineData("SimCLR")]
    [InlineData("BYOL")]
    [InlineData("MoCoV2")]
    public void A_run_continued_from_its_checkpoint_ends_like_one_without_a_break(string name)
    {
        SelfSupervisedLearningMethodBase<double> Method(SelfSupervisedLearningConfig<double> config) => name switch
        {
            "SimCLR" => new SimCLR<double>(Encoder(), 8, config),
            "BYOL" => new BYOL<double>(Encoder(), 8, config),
            _ => new MoCoV2<double>(Encoder(), 8, config),
        };
        string path = Path.Combine(Path.GetTempPath(), $"ssl-{Guid.NewGuid():N}.bin");
        try
        {
            var data = Data(10);
            var whole = Method(Config(4));
            new SelfSupervisedLearningSession<double>(whole, Config(4)).Train(data);

            var config = Config(4);
            config.CheckpointPath = path;
            config.CheckpointFrequency = 1;
            config.ResumeFromCheckpoint = true;
            var first = new SelfSupervisedLearningSession<double>(Method(config), config);
            first.OnEpochEnd += (epoch, _) => { if (epoch == 1) first.Stop(); };
            first.Train(data);

            var second = new SelfSupervisedLearningSession<double>(Method(config), config);
            var result = second.Train(data);

            Assert.Equal(4, result.EpochsTrained);
            Assert.Equal(0, Difference(whole.GetParameters(), ((SelfSupervisedLearningMethodBase<double>)second.Method).GetParameters()));
            Assert.Equal(4, second.GetHistory().LossHistory.Count);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("SimCLR")]
    [InlineData("SimSiam")]
    [InlineData("MoCo")]
    public void Two_workers_train_like_one_with_the_whole_batch(string name)
    {
        // Without batch normalization, whose statistics belong to one worker, the split must not change anything.
        SelfSupervisedLearningMethodBase<double> Method(int worldSize)
        {
            var config = Config(1);
            config.BatchSize = 8 / worldSize;
            return name switch
            {
                "SimCLR" => new SimCLR<double>(Encoder(), PlainHead(), config),
                "SimSiam" => new SimSiam<double>(Encoder(), PlainHead(8), PlainHead(8), config),
                _ => new MoCo<double>(Encoder(), PlainHead(), config),
            };
        }

        var view1 = Data(8, 1);
        var view2 = Data(8, 2);
        SelfSupervisedLearningAugmentationContext<double> Second(Tensor<double> view) => new() { PrecomputedView = view };
        var single = Method(1);
        single.TrainStep(view1, Second(view2));
        single.TrainStep(view2, Second(view1));

        var workers = new SelfSupervisedLearningMethodBase<double>[2];
        string environment = Guid.NewGuid().ToString("N");
        Task.WaitAll(Enumerable.Range(0, 2).Select(rank => Task.Factory.StartNew(() =>
        {
            var backend = new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(rank, 2, environment);
            backend.Initialize();
            var method = Method(2);
            method.Workers = backend;
            Tensor<double> Part(Tensor<double> data) => SampleRows.Take(data, Enumerable.Range(4 * rank, 4).ToArray());
            method.TrainStep(Part(view1), Second(Part(view2)));
            method.TrainStep(Part(view2), Second(Part(view1)));
            backend.Shutdown();
            workers[rank] = method;
        }, TaskCreationOptions.LongRunning)).ToArray());

        Assert.True(Difference(workers[0].GetParameters(), workers[1].GetParameters()) < 1e-12);
        Assert.True(Difference(single.GetParameters(), workers[0].GetParameters()) < 1e-10);
    }

    [Fact]
    public void Labelled_data_is_measured_on_samples_the_evaluation_did_not_learn_from()
    {
        var data = Data(24);
        var labels = Enumerable.Range(0, 24).Select(i => data[i, 0] > 0 ? 1 : 0).ToArray();
        var config = Config(2);
        config.EnableKNNEvaluation = config.EnableLinearEvaluation = true;
        config.KNNNeighbors = 3;
        var part = Enumerable.Range(16, 8).ToArray();
        var evaluation = new SelfSupervisedLearningEvaluationData<double>(
            SampleRows.Take(data, Enumerable.Range(0, 16).ToArray()), labels.Take(16).ToArray(), SampleRows.Take(data, part), labels.Skip(16).ToArray());

        var result = new SelfSupervisedLearningSession<double>(new SimCLR<double>(Encoder(), 8, config), config).Train(data, evaluation);

        Assert.InRange(result.KNNAccuracy ?? double.NaN, 0, 1);
        Assert.NotNull(result.LinearEvaluation);
        Assert.Throws<ArgumentException>(() => new SelfSupervisedLearningEvaluationData<double>(data, labels.Take(3).ToArray(), data, labels));
    }

    [Fact]
    public void Failures_of_a_step_reach_the_caller()
    {
        var session = new SelfSupervisedLearningSession<double>(new SimCLR<double>(Encoder(), 8, Config(1)), Config(1));
        Assert.ThrowsAny<Exception>(() => session.Train(new Tensor<double>(new[] { 4, 3 })));
        Assert.False(session.IsTraining);
    }

    [Fact]
    public void Every_optimizer_and_schedule_setting_changes_the_result()
    {
        Vector<double> After(Action<SelfSupervisedLearningConfig<double>> change)
        {
            var config = Config(3);
            config.OptimizerType = SelfSupervisedLearningOptimizerType.AdamW;
            config.LearningRate = 1;
            config.WeightDecay = 0.1;
            change(config);
            var method = new SimCLR<double>(Encoder(), 8, config);
            new SelfSupervisedLearningSession<double>(method, config).Train(Data(10));
            return method.GetParameters();
        }

        var plain = After(_ => { });
        Assert.Equal(0, Difference(plain, After(_ => { })));
        var changes = new Dictionary<string, Action<SelfSupervisedLearningConfig<double>>>
        {
            ["OptimizerType"] = config => config.OptimizerType = SelfSupervisedLearningOptimizerType.LAMB,
            ["LearningRate"] = config => config.LearningRate = 2,
            ["FinalLearningRate"] = config => config.FinalLearningRate = 0.01,
            ["UseCosineDecay"] = config => config.UseCosineDecay = false,
            ["WarmupEpochs"] = config => config.WarmupEpochs = 2,
            ["WeightDecay"] = config => config.WeightDecay = 0.4,
            ["FinalWeightDecay"] = config => config.FinalWeightDecay = 0.8,
            ["ExcludeBiasAndNormalization"] = config => config.ExcludeBiasAndNormalization = false,
            ["Beta1"] = config => config.Beta1 = 0.5,
            ["Beta2"] = config => config.Beta2 = 0.5,
            ["GradientClipNorm"] = config => config.GradientClipNorm = 1e-9,
            ["Temperature"] = config => config.Temperature = 0.5,
            ["FinalTemperature"] = config => { config.FinalTemperature = 0.9; config.TemperatureSchedule = TemperatureScheduleType.LinearDecay; },
            ["ShuffleData"] = config => config.ShuffleData = false,
            ["DropIncompleteBatches"] = config => config.DropIncompleteBatches = !new SelfSupervisedLearningConfig<double>().DropIncompleteBatches,
            ["FirstViewAugmentation"] = config => config.FirstViewAugmentation = new ViewAugmentation { FeatureCorruption = 0.1 },
            ["SecondViewAugmentation"] = config => config.SecondViewAugmentation = new ViewAugmentation { FeatureCorruption = 0.1 },
            ["Seed"] = config => config.Seed = 10,
        };
        foreach (var change in changes)
            Assert.True(Difference(plain, After(change.Value)) > 1e-12, $"{change.Key} changes nothing.");
    }
}
