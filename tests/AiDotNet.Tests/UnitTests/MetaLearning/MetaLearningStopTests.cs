using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Data;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>A build that meta-learns reports every meta-iteration, and can be ended with or without its result.</summary>
public class MetaLearningStopTests
{
    private const int Planned = 1_000_000;

    [Fact(Timeout = 120000)]
    public async Task ACallbackSeesEveryIterationAndKeepsWhatWasLearned()
    {
        // xUnit starts the timeout only at the first await that does not complete, and the build trains synchronously.
        await Task.Yield();
        var model = new LinearVectorModel(2);
        var start = model.GetParameters().ToArray();
        var seen = new List<(int Round, int Total, double Loss)>();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureMetaLearning(Learner(model))
            .ConfigureTrainingCallback(progress =>
            {
                seen.Add((progress.Epoch, progress.TotalEpochs, progress.Loss));
                return seen.Count < 3;
            })
            .BuildAsync();

        Assert.Equal(new[] { 0, 1, 2 }, seen.ConvertAll(s => s.Round));
        Assert.All(seen, s => Assert.Equal(Planned, s.Total));
        Assert.All(seen, s => Assert.True(s.Loss > 0 && !double.IsInfinity(s.Loss)));
        Assert.True(result.EarlyStopTriggered);
        Assert.NotEqual(start, model.GetParameters().ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ACancelledBuildEndsWithoutAResult(bool watched)
    {
        await Task.Yield();
        using var source = new CancellationTokenSource();
        var learner = Learner(new LinearVectorModel(2), served =>
        {
            if (served == 5) source.Cancel();
            Assert.True(served <= 5, "It went on after the build was cancelled.");
        });
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureMetaLearning(learner);
        if (watched) builder.ConfigureTrainingCallback(_ => true);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => builder.BuildAsync(source.Token));
        Assert.Null(((ITrainingEpochReporter<double>)learner).TrainingEpochCallback);
    }

    [Fact(Timeout = 120000)]
    public async Task TheLearnersOwnCallbackEndsTheBuildAndIsReportedAsTheStop()
    {
        await Task.Yield();
        // No callback of the builder's, no monitor and no stopping criterion: only the learner's own callback.
        var learner = Learner(new LinearVectorModel(2));
        int rounds = 0;
        ((ITrainingEpochReporter<double>)learner).TrainingEpochCallback = _ => ++rounds < 3;

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureMetaLearning(learner)
            .BuildAsync();

        Assert.Equal(3, rounds);
        Assert.True(result.EarlyStopTriggered);
        Assert.False(string.IsNullOrEmpty(result.StopReason));
    }

    private static MAMLAlgorithm<double, Matrix<double>, Vector<double>> Learner(LinearVectorModel model, Action<int>? served = null)
    {
        var x = new Matrix<double>(4, 2);
        var y = new Vector<double>(4);
        for (int i = 0; i < 4; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i % 2;
            y[i] = i % 2;
        }

        var task = new MetaLearningTask<double, Matrix<double>, Vector<double>>
        {
            SupportSetX = x, SupportSetY = y, QuerySetX = x, QuerySetY = y, NumWays = 2, NumShots = 2, NumQueryPerClass = 2
        };
        return new CountingLearner(
            new MAMLOptions<double, Matrix<double>, Vector<double>>(model)
            {
                MetaBatchSize = 1, NumMetaIterations = Planned, RandomSeed = 1,
                DataLoader = new TestEpisodicDataLoader<double, Matrix<double>, Vector<double>>(new[] { task }, 2, 2, 2, 2)
            }, served);
    }

    private sealed class CountingLearner : MAMLAlgorithm<double, Matrix<double>, Vector<double>>
    {
        private readonly Action<int>? _served;
        private int _count;

        public CountingLearner(MAMLOptions<double, Matrix<double>, Vector<double>> options, Action<int>? served) : base(options) => _served = served;

        public override double MetaTrain(AiDotNet.Data.Structures.TaskBatch<double, Matrix<double>, Vector<double>> taskBatch)
        {
            _served?.Invoke(++_count);
            return base.MetaTrain(taskBatch);
        }
    }
}
