using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>The time limit and the cancel of a search reach the candidate that is training.</summary>
/// <remarks>A candidate that never ends is played by a hook that waits until the training is told to stop.</remarks>
public class AutoMLTimeLimitTests
{
    [Fact(Timeout = 120_000)]
    public async Task AtTheLimit_TheCandidateInTrainingIsStopped_AndTheFinishedOneIsReturned()
    {
        var search = Search("random");
        int created = 0;
        search.OnCandidateCreated += _ =>
        {
            if (Interlocked.Increment(ref created) > 1) TrainUntilStopped();
        };

        var best = await Run(search, TimeSpan.FromSeconds(10));

        Assert.NotNull(best);
        Assert.Equal(AutoMLStatus.Completed, search.Status);
        var trials = search.GetTrialHistory();
        Assert.Equal(new[] { true, false }, trials.Select(t => t.Success));
        Assert.True(double.IsInfinity(trials[1].Score), "A stopped candidate must not get a score.");
        Assert.Equal(trials[0].Score, search.BestScore);
    }

    [Theory(Timeout = 120_000)]
    [InlineData("random")]
    [InlineData("evolutionary")]
    [InlineData("bayesian")]
    [InlineData("multi-fidelity")]
    [InlineData("multi-fidelity, parallel")]
    [InlineData("map-elites")]
    public async Task WhenNoCandidateFinishes_TheErrorSaysSo(string kind)
    {
        var search = Search(kind);
        search.OnCandidateCreated += _ => TrainUntilStopped();

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(search, TimeSpan.FromSeconds(2)));

        Assert.Contains("stopped at the time limit", error.Message);
        Assert.DoesNotContain("of which 0 stopped", error.Message);
        Assert.Contains(search.GetTrialHistory(), t => !t.Success);
        Assert.DoesNotContain(search.GetTrialHistory(), t => t.Success);
    }

    /// <summary>The model of an earlier search was fitted to other data, so it is no answer to this one.</summary>
    [Theory(Timeout = 120_000)]
    [InlineData("random")]
    [InlineData("evolutionary")]
    [InlineData("bayesian")]
    [InlineData("multi-fidelity")]
    [InlineData("multi-fidelity, parallel")]
    public async Task ASecondSearchWithoutAFinishedTrial_DoesNotReturnTheFirstOnesModel(string kind)
    {
        var search = Search(kind);
        search.EnableEarlyStopping(patience: 100);
        Assert.NotNull(await Run(search, TimeSpan.FromMinutes(1)));
        search.OnCandidateCreated += _ => TrainUntilStopped();

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(search, TimeSpan.FromSeconds(2)));

        Assert.Contains("success: 0", error.Message);
        Assert.Null(search.BestModel);
        Assert.True(double.IsInfinity(search.BestScore));
        Assert.Equal(AutoMLStatus.Failed, search.Status);
    }

    [Fact(Timeout = 120_000)]
    public async Task ASecondSearch_StartsItsOwnPatience()
    {
        var search = Search("random");
        search.EnableEarlyStopping(patience: 1);
        await Run(search, TimeSpan.FromMinutes(1));

        Assert.NotNull(await Run(search, TimeSpan.FromMinutes(1)));
    }

    // Shows which candidates the defaults choose for some data.
    private sealed class CandidateProbe : RandomSearchAutoML<double, Matrix<double>, Vector<double>>
    {
        internal Type[] CandidatesFor(Vector<double> targets)
        {
            EnsureDefaultCandidateModels(new Matrix<double>(targets.Length, 2), targets);
            return _candidateModels.ToArray();
        }
    }

    [Fact]
    public void DefaultCandidates_AreChosenForEachSearch_AndGivenOnesAreKept()
    {
        var values = Vector<double>.FromArray(Enumerable.Range(0, 40).Select(i => Math.Sin(i) * 10).ToArray());
        var classes = Vector<double>.FromArray(Enumerable.Range(0, 40).Select(i => (double)(i % 2)).ToArray());
        var probe = new CandidateProbe();

        Assert.DoesNotContain(typeof(LogisticRegression<>), probe.CandidatesFor(values));
        var forClasses = probe.CandidatesFor(classes);
        Assert.Equal(new CandidateProbe().CandidatesFor(classes), forClasses);
        Assert.NotEqual(probe.CandidatesFor(values), forClasses);

        probe.SetCandidateModels(new List<Type> { typeof(MultipleRegression<>) });
        Assert.Equal(new[] { typeof(MultipleRegression<>) }, probe.CandidatesFor(classes));
    }

    [Theory(Timeout = 120_000)]
    [InlineData("random")]
    [InlineData("multi-fidelity, parallel")]
    public async Task ACancel_StopsTheCandidateInTraining(string kind)
    {
        using var cancel = new CancellationTokenSource();
        var search = Search(kind);
        search.OnCandidateCreated += _ =>
        {
            cancel.Cancel();
            TrainUntilStopped();
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(search, TimeSpan.FromMinutes(10), cancel.Token));
        Assert.Equal(AutoMLStatus.Cancelled, search.Status);
    }

    [Theory(Timeout = 120_000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ACandidateThatRunsOutOfMemory_IsAFailedTrial(bool insideAParallelLoop)
    {
        var search = Search("random");
        int created = 0;
        search.OnCandidateCreated += _ =>
        {
            if (Interlocked.Increment(ref created) > 1) return;
            var error = new OutOfMemoryException("too large");
            throw insideAParallelLoop ? new AggregateException(error) : error;
        };

        Assert.NotNull(await Run(search, TimeSpan.FromMinutes(10)));
        Assert.Equal(new[] { false, true }, search.GetTrialHistory().Select(t => t.Success));
    }

    /// <summary>An agent's episodes went on past the limit, however many the trial had left.</summary>
    [Theory(Timeout = 120_000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnAgentInTraining_IsStopped(bool cancelled)
    {
        await Task.Yield();
        var search = new AiDotNet.AutoML.RL.RandomSearchRLAutoML<double>(
            new AiDotNet.ReinforcementLearning.Environments.CartPoleEnvironment<double>(maxSteps: 50, seed: 1),
            new RLAutoMLOptions<double>
            {
                TrainingEpisodesPerTrial = int.MaxValue,
                CandidateAgents = new List<RLAutoMLAgentType> { RLAutoMLAgentType.DQN },
            },
            cancelled ? TimeSpan.FromHours(1) : TimeSpan.FromSeconds(3), trialLimit: 2, maxStepsPerEpisode: 50, seed: 1);

        if (cancelled)
        {
            using var source = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            using var build = BuildCancellation.Enter(source.Token);
            Assert.ThrowsAny<OperationCanceledException>(() => { search.Search(); });
            return;
        }

        var error = Assert.Throws<InvalidOperationException>(() => { search.Search(); });
        Assert.Contains("1 stopped at the time limit", error.Message);
    }

    private static void TrainUntilStopped()
    {
        BuildCancellation.Token.WaitHandle.WaitOne(TimeSpan.FromMinutes(1));
        BuildCancellation.ThrowIfRequested();
    }

    private static AutoMLModelBase<double, Matrix<double>, Vector<double>> Search(string kind)
    {
        var random = new Random(1);
        AutoMLModelBase<double, Matrix<double>, Vector<double>> search = kind switch
        {
            "random" => new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(random),
            "evolutionary" => new EvolutionaryAutoML<double, Matrix<double>, Vector<double>>(random),
            "bayesian" => new BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>(random),
            "multi-fidelity" => new MultiFidelityAutoML<double, Matrix<double>, Vector<double>>(random),
            "multi-fidelity, parallel" => new MultiFidelityAutoML<double, Matrix<double>, Vector<double>>(
                random, new AutoMLMultiFidelityOptions { EnableAsyncExecution = true, MaxParallelism = 2 }),
            _ => new MapElitesAutoML<double, Matrix<double>, Vector<double>>()
        };
        search.TrialLimit = kind.StartsWith("multi", StringComparison.Ordinal) ? 6 : 2;
        search.SetCandidateModels(new List<Type> { typeof(MultipleRegression<>) });
        return search;
    }

    private static Task<IFullModel<double, Matrix<double>, Vector<double>>> Run(
        AutoMLModelBase<double, Matrix<double>, Vector<double>> search, TimeSpan limit, CancellationToken cancel = default)
    {
        const int rows = 40;
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = Math.Cos(2.0 * i);
            y[i] = 3.0 * x[i, 0] - x[i, 1] + 0.1 * Math.Sin(7.0 * i);
        }

        return search.SearchAsync(x, y, x, y, limit, cancel);
    }
}
