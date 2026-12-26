using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.AutoML.Policies;
using AiDotNet.AutoML.Registry;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Trees;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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

    /// <summary>A parallel loop reports the cancel together with what failed in it.</summary>
    [Theory(Timeout = 120_000)]
    [InlineData("random")]
    [InlineData("bayesian")]
    [InlineData("multi-fidelity, parallel")]
    public async Task ACancelReportedTogetherWithAFailure_EndsTheSearch(string kind)
    {
        using var cancel = new CancellationTokenSource();
        var search = Search(kind);
        search.TrialLimit = 1;
        search.OnCandidateCreated += _ =>
        {
            cancel.Cancel();
            throw new AggregateException(new OperationCanceledException(), new InvalidOperationException("half done"));
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(search, TimeSpan.FromMinutes(10), cancel.Token));
        Assert.Equal(AutoMLStatus.Cancelled, search.Status);
    }

    // Two searches, each with a model of its own, without training anything.
    private sealed class ModelPerSearch : RandomSearchAutoML<double, Matrix<double>, Vector<double>>
    {
        internal void Begin(IFullModel<double, Matrix<double>, Vector<double>>? found)
        {
            BeginSearch(TimeSpan.FromMinutes(1));
            BestModel = found;
        }
    }

    private sealed class DisposableModel : MultipleRegression<double>, IDisposable
    {
        internal int Disposals { get; private set; }

        void IDisposable.Dispose() => Disposals++;
    }

    /// <summary>The caller of the first search may still use its model, so only the search's own disposal releases it.</summary>
    [Fact]
    public void Dispose_ReleasesTheModelsOfEverySearch()
    {
        var first = new DisposableModel();
        var second = new DisposableModel();
        var search = new ModelPerSearch();
        search.Begin(first);
        search.Begin(second);
        search.Begin(null);
        Assert.Equal((0, 0), (first.Disposals, second.Disposals));

        search.Dispose();

        Assert.Equal((1, 1), (first.Disposals, second.Disposals));
    }

    [Theory]
    [InlineData(5000, true)]
    [InlineData(5001, false)]
    public void ModelsThatSolveAMatrixOfAllRows_AreDefaultsOnlyUpToTheDocumentedRows(int rows, bool tried)
    {
        var candidates = AutoMLDefaultCandidateModelsPolicy.GetDefaultCandidates(
            AutoMLTaskFamily.Regression, featureCount: 8, AutoMLBudgetPreset.Thorough, rows);

        Assert.Equal(tried, candidates.Contains(typeof(AiDotNet.Regression.KernelRidgeRegression<>)));
        Assert.Equal(tried, candidates.Contains(typeof(AiDotNet.Regression.GaussianProcessRegression<>)));
        Assert.Contains(typeof(AiDotNet.Regression.SupportVectorRegression<>), candidates);

        // A list of one's own is never shortened.
        var named = new List<Type> { typeof(AiDotNet.Regression.KernelRidgeRegression<>) };
        Assert.Equal(named, new AiDotNet.Configuration.AutoMLSearchSpace { CandidateModels = named }.ResolveCandidates(candidates));
    }

    [Theory]
    [InlineData(typeof(SupportVectorRegression<>), false)]
    [InlineData(typeof(KernelRidgeRegression<>), false)]
    [InlineData(typeof(GaussianProcessRegression<>), false)]
    [InlineData(typeof(RandomForestRegression<>), false)]
    [InlineData(typeof(ExtremelyRandomizedTreesRegression<>), false)]
    [InlineData(typeof(DecisionTreeRegression<>), false)]
    [InlineData(typeof(ConditionalInferenceTreeRegression<>), false)]
    [InlineData(typeof(M5ModelTree<>), false)]
    [InlineData(typeof(AdaBoostR2Regression<>), false)]
    [InlineData(typeof(QuantileRegressionForests<>), false)]
    [InlineData(typeof(GradientBoostingRegression<>), false)]
    [InlineData(typeof(RadialBasisFunctionRegression<>), false)]
    [InlineData(typeof(GeneralizedAdditiveModel<>), false)]
    [InlineData(typeof(QuantileRegression<>), false)]
    [InlineData(typeof(RobustRegression<>), false)]
    [InlineData(typeof(NeuralNetworkRegression<>), false)]
    [InlineData(typeof(LogisticRegression<>), true)]
    [InlineData(typeof(RandomForestClassifier<>), true)]
    [InlineData(typeof(GradientBoostingClassifier<>), true)]
    [InlineData(typeof(DecisionTreeClassifier<>), true)]
    [InlineData(typeof(ExtraTreesClassifier<>), true)]
    public void EveryIterativeAutoMLCandidate_StopsInTraining(Type modelType, bool classifies)
    {
        var (x, y) = Table(60);
        if (classifies)
            for (int r = 0; r < y.Length; r++) y[r] = y[r] > 0 ? 1.0 : 0.0;
        var parameters = new Dictionary<string, object>();

        using var source = new CancellationTokenSource();
        source.Cancel();
        using var scope = BuildCancellation.Enter(source.Token);
        var error = Record.Exception(() => AutoMLTabularModelFactory<double>.Create(modelType, parameters).Train(x, y));
        Assert.True(error is OperationCanceledException || (error is AggregateException many && BuildCancellation.Caused(many, source.Token)),
            $"expected a cancellation, got {error?.GetType().Name ?? "no exception"}: {error?.Message}");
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
        var (x, y) = Table(40);
        return search.SearchAsync(x, y, x, y, limit, cancel);
    }

    private static (Matrix<double> X, Vector<double> Y) Table(int rows)
    {
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            x[i, 1] = Math.Cos(2.0 * i);
            y[i] = 3.0 * x[i, 0] - x[i, 1] + 0.1 * Math.Sin(7.0 * i);
        }

        return (x, y);
    }
}

/// <summary>A search candidate does not hold an entry per pair of training rows when its method does not need that.</summary>
public class LargeTableMemoryTests
{
    /// <summary>A large kernel matrix is built in blocks, which must not change what is refused.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(2100)] // More entries than one block holds.
    public void KernelMatrix_RefusesRowsOfDifferentLengths(int rows)
    {
        var left = new Matrix<double>(rows, 2);
        var right = new Matrix<double>(rows, 3);
        var options = new NonLinearRegressionOptions();

        var error = Assert.Throws<System.ArgumentException>(() => RegressionEngineOps2.KernelMatrix(left, right, options));
        Assert.Equal("right", error.ParamName);

        var empty = RegressionEngineOps2.KernelMatrix(new Matrix<double>(0, 2), right, options);
        Assert.Equal((0, rows), (empty.Rows, empty.Columns));
    }

    [Fact(Timeout = 300_000)]
    public async System.Threading.Tasks.Task SupportVectors_LearnFromMoreRowsThanTheKernelMatrixIsBuiltFor()
    {
        await System.Threading.Tasks.Task.Yield();
        const int rows = 6000; // The whole kernel matrix is built up to 5120 rows of doubles (200 MB).
        var (x, y) = Curve(rows);
        var model = new SupportVectorRegression<double>(new SupportVectorRegressionOptions { C = 10 });

        model.Train(x, y);

        AssertFits(model, x, y, within: 0.2);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void KernelModels_DoNotKeepTheKernelMatrix(bool ridge)
    {
        const int rows = 300;
        var (x, y) = Curve(rows);
        IFullModel<double, Matrix<double>, Vector<double>> model =
            ridge ? new KernelRidgeRegression<double>() : new GaussianProcessRegression<double>();

        model.Train(x, y);
        var predictions = model.Predict(x);
        byte[] saved = model.Serialize();

        Assert.True(saved.Length < rows * rows * sizeof(double) / 2,
            $"The saved model takes {saved.Length} bytes; the kernel matrix alone would take {rows * rows * sizeof(double)}.");
        IFullModel<double, Matrix<double>, Vector<double>> loaded =
            ridge ? new KernelRidgeRegression<double>() : new GaussianProcessRegression<double>();
        loaded.Deserialize(saved);
        var again = loaded.Predict(x);
        for (int i = 0; i < rows; i++) Assert.Equal(predictions[i], again[i], 12);
    }

    [Fact(Timeout = 300_000)]
    public async System.Threading.Tasks.Task RobustRegression_WeighsManyRowsWithoutADiagonalMatrix()
    {
        await System.Threading.Tasks.Task.Yield();
        const int rows = 20_000; // A diagonal matrix of the weights would take 3.2 GB.
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = Math.Sin(i);
            y[i] = 1.0 + (2.0 * x[i, 0]) + (0.01 * Math.Sin(3.0 * i)) + (i % 50 == 0 ? 100.0 : 0.0);
        }

        var model = new RobustRegression<double>();
        model.Train(x, y);

        var line = model.Predict(new Matrix<double>(new double[,] { { 0.0 }, { 1.0 } }));
        Assert.InRange(line[0], 0.95, 1.05);
        Assert.InRange(line[1], 2.95, 3.05);
    }

    private static (Matrix<double> X, Vector<double> Y) Curve(int rows)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = 4.0 * i / rows;
            y[i] = Math.Sin(2.0 * x[i, 0]);
        }

        return (x, y);
    }

    private static void AssertFits(
        IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y, double within)
    {
        var predicted = model.Predict(x);
        for (int i = 0; i < y.Length; i++) Assert.InRange(predicted[i], y[i] - within, y[i] + within);
    }
}
