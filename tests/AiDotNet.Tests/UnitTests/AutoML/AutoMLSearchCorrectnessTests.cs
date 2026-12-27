using System.Diagnostics;
using System.Reflection;
using AiDotNet.AutoML;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>
/// What a search returns is what it says: the model of its best trial, trained as that model alone would be, with the score
/// it reaches on the held-out rows, and never better than the best of all settings.
/// </summary>
/// <remarks>The space has 16 settings, few enough to train every one and know the best.</remarks>
public class AutoMLSearchCorrectnessTests
{
    private const int MostNeighbors = 8;
    private const string Fidelity = "FidelityFraction";
    private static readonly WeightingScheme[] Weightings = { WeightingScheme.Uniform, WeightingScheme.Distance };

    public static TheoryData<string> Searches => new() { "random", "evolutionary", "multi-fidelity" };

    [Theory(Timeout = 300_000)]
    [MemberData(nameof(Searches))]
    public async Task TheWinner_IsTheModelOfItsSettings_WithItsScore(string kind)
    {
        var data = Rows();
        var search = Search(kind);
        var winner = await Run(search, data);

        var trial = BestTrial(search);
        Assert.Equal(search.BestScore, trial.Score);
        var alone = Train(data, Convert.ToInt32(trial.Parameters["NNeighbors"]), (WeightingScheme)trial.Parameters["Weights"]);
        Assert.Equal(alone.Predict(data.TestX).ToArray(), winner.Predict(data.TestX).ToArray());
        Assert.Equal(alone.PredictProbabilities(data.TestX).ToArray(),
            ((IProbabilisticClassifier<double>)winner).PredictProbabilities(data.TestX).ToArray());
        Assert.Equal(Accuracy(winner, data), search.BestScore, 12);
        Assert.Same(winner, search.BestModel);
    }

    [Theory(Timeout = 300_000)]
    [MemberData(nameof(Searches))]
    public async Task TheBestScore_IsNeverAboveThatOfAllSettings(string kind)
    {
        var data = Rows();
        double best = 0, worst = 1;
        for (int neighbors = 1; neighbors <= MostNeighbors; neighbors++)
        {
            foreach (var weights in Weightings)
            {
                double accuracy = Accuracy(Train(data, neighbors, weights), data);
                best = Math.Max(best, accuracy);
                worst = Math.Min(worst, accuracy);
            }
        }

        Assert.True(best > worst, "The settings must differ, or the search has nothing to find.");
        var search = Search(kind);
        await Run(search, data);
        Assert.InRange(search.BestScore, worst, best + 1e-12);

        // 150 trials reach every one of the 16 settings. The multi-fidelity search ranks most of them on fewer rows, so it
        // may drop the best one early.
        if (kind != "multi-fidelity") Assert.Equal(best, search.BestScore, 12);
    }

    [Theory(Timeout = 300_000)]
    [MemberData(nameof(Searches))]
    public async Task OneSeed_GivesOneResult(string kind)
    {
        var data = Rows();
        AutoMLModelBase<double, Matrix<double>, Vector<double>> first = Search(kind), second = Search(kind);
        double[] answers = (await Run(first, data)).Predict(data.TestX).ToArray();
        Assert.Equal(answers, (await Run(second, data)).Predict(data.TestX).ToArray());
        Assert.Equal(first.BestScore, second.BestScore);
        Assert.Equal(Trials(first), Trials(second));
        Assert.NotEqual(Trials(first), Trials(await Finished(Search(kind, seed: 2), data)));
    }

    [Theory(Timeout = 300_000)]
    [MemberData(nameof(Searches))]
    public async Task AtTheTimeLimit_TheBestSoFarIsReturned(string kind)
    {
        var data = Rows();
        var search = Search(kind);
        search.TrialLimit = 100_000;
        search.OnCandidateCreated += _ => Thread.Sleep(20);
        var watch = Stopwatch.StartNew();
        var winner = await Run(search, data, TimeSpan.FromSeconds(2));

        Assert.InRange(watch.Elapsed.TotalSeconds, 0, 60);
        Assert.InRange(search.GetTrialHistory().Count, 1, 99_999);
        Assert.Equal(AutoMLStatus.Completed, search.Status);
        Assert.Equal(BestTrial(search).Score, search.BestScore);
        Assert.Equal(Accuracy(winner, data), search.BestScore, 12);
    }

    [Theory(Timeout = 300_000)]
    [MemberData(nameof(Searches))]
    public async Task AfterACancel_TheBestSoFarIsKept(string kind)
    {
        var data = Rows();
        using var cancel = new CancellationTokenSource();
        var search = Search(kind);
        int created = 0;
        search.OnCandidateCreated += _ =>
        {
            if (++created == 6) cancel.Cancel();
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(search, data, cancel: cancel.Token));

        Assert.Equal(AutoMLStatus.Cancelled, search.Status);
        Assert.Equal(6, created);
        Assert.Equal(5, search.GetTrialHistory().Count);
        Assert.Equal(BestTrial(search).Score, search.BestScore);
        Assert.Equal(Accuracy(Assert.IsAssignableFrom<IFullModel<double, Matrix<double>, Vector<double>>>(search.BestModel), data),
            search.BestScore, 12);
    }

    /// <summary>The candidates and settings a search takes when it is given none.</summary>
    [Theory(Timeout = 600_000)]
    [MemberData(nameof(Searches))]
    public async Task WithDefaultCandidates_TheScoreIsThatOfTheReturnedModel(string kind)
    {
        var data = Rows();
        var search = Create(kind, 1);
        search.TrialLimit = 8;
        search.SetOptimizationMetric(MetricType.Accuracy);
        var winner = await Run(search, data);
        Assert.Equal(BestTrial(search).Score, search.BestScore);
        Assert.Equal(Accuracy(winner, data), search.BestScore, 12);
        Assert.InRange(search.BestScore, 0.6, 1.0);
    }

    private static AutoMLModelBase<double, Matrix<double>, Vector<double>> Create(string kind, int seed) => kind switch
    {
        "random" => new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(seed)),
        "evolutionary" => new EvolutionaryAutoML<double, Matrix<double>, Vector<double>>(new Random(seed)),
        "multi-fidelity" => new MultiFidelityAutoML<double, Matrix<double>, Vector<double>>(new Random(seed)),
        _ => throw new ArgumentException($"No search '{kind}'.", nameof(kind)),
    };

    private static AutoMLModelBase<double, Matrix<double>, Vector<double>> Search(string kind, int seed = 1)
    {
        var search = Create(kind, seed);
        search.TrialLimit = 150;
        search.SetOptimizationMetric(MetricType.Accuracy);
        search.SetCandidateModels(new List<Type> { typeof(KNeighborsClassifier<>) });
        search.SetSearchSpace(new Dictionary<string, ParameterRange>
        {
            ["NNeighbors"] = new() { Type = ParameterType.Integer, MinValue = 1, MaxValue = MostNeighbors },
            ["Weights"] = new() { Type = ParameterType.Categorical, CategoricalValues = Weightings.Cast<object>().ToList() },
        });
        return search;
    }

    private static Task<IFullModel<double, Matrix<double>, Vector<double>>> Run(
        AutoMLModelBase<double, Matrix<double>, Vector<double>> search, Data data, TimeSpan? limit = null, CancellationToken cancel = default)
        => search.SearchAsync(data.X, data.Y, data.TestX, data.TestY, limit ?? TimeSpan.FromMinutes(4), cancel);

    private static async Task<AutoMLModelBase<double, Matrix<double>, Vector<double>>> Finished(
        AutoMLModelBase<double, Matrix<double>, Vector<double>> search, Data data)
    {
        await Run(search, data);
        return search;
    }

    // A search that trains on fewer rows first counts only the trials on all rows, unless it was stopped before the first.
    private static TrialResult BestTrial(AutoMLModelBase<double, Matrix<double>, Vector<double>> search)
    {
        var finished = RecordedTrials(search).Where(trial => trial.Success).ToList();
        var onAllRows = finished.Where(trial => !trial.Parameters.TryGetValue(Fidelity, out var share) || (double)share >= 1).ToList();
        return (onAllRows.Count > 0 ? onAllRows : finished).OrderByDescending(trial => trial.Score).First();
    }

    // GetTrialHistory leaves out the settings of every trial, on purpose. The search's own records hold them.
    private static List<TrialResult> RecordedTrials(AutoMLModelBase<double, Matrix<double>, Vector<double>> search)
    {
        var field = typeof(AutoMLModelBase<double, Matrix<double>, Vector<double>>)
            .GetField("_trialHistory", BindingFlags.Instance | BindingFlags.NonPublic);
        var trials = Assert.IsType<List<TrialResult>>(field?.GetValue(search));
        Assert.Equal(trials.Select(trial => trial.Score), search.GetTrialHistory().Select(trial => trial.Score));
        return trials;
    }

    private static string[] Trials(AutoMLModelBase<double, Matrix<double>, Vector<double>> search)
        => RecordedTrials(search).Select(trial => $"{trial.Parameters["NNeighbors"]} {trial.Parameters["Weights"]} {trial.Score:R}").ToArray();

    private static KNeighborsClassifier<double> Train(Data data, int neighbors, WeightingScheme weights)
    {
        var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double> { NNeighbors = neighbors, Weights = weights });
        model.Train(data.X, data.Y);
        return model;
    }

    private static double Accuracy(IFullModel<double, Matrix<double>, Vector<double>> model, Data data)
    {
        var answers = model.Predict(data.TestX);
        return Enumerable.Range(0, data.TestY.Length).Count(i => answers[i] == data.TestY[i]) / (double)data.TestY.Length;
    }

    private sealed record Data(Matrix<double> X, Vector<double> Y, Matrix<double> TestX, Vector<double> TestY);

    // Two overlapping classes, so that the number of neighbours matters.
    private static Data Rows()
    {
        var random = new Random(5);
        (Matrix<double>, Vector<double>) Draw(int rows)
        {
            var x = new Matrix<double>(rows, 2);
            var y = new Vector<double>(rows);
            for (int i = 0; i < rows; i++)
            {
                x[i, 0] = random.NextDouble() * 2 - 1;
                x[i, 1] = random.NextDouble() * 2 - 1;
                y[i] = x[i, 0] * x[i, 0] + x[i, 1] + 0.8 * (random.NextDouble() - 0.5) > 0.3 ? 1 : 0;
            }

            return (x, y);
        }

        var (trainX, trainY) = Draw(160);
        var (testX, testY) = Draw(97);
        return new Data(trainX, trainY, testX, testY);
    }
}
