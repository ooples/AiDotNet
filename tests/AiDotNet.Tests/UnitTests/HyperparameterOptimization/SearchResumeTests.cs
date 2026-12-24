using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CrossValidators;
using AiDotNet.Enums;
using AiDotNet.HyperparameterOptimization;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Search = AiDotNet.Interfaces.IHyperparameterOptimizer<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using SearchOptions = AiDotNet.Models.Options.HyperparameterSearchOptions<
    double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.HyperparameterOptimization;

/// <summary>
/// A search that is interrupted and started again ends exactly like one that was not, and refuses a folder that belongs to
/// other settings.
/// </summary>
public sealed class SearchResumeTests : IDisposable
{
    private const int Rows = 40;
    private readonly string _folder = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
    private bool _dropout;
    private int? _optimizerSeed = 4;
    private Func<FeedForwardNeuralNetwork<double>>? _createNetwork;
    private readonly FeedForwardNeuralNetwork<double> _network = new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(4, activationFunction: new TanhActivation<double>()),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        }));

    // Trials scored in the current run, and the one at which the program "stops".
    private int _scored;
    private int _stopAt = int.MaxValue;
    private int _failAt = int.MaxValue;

    public void Dispose()
    {
        if (Directory.Exists(_folder)) Directory.Delete(_folder, recursive: true);
    }

    private double Score(Tensor<double> actual, Tensor<double> predicted)
    {
        if (++_scored == _stopAt) throw new OperationCanceledException("Interrupted.");
        if (_scored == _failAt) throw new InvalidOperationException("This trial fails.");
        return actual.ToArray().Zip(predicted.ToArray(), (a, p) => (a - p) * (a - p)).Average();
    }

    private SearchOptions Kept(string? label = "version 1") => new()
    {
        Scorer = Score, ScorerGreaterIsBetter = false, ResumeFolder = _folder, ResumeLabel = label,
    };

    private Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Run(
        Search search, SearchOptions options, int trials = 6, double highestRate = 0.2, double lastTarget = 0.0)
    {
        _scored = 0;
        var x = new Tensor<double>(new[] { Rows, 2 });
        var y = new Tensor<double>(new[] { Rows, 1 });
        for (int i = 0; i < Rows; i++)
        {
            (x[i, 0], x[i, 1]) = (Math.Sin(i), Math.Cos(2.3 * i));
            y[i, 0] = (2.0 * x[i, 0]) - x[i, 1] + 0.5;
        }

        y[Rows - 1, 0] += lastTarget;
        var space = new HyperparameterSearchSpace();
        space.AddContinuous("learningrate", 0.001, highestRate, logScale: true);
        var network = _createNetwork is { } create ? create() : _dropout ? WithDropout() : Assert.IsType<FeedForwardNeuralNetwork<double>>(_network.DeepCopy());
        return new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { MaxIterations = 9, BatchSize = 8, Seed = _optimizerSeed, UseEarlyStopping = false }))
            .ConfigureHyperparameterOptimizer(search, space, trials, options)
            .BuildAsync(x, y);
    }

    private static FeedForwardNeuralNetwork<double> WithDropout(int? seed = 7) => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
        layers: new List<ILayer<double>>
        {
            new InputLayer<double>(2),
            new DenseLayer<double>(8, activationFunction: new TanhActivation<double>()),
            new DropoutLayer<double>(0.25),
            new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
        }) { RandomSeed = seed });

    private static HyperparameterOptimizationResult<double> SearchOf(AiModelResult<double, Tensor<double>, Tensor<double>> result)
        => result.HyperparameterOptimizationResult ?? throw new InvalidOperationException("The search left no result.");

    private static Search Create(string kind) => kind switch
    {
        "random" => new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, seed: 5),
        "grid" => new GridSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false),
        "bayesian" => new BayesianOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, nInitialPoints: 3, seed: 5),
        "asha" => new ASHAOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, maxResource: 9, seed: 5),
        "hyperband" => new HyperbandOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, maxResource: 9, seed: 5),
        "population" => new PopulationBasedTrainingOptimizer<double, Tensor<double>, Tensor<double>>(
            maximize: false, populationSize: 3, readyInterval: 1, exploitFraction: 0.34, seed: 5),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    private static void AssertSame(
        AiModelResult<double, Tensor<double>, Tensor<double>> expected, AiModelResult<double, Tensor<double>, Tensor<double>> actual)
    {
        var first = SearchOf(expected).AllTrials;
        var second = SearchOf(actual).AllTrials;
        Assert.Equal(first.Select(t => t.Parameters), second.Select(t => t.Parameters));
        Assert.Equal(first.Select(t => t.Status), second.Select(t => t.Status));
        Assert.Equal(first.Select(t => t.ObjectiveValue), second.Select(t => t.ObjectiveValue));
        Assert.Equal(SearchOf(expected).BestParameters, SearchOf(actual).BestParameters);
        var input = new Tensor<double>(new[] { 0.3, -0.4, 0.9, 0.1 }, new[] { 2, 2 });
        Assert.Equal(expected.Predict(input).ToArray(), actual.Predict(input).ToArray());
    }

    [Theory(Timeout = 300000)]
    [InlineData("random")]
    [InlineData("grid")]
    [InlineData("bayesian")]
    [InlineData("asha")]
    [InlineData("hyperband")]
    [InlineData("population")]
    public async Task AnInterruptedSearch_EndsLikeAnUninterruptedOne(string kind)
    {
        var whole = await Run(Create(kind), new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false });
        int all = _scored;
        Assert.InRange(all, 4, int.MaxValue);

        _stopAt = all - 1;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create(kind), Kept()));
        Assert.Equal(all - 2, Directory.GetFiles(_folder, "trial-*.json").Length);

        _stopAt = int.MaxValue;
        var continued = await Run(Create(kind), Kept());
        Assert.Equal(2, _scored);
        AssertSame(whole, continued);

        // Everything is in the folder now.
        AssertSame(whole, await Run(Create(kind), Kept()));
        Assert.Equal(0, _scored);
    }

    /// <summary>Members go on with their weights, optimizer state and dropout masks, also those that copied another one.</summary>
    [Fact(Timeout = 600000)]
    public async Task APopulation_EndsLikeAnUninterruptedOne_WhereverItStops()
    {
        _dropout = true;
        using var restarts = new Restarts();
        var whole = await Run(Create("population"), new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false }, trials: 12);
        int all = _scored;
        for (int stop = 2; stop <= all; stop += 2)
        {
            _stopAt = stop;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create("population"), Kept(), trials: 12));
            _stopAt = int.MaxValue;
            AssertSame(whole, await Run(Create("population"), Kept(), trials: 12));

            // The best member is the final model, so it stays.
            Assert.Single(Directory.GetFiles(_folder, "*.training"));
            Directory.Delete(_folder, recursive: true);
        }

        Assert.Empty(restarts.Notices);
    }

    /// <summary>The pruner compares new trials with those of before the interruption, epoch by epoch.</summary>
    [Fact(Timeout = 300000)]
    public async Task APrunedSearch_EndsLikeAnUninterruptedOne()
    {
        SearchOptions Pruned(SearchOptions options)
        {
            options.Pruner = new TrialPruner<double>(maximize: false, warmupSteps: 2);
            return options;
        }

        var whole = await Run(Create("random"), Pruned(new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false }), trials: 8);
        Assert.InRange(SearchOf(whole).PrunedTrials, 1, 6);
        int all = _scored;
        foreach (int stop in new[] { all / 3, all / 2, all - 1 })
        {
            _stopAt = stop;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create("random"), Pruned(Kept()), trials: 8));
            _stopAt = int.MaxValue;
            var continued = await Run(Create("random"), Pruned(Kept()), trials: 8);
            AssertSame(whole, continued);
            Assert.Equal(
                SearchOf(whole).AllTrials.Select(t => t.IntermediateValues), SearchOf(continued).AllTrials.Select(t => t.IntermediateValues));
            Directory.Delete(_folder, recursive: true);
        }
    }

    /// <summary>Every place at which a search can stop, with and without folds, and a network that draws dropout masks.</summary>
    [Theory(Timeout = 600000)]
    [InlineData("asha", false)]
    [InlineData("asha", true)]
    [InlineData("hyperband", false)]
    [InlineData("hyperband", true)]
    public async Task APromotedTrial_GoesOnWithItsTraining_AfterAnInterruption(string kind, bool folds)
    {
        _dropout = true;
        SearchOptions With(SearchOptions options)
        {
            if (folds)
            {
                options.CrossValidator = new KFoldCrossValidator<double, Tensor<double>, Tensor<double>>(
                    new CrossValidationOptions { NumberOfFolds = 2, Seed = 3 });
            }

            return options;
        }

        using var restarts = new Restarts();
        var whole = await Run(Create(kind), With(new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false }));
        int all = _scored;
        int paused = 0;
        for (int stop = 2; stop <= all; stop += 3)
        {
            _stopAt = stop;
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create(kind), With(Kept())));
            paused = Math.Max(paused, Directory.GetFiles(_folder, "*.training").Length);
            _stopAt = int.MaxValue;
            AssertSame(whole, await Run(Create(kind), With(Kept())));
            Assert.Empty(Directory.GetFiles(_folder, "*.training"));
            Directory.Delete(_folder, recursive: true);
        }

        Assert.True(paused > 0, "No training was kept.");
        Assert.Empty(restarts.Notices);
    }

    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task LostTraining_StartsTheTrialAgain_AndSaysWhy(bool missing)
    {
        var whole = await Run(Create("asha"), new SearchOptions { Scorer = Score, ScorerGreaterIsBetter = false });
        _stopAt = _scored;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Run(Create("asha"), Kept()));
        foreach (string path in Directory.GetFiles(_folder, "*.training"))
        {
            if (missing)
            {
                File.Delete(path);
                continue;
            }

            byte[] content = File.ReadAllBytes(path);
            content[content.Length / 2] ^= 1;
            File.WriteAllBytes(path, content);
        }

        _stopAt = int.MaxValue;
        using var restarts = new Restarts();
        AssertSame(whole, await Run(Create("asha"), Kept()));
        Assert.Contains(missing ? "not the training" : "damaged", Assert.Single(restarts.Notices));
    }

    /// <summary>The builds' notices about trials that started again.</summary>
    private sealed class Restarts : TraceListener
    {
        private static readonly AsyncLocal<Restarts?> Listening = new();

        public Restarts()
        {
            Listening.Value = this;
            Trace.Listeners.Add(this);
        }

        public List<string> Notices { get; } = new();

        public override void Write(string? message)
        {
        }

        public override void WriteLine(string? message)
        {
            if (Listening.Value == this && message is not null && message.Contains("started again")) Notices.Add(message);
        }

        protected override void Dispose(bool disposing)
        {
            Trace.Listeners.Remove(this);
            base.Dispose(disposing);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ASearchWithoutASeed_ContinuesWithTheSeedOfItsFolder()
    {
        Search Unseeded() => new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false);
        var first = await Run(Unseeded(), Kept());
        AssertSame(first, await Run(Unseeded(), Kept()));
        Assert.Equal(0, _scored);
    }

    // Trials 0 and 4 have to be trained again, and get the scores they had.
    private async Task TrainAgain()
    {
        _optimizerSeed = null;
        var whole = await Run(Create("random"), Kept());
        File.Delete(Path.Combine(_folder, "trial-00000.json"));
        File.Delete(Path.Combine(_folder, "trial-00004.json"));
        AssertSame(whole, await Run(Create("random"), Kept()));
        Assert.Equal(2, _scored);
    }

    [Fact(Timeout = 120000)]
    public async Task ANetworkWithoutASeed_TakesItsWeightsFromTheFolder()
    {
        _createNetwork = () => new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1));
        await TrainAgain();
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ALoadedNetwork_KeepsItsWeights_AndDrawsTheSameMasks(bool cloned)
    {
        byte[] saved = Saved();
        _createNetwork = () => Loaded(saved, cloned);
        await TrainAgain();

        byte[] other = Saved();
        _createNetwork = () => Loaded(other, cloned);
        double[] weights = Loaded(other, cloned).GetParameters().ToArray();
        var network = Loaded(other, cloned);
        _createNetwork = () => network;
        var refused = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Create("random"), Kept()));
        Assert.Contains("model weights", refused.Message);
        Assert.Contains("Choose an empty folder", refused.Message);
        Assert.Contains("the weights that search started from", refused.Message);
        Assert.Equal(weights, network.GetParameters().ToArray());

        static byte[] Saved()
        {
            var network = WithDropout(seed: null);
            network.GetParameters();
            return network.Serialize();
        }

        static FeedForwardNeuralNetwork<double> Loaded(byte[] saved, bool cloned)
        {
            var network = WithDropout(seed: null);
            network.Deserialize(saved);
            return cloned ? Assert.IsType<FeedForwardNeuralNetwork<double>>(network.DeepCopy()) : network;
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData(3)]
    [InlineData(null)]
    public async Task RandomSplitsOfACrossValidator_GoOnWhereTheyStopped(int? seed)
    {
        SearchOptions Folds()
        {
            var options = Kept();
            options.CrossValidator = new MonteCarloValidator<double, Tensor<double>, Tensor<double>>(
                new MonteCarloValidationOptions { NumberOfFolds = 2, ValidationSize = 0.25, Seed = seed });
            return options;
        }

        var whole = await Run(Create("random"), Folds());
        Assert.Equal(12, _scored);
        File.Delete(Path.Combine(_folder, "trial-00000.json"));
        File.Delete(Path.Combine(_folder, "trial-00004.json"));
        var continued = await Run(Create("random"), Folds());
        Assert.Equal(4, _scored);
        Assert.Equal(
            SearchOf(whole).AllTrials.Select(trial => trial.ObjectiveValue),
            SearchOf(continued).AllTrials.Select(trial => trial.ObjectiveValue));
    }

    [Fact(Timeout = 120000)]
    public async Task OtherSettingsDataOrWeights_AreRefusedByName()
    {
        await Run(Create("random"), Kept());
        async Task Refused(string name, Func<Task> run)
            => Assert.Contains(name, (await Assert.ThrowsAsync<InvalidOperationException>(run)).Message);

        await Refused("search space", () => Run(Create("random"), Kept(), highestRate: 0.3));
        await Refused("number of trials", () => Run(Create("random"), Kept(), trials: 7));
        await Refused("ResumeLabel", () => Run(Create("random"), Kept("version 2")));
        await Refused("search", () => Run(Create("grid"), Kept()));
        await Refused("search seed", () => Run(
            new RandomSearchOptimizer<double, Tensor<double>, Tensor<double>>(maximize: false, seed: 6), Kept()));
        await Refused("targets", () => Run(Create("random"), Kept(), lastTarget: 1e-9));

        var weights = _network.GetParameters();
        weights[0] += 1e-9;
        _network.UpdateParameters(weights);
        await Refused("model weights", () => Run(Create("random"), Kept()));
    }

    [Theory(Timeout = 120000)]
    [InlineData("half")]
    [InlineData("changed")]
    [InlineData("empty")]
    [InlineData("missing")]
    public async Task ADamagedFile_CostsOnlyItsTrial(string damage)
    {
        var whole = await Run(Create("bayesian"), Kept());
        string path = Directory.GetFiles(_folder, "trial-*.json").OrderBy(name => name, StringComparer.Ordinal).ElementAt(2);
        string text = File.ReadAllText(path);
        if (damage == "missing") File.Delete(path);
        else File.WriteAllText(path, damage == "half" ? text.Substring(0, text.Length / 2) : damage == "empty" ? "" : text.Replace("\"Score\": \"", "\"Score\": \"1"));
        AssertSame(whole, await Run(Create("bayesian"), Kept()));
        Assert.Equal(1, _scored);
    }

    [Fact(Timeout = 120000)]
    public async Task AFailedTrial_StaysFailed()
    {
        _failAt = 2;
        var whole = await Run(Create("random"), Kept());
        Assert.Equal(1, SearchOf(whole).FailedTrials);
        _failAt = int.MaxValue;
        var again = SearchOf(await Run(Create("random"), Kept()));
        Assert.Equal(0, _scored);
        Assert.Equal(1, again.FailedTrials);
        Assert.Equal(
            SearchOf(whole).AllTrials.Select(t => t.UserAttributes.TryGetValue("error", out object? error) ? error : null),
            again.AllTrials.Select(t => t.UserAttributes.TryGetValue("error", out object? error) ? error : null));
    }

    [Fact(Timeout = 120000)]
    public async Task CodeOfTheUsersOwn_NeedsALabel_AndALabelNeedsAFolder()
    {
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Create("random"), Kept(label: null)));
        Assert.Contains("ResumeLabel", error.Message);
        Assert.Contains("Scorer", error.Message);
        error = await Assert.ThrowsAsync<InvalidOperationException>(
            () => Run(Create("random"), new SearchOptions { ResumeLabel = "version 1" }));
        Assert.Contains("ResumeFolder", error.Message);

        // The library's own metrics need none.
        await Run(Create("random"), new SearchOptions { ResumeFolder = _folder });
        Assert.Equal(6, Directory.GetFiles(_folder, "trial-*.json").Length);
    }

    [Fact(Timeout = 120000)]
    public async Task AFolderInUse_IsRefused()
    {
        Directory.CreateDirectory(_folder);
        using (new FileStream(Path.Combine(_folder, "search.lock"), FileMode.Create, FileAccess.ReadWrite, FileShare.None))
        {
            var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(Create("random"), Kept()));
            Assert.Contains("Another", error.Message);
        }

        await Run(Create("random"), Kept());
    }
}
