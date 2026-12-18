using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Member = AiDotNet.MetaLearning.Models.LinearVectorModel;

namespace AiDotNet.Tests.UnitTests.AutoML;

/// <summary>
/// Regression tests for the AutoML sampler, multi-fidelity, ensembling and diffusion search bugs of #2980 and #3013.
/// </summary>
public class AutoMLSamplingAndSelectionRegressionTests
{
    private static readonly IReadOnlyDictionary<string, ParameterRange> SteppedFloat = new Dictionary<string, ParameterRange>
    {
        ["f"] = new() { Type = ParameterType.Float, MinValue = 0.0, MaxValue = 1.0, Step = 0.6 }
    };

    [Fact]
    public void SteppedFloat_StaysOnTheGridInsideTheBounds()
    {
        // #2980.1: round((x - min) / step) reached min + 2 step = 1.2 > MaxValue for every draw >= 0.9.
        var random = new Random(5);
        var seen = new HashSet<double>();
        for (int i = 0; i < 2000; i++)
        {
            double v = (double)AutoMLParameterSampler.Sample(random, SteppedFloat)["f"];
            Assert.InRange(v, 0.0, 1.0);
            seen.Add(Math.Round(v, 12));
        }

        Assert.Equal(new[] { 0.0, 0.6 }, seen.OrderBy(v => v).ToArray());
    }

    [Fact]
    public void SteppedFloat_WithMoreGridPointsThanAnIntHolds_StillSamplesOnTheGrid()
    {
        // [0, 1] at step 1e-10 has 10,000,000,001 grid points: an int point count overflowed.
        var fine = new Dictionary<string, ParameterRange>
        {
            ["f"] = new() { Type = ParameterType.Float, MinValue = 0.0, MaxValue = 1.0, Step = 1e-10 }
        };
        var random = new Random(11);
        for (int i = 0; i < 200; i++)
        {
            double v = (double)AutoMLParameterSampler.Sample(random, fine)["f"];
            Assert.InRange(v, 0.0, 1.0);
            double k = v / 1e-10;
            Assert.True(Math.Abs(k - Math.Round(k)) < 1e-3, $"{v} is not on the 1e-10 grid");
        }
    }

    [Theory]
    [InlineData(0.95, 0.6)]
    [InlineData(1.0, 0.6)]
    [InlineData(0.31, 0.6)]
    [InlineData(0.29, 0.0)]
    [InlineData(-0.5, 0.0)]
    public void SnapToGrid_RoundsToTheNearestGridPointWithinTheBounds(double value, double expected)
    {
        Assert.Equal(expected, AutoMLParameterSampler.SnapToGrid(value, 0.0, 1.0, 0.6), 12);
    }

    [Fact]
    public async Task EverySearcher_KeepsSteppedFloatsInBounds()
    {
        var searchers = new AutoMLModelBase<double, Matrix<double>, Vector<double>>[]
        {
            new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(5)),
            new BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>(new Random(5)),
            new EvolutionaryAutoML<double, Matrix<double>, Vector<double>>(new Random(5)),
            new MultiFidelityAutoML<double, Matrix<double>, Vector<double>>(new Random(5)),
        };

        foreach (var searcher in searchers)
        {
            searcher.SetSearchSpace(SteppedFloat.ToDictionary(kv => kv.Key, kv => kv.Value));
            searcher.SetCandidateModels(new List<Type> { typeof(RandomForestRegression<double>) });
            var random = new Random(1);
            for (int t = 0; t < 300; t++)
            {
                var p = await searcher.SuggestNextTrialAsync();
                double f = Convert.ToDouble(p["f"]);
                Assert.True(Math.Abs(f) < 1e-12 || Math.Abs(f - 0.6) < 1e-12, $"{searcher.GetType().Name} drew {f}");
                await searcher.ReportTrialResultAsync(p, random.NextDouble(), TimeSpan.FromMilliseconds(1));
            }
        }
    }

    [Fact]
    public void LogScaleInteger_IsLogUniformLikeOptuna()
    {
        // Optuna suggest_int(1, 1000, log=True): u ~ U[log 0.5, log 1000.5], round(exp(u)).
        // P(i < 10) = log(19) / log(2001) = 0.38735, P(i = 1) = log(3) / log(2001) = 0.14453
        // (optuna 5.1 RandomSampler, 20000 draws: 0.3924 and 0.1511).
        var space = new Dictionary<string, ParameterRange>
        {
            ["i"] = new() { Type = ParameterType.Integer, MinValue = 1, MaxValue = 1000, UseLogScale = true }
        };
        var random = new Random(3);
        const int draws = 6000;
        int below10 = 0, ones = 0;
        for (int t = 0; t < draws; t++)
        {
            int v = (int)AutoMLParameterSampler.Sample(random, space)["i"];
            Assert.InRange(v, 1, 1000);
            if (v < 10) below10++;
            if (v == 1) ones++;
        }

        Assert.Equal(Math.Log(19) / Math.Log(2001), below10 / (double)draws, 0.025);
        Assert.Equal(Math.Log(3) / Math.Log(2001), ones / (double)draws, 0.02);
    }

    [Fact]
    public void LogScaleWithStep_IsRejectedLikeOptuna()
    {
        // Optuna: "The parameter `step` is not supported when `log` is true."
        var space = new Dictionary<string, ParameterRange>
        {
            ["g"] = new() { Type = ParameterType.Float, MinValue = 0.001, MaxValue = 10.0, UseLogScale = true, Step = 0.5 }
        };
        var automl = new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(5));
        Assert.Throws<ArgumentException>(() => automl.SetSearchSpace(space));
        Assert.Throws<ArgumentException>(() => AutoMLParameterSampler.Sample(new Random(1), space));
    }

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Xv, Vector<double> Yv) RegressionData(int seed)
    {
        var random = new Random(seed);
        Matrix<double> X = new(120, 3), Xv = new(60, 3);
        Vector<double> Y = new(120), Yv = new(60);
        for (int i = 0; i < 180; i++)
        {
            double a = random.NextDouble() * 4 - 2, b = random.NextDouble() * 4 - 2, c = random.NextDouble() * 4 - 2;
            double y = 2 * a - b + 0.5 * c * c + 0.1 * (random.NextDouble() - 0.5);
            if (i < 120)
            {
                X[i, 0] = a; X[i, 1] = b; X[i, 2] = c;
                Y[i] = i % 10 < 3 ? y + 50 * (random.NextDouble() - 0.5) : y;
            }
            else
            {
                Xv[i - 120, 0] = a; Xv[i - 120, 1] = b; Xv[i - 120, 2] = c;
                Yv[i - 120] = y;
            }
        }

        return (X, Y, Xv, Yv);
    }

    private static double Rmse(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y)
    {
        var p = model.Predict(x).ToArray();
        var t = y.ToArray();
        return Math.Sqrt(p.Zip(t, (a, b) => (a - b) * (a - b)).Average());
    }

    [Theory]
    [InlineData(9, 1)]
    [InlineData(13, 12)]
    [InlineData(13, 4)]
    public async Task MultiFidelity_ReturnsTheFullFidelityTrialModelWithItsOwnScore(int trialLimit, int seed)
    {
        var (x, y, xv, yv) = RegressionData(seed);
        var automl = new MultiFidelityAutoML<double, Matrix<double>, Vector<double>>(new Random(seed));
        automl.SetCandidateModels(new List<Type> { typeof(RandomForestRegression<double>) });
        automl.SetOptimizationMetric(MetricType.RMSE, maximize: false);
        automl.SetTrialLimit(trialLimit);

        var best = await automl.SearchAsync(x, y, xv, yv, TimeSpan.FromMinutes(5));

        // #2980.3a: the top rung always runs (9 trials gave rungs [7, 2, 0]).
        // GetTrialHistory redacts parameters; read the search's own record.
        var history = InternalHistory(automl);
        Assert.Contains(history, t => t.Success && t.Parameters.TryGetValue("FidelityFraction", out var f) && (double)f >= 1.0 - 1e-12);

        // #2980.3b: the returned model is the full-fidelity trial's own model, so its validation RMSE is BestScore.
        Assert.Equal(automl.BestScore, Rmse(best, xv, yv), 9);
    }

    [Fact]
    public async Task Ensemble_KeepsEveryMemberWithAPositiveWeight()
    {
        // #3013.3: min-shifted weights gave the worst member 1e-9, so a 2-member "ensemble" was the best model.
        var (x, y, xv, yv) = RegressionData(2);
        var automl = new RandomSearchAutoML<double, Matrix<double>, Vector<double>>(new Random(2));
        automl.SetCandidateModels(new List<Type> { typeof(RandomForestRegression<double>) });
        automl.SetOptimizationMetric(MetricType.RMSE, maximize: false);
        automl.SetTrialLimit(4);
        automl.EnsembleOptions = new AutoMLEnsembleOptions
        {
            Enabled = true,
            MaxModelCount = 3,
            FinalSelectionPolicy = AutoMLFinalModelSelectionPolicy.AlwaysUseEnsemble
        };

        var best = await automl.SearchAsync(x, y, xv, yv, TimeSpan.FromMinutes(5));

        var ensemble = Assert.IsType<AutoMLEnsembleModel<double>>(best);
        Assert.Equal(3, ensemble.Members.Count);
        Assert.All(ensemble.Weights, w => Assert.True(w > 0, $"weight {w}"));
        Assert.Equal(1.0, ensemble.Weights.Sum(), 12);
    }

    // A one-feature linear member predicting `first` on row x = 0 and `second` on row x = 1.
    private static IFullModel<double, Matrix<double>, Vector<double>> Labels(double first, double second)
    {
        var member = new Member(1);
        member.SetParameters(new Vector<double>(new[] { second - first, first }));
        return member;
    }

    [Fact]
    public void BinaryEnsemble_ReturnsClassLabels()
    {
        // #3013.3: a BinaryClassification ensemble averaged the members' hard labels ([2/3, 1/3] here).
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 1.0 } });
        var ensemble = new AutoMLEnsembleModel<double>(
            new[] { Labels(1, 0), Labels(0, 0), Labels(1, 1) }, PredictionType.BinaryClassification);

        Assert.Equal(new[] { 1.0, 0.0 }, ensemble.Predict(x).ToArray());
    }

    [Fact]
    public void BinaryEnsemble_KeepsAveragedProbabilitiesForRanking()
    {
        // Linear members score 0.1 + 0.1 x. Members that emit positive-class probabilities keep their averaged scores, so AUC still ranks them:
        // thresholding turned [0.1, 0.2, 0.3, 0.4] into all zeros.
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 1.0 }, { 2.0 }, { 3.0 } });
        var ensemble = new AutoMLEnsembleModel<double>(
            new[] { Labels(0.1, 0.2), Labels(0.1, 0.2) }, PredictionType.BinaryClassification);

        var scores = ensemble.Predict(x).ToArray();
        Assert.Equal(new[] { 0.1, 0.2, 0.3, 0.4 }, scores.Select(s => Math.Round(s, 12)).ToArray());
    }

    [Fact]
    public async Task DiffusionAutoML_GuidanceScaleHonorsItsStep()
    {
        var automl = new DiffusionAutoML<double>(seed: 5);
        for (int i = 0; i < 50; i++)
        {
            var p = await automl.SuggestNextTrialAsync();
            double g = Convert.ToDouble(p["GuidanceScale"]);
            Assert.InRange(g, 1.0, 15.0);
            Assert.Equal(0.0, Math.IEEERemainder(g - 1.0, 0.5), 9);
        }
    }

    [Fact]
    public async Task DiffusionAutoML_ReturnsTheBestTrialsConfig()
    {
        // #3013.9: ReportTrialResultAsync moved BestScore first, so "score < BestScore" never held and the search
        // returned an untrained default model with the default config.
        var automl = new DiffusionAutoML<double>(seed: 5) { AutoencoderTrainingIterations = 2, DiffusionTrainingIterations = 2 };
        automl.NoisePredictorTypesToTry.Clear();
        automl.NoisePredictorTypesToTry.Add(NoisePredictorType.DiT);
        automl.SetSearchSpace(new Dictionary<string, ParameterRange>
        {
            ["InferenceSteps"] = new() { Type = ParameterType.Integer, MinValue = 2, MaxValue = 2 },
            ["GuidanceScale"] = new() { Type = ParameterType.Float, MinValue = 1.0, MaxValue = 3.0, Step = 0.5 },
            ["LearningRate"] = new() { Type = ParameterType.Float, MinValue = 1e-4, MaxValue = 1e-3, UseLogScale = true },
            ["BaseChannels"] = new() { Type = ParameterType.Integer, MinValue = 16, MaxValue = 16 },
            ["NumResBlocks"] = new() { Type = ParameterType.Integer, MinValue = 1, MaxValue = 1 },
            ["LatentDim"] = new() { Type = ParameterType.Integer, MinValue = 4, MaxValue = 4 },
        });
        automl.SetTrialLimit(2);

        var random = new Random(1);
        Tensor<double> Fill(params int[] shape)
        {
            int length = shape.Aggregate(1, (a, b) => a * b);
            var values = Enumerable.Range(0, length).Select(_ => random.NextDouble()).ToArray();
            return Tensor<double>.FromVector(new Vector<double>(values)).Reshape(shape);
        }

        await automl.SearchAsync(Fill(4, 8), Fill(4, 3, 16, 16), Fill(2, 8), Fill(2, 3, 16, 16), TimeSpan.FromMinutes(8));

        var successful = InternalHistory(automl).Where(t => t.Success).ToList();
        Assert.NotEmpty(successful);
        var bestTrial = successful.OrderBy(t => t.Score).First();
        Assert.Equal(bestTrial.Score, automl.BestScore, 12);
        var config = Assert.IsType<DiffusionTrialConfig<double>>(automl.BestConfig);
        Assert.Equal(Convert.ToDouble(bestTrial.Parameters["LearningRate"]), config.LearningRate, 12);
        Assert.Equal(Convert.ToDouble(bestTrial.Parameters["GuidanceScale"]), config.GuidanceScale, 12);
    }

    /// <summary>
    /// A copy of the search's unredacted trial history. The public GetTrialHistory clears every trial's parameters,
    /// so a test that checks which parameters a trial ran with reads the protected record instead.
    /// </summary>
    private static List<TrialResult> InternalHistory(object automl)
    {
        for (var type = automl.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField("_trialHistory",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
            if (field is not null)
                return Assert.IsType<List<TrialResult>>(field.GetValue(automl)).Select(t => t.Clone()).ToList();
        }

        throw new InvalidOperationException("Trial history field not found.");
    }
}
