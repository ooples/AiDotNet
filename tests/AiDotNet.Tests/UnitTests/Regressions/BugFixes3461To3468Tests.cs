using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ReinforcementLearning.Agents.A3C;
using AiDotNet.ReinforcementLearning.Agents.REINFORCE;
using AiDotNet.ReinforcementLearning.Agents.TRPO;
using AiDotNet.ReinforcementLearning.Environments;
using AiDotNet.ReinforcementLearning.Training;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regressions;

public class BugFixes3461To3468Tests
{
    [Fact]
    public void Issue3461_GraphAttentionPortfolio_DefaultLayersOmitPerAssetLayerNorm_AndBeatEqualWeightsOnSmallUniverse()
    {
        var defaultLayers = LayerHelper<double>.CreateDefaultGraphAttentionPortfolioLayers(
            numFeatures: 8, hiddenDimension: 8, numHeads: 2, numAssets: 3, sequenceLength: 40, dropoutRate: 0.0).ToList();
        Assert.DoesNotContain(defaultLayers, layer => layer is LayerNormalizationLayer<double>);

        // Simulated 3-asset persistent-drift return histories (320 days, 8 passes, rolling windows).
        const int assets = 3;
        const int days = 320;
        const int window = 20;
        const int horizon = 10;
        double totalGain = 0.0;
        int fits = 0;

        for (int h = 0; h < 6; h++)
        {
            var rng = new Random(100 + h * 37);
            var drifts = new double[days, assets];
            var returns = new double[days, assets];
            for (int t = 1; t < days; t++)
            {
                for (int a = 0; a < assets; a++)
                {
                    drifts[t, a] = 0.95 * drifts[t - 1, a] + 0.002 * NextGaussian(rng);
                    returns[t, a] = drifts[t, a] + 0.006 * NextGaussian(rng);
                }
            }

            foreach (int endDay in new[] { 200, 240, 280, 319 })
            {
                var model = new GraphAttentionPortfolio<double>(new GraphAttentionPortfolioOptions<double>
                {
                    NumAssets = assets,
                    CorrelationWindow = window,
                    VolatilityLookback = 5,
                    NumHeads = 2,
                    AttentionFeatureDimension = 4,
                    DropoutRate = 0.0,
                    L1Regularization = 0.0,
                    Seed = 42,
                });

                for (int pass = 0; pass < 8; pass++)
                {
                    for (int start = 0; start + window + horizon <= endDay; start += 5)
                    {
                        var x = SlicePanel(returns, start, window, assets);
                        var y = SlicePanel(returns, start + window, horizon, assets);
                        model.Train(x, y);
                    }
                }

                var evalWindow = SlicePanel(returns, endDay - window, window, assets);
                var weights = model.OptimizePortfolio(evalWindow);
                double modelDrift = 0.0;
                double equalDrift = 0.0;
                double maxDrift = double.NegativeInfinity;
                for (int a = 0; a < assets; a++)
                {
                    double d = drifts[endDay, a];
                    modelDrift += weights[a] * d;
                    equalDrift += d / assets;
                    if (d > maxDrift) maxDrift = d;
                }

                double denom = maxDrift - equalDrift;
                if (denom > 1e-12)
                {
                    totalGain += (modelDrift - equalDrift) / denom;
                    fits++;
                }
            }
        }

        Assert.True(fits > 0);
        double avgGain = totalGain / fits;
        Assert.True(avgGain > 0.0, $"Expected positive average drift gain over equal weights on 3-asset universe, got {avgGain:P2}.");
    }

    [Fact]
    public void Issue3465_TimeMoE_CompiledAndUncompiledTraining_MatchAcrossChangingBatchScales()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.TwoDimensional,
            NeuralNetworkTaskType.TimeSeriesForecasting,
            inputHeight: 12,
            inputWidth: 1,
            outputSize: 1);

        double Run(bool compiled)
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            try
            {
                var net = new TimeMoE<double>(architecture, options: new TimeMoEOptions<double>
                {
                    ContextLength = 12,
                    ForecastHorizon = 1,
                    PatchLength = 4,
                    HiddenDimension = 32,
                    NumLayers = 2,
                    NumHeads = 4,
                    IntermediateSize = 64,
                    DropoutRate = 0,
                    Seed = 401,
                });
                var random = new Random(3);
                for (int step = 0; step < 3; step++)
                {
                    var x = new Tensor<double>(new[] { 8, 12, 1 }, new Vector<double>(Enumerable.Range(0, 96)
                        .Select(_ => step + (1 + step) * (2 * random.NextDouble() - 1)).ToArray()));
                    var y = Enumerable.Range(0, 8).Select(_ => random.NextDouble()).ToArray();
                    net.SetTrainingMode(false);
                    var shape = net.Predict(x).Shape.ToArray();
                    net.SetTrainingMode(true);
                    net.Train(x, new Tensor<double>(shape, new Vector<double>(y)));
                }

                net.SetTrainingMode(false);
                return net.Predict(new Tensor<double>(new[] { 1, 12, 1 },
                    new Vector<double>(Enumerable.Range(0, 12).Select(i => Math.Sin(i)).ToArray())))[0];
            }
            finally
            {
                TensorCodecOptions.SetCurrent(null);
            }
        }

        double compiledForecast = Run(true);
        double uncompiledForecast = Run(false);
        Assert.False(double.IsNaN(compiledForecast) || double.IsInfinity(compiledForecast));
        Assert.True(Math.Abs(compiledForecast - uncompiledForecast) < 1e-7,
            $"Compiled ({compiledForecast:G17}) and uncompiled ({uncompiledForecast:G17}) TimeMoE forecasts diverged by {Math.Abs(compiledForecast - uncompiledForecast):G6}.");
    }

    [Fact]
    public void Issue3467_A3C_Train_HonorsTMaxAndEpisodeEnd()
    {
        using var agent = new A3CAgent<double>(new A3COptions<double>
        {
            StateSize = 4,
            ActionSize = 2,
            TMax = 5,
            PolicyHiddenLayers = new List<int> { 16 },
            ValueHiddenLayers = new List<int> { 16 },
            Seed = 7,
        });

        var s = new Vector<double>(new[] { 0.1, -0.2, 0.05, 0.0 });
        var a = new Vector<double>(new[] { 1.0, 0.0 });
        var ns = new Vector<double>(new[] { 0.12, -0.18, 0.04, 0.01 });

        // First 4 non-terminal steps must buffer without updating.
        for (int i = 0; i < 4; i++)
        {
            agent.StoreExperience(s, a, 1.0, ns, done: false);
            agent.Train();
            Assert.Equal(0.0, agent.GetMetrics()["global_steps"]);
        }

        // 5th step reaches TMax = 5 and triggers one update.
        agent.StoreExperience(s, a, 1.0, ns, done: false);
        agent.Train();
        Assert.Equal(1.0, agent.GetMetrics()["global_steps"]);

        // Episode termination triggers an update before TMax steps.
        agent.StoreExperience(s, a, 1.0, ns, done: false);
        agent.Train();
        Assert.Equal(1.0, agent.GetMetrics()["global_steps"]);
        agent.StoreExperience(s, a, 1.0, ns, done: true);
        agent.Train();
        Assert.Equal(2.0, agent.GetMetrics()["global_steps"]);
    }

    [Fact]
    public void Issue3467_A3C_LearnsCartPoleWithDefaultMaxGradientNorm()
    {
        using var agent = new A3CAgent<double>(new A3COptions<double>
        {
            StateSize = 4,
            ActionSize = 2,
            PolicyHiddenLayers = new List<int> { 32, 32 },
            ValueHiddenLayers = new List<int> { 32, 32 },
            PolicyLearningRate = 0.001,
            ValueLearningRate = 0.001,
            DiscountFactor = 0.99,
            EntropyCoefficient = 0.01,
            TMax = 5,
            Seed = 7,
        });

        var env = new CartPoleEnvironment<double>(maxSteps: 200, seed: 7);
        var state = env.Reset();
        for (int step = 0; step < 20000; step++)
        {
            var action = agent.SelectAction(state, training: true);
            var (nextState, reward, done, _) = env.Step(action);
            agent.StoreExperience(state, action, reward, nextState, done);
            agent.Train();
            state = done ? env.Reset() : nextState;
        }

        // Evaluate greedy policy over 25 episodes with different starting seeds.
        var evalEnv = new CartPoleEnvironment<double>(maxSteps: 200, seed: 1001);
        double totalReward = 0.0;
        const int evalEpisodes = 25;
        for (int ep = 0; ep < evalEpisodes; ep++)
        {
            var s = evalEnv.Reset();
            for (int t = 0; t < 200; t++)
            {
                var action = agent.SelectAction(s, training: false);
                var (ns, r, done, _) = evalEnv.Step(action);
                totalReward += r;
                s = ns;
                if (done) break;
            }
        }

        double meanReward = totalReward / evalEpisodes;
        Assert.True(meanReward > 80.0, $"A3C with default MaxGradientNorm failed to learn CartPole: mean reward {meanReward:F1} (random ~22.9).");
    }

    [Fact(Timeout = 120000)]
    public async Task Issue3468_REINFORCE_BuilderTrainingLoop_UpdatesOncePerEpisode()
    {
        using var agent = new REINFORCEAgent<double>(new REINFORCEOptions<double>
        {
            StateSize = 4,
            ActionSize = 2,
            HiddenLayers = new List<int> { 32, 32 },
            LearningRate = 0.001,
            DiscountFactor = 0.99,
            Seed = 7,
        });

        var env = new CartPoleEnvironment<double>(maxSteps: 200, seed: 7);
        const int episodes = 5;
        using var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureModel(agent)
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = env,
                Episodes = episodes,
                MaxStepsPerEpisode = 200,
                Seed = 7,
            })
            .BuildAsync();

        double trainingSteps = agent.GetMetrics()["TrainingSteps"];
        Assert.Equal(episodes, trainingSteps);
    }

    [Fact(Timeout = 120000)]
    public async Task Issue3468_TRPO_BuilderTrainingLoop_DoesNotUpdateOnUnfinishedRollouts()
    {
        const int stepsPerUpdate = 32;
        using var agent = new TRPOAgent<double>(new TRPOOptions<double>
        {
            StateSize = 4,
            ActionSize = 2,
            PolicyHiddenLayers = new List<int> { 16 },
            ValueHiddenLayers = new List<int> { 16 },
            StepsPerUpdate = stepsPerUpdate,
            ValueIterations = 2,
            Seed = 7,
        });

        var env = new CartPoleEnvironment<double>(maxSteps: 200, seed: 7);
        int totalSteps = 0;
        using var result = await new AiModelBuilder<double, Vector<double>, Vector<double>>()
            .ConfigureModel(agent)
            .ConfigureReinforcementLearning(new RLTrainingOptions<double>
            {
                Environment = env,
                Episodes = 3,
                MaxStepsPerEpisode = 25,
                Seed = 7,
                OnStepComplete = m => totalSteps = m.TotalSteps,
            })
            .BuildAsync();

        int expectedUpdates = totalSteps / stepsPerUpdate;
        double actualUpdates = agent.GetMetrics()["updates"];
        Assert.Equal(expectedUpdates, actualUpdates);
    }

    private static double NextGaussian(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static Tensor<double> SlicePanel(double[,] data, int start, int length, int assets)
    {
        var t = new Tensor<double>(new[] { length, assets });
        for (int i = 0; i < length; i++)
            for (int a = 0; a < assets; a++)
                t[i, a] = data[start + i, a];
        return t;
    }
}
