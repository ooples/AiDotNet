using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FineTuning;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.FineTuning;

/// <summary>
/// What each fine-tuning method does to a model that a user hands to <c>AiModelBuilder.ConfigureFineTuning</c>: the built model's
/// weights must differ from those before the stage, and it must favour the preferred answers more than before.
/// </summary>
/// <remarks>
/// The loss is measured here and not taken from the method's own metrics: the mean of −log p(preferred) + log p(rejected), or of
/// −log p(answer) for methods that learn from answers alone. Every method of this list lowers it when it works.
/// </remarks>
public class FineTuningMethodsTrainTests
{
    private const int Samples = 12, Features = 4, Classes = 3;

    private readonly ITestOutputHelper _output;

    public FineTuningMethodsTrainTests(ITestOutputHelper output) => _output = output;

    [Theory(Timeout = 300000)]
    [InlineData("SFT")]   // shows that this setup can see a method train
    [InlineData("DPO")]
    [InlineData("RDPO")]
    [InlineData("SimPO")]
    [InlineData("CPO")]
    [InlineData("IPO")]
    [InlineData("ORPO")]
    [InlineData("PRO")]
    [InlineData("RRHF")]
    [InlineData("SLiC")]
    [InlineData("SPIN")]
    [InlineData("GRPO")]
    [InlineData("GRPO with pairs")]
    public async Task Method_ChangesTheWeightsAndLowersTheLoss(string method)
    {
        await Task.Yield();
        var inputs = Enumerable.Range(0, Samples).Select(Input).ToArray();
        var preferred = Enumerable.Range(0, Samples).Select(i => OneHot(Preferred(i))).ToArray();
        var rejected = Enumerable.Range(0, Samples).Select(i => OneHot((Preferred(i) + 1) % Classes)).ToArray();
        bool answersOnly = method is "SFT" or "SPIN" or "GRPO";
        var data = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = inputs };
        if (method is "SFT" or "SPIN" or "ORPO") data.Outputs = preferred;
        if (method is "PRO" or "RRHF" or "SLiC") data.RankedOutputs = preferred.Zip(rejected, (good, bad) => new[] { good, bad }).ToArray();
        if (!answersOnly && method != "RRHF") (data.ChosenOutputs, data.RejectedOutputs) = (preferred, rejected);

        double Loss(IFullModel<double, Tensor<double>, Tensor<double>> model) => Enumerable.Range(0, Samples).Average(i =>
        {
            var p = LogProbabilities(model.Predict(inputs[i]));
            return (answersOnly ? 0 : p[(Preferred(i) + 1) % Classes]) - p[Preferred(i)];
        });

        var stage = new Measured(Create(method), Loss);
        var x = new Tensor<double>(inputs.SelectMany(v => v.ToArray()).ToArray(), new[] { Samples, Features });
        // The main fit learns other answers, so that fine-tuning has something to change.
        var y = new Tensor<double>(rejected.SelectMany(v => v.ToArray()).ToArray(), new[] { Samples, Classes });
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: Features, outputSize: Classes));
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .ConfigureFineTuning(new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
            {
                Enabled = true, Implementation = stage, TrainingData = data,
            })
            .BuildAsync();

        var built = result.Model ?? throw new InvalidOperationException("The build returned no model.");
        var weights = built.GetParameters().ToArray();
        double moved = weights.Zip(stage.WeightsBefore, (a, b) => Math.Abs(a - b)).Max(), loss = Loss(built);
        string measured = string.Format(CultureInfo.InvariantCulture, "{0}: largest weight change {1:E3}, loss {2:F6} -> {3:F6}", method, moved, stage.LossBefore, loss);
        _output.WriteLine(measured);
        Assert.True(moved > 0 && loss < stage.LossBefore, measured);
    }

    private static IFineTuning<double, Tensor<double>, Tensor<double>> Create(string method)
    {
        var options = new FineTuningOptions<double> { LearningRate = 0.01, Epochs = 20, BatchSize = 4, WarmupRatio = 0, Seed = 7 };
        if (method.StartsWith("GRPO", StringComparison.Ordinal))
        {
            var grpo = new GroupRelativePolicyOptimization<double, Tensor<double>, Tensor<double>>(options);
            // How far an answer agrees with the preferred class of its question.
            grpo.SetRewardFunction((input, answer) => answer.ToArray()[Preferred((int)Math.Round(input.ToArray()[Features - 1] * Samples))]);
            return grpo;
        }
        return method switch
        {
            "SFT" => new SupervisedFineTuning<double, Tensor<double>, Tensor<double>>(options),
            "DPO" => new DirectPreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "RDPO" => new RobustDirectPreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "SimPO" => new SimplePreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "CPO" => new ContrastivePreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "IPO" => new IdentityPreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "ORPO" => new OddsRatioPreferenceOptimization<double, Tensor<double>, Tensor<double>>(options),
            "PRO" => new PairwiseRankingOptimization<double, Tensor<double>, Tensor<double>>(options),
            "RRHF" => new RankResponsesHumanFeedback<double, Tensor<double>, Tensor<double>>(options),
            "SLiC" => new StatisticalRejectionSampling<double, Tensor<double>, Tensor<double>>(options),
            "SPIN" => new SelfPlayFineTuning<double, Tensor<double>, Tensor<double>>(options),
            _ => throw new ArgumentOutOfRangeException(nameof(method), method, null),
        };
    }

    private static int Preferred(int sample) => sample % Classes;

    // The last feature tells the reward function which sample it sees.
    private static Tensor<double> Input(int sample) => new(new[]
    {
        Math.Sin(sample), Math.Cos(2.0 * sample), sample % Classes - 1.0, sample / (double)Samples,
    }, new[] { 1, Features });

    private static Tensor<double> OneHot(int label) =>
        new(Enumerable.Range(0, Classes).Select(c => c == label ? 1.0 : 0.0).ToArray(), new[] { 1, Classes });

    /// <summary>The log-probabilities of an output that holds either probabilities or scores.</summary>
    private static double[] LogProbabilities(Tensor<double> output)
    {
        var values = output.ToArray();
        if (values.All(v => v >= 0) && Math.Abs(values.Sum() - 1) < 1e-6) return values.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray();
        double largest = values.Max(), total = Math.Log(values.Sum(v => Math.Exp(v - largest))) + largest;
        return values.Select(v => v - total).ToArray();
    }

    /// <summary>Runs a method and keeps the weights and the loss of the model it was given.</summary>
    private sealed class Measured : IFineTuning<double, Tensor<double>, Tensor<double>>
    {
        private readonly IFineTuning<double, Tensor<double>, Tensor<double>> _method;
        private readonly Func<IFullModel<double, Tensor<double>, Tensor<double>>, double> _loss;

        public Measured(IFineTuning<double, Tensor<double>, Tensor<double>> method, Func<IFullModel<double, Tensor<double>, Tensor<double>>, double> loss) =>
            (_method, _loss) = (method, loss);

        public double[] WeightsBefore { get; private set; } = Array.Empty<double>();

        public double LossBefore { get; private set; } = double.NaN;

        public string MethodName => _method.MethodName;
        public FineTuningCategory Category => _method.Category;
        public bool RequiresRewardModel => _method.RequiresRewardModel;
        public bool RequiresReferenceModel => _method.RequiresReferenceModel;
        public bool SupportsPEFT => _method.SupportsPEFT;

        public Task<IFullModel<double, Tensor<double>, Tensor<double>>> FineTuneAsync(IFullModel<double, Tensor<double>, Tensor<double>> baseModel,
            FineTuningData<double, Tensor<double>, Tensor<double>> trainingData, CancellationToken cancellationToken = default)
        {
            LossBefore = _loss(baseModel);
            WeightsBefore = baseModel.GetParameters().ToArray();
            return _method.FineTuneAsync(baseModel, trainingData, cancellationToken);
        }

        public Task<FineTuningMetrics<double>> EvaluateAsync(IFullModel<double, Tensor<double>, Tensor<double>> model,
            FineTuningData<double, Tensor<double>, Tensor<double>> evaluationData, CancellationToken cancellationToken = default) =>
            _method.EvaluateAsync(model, evaluationData, cancellationToken);

        public FineTuningOptions<double> GetOptions() => _method.GetOptions();
        public void Reset() => _method.Reset();
        public void SaveModel(string filePath) => _method.SaveModel(filePath);
        public void LoadModel(string filePath) => _method.LoadModel(filePath);
        public byte[] Serialize() => _method.Serialize();
        public void Deserialize(byte[] data) => _method.Deserialize(data);
    }
}
