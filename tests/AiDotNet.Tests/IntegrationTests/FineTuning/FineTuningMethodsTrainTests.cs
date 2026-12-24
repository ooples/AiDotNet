using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.CheckpointManagement;
using AiDotNet.Configuration;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.FineTuning;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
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
    private const int Samples = 12, Features = 4, Classes = 3, Vocabulary = 8;

    private readonly ITestOutputHelper _output;

    public FineTuningMethodsTrainTests(ITestOutputHelper output) => _output = output;

    public static IEnumerable<object[]> Methods() => Enum.GetValues(typeof(FineTuningMethodType)).Cast<FineTuningMethodType>()
        .SelectMany(method => new[] { new object[] { method, false }, new object[] { method, true } });

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Methods))]
    public async Task Method_ChangesTheWeightsAndLowersTheLoss(FineTuningMethodType method, bool languageModel)
    {
        var task = languageModel ? Text() : Classification();
        var data = DataFor(method, task);
        bool answersOnly = method is FineTuningMethodType.SFT or FineTuningMethodType.SPIN or FineTuningMethodType.GRPO
            or FineTuningMethodType.RLHF or FineTuningMethodType.PPO or FineTuningMethodType.ConstitutionalAI;
        var start = new Start();
        var built = await Build(task, new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
        {
            Enabled = true, Options = Options(method), TrainingData = data, RewardFunction = answersOnly ? task.Reward : null,
        }, start);

        double before = Loss(start.Model ?? throw new InvalidOperationException("No starting model."), task, answersOnly), after = Loss(built, task, answersOnly);
        double moved = LargestChange(start.Weights, built.GetParameters().ToArray());
        string measured = string.Format(CultureInfo.InvariantCulture, "{0}, {1}: largest weight change {2:E3}, loss {3:F6} -> {4:F6}",
            method, languageModel ? "language model" : "classifier", moved, before, after);
        _output.WriteLine(measured);
        Assert.True(moved > 0 && after < before, measured);
        Assert.True(LargestChange(start.Weights, start.Model.GetParameters().ToArray()) == 0, "The model that fine-tuning started from was changed.");
    }

    [Fact(Timeout = 300000)]
    public async Task RejectionSampling_LearnsFromItsOwnAnswers()
    {
        var task = Text();
        var start = new Start();
        var options = Options(FineTuningMethodType.RSO);
        options.RankingTemperature = 0.2;
        var built = await Build(task, new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
        {
            Enabled = true, Options = options, RewardFunction = task.Reward,
            TrainingData = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = task.Questions },
        }, start);
        double before = Loss(start.Model ?? throw new InvalidOperationException("No starting model."), task, true), after = Loss(built, task, true);
        Assert.True(after < before, $"{before} -> {after}");
    }

    [Theory(Timeout = 120000)]
    [InlineData(FineTuningMethodType.GRPO)]
    [InlineData(FineTuningMethodType.RLHF)]
    public async Task RewardMethods_WithoutARewardFunction_SayWhatIsMissing(FineTuningMethodType method)
    {
        var task = Classification();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(task, new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
        {
            Enabled = true, Options = Options(method), TrainingData = DataFor(method, task),
        }, new Start()));
        Assert.Contains("FineTuningConfiguration.RewardFunction", error.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task ConstitutionalAI_WithoutRevisionsOrTokenizer_SaysWhatIsMissing()
    {
        var task = Text();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => Build(task, new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
        {
            Enabled = true, Options = Options(FineTuningMethodType.ConstitutionalAI),
            TrainingData = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = task.Questions },
        }, new Start()));
        Assert.Contains("ConfigureTokenizer", error.Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]   // QLoRA
    public async Task ConfigureLoRA_HoldsForFineTuning_TheFrozenWeightsStay(bool compressedBase)
    {
        var task = Classification();
        var start = new Start();
        var built = (NeuralNetworkBase<double>)await Build(task, Preference(task), start,
            builder => builder.ConfigureLoRA(new DefaultLoRAConfiguration<double>(rank: 2, alpha: 4,
                loraAdapter: compressedBase ? new QLoRAAdapter<double>(Prototype(), rank: 2) : null)));
        var before = (NeuralNetworkBase<double>)(start.Model ?? throw new InvalidOperationException("No starting model."));
        var trainable = built.CollectTrainableParameters();
        double moved = LargestChange(Join(before.CollectTrainableParameters()), Join(trainable));
        int changed = start.Weights.Zip(built.GetParameters().ToArray(), (a, b) => a != b).Count(different => different);
        if (compressedBase) Assert.Contains(built.Layers, layer => layer is QLoRAAdapter<double>);
        Assert.True(moved > 0, "The adapters didn't learn.");
        Assert.True(changed <= trainable.Sum(tensor => tensor.Length) && changed < start.Weights.Length,
            $"{changed} of {start.Weights.Length} weights changed, {trainable.Sum(tensor => tensor.Length)} are trainable.");
    }

    /// <summary>Batches differ from step to step, so a compiled step that kept its first batch would end elsewhere.</summary>
    [Theory(Timeout = 300000)]
    [InlineData(FineTuningMethodType.DPO, false)]
    [InlineData(FineTuningMethodType.DPO, true)]
    [InlineData(FineTuningMethodType.KTO, false)]
    [InlineData(FineTuningMethodType.RRHF, true)]
    public async Task ConfigureJitCompilation_GivesTheSameWeights(FineTuningMethodType method, bool adapters)
    {
        var task = Text();
        var network = Started(task.Network());
        if (adapters) network.Layers[1] = new StandardLoRAAdapter<double>(network.Layers[1], 2);
        async Task<double[]> Train(JitCompilationConfig compilation)
        {
            var same = new Problem { Network = () => (NeuralNetworkBase<double>)network.Clone(), X = task.X, Y = task.Y };
            var start = new Start();
            var built = await Build(same, new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
            {
                Enabled = true, Options = Options(method), TrainingData = DataFor(method, task),
            }, start, builder => builder.ConfigureJitCompilation(compilation));
            var weights = built.GetParameters().ToArray();
            Assert.True(LargestChange(start.Weights, weights) > 1e-4, "Nothing was learned.");
            return start.Weights.Concat(weights).ToArray();
        }

        double largest = LargestChange(await Train(JitCompilationConfig.Disabled), await Train(JitCompilationConfig.Default));
        Assert.True(largest < 1e-9, $"Largest difference {largest:R}");
    }

    /// <summary>With dropout off, a network with a dropout layer must learn exactly what the same network without one learns.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(FineTuningMethodType.DPO, null, false)]
    [InlineData(FineTuningMethodType.DPO, true, true)]
    [InlineData(FineTuningMethodType.SFT, null, true)]
    [InlineData(FineTuningMethodType.SFT, false, false)]
    public async Task UseDropout_TurnsTheDropoutLayersOnOrOff(FineTuningMethodType method, bool? useDropout, bool active)
    {
        var task = Text();
        var plain = Started(LanguageModel(Vocabulary));
        var dropping = Started(LanguageModel(Vocabulary, new DropoutLayer<double>(0.5)));
        dropping.SetParameters(plain.GetParameters());
        async Task<double[]> Train(NeuralNetworkBase<double> network)
        {
            var options = Options(method);
            options.UseDropout = useDropout;
            return (await Create(options).FineTuneAsync(network, DataFor(method, task))).GetParameters().ToArray();
        }

        double difference = LargestChange(await Train(plain), await Train(dropping));
        Assert.True(active ? difference > 1e-6 : difference < 1e-12, $"Largest difference {difference:R}");
    }

    [Fact(Timeout = 120000)]
    public async Task ConfigureCheckpointManager_SavesDuringFineTuning()
    {
        string folder = Path.Combine(Path.GetTempPath(), "aidotnet-fine-tuning-" + Guid.NewGuid().ToString("N"));
        try
        {
            var task = Classification();
            var manager = new CheckpointManager<double, Tensor<double>, Tensor<double>>(folder);
            manager.ConfigureAutoCheckpointing(saveFrequency: 5, keepLast: 100, saveOnImprovement: false);
            await Build(task, Preference(task), new Start(), builder => builder.ConfigureCheckpointManager(manager));
            Assert.Contains(manager.ListCheckpoints(), checkpoint => checkpoint.Metrics.ContainsKey("fine_tuning_loss"));
        }
        finally
        {
            if (Directory.Exists(folder)) Directory.Delete(folder, true);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task MixedPrecision_IsCarriedToTheFineTunedCopy()
    {
        var network = new FeedForwardNeuralNetwork<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: 2, outputSize: 2));
        network.EnableMixedPrecision();
        var inputs = new[] { new Tensor<float>(new[] { 1f, 2f }, new[] { 2 }), new Tensor<float>(new[] { -1f, 0.5f }, new[] { 2 }) };
        var good = new[] { new Tensor<float>(new[] { 0f }, new[] { 1 }), new Tensor<float>(new[] { 1f }, new[] { 1 }) };
        var tuned = await new DirectPreferenceOptimization<float, Tensor<float>, Tensor<float>>(new FineTuningOptions<float> { LearningRate = 0.01, Epochs = 5, BatchSize = 2 })
            .FineTuneAsync(network, new FineTuningData<float, Tensor<float>, Tensor<float>> { Inputs = inputs, ChosenOutputs = good, RejectedOutputs = new[] { good[1], good[0] } });
        Assert.True(((NeuralNetworkBase<float>)tuned).IsMixedPrecisionEnabled);
        Assert.NotEqual(network.GetParameters().ToArray(), tuned.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task EvaluateAsync_ReportsThatThePreferredAnswersWin()
    {
        var task = Text();
        var data = DataFor(FineTuningMethodType.DPO, task);
        var method = new DirectPreferenceOptimization<double, Tensor<double>, Tensor<double>>(Options(FineTuningMethodType.DPO));
        var network = task.Network();
        var before = await method.EvaluateAsync(network, data);
        var after = await method.EvaluateAsync(await method.FineTuneAsync(network, data), data);
        Assert.Equal(Math.Log(2), before.ValidationLoss, 9);   // no distance to the reference yet
        Assert.True(after.ValidationLoss < before.ValidationLoss && after.LogProbMargin > before.LogProbMargin);
        Assert.Equal(1.0, after.PreferenceAccuracy);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_RunsTheMethodThatTheOptionsName()
    {
        var task = Classification();
        var network = task.Network();
        var fineTuning = Preference(task);
        Assert.Null(fineTuning.Implementation);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(task.X, task.Y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .ConfigureFineTuning(fineTuning)
            .BuildAsync();
        // The main fit teaches the rejected answers, so only fine-tuning can make the preferred ones win.
        Assert.True(Loss(result.Model ?? throw new InvalidOperationException("The build returned no model."), task, false) < 0);
    }

    [Fact(Timeout = 60000)]
    public async Task SavedOptions_ComeBack()
    {
        await Task.Yield();
        var saved = new SimplePreferenceOptimization<double, Tensor<double>, Tensor<double>>(new FineTuningOptions<double> { SimPOBeta = 3, EndOfTextToken = 2 }).Serialize();
        var loaded = new SimplePreferenceOptimization<double, Tensor<double>, Tensor<double>>(new FineTuningOptions<double>());
        loaded.Deserialize(saved);
        Assert.Equal(3.0, loaded.GetOptions().SimPOBeta);
        Assert.Equal(2, loaded.GetOptions().EndOfTextToken);
        Assert.Null(loaded.GetOptions().LearningRate);
    }

    [Theory(Timeout = 60000)]
    [InlineData("4", "RLAIF")]
    [InlineData("27", "KnowledgeDistillation")]
    [InlineData("\"SLiCHF\"", "SLiCHF")]
    [InlineData("99", "99")]
    public async Task OldFile_WithARemovedMethod_SaysSo(string saved, string name)
    {
        await Task.Yield();
        var method = new SupervisedFineTuning<double, Tensor<double>, Tensor<double>>(new FineTuningOptions<double>());
        string json = Newtonsoft.Json.JsonConvert.SerializeObject(method.GetOptions());
        Assert.Contains("\"MethodType\":0", json);
        json = json.Replace("\"MethodType\":0", "\"MethodType\":" + saved);
        var error = Assert.Throws<NotSupportedException>(() => method.Deserialize(System.Text.Encoding.UTF8.GetBytes(json)));
        Assert.Contains(name, error.Message);
    }

    /// <summary>Without a reward function the build stops before the main fit.</summary>
    [Theory(Timeout = 60000)]
    [InlineData(FineTuningMethodType.GRPO)]
    [InlineData(FineTuningMethodType.RLHF)]
    [InlineData(FineTuningMethodType.PPO)]
    public async Task Validate_NamesTheMissingRewardFunction(FineTuningMethodType method)
    {
        var task = Classification();
        var configuration = new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
        {
            Enabled = true, Options = Options(method), TrainingData = DataFor(method, task),
        };
        Assert.Contains("RewardFunction", Assert.Throws<InvalidOperationException>(configuration.Validate).Message);
        var network = Started(task.Network(), Features);
        var before = network.GetParameters().ToArray();
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network).ConfigureDataLoader(DataLoaders.FromTensors(task.X, task.Y)).ConfigureFineTuning(configuration).BuildAsync());
        Assert.Contains("RewardFunction", error.Message);
        Assert.Equal(before, network.GetParameters().ToArray());
        configuration.RewardFunction = task.Reward;
        configuration.Validate();
    }

    [Fact(Timeout = 300000)]
    public async Task RewardFunction_IsMentionedInTheSavedResult()
    {
        var task = Classification();
        var network = task.Network();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(task.X, task.Y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .ConfigureFineTuning(new FineTuningConfiguration<double, Tensor<double>, Tensor<double>>
            {
                Enabled = true, Options = Options(FineTuningMethodType.GRPO), RewardFunction = task.Reward,
                TrainingData = DataFor(FineTuningMethodType.GRPO, task),
            })
            .BuildAsync();
        var loaded = new AiDotNet.Models.Results.AiModelResult<double, Tensor<double>, Tensor<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Contains(loaded.TrainingNotices, notice => notice.Contains("GRPO") && notice.Contains("reward function"));
    }

    [Fact(Timeout = 60000)]
    public async Task EveryMethod_ChecksItsArguments_AndStopsWhenCancelled()
    {
        var task = Text();
        var network = Started(task.Network());
        var names = new HashSet<string>();
        foreach (FineTuningMethodType type in Enum.GetValues(typeof(FineTuningMethodType)))
        {
            var method = Create(Options(type));
            Assert.True(names.Add(method.MethodName) || type == FineTuningMethodType.PPO, method.MethodName);
            Assert.Equal(type is FineTuningMethodType.RLHF or FineTuningMethodType.PPO or FineTuningMethodType.GRPO, method.RequiresRewardModel);
            var data = DataFor(type, task);
            method.RewardFunction = task.Reward;
            IFullModel<double, Tensor<double>, Tensor<double>>? missing = null;
#pragma warning disable CS8604 // the check for null is what is tested
            await Assert.ThrowsAsync<ArgumentNullException>(async () => await method.FineTuneAsync(missing, data));
#pragma warning restore CS8604
            await Assert.ThrowsAsync<ArgumentException>(async () => await method.FineTuneAsync(network, new FineTuningData<double, Tensor<double>, Tensor<double>>()));
            using var cancelled = new CancellationTokenSource();
            cancelled.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(async () => await method.FineTuneAsync(network, data, cancelled.Token));
        }

        await Assert.ThrowsAsync<ArgumentException>(async () => await Create(Options(FineTuningMethodType.DPO)).FineTuneAsync(network, DataFor(FineTuningMethodType.SFT, task)));
    }

    [Fact(Timeout = 60000)]
    public async Task ZeroLearningRate_ChangesNothing_AndOneExampleIsEnough()
    {
        var task = Text();
        var network = Started(task.Network());
        var one = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = new[] { task.Questions[0] }, Outputs = new[] { task.Preferred[0] } };
        var options = Options(FineTuningMethodType.SFT);
        options.LearningRate = 0;
        Assert.Equal(network.GetParameters().ToArray(), (await Create(options).FineTuneAsync(network, one)).GetParameters().ToArray());
        options.LearningRate = 0.01;
        var method = Create(options);
        Assert.True((await method.EvaluateAsync(await method.FineTuneAsync(network, one), one)).ValidationLoss < (await method.EvaluateAsync(network, one)).ValidationLoss);
    }

    [Fact(Timeout = 60000)]
    public async Task Data_KnowsWhatItHolds_AndCanBeDivided()
    {
        await Task.Yield();
        var task = Text();
        var data = DataFor(FineTuningMethodType.DPO, task);
        Assert.True(data.HasPairwisePreferenceData);
        Assert.False(data.HasSFTData);
        Assert.True(DataFor(FineTuningMethodType.SFT, task).HasSFTData);
        var (train, validation) = data.Split(0.25, seed: 1);
        Assert.Equal(Samples, train.Count + validation.Count);
        Assert.Equal(3, validation.Count);
        Assert.Empty(train.Inputs.Intersect(validation.Inputs));
        var part = data.Subset(new[] { 5, 2 });
        Assert.Same(task.Questions[5], part.Inputs[0]);
        Assert.Same(task.Rejected[2], part.RejectedOutputs[1]);
    }

    /// <summary>The method that <c>AiModelBuilder</c> creates for these options.</summary>
    internal static FineTuningBase<double, Tensor<double>, Tensor<double>> Create(FineTuningOptions<double> options) =>
        (FineTuningBase<double, Tensor<double>, Tensor<double>>)((typeof(AiModelBuilder<double, Tensor<double>, Tensor<double>>)
            .GetMethod("CreateFineTuning", BindingFlags.Static | BindingFlags.NonPublic) ?? throw new MissingMethodException("CreateFineTuning"))
            .Invoke(null, new object[] { options }) ?? throw new InvalidOperationException("No method was created."));

    /// <summary>A small language model whose next token depends on the last one.</summary>
    internal static NeuralNetwork<double> LanguageModel(int vocabulary, params ILayer<double>[] between) => new(new NeuralNetworkArchitecture<double>(
        InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration, NetworkComplexity.Simple, inputSize: 1, outputSize: vocabulary,
        layers: new ILayer<double>[] { new EmbeddingLayer<double>(vocabulary, 16) }.Concat(between).Append(new DenseLayer<double>(vocabulary)).ToList()));

    /// <summary>The network after a prediction, which creates its weights.</summary>
    private static NeuralNetworkBase<double> Started(NeuralNetworkBase<double> network, int width = 1)
    {
        network.Predict(new Tensor<double>(new[] { 1, width }));
        return network;
    }

    private static FineTuningOptions<double> Options(FineTuningMethodType method) => new()
    {
        MethodType = method, LearningRate = 0.01, Epochs = method == FineTuningMethodType.SPIN ? 7 : 20, BatchSize = 4, WarmupRatio = 0,
        MaxNewTokens = 2, Seed = 7,
    };

    private static FineTuningConfiguration<double, Tensor<double>, Tensor<double>> Preference(Problem task) => new()
    {
        Enabled = true, Options = Options(FineTuningMethodType.DPO), TrainingData = DataFor(FineTuningMethodType.DPO, task),
    };

    private static FineTuningData<double, Tensor<double>, Tensor<double>> DataFor(FineTuningMethodType method, Problem task)
    {
        var data = new FineTuningData<double, Tensor<double>, Tensor<double>> { Inputs = task.Questions };
        switch (method)
        {
            case FineTuningMethodType.SFT or FineTuningMethodType.SPIN:
                data.Outputs = task.Preferred;
                break;
            case FineTuningMethodType.PRO or FineTuningMethodType.RRHF or FineTuningMethodType.RSO:
                data.RankedOutputs = task.Preferred.Zip(task.Rejected, (good, bad) => new[] { good, bad }).ToArray();
                break;
            case FineTuningMethodType.ConstitutionalAI:
                data.CritiqueRevisions = task.Rejected.Zip(task.Preferred, (bad, good) => (bad, "It breaks a principle.", good)).ToArray();
                break;
            case FineTuningMethodType.KTO:   // one marked answer for each question
                data.DesirabilityLabels = Enumerable.Range(0, Samples).Select(i => i % 4 < 2).ToArray();
                data.ChosenOutputs = task.Preferred.Where((_, i) => i % 4 < 2).ToArray();
                data.RejectedOutputs = task.Rejected.Where((_, i) => i % 4 >= 2).ToArray();
                break;
            case FineTuningMethodType.GRPO or FineTuningMethodType.RLHF or FineTuningMethodType.PPO:
                break;
            default:
                (data.ChosenOutputs, data.RejectedOutputs) = (task.Preferred, task.Rejected);
                break;
        }

        return data;
    }

    private static async Task<IFullModel<double, Tensor<double>, Tensor<double>>> Build(Problem task, FineTuningConfiguration<double, Tensor<double>, Tensor<double>> fineTuning,
        Start start, Func<IAiModelBuilder<double, Tensor<double>, Tensor<double>>, IAiModelBuilder<double, Tensor<double>, Tensor<double>>>? configure = null)
    {
        fineTuning.Implementation = start;
        start.Method = Create(fineTuning.Options);
        var network = task.Network();
        IAiModelBuilder<double, Tensor<double>, Tensor<double>> builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(DataLoaders.FromTensors(task.X, task.Y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .ConfigureFineTuning(fineTuning);
        if (configure is not null) builder = configure(builder);
        var result = await builder.BuildAsync();
        return result.Model ?? throw new InvalidOperationException("The build returned no model.");
    }

    private static double Loss(IFullModel<double, Tensor<double>, Tensor<double>> model, Problem task, bool answersOnly) => Enumerable.Range(0, Samples).Average(i =>
        (answersOnly ? 0 : LogProbability(model, task.Questions[i], task.Rejected[i])) - LogProbability(model, task.Questions[i], task.Preferred[i]));

    /// <summary>log p(answer | question), computed from Predict one token at a time.</summary>
    private static double LogProbability(IFullModel<double, Tensor<double>, Tensor<double>> model, Tensor<double> question, Tensor<double> answer)
    {
        if (question.Shape.Length == 2) return LogProbabilities(model.Predict(question).ToArray())[Array.IndexOf(answer.ToArray(), 1.0)];
        var text = question.ToArray().ToList();
        double total = 0;
        foreach (double token in answer.ToArray())
        {
            var output = model.Predict(new Tensor<double>(text.ToArray(), new[] { 1, text.Count })).ToArray();
            total += LogProbabilities(output.Skip(output.Length - Vocabulary).ToArray())[(int)token];
            text.Add(token);
        }

        return total;
    }

    /// <summary>The log-probabilities of an output that holds either probabilities or scores.</summary>
    private static double[] LogProbabilities(double[] values)
    {
        if (values.All(v => v >= 0) && Math.Abs(values.Sum() - 1) < 1e-6) return values.Select(v => Math.Log(Math.Max(v, 1e-300))).ToArray();
        double largest = values.Max(), total = Math.Log(values.Sum(v => Math.Exp(v - largest))) + largest;
        return values.Select(v => v - total).ToArray();
    }

    private static DenseLayer<double> Prototype()
    {
        var layer = new DenseLayer<double>(Classes);
        layer.ResolveFromShape(new[] { Features });
        return layer;
    }

    private static double LargestChange(double[] a, double[] b) => a.Zip(b, (x, y) => Math.Abs(x - y)).Max();

    private static double[] Join(IEnumerable<Tensor<double>> tensors) => tensors.SelectMany(tensor => tensor.ToArray()).ToArray();

    // Each question asks for a class; its last feature tells the reward function which question it is.
    private static Problem Classification()
    {
        static Tensor<double> OneHot(int label) => new(Enumerable.Range(0, Classes).Select(c => c == label ? 1.0 : 0.0).ToArray(), new[] { 1, Classes });
        var questions = Enumerable.Range(0, Samples).Select(i => new Tensor<double>(new[]
        {
            Math.Sin(i), Math.Cos(2.0 * i), i % Classes - 1.0, i / (double)Samples,
        }, new[] { 1, Features })).ToArray();
        var rejected = Enumerable.Range(0, Samples).Select(i => OneHot((i + 1) % Classes)).ToArray();
        return new Problem
        {
            Network = () => new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
                NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Simple, inputSize: Features, outputSize: Classes)),
            Questions = questions,
            Preferred = Enumerable.Range(0, Samples).Select(i => OneHot(i % Classes)).ToArray(),
            Rejected = rejected,
            // The main fit learns other answers, so that fine-tuning has something to change.
            X = new Tensor<double>(Join(questions), new[] { Samples, Features }),
            Y = new Tensor<double>(Join(rejected), new[] { Samples, Classes }),
            Reward = (question, answer) => answer.ToArray()[(int)Math.Round(question.ToArray()[Features - 1] * Samples) % Classes],
        };
    }

    // After a token t the preferred answer is t + 1, t + 2 and the rejected one t, or t, t, t.
    private static Problem Text()
    {
        static Tensor<double> Tokens(params int[] ids) => new(ids.Select(id => (double)id).ToArray(), new[] { ids.Length });
        static int Next(double token, int by) => ((int)token + by) % Vocabulary;
        // Questions of different lengths, for the padding.
        var questions = Enumerable.Range(0, Samples).Select(i => Tokens(Enumerable.Range(0, 1 + i % 3).Select(k => (3 * i + 5 * k) % Vocabulary).ToArray())).ToArray();
        var fit = Enumerable.Range(0, Samples).Select(i => i % Vocabulary).ToArray();
        return new Problem
        {
            Network = () => LanguageModel(Vocabulary),
            Questions = questions,
            Preferred = questions.Select(q => Tokens(Next(q.ToArray().Last(), 1), Next(q.ToArray().Last(), 2))).ToArray(),
            Rejected = questions.Select((q, i) => Tokens(Enumerable.Repeat(Next(q.ToArray().Last(), 0), 1 + 2 * (i % 2)).ToArray())).ToArray(),
            X = new Tensor<double>(fit.Select(id => (double)id).ToArray(), new[] { Samples, 1 }),
            Y = new Tensor<double>(fit.SelectMany(id => Enumerable.Range(0, Vocabulary).Select(c => c == id ? 1.0 : 0.0)).ToArray(), new[] { Samples, 1, Vocabulary }),
            Reward = (question, answer) => answer.ToArray().Select((token, k) => (int)token == Next(question.ToArray().Last(), k + 1) ? 0.5 : 0.0).Sum(),
        };
    }

    /// <summary>Keeps the model that fine-tuning gets, then runs the method that the builder makes from the options.</summary>
    private sealed class Start : FineTuningBase<double, Tensor<double>, Tensor<double>>
    {
        public Start() : base(new FineTuningOptions<double>()) { }

        public FineTuningBase<double, Tensor<double>, Tensor<double>>? Method { get; set; }

        public IFullModel<double, Tensor<double>, Tensor<double>>? Model { get; private set; }

        public double[] Weights { get; private set; } = Array.Empty<double>();

        public override string MethodName => "Start";
        public override FineTuningCategory Category => FineTuningCategory.SupervisedFineTuning;
        public override bool RequiresRewardModel => false;
        public override bool RequiresReferenceModel => false;

        public override Task<IFullModel<double, Tensor<double>, Tensor<double>>> FineTuneAsync(IFullModel<double, Tensor<double>, Tensor<double>> baseModel,
            FineTuningData<double, Tensor<double>, Tensor<double>> trainingData, CancellationToken cancellationToken = default)
        {
            var method = Method ?? throw new InvalidOperationException("No method.");
            (Model, Weights) = (baseModel, baseModel.GetParameters().ToArray());
            (method.RewardFunction, method.Tokenizer, method.AfterUpdate) = (RewardFunction, Tokenizer, AfterUpdate);
            return method.FineTuneAsync(baseModel, trainingData, cancellationToken);
        }
    }

    private sealed class Problem
    {
        public Func<NeuralNetworkBase<double>> Network { get; set; } = () => throw new InvalidOperationException();
        public Tensor<double>[] Questions { get; set; } = Array.Empty<Tensor<double>>();
        public Tensor<double>[] Preferred { get; set; } = Array.Empty<Tensor<double>>();
        public Tensor<double>[] Rejected { get; set; } = Array.Empty<Tensor<double>>();
        public Tensor<double> X { get; set; } = new(new[] { 1 });
        public Tensor<double> Y { get; set; } = new(new[] { 1 });
        public Func<Tensor<double>, Tensor<double>, double> Reward { get; set; } = (_, _) => 0;
    }
}
