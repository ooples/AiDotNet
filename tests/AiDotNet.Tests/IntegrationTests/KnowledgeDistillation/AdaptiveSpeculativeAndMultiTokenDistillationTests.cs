using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// End-to-end <see cref="AiModelBuilder{T, TInput, TOutput}"/> distillation with the TAID and speculative contrastive
/// strategies (in-memory and streaming paths) and with DeepSeek-V3 multi-token prediction heads on a token-level student.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class AdaptiveSpeculativeAndMultiTokenDistillationTests
{
    private const int InputDim = 6, Classes = 10, Rows = 16, Epochs = 3;

    private static NeuralNetwork<float> Classifier(int hidden)
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: InputDim,
            outputSize: Classes,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(hidden, activationFunction: new SiLUActivation<float>()),
                new DenseLayer<float>(Classes, activationFunction: new IdentityActivation<float>()),
            });
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>(new[] { Rows, InputDim });
        var y = new Tensor<float>(new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            for (int d = 0; d < InputDim; d++) x[r, d] = (float)(rng.NextDouble() * 2 - 1);
            y[r, r % Classes] = 1f;
        }
        return (x, y);
    }

    private static KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> Kd(
        IFullModel<float, Tensor<float>, Tensor<float>> teacher, IDistillationStrategy<float> strategy, List<float> losses)
        => new()
        {
            TeacherModel = teacher,
            Strategy = strategy,
            BatchSize = 4,
            Epochs = Epochs,
            FreezeTeacher = true,
            ValidateAfterEpoch = false,
            UseEarlyStopping = false,
            OnEpochComplete = (_, loss) => losses.Add(loss),
        };

    private static AdamWOptimizer<float, Tensor<float>, Tensor<float>> Optimizer(NeuralNetwork<float> student)
        => new(student, new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02, MaxIterations = Epochs });

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> Streaming(Tensor<float> x, Tensor<float> y)
    {
        var inputs = Enumerable.Range(0, Rows).Select(r =>
        {
            var t = new Tensor<float>(new[] { InputDim });
            for (int d = 0; d < InputDim; d++) t[d] = x[r, d];
            return t;
        }).ToArray();
        var targets = Enumerable.Range(0, Rows).Select(r =>
        {
            var t = new Tensor<float>(new[] { Classes });
            for (int c = 0; c < Classes; c++) t[c] = y[r, c];
            return t;
        }).ToArray();
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: Rows,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: 8,
            prefetchCount: 1,
            numWorkers: 1);
    }

    private static async Task<List<float>> Distill(IDistillationStrategy<float> strategy, bool streaming, NeuralNetwork<float> student)
    {
        var (x, y) = Data(3);
        var teacher = Classifier(12);
        _ = teacher.Predict(x);
        _ = student.Predict(x);
        var losses = new List<float>();
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(student))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(Kd(teacher, strategy, losses));
        if (streaming)
            _ = await builder.ConfigureDataLoader(Streaming(x, y)).BuildAsync();
        else
            _ = await builder.BuildAsync(x, y);
        return losses;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, 0)]
    [InlineData(true, 0)]
    [InlineData(false, 4)]
    [InlineData(true, 4)]
    public async Task Taid_trains_through_the_builder_and_advances_its_schedule(bool streaming, int topK)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var strategy = new TaidAdaptiveDistillationStrategy<float>(
                temperature: 1.0, initialInterpolation: 0.4, interpolationStepRate: 0.05, progressMomentum: 0.5, topK: topK);
            var student = Classifier(6);
            var before = student.GetParameters().ToArray();
            var losses = await Distill(strategy, streaming, student);

            Assert.True(strategy.CurrentInterpolation > 0.4, "the TAID schedule never advanced during training");
            Assert.InRange(strategy.CurrentInterpolation, 0.4, 1.0);
            Assert.NotEmpty(losses);
            Assert.All(losses, l => Assert.True(!(float.IsNaN(l) || float.IsInfinity(l)) && l >= -1e-5f, $"loss {l}"));
            Assert.NotEqual(before, student.GetParameters().ToArray());
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, 0)]
    [InlineData(true, 0)]
    [InlineData(false, 3)]
    [InlineData(true, 3)]
    public async Task Speculative_contrastive_trains_through_the_builder(bool streaming, int topK)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var strategy = new SpeculativeContrastiveDistillationStrategy<float>(acceptanceTopK: 3, skew: 0.1, reverseWeight: 0.5, topK: topK);
            var student = Classifier(6);
            var before = student.GetParameters().ToArray();
            var losses = await Distill(strategy, streaming, student);

            Assert.InRange(strategy.LastAcceptanceRate, 0.0, 1.0);
            Assert.NotEmpty(losses);
            Assert.All(losses, l => Assert.True(!(float.IsNaN(l) || float.IsInfinity(l)) && l >= -1e-5f, $"loss {l}"));
            Assert.NotEqual(before, student.GetParameters().ToArray());
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact(Timeout = 120000)]
    public async Task ConfigureDistillationStrategy_alone_uses_the_new_strategy()
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var (x, y) = Data(5);
            var student = Classifier(6);
            var teacher = Classifier(12);
            _ = teacher.Predict(x);
            _ = student.Predict(x);
            var strategy = new TaidAdaptiveDistillationStrategy<float>(interpolationStepRate: 0.05);
            var losses = new List<float>();
            var kd = Kd(teacher, strategy, losses);
            kd.Strategy = null;
            _ = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(student)
                .ConfigureOptimizer(Optimizer(student))
                .ConfigureCompilation(CompilationOptions.Eager)
                .ConfigureKnowledgeDistillation(kd)
                .ConfigureDistillationStrategy(strategy)
                .BuildAsync(x, y);
            Assert.True(strategy.CurrentInterpolation > 0.4);
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    // ---------------------------------------------------------------- multi-token prediction

    private const int Vocab = 11, Dim = 8, Sequence = 7, Sequences = 8;

    private static NeuralNetwork<float> TokenModel()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: Sequence,
            outputSize: Vocab,
            layers: new List<ILayer<float>>
            {
                new EmbeddingLayer<float>(Vocab, Dim),
                new DenseLayer<float>(Dim, activationFunction: new SiLUActivation<float>()),
                new DenseLayer<float>(Vocab, activationFunction: new IdentityActivation<float>()),
            });
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyLoss<float>());
    }

    private static Tensor<float> Tokens()
    {
        var rng = RandomHelper.CreateSeededRandom(11);
        var x = new Tensor<float>(new[] { Sequences, Sequence });
        for (int b = 0; b < Sequences; b++)
            for (int s = 0; s < Sequence; s++)
                x[b, s] = rng.Next(Vocab);
        return x;
    }

    private static Task<(NeuralNetwork<float> Student, Tensor<float> Prediction, int OwnParameters)> DistillWithMtp(
        int lookahead, bool discard, bool streaming)
        => DistillWithMtp(lookahead, discard, streaming, _ => { });

    private static async Task<(NeuralNetwork<float> Student, Tensor<float> Prediction, int OwnParameters)> DistillWithMtp(
        int lookahead, bool discard, bool streaming, Action<AdamWOptimizer<float, Tensor<float>, Tensor<float>>> inspectOptimizer,
        int gradientAccumulationSteps = 1)
    {
        var x = Tokens();
        var y = new Tensor<float>(new[] { Sequences, Sequence, Vocab });
        var teacher = TokenModel();
        var student = TokenModel();
        _ = teacher.Predict(x);
        _ = student.Predict(x);
        int ownParameters = student.GetParameters().Length;
        var losses = new List<float>();
        var kd = Kd(teacher, new TaidAdaptiveDistillationStrategy<float>(), losses);
        kd.BatchSize = 4;
        kd.MultiTokenLookaheadSteps = lookahead;
        kd.MultiTokenLossWeight = 0.3;
        kd.DiscardAuxiliaryHeadsOnExport = discard;

        var optimizer = Optimizer(student);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(optimizer)
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd);
        if (streaming)
        {
            var inputs = Enumerable.Range(0, Sequences).Select(b =>
            {
                var t = new Tensor<float>(new[] { Sequence });
                for (int s = 0; s < Sequence; s++) t[s] = x[b, s];
                return t;
            }).ToArray();
            var targets = Enumerable.Range(0, Sequences).Select(_ => new Tensor<float>(new[] { Sequence, Vocab })).ToArray();
            _ = await builder.ConfigureDataLoader(new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                sampleCount: Sequences,
                sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
                batchSize: 4,
                prefetchCount: 1,
                numWorkers: 1), new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    GradientAccumulationSteps = gradientAccumulationSteps,
                }).BuildAsync();
        }
        else
        {
            _ = await builder.BuildAsync(x, y);
        }

        Assert.NotEmpty(losses);
        Assert.All(losses, l => Assert.True(!(float.IsNaN(l) || float.IsInfinity(l)), $"loss {l}"));
        inspectOptimizer(optimizer);
        return (student, student.Predict(x), ownParameters);
    }

    // RMSNorm scales start at exactly one; a trained module has moved them.
    private static int ExactOnes(LayerBase<float> head) => head.GetParameters().ToArray().Count(v => v == 1f);

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Multi_token_heads_train_and_are_discarded_on_export_by_default(bool streaming)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var (student, prediction, ownParameters) = await DistillWithMtp(lookahead: 2, discard: true, streaming);
            Assert.Empty(student.AttachedAuxiliaryTrainingHeads);
            Assert.Equal(ownParameters, student.GetParameters().Length);
            Assert.Equal(new[] { Sequences, Sequence, Vocab }, prediction.Shape.ToArray());
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Multi_token_heads_are_kept_and_trained_when_requested(bool streaming)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var (student, prediction, ownParameters) = await DistillWithMtp(lookahead: 2, discard: false, streaming);
            var heads = student.AttachedAuxiliaryTrainingHeads.OfType<MultiTokenPredictionHeadLayer<float>>().ToList();
            Assert.Equal(2, heads.Count);
            Assert.Equal(ownParameters + heads.Sum(h => h.GetParameters().Length), student.GetParameters().Length);

            int untrainedOnes = ExactOnes(new MultiTokenPredictionHeadLayer<float>(Dim));
            Assert.True(untrainedOnes >= 4 * Dim, "a fresh module should start with unit RMSNorm scales");
            foreach (var head in heads)
                Assert.True(ExactOnes(head) < untrainedOnes / 2, "the multi-token head did not train");

            // Retained heads are part of the exported model: they survive serialization into a freshly constructed
            // student (which has no heads attached) and DeepCopy, with their trained values.
            var bytes = student.Serialize();
            var fresh = TokenModel();
            _ = fresh.Predict(Tokens());
            fresh.Deserialize(bytes);
            var restored = fresh.AttachedAuxiliaryTrainingHeads.OfType<MultiTokenPredictionHeadLayer<float>>().ToList();
            Assert.Equal(heads.Count, restored.Count);
            for (int i = 0; i < heads.Count; i++)
                Assert.Equal(heads[i].GetParameters().ToArray(), restored[i].GetParameters().ToArray());
            Assert.Equal(student.GetParameters().ToArray(), fresh.GetParameters().ToArray());
            Assert.Equal(prediction.ToArray(), fresh.Predict(Tokens()).ToArray());
            var copy = (NeuralNetworkBase<float>)student.DeepCopy();
            Assert.Equal(heads.Count, copy.AttachedAuxiliaryTrainingHeads.Count);
            Assert.Equal(student.GetParameters().ToArray(), copy.GetParameters().ToArray());

            // The heads never take part in the main model's inference.
            student.DetachAuxiliaryTrainingHeads();
            Assert.Equal(prediction.ToArray(), student.Predict(Tokens()).ToArray());
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact(Timeout = 120000)]
    public async Task Multi_token_heads_train_when_streaming_steps_accumulate_micro_batches()
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // Two loader batches per optimizer step: each micro-batch's forward must bind the multi-token objective to
            // that micro-batch's tokens, or the heads get no gradient.
            var (student, _, _) = await DistillWithMtp(lookahead: 2, discard: false, streaming: true, _ => { },
                gradientAccumulationSteps: 2);
            var heads = student.AttachedAuxiliaryTrainingHeads.OfType<MultiTokenPredictionHeadLayer<float>>().ToList();
            Assert.Equal(2, heads.Count);
            int untrainedOnes = ExactOnes(new MultiTokenPredictionHeadLayer<float>(Dim));
            foreach (var head in heads)
                Assert.True(ExactOnes(head) < untrainedOnes / 2, "the multi-token head did not train under accumulation");
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Kept_multi_token_heads_are_stepped_by_the_configured_optimizer(bool streaming)
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            System.Collections.Concurrent.ConcurrentDictionary<Tensor<float>, Tensor<float>>? firstMoments = null;
            var (student, _, _) = await DistillWithMtp(lookahead: 2, discard: false, streaming, optimizer =>
                firstMoments = typeof(AdamWOptimizer<float, Tensor<float>, Tensor<float>>)
                    .GetField("_tapeM", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
                    ?.GetValue(optimizer) as System.Collections.Concurrent.ConcurrentDictionary<Tensor<float>, Tensor<float>>);

            Assert.NotNull(firstMoments);
            var heads = student.AttachedAuxiliaryTrainingHeads.OfType<MultiTokenPredictionHeadLayer<float>>().ToList();
            Assert.Equal(2, heads.Count);
            var headTensors = heads
                .SelectMany(h => h.GetSubLayers())
                .OfType<LayerBase<float>>()
                .SelectMany(sub => sub.GetTrainableParameters())
                .Where(t => t.Length > 0)
                .ToList();
            Assert.NotEmpty(headTensors);

            // AdamW keeps a first moment for every head tensor, so the heads took AdamW steps rather than plain SGD.
            foreach (var tensor in headTensors)
            {
                Assert.True(firstMoments is not null && firstMoments.ContainsKey(tensor), "a kept head tensor has no AdamW state");
            }
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact]
    public void Multi_token_loss_reuses_the_students_own_forward_instead_of_recomputing_the_trunk()
    {
        // Recomputing the trunk would run stateful layers (batch-norm running statistics, routing biases) twice per
        // step; the objective must read h^0 and the embedding output from the step's own forward.
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var student = TokenModel();
            var x = Tokens();
            _ = student.Predict(x);
            var objective = MultiTokenPredictionObjective<float>.Attach(student, depth: 2, weight: 0.3);
            try
            {
                objective.BeginStep(x, null);
                var prediction = student.Predict(x);
                var loss = objective.ComputeTapeLoss(prediction);
                Assert.NotNull(loss);
                Assert.Equal(1, objective.TrunkReuseCount);
                Assert.Equal(0, objective.TrunkRecomputeCount);
            }
            finally
            {
                objective.Finish(discard: true);
            }
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    private static IAiModelBuilder<float, Tensor<float>, Tensor<float>> MtpBuilder(
        NeuralNetwork<float> student, KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> kd)
        => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(Optimizer(student))
            .ConfigureCompilation(CompilationOptions.Eager)
            .ConfigureKnowledgeDistillation(kd);

    private static StreamingDataLoader<float, Tensor<float>, Tensor<float>> TokenStream(Tensor<float> x)
    {
        var inputs = Enumerable.Range(0, Sequences).Select(b =>
        {
            var t = new Tensor<float>(new[] { Sequence });
            for (int s = 0; s < Sequence; s++) t[s] = x[b, s];
            return t;
        }).ToArray();
        var targets = Enumerable.Range(0, Sequences).Select(_ => new Tensor<float>(new[] { Sequence, Vocab })).ToArray();
        return new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            sampleCount: Sequences,
            sampleReader: (idx, ct) => Task.FromResult((inputs[idx], targets[idx])),
            batchSize: 4,
            prefetchCount: 1,
            numWorkers: 1);
    }

    /// <summary>
    /// A feature pair that cannot be parsed refuses the build before the multi-token heads are attached: the caller's
    /// student is left without heads or forward taps.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_refused_feature_pair_leaves_no_multi_token_heads_on_the_student(bool streaming)
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Tokens();
            var teacher = TokenModel();
            var student = TokenModel();
            _ = teacher.Predict(x);
            _ = student.Predict(x);
            var kd = Kd(teacher, new TaidAdaptiveDistillationStrategy<float>(), new List<float>());
            kd.MultiTokenLookaheadSteps = 2;
            kd.FeatureLayerPairs = new Vector<string>(new[] { "no separator" });
            var builder = MtpBuilder(student, kd);
            await Assert.ThrowsAnyAsync<ArgumentException>(() => streaming
                ? builder.ConfigureDataLoader(TokenStream(x)).BuildAsync()
                : builder.BuildAsync(x, new Tensor<float>(new[] { Sequences, Sequence, Vocab })));
            Assert.Empty(student.AttachedAuxiliaryTrainingHeads);
            Assert.All(student.Layers.OfType<LayerBase<float>>(), layer => Assert.Null(layer.ForwardTap));
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    /// <summary>
    /// Feature matching of the output head beside multi-token prediction: the heads call the student's output head
    /// again (on the shifted positions) while their term is computed, and those calls must not be taken for the main
    /// forward's output-head feature, whose size is the teacher's.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task Output_head_features_come_from_the_main_forward_beside_multi_token_heads()
    {
        await Task.Yield();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var x = Tokens();
            var teacher = TokenModel();
            var student = TokenModel();
            _ = teacher.Predict(x);
            _ = student.Predict(x);
            var losses = new List<float>();
            var kd = Kd(teacher, new TaidAdaptiveDistillationStrategy<float>(), losses);
            kd.MultiTokenLookaheadSteps = 1;
            kd.FeatureLayerPairs = new Vector<string>(new[] { "Layer_2_DenseLayer`1:Layer_2_DenseLayer`1" });
            kd.FeatureWeight = 0.5;
            _ = await MtpBuilder(student, kd).BuildAsync(x, new Tensor<float>(new[] { Sequences, Sequence, Vocab }));
            Assert.NotEmpty(losses);
            Assert.All(losses, l => Assert.True(!(float.IsNaN(l) || float.IsInfinity(l)), $"loss {l}"));
        }
        finally { AiDotNetEngine.Current = previous; }
    }

    [Fact]
    public void Options_validate_the_multi_token_settings()
    {
        var kd = new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>> { ValidateAfterEpoch = false };
        Assert.Equal(0, kd.MultiTokenLookaheadSteps);
        Assert.Equal(0.3, kd.MultiTokenLossWeight);
        Assert.True(kd.DiscardAuxiliaryHeadsOnExport);
        kd.Validate();
        kd.MultiTokenLookaheadSteps = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => kd.Validate());
        kd.MultiTokenLookaheadSteps = 1;
        kd.MultiTokenLossWeight = double.NaN;
        Assert.Throws<ArgumentOutOfRangeException>(() => kd.Validate());
    }
}
