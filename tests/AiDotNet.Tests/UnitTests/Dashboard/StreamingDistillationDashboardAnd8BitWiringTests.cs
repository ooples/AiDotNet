using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.CheckpointManagement;
using AiDotNet.Dashboard.Dashboard;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Dashboard;

public partial class StreamingDistillationDashboardAnd8BitWiringTests
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(20) };

    private static async Task<JToken> GetJson(string url)
    {
        using var response = await Http.GetAsync(url);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        return JToken.Parse(await response.Content.ReadAsStringAsync());
    }

    private sealed partial class SimpleClassifierNetwork : SequentialVectorModelLayoutBase<float>
    {
        private readonly int _inputDim;
        private readonly int _hiddenDim;
        private readonly int _numClasses;
        private readonly int _seed;

        public SimpleClassifierNetwork(int inputDim, int hiddenDim, int numClasses, int seed)
            : base(
                new NeuralNetworkArchitecture<float>(
                    InputType.OneDimensional,
                    NeuralNetworkTaskType.MultiClassClassification,
                    inputSize: inputDim,
                    outputSize: numClasses),
                new CrossEntropyWithLogitsLoss<float>())
        {
            _inputDim = inputDim;
            _hiddenDim = hiddenDim;
            _numClasses = numClasses;
            _seed = seed;
            var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
            var l1 = new DenseLayer<float>(hiddenDim, (IActivationFunction<float>)new AiDotNet.ActivationFunctions.ReLUActivation<float>());
            var l2 = new DenseLayer<float>(numClasses, (IActivationFunction<float>)new AiDotNet.ActivationFunctions.IdentityActivation<float>());
            Layers.Add(l1);
            Layers.Add(l2);
            _ = Predict(new Tensor<float>(new[] { 1, _inputDim }));
            InitDenseDeterministically(l1, rng);
            InitDenseDeterministically(l2, rng);
        }

        private static void InitDenseDeterministically(DenseLayer<float> layer, Random rng)
        {
            var p = layer.GetParameters();
            for (int i = 0; i < p.Length; i++)
                p[i] = (float)((rng.NextDouble() - 0.5) * 0.25);
            layer.SetParameters(p);
        }

        public override bool SupportsTraining => true;
        protected override void InitializeLayers() { }
        public override ModelMetadata<float> GetModelMetadata() => new() { AdditionalInfo = { ["Classes"] = _numClasses } };
    }

    // Deliberately does NOT implement ITokenEmbedding<float> so Test 3 verifies that
    // OptimizerBase.IsEmbeddingBasedModel detects NeuralNetworkTaskType.TextGeneration directly.
#pragma warning disable AIDN052
    [TensorLayout(TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
    [AutoParameters]
    private sealed partial class CustomTokenLookupLayer : LayerBase<float>, IShapeContract
    {
        [TrainableParameter(Role = AiDotNet.Tensors.Engines.PersistentTensorRole.Weights, Shape = "_vocabSize, _embedDim")]
        private Tensor<float> _table;
        private readonly int _vocabSize;
        private readonly int _embedDim;

        public int LastObservedSeqLen { get; private set; }

        public CustomTokenLookupLayer(int vocabSize, int embedDim)
            : base(new[] { 1 }, new[] { embedDim })
        {
            _vocabSize = vocabSize;
            _embedDim = embedDim;
            var init = new float[vocabSize * embedDim];
            for (int i = 0; i < init.Length; i++)
                init[i] = ((i * 17 + 3) % 29 - 14) * 0.02f;
            _table = new Tensor<float>(new[] { vocabSize, embedDim }, new Vector<float>(init));
            RegisterTrainableParameter(_table, AiDotNet.Tensors.Engines.PersistentTensorRole.Weights);
        }

        public override bool SupportsTraining => true;

        public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
        {
            1 => new[]
            {
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_embedDim)),
            },
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(_embedDim)),
            },
            _ => null,
        };

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            LastObservedSeqLen = input.Rank >= 2 ? input.Shape[1] : input.Shape[0];

            Tensor<float> gathered;
            if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
            {
                gathered = Engine.TensorEmbeddingLookupFromFloatIndices(_table, input);
            }
            else
            {
                int totalTokens = input.Length;
                Tensor<int> flatIndices;
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<float>())
                {
                    var integerInput = Engine.TensorTrunc(input);
                    flatIndices = Engine.Reshape(integerInput, new[] { totalTokens }).Cast<int>();
                }
                gathered = Engine.TensorEmbeddingLookup<float, int>(_table, flatIndices);
            }

            if (input.Rank == 2)
                return Engine.Reshape(gathered, new[] { input.Shape[0], input.Shape[1], _embedDim });
            return Engine.Reshape(gathered, new[] { input.Shape[0], _embedDim });
        }

        public override void ResetState() { }
    }

    [TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
        BatchOptional = true, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Classes,
        BatchOptional = true, Direction = TensorLayoutDirection.Output)]
    [AutoParameters]
    private sealed partial class CustomProjectionHeadLayer : LayerBase<float>, IShapeContract
    {
        [TrainableParameter(Role = AiDotNet.Tensors.Engines.PersistentTensorRole.Weights, Shape = "_embedDim, _vocabSize")]
        private Tensor<float> _proj;
        private readonly int _embedDim;
        private readonly int _vocabSize;

        public CustomProjectionHeadLayer(int embedDim, int vocabSize)
            : base(new[] { embedDim }, new[] { vocabSize })
        {
            _embedDim = embedDim;
            _vocabSize = vocabSize;
            var init = new float[embedDim * vocabSize];
            for (int i = 0; i < init.Length; i++)
                init[i] = ((i * 13 + 7) % 23 - 11) * 0.02f;
            _proj = new Tensor<float>(new[] { embedDim, vocabSize }, new Vector<float>(init));
            RegisterTrainableParameter(_proj, AiDotNet.Tensors.Engines.PersistentTensorRole.Weights);
        }

        public override bool SupportsTraining => true;

        public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank switch
        {
            2 => new[]
            {
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(_vocabSize)),
            },
            3 => new[]
            {
                new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
                new OutputAxisContract(TensorAxis.Time, AxisRelation.Same(TensorAxis.Time)),
                new OutputAxisContract(TensorAxis.Classes, AxisRelation.Fixed(_vocabSize)),
            },
            _ => null,
        };

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
        {
            if (input.Rank == 3)
            {
                int b = input.Shape[0];
                int s = input.Shape[1];
                var twoD = Engine.Reshape(input, new[] { b * s, _embedDim });
                var logits2D = Engine.TensorMatMul(twoD, _proj);
                return Engine.Reshape(logits2D, new[] { b, s, _vocabSize });
            }

            return Engine.TensorMatMul(input, _proj);
        }

        public override void ResetState() { }
    }
#pragma warning restore AIDN052

    private sealed partial class CustomTokenTextGenerationNetwork : TokenLanguageModelLayoutBase<float>
    {
        private readonly int _seqLen;
        private readonly int _vocabSize;
        private readonly int _embedDim;

        public CustomTokenLookupLayer LookupLayer { get; }

        public CustomTokenTextGenerationNetwork(int seqLen, int vocabSize, int embedDim)
            : base(
                new NeuralNetworkArchitecture<float>(
                    InputType.OneDimensional,
                    NeuralNetworkTaskType.TextGeneration,
                    inputSize: seqLen,
                    outputSize: vocabSize),
                new CrossEntropyWithLogitsLoss<float>())
        {
            _seqLen = seqLen;
            _vocabSize = vocabSize;
            _embedDim = embedDim;
            LookupLayer = new CustomTokenLookupLayer(vocabSize, embedDim);
            Layers.Add(LookupLayer);
            Layers.Add(new CustomProjectionHeadLayer(embedDim, vocabSize));
        }

        public override bool SupportsTraining => true;
        protected override void InitializeLayers() { }
        public override ModelMetadata<float> GetModelMetadata() => new() { AdditionalInfo = { ["SeqLen"] = _seqLen } };
    }

    [Fact(Timeout = 60000)]
    public async Task StreamingKnowledgeDistillation_LogsStepComponentMetricsAndBoundsEpochCount()
    {
        const int inputDim = 6;
        const int numClasses = 5;
        const int totalSamples = 8;

        var teacher = new SimpleClassifierNetwork(inputDim, 8, numClasses, seed: 11);
        var student = new SimpleClassifierNetwork(inputDim, 6, numClasses, seed: 22);

        var samplesX = new Tensor<float>[totalSamples];
        var samplesY = new Tensor<float>[totalSamples];
        for (int i = 0; i < totalSamples; i++)
        {
            var x = new Tensor<float>(new[] { inputDim });
            for (int d = 0; d < inputDim; d++)
                x[d] = ((i + 1) * (d + 2) % 9 - 4) * 0.15f;
            var y = new Tensor<float>(new[] { numClasses });
            y[i % numClasses] = 1.0f;
            samplesX[i] = x;
            samplesY[i] = y;
        }

        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            totalSamples,
            (idx, _) => Task.FromResult((samplesX[idx], samplesY[idx])),
            batchSize: 4);

        var opt = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(
            student,
            new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 10_000_000,
                BatchSize = 4,
            });

        int kdEpochCallbacks = 0;
        using var dashboard = new TrainingMonitorDashboard<float>("streaming-kd-test")
        {
            ShowCurves = false,
            ShowResources = false,
            UseColors = false,
        };
        string baseUrl = dashboard.StartWebServer(0, "127.0.0.1").TrimEnd('/');

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(opt)
            .ConfigureDataLoader(loader)
            .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
            {
                TeacherModel = teacher,
                Temperature = 2.0,
                Alpha = 0.4,
                BatchSize = 4,
                OnEpochComplete = (_, _) => kdEpochCallbacks++,
            })
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
            {
                Seed = 123,
                MaxSteps = 2,
                MonitorEveryNSteps = 1,
            })
            .ConfigureTrainingMonitor(dashboard)
            .BuildAsync();

        Assert.Equal(1, kdEpochCallbacks);

        var sessions = (JArray)await GetJson(baseUrl + "/api/sessions");
        Assert.Single(sessions);
        var sess = sessions[0];
        string sessionId = sess["id"]?.Value<string>() ?? string.Empty;
        Assert.False(string.IsNullOrEmpty(sessionId));
        Assert.Equal(1, sess["totalEpochs"]?.Value<int>());
        Assert.Equal(2, sess["totalSteps"]?.Value<int>());

        var metricsPayload = await GetJson(baseUrl + "/api/metrics?session=" + Uri.EscapeDataString(sessionId));
        var series = metricsPayload["metrics"] as JObject;
        Assert.NotNull(series);
        if (series is null)
            return;
        Assert.True(series.ContainsKey("train_kd_soft_kl"), "Expected train_kd_soft_kl in streaming dashboard metrics.");
        Assert.True(series.ContainsKey("train_kd_hard_ce"), "Expected train_kd_hard_ce in streaming dashboard metrics.");
        Assert.True(series.ContainsKey("train_kd_teacher_entropy"), "Expected train_kd_teacher_entropy in streaming dashboard metrics.");
        Assert.True(series.ContainsKey("train_kd_top1_agreement"), "Expected train_kd_top1_agreement in streaming dashboard metrics.");
    }

    [Fact(Timeout = 60000)]
    public async Task TrainingMonitorDashboard_EndSessionClearsProgressBarsAndSupportsStepOnlySessions()
    {
        using var dashboard = new TrainingMonitorDashboard<float>("multi-session-test")
        {
            ShowCurves = false,
            ShowResources = false,
            UseColors = false,
        };
        string baseUrl = dashboard.StartWebServer(0, "127.0.0.1").TrimEnd('/');

        string s1 = dashboard.StartSession("epoch-run");
        dashboard.UpdateProgress(s1, currentStep: 10, totalSteps: 1000, currentEpoch: 1, totalEpochs: 100);
        dashboard.EndSession(s1);

        string s2 = dashboard.StartSession("step-only-run");
        for (int step = 1; step <= 6; step++)
        {
            dashboard.LogMetric(s2, "train_loss", 5.0f - 0.1f * step, step);
            dashboard.UpdateProgress(s2, currentStep: step, totalSteps: 6, currentEpoch: 0, totalEpochs: 0);
        }
        dashboard.EndSession(s2);

        var sessions = (JArray)await GetJson(baseUrl + "/api/sessions");
        var second = sessions.FirstOrDefault(tok => tok["name"]?.Value<string>() == "step-only-run");
        Assert.NotNull(second);
        if (second is null)
            return;
        Assert.Equal(0, second["totalEpochs"]?.Value<int>());
        Assert.Equal(0, second["currentEpoch"]?.Value<int>());
        Assert.Equal(6, second["totalSteps"]?.Value<int>());
        Assert.Equal(6, second["currentStep"]?.Value<int>());
    }

    [Fact(Timeout = 60000)]
    public async Task Adam8BitOptimizer_TextGenerationCustomTokenNetwork_InMemoryBuildAsyncSkipsFeatureSelectionAndDefersFlatState()
    {
        const int numSamples = 8;
        const int batchSize = 2;
        const int seqLen = 6;
        const int vocabSize = 24;
        const int embedDim = 16;

        var model = new CustomTokenTextGenerationNetwork(seqLen, vocabSize, embedDim);
        var beforeParams = model.GetParameters().ToArray();

        var opt = new Adam8BitOptimizer<float, Tensor<float>, Tensor<float>>(
            model,
            new Adam8BitOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 1e-2,
                MaxIterations = 2,
                BatchSize = batchSize,
                Min8BitSize = 32,
                BlockSize = 32,
            });

        var x = new Tensor<float>(new[] { numSamples, seqLen });
        var y = new Tensor<float>(new[] { numSamples, seqLen, vocabSize });
        for (int b = 0; b < numSamples; b++)
        {
            for (int t = 0; t < seqLen; t++)
            {
                int tok = (b * 5 + t * 3 + 1) % vocabSize;
                int nextTok = (tok + 1) % vocabSize;
                x[b, t] = tok;
                y[b, t, nextTok] = 1.0f;
            }
        }

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(opt)
            .BuildAsync(x, y);

        Assert.NotNull(result);
        Assert.Equal(seqLen, model.LookupLayer.LastObservedSeqLen);

        var afterParams = model.GetParameters().ToArray();
        double maxDelta = 0.0;
        for (int i = 0; i < beforeParams.Length; i++)
            maxDelta = Math.Max(maxDelta, Math.Abs(afterParams[i] - beforeParams[i]));
        Assert.True(maxDelta > 1e-5, $"Expected parameters to update under Adam8BitOptimizer; maxDelta={maxDelta:E3}");

        var memStats = opt.GetMemoryUsage();
        long expectedStandardAdamBytes = 2L * model.ParameterCount * sizeof(float);
        Assert.Equal(expectedStandardAdamBytes, memStats["StandardAdamBytes"]);
    }

    private sealed class RecordingMonitor : AiDotNet.TrainingMonitoring.TrainingMonitor<float>
    {
        public int Started;
        public int Ended;
        public readonly List<(int CurrentStep, int TotalSteps, int CurrentEpoch, int TotalEpochs)> ProgressHistory = new();

        public override string StartSession(string sessionName, Dictionary<string, object>? metadata = null)
        {
            Started++;
            return base.StartSession(sessionName, metadata);
        }

        public override void EndSession(string sessionId)
        {
            Ended++;
            base.EndSession(sessionId);
        }

        public override void UpdateProgress(string sessionId, int currentStep, int totalSteps, int currentEpoch, int totalEpochs)
        {
            ProgressHistory.Add((currentStep, totalSteps, currentEpoch, totalEpochs));
            base.UpdateProgress(sessionId, currentStep, totalSteps, currentEpoch, totalEpochs);
        }
    }

    private sealed class RecordingCallback : ITrainingCallback<float>
    {
        public int BeginCalls;
        public int EndCalls;
        public readonly List<(int Epoch, int TotalEpochs)> EpochHistory = new();

        public void OnTrainBegin(TrainingProgress<float> progress) => BeginCalls++;

        public bool OnEpochEnd(TrainingProgress<float> progress)
        {
            EpochHistory.Add((progress.Epoch, progress.TotalEpochs));
            return true;
        }

        public void OnTrainEnd(TrainingProgress<float> progress) => EndCalls++;
    }

    private sealed class ThrowingBeginCallback : ITrainingCallback<float>
    {
        public int EndCalls;

        public void OnTrainBegin(TrainingProgress<float> progress) => throw new InvalidOperationException("begin failed");
        public bool OnEpochEnd(TrainingProgress<float> progress) => true;
        public void OnTrainEnd(TrainingProgress<float> progress) => EndCalls++;
    }

    [Fact(Timeout = 60000)]
    public async Task StreamingDistillationSetupFailure_ClosesMonitorSessionWithoutOrphanOnTrainEnd()
    {
        const int inputDim = 6, numClasses = 5, totalSamples = 8;
        var student = new SimpleClassifierNetwork(inputDim, 6, numClasses, seed: 22);
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            totalSamples,
            (idx, _) =>
            {
                var x = new Tensor<float>(new[] { inputDim });
                var y = new Tensor<float>(new[] { numClasses });
                y[idx % numClasses] = 1.0f;
                return Task.FromResult((x, y));
            },
            batchSize: 4);
        var monitor = new RecordingMonitor();
        var callback = new RecordingCallback();

        await Assert.ThrowsAnyAsync<Exception>(() => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureDataLoader(loader)
            .ConfigureDistillationStrategy(new AiDotNet.KnowledgeDistillation.DistillationLoss<float>(temperature: 2.0, alpha: 0.5))
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1, MaxSteps = 2 })
            .ConfigureTrainingMonitor(monitor)
            .ConfigureTrainingCallback(callback)
            .BuildAsync());

        Assert.Equal(1, monitor.Started);
        Assert.Equal(1, monitor.Ended);
        Assert.Equal(0, callback.BeginCalls);
        Assert.Equal(0, callback.EndCalls);
    }

    [Fact(Timeout = 60000)]
    public async Task StreamingCallbackBeginFailure_ClosesMonitorSessionWithoutOrphanOnTrainEnd()
    {
        const int inputDim = 6, numClasses = 5, totalSamples = 8;
        var student = new SimpleClassifierNetwork(inputDim, 6, numClasses, seed: 22);
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            totalSamples,
            (idx, _) =>
            {
                var x = new Tensor<float>(new[] { inputDim });
                var y = new Tensor<float>(new[] { numClasses });
                y[idx % numClasses] = 1.0f;
                return Task.FromResult((x, y));
            },
            batchSize: 4);
        var monitor = new RecordingMonitor();
        var throwingCallback = new ThrowingBeginCallback();

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() => new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(student)
            .ConfigureDataLoader(loader)
            .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { Seed = 1, MaxSteps = 2 })
            .ConfigureTrainingMonitor(monitor)
            .ConfigureTrainingCallback(throwingCallback)
            .BuildAsync());

        Assert.Equal("begin failed", ex.Message);
        Assert.Equal(1, monitor.Started);
        Assert.Equal(1, monitor.Ended);
        Assert.Equal(0, throwingCallback.EndCalls);
    }

    private static int ResolveMonitorEpochs(int epochs, long maxSteps, int startEpoch, long consumed, long startStep)
    {
        var loader = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
            8, (_, _) => Task.FromResult((new Tensor<float>(new[] { 1 }), new Tensor<float>(new[] { 1 }))), batchSize: 4);
        var method = typeof(AiModelBuilder<float, Tensor<float>, Tensor<float>>).GetMethod(
            "ResolveStreamingMonitorEpochCount",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)
            ?? throw new InvalidOperationException("ResolveStreamingMonitorEpochCount not found.");
        var options = new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> { MaxSteps = maxSteps };
        object? result = method.Invoke(null, new object?[] { loader, false, 1, epochs, options, startEpoch, consumed, startStep });
        return Assert.IsType<int>(result);
    }

    [Theory]
    // Fresh runs: ceil(MaxSteps / steps-per-epoch), capped at configured epochs (8 samples, BatchSize 4 -> 2 steps/epoch).
    [InlineData(100, 7L, 0, 0L, 0L, 4)]
    [InlineData(100, 1L, 0, 0L, 0L, 1)]
    [InlineData(3, 70L, 0, 0L, 0L, 3)]
    // Resumed at the end of epoch 4 with 5 of 7 steps taken: epoch 4 has 0 samples left, epoch 5 takes the remaining 2 steps.
    [InlineData(100, 7L, 4, 8L, 5L, 6)]
    // Resumed halfway through epoch 2 with 5 of 7 steps taken: epoch 2 takes 1 step, epoch 3 takes the final step.
    [InlineData(100, 7L, 2, 4L, 5L, 4)]
    // Overflow guard: MaxSteps = long.MaxValue must never wrap to negative or return < configured epochs.
    [InlineData(100, long.MaxValue, 4, 8L, 5L, 100)]
    [InlineData(100, long.MaxValue, 0, 0L, 0L, 100)]
    public void MonitorEpochCount_CountsFromRestoredCursorAndGuardsMaxValueOverflow(
        int epochs,
        long maxSteps,
        int startEpoch,
        long consumed,
        long startStep,
        int expected)
    {
        Assert.Equal(expected, ResolveMonitorEpochs(epochs, maxSteps, startEpoch, consumed, startStep));
    }

    [Fact(Timeout = 60000)]
    public async Task StreamingCheckpointResumeWithChangedBatchSize_ReportsBoundedEpochsAndSteps()
    {
        const int inputDim = 4, totalSamples = 8, seed = 4242;
        string ckptDir = Path.Combine(Path.GetTempPath(), "aidotnet-stream-resume-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(ckptDir);
        try
        {
            var samplesX = new Tensor<float>[totalSamples];
            var samplesY = new Tensor<float>[totalSamples];
            for (int i = 0; i < totalSamples; i++)
            {
                var x = new Tensor<float>(new[] { inputDim });
                for (int d = 0; d < inputDim; d++)
                    x[d] = (i + 1) * 0.1f + d * 0.05f;
                var y = new Tensor<float>(new[] { 1 });
                y[0] = i * 0.2f;
                samplesX[i] = x;
                samplesY[i] = y;
            }

            static FeedForwardNeuralNetwork<float> BuildMlp(AdamOptimizer<float, Tensor<float>, Tensor<float>> opt)
            {
                var layers = new List<ILayer<float>>
                {
                    new InputLayer<float>(inputDim),
                    new DenseLayer<float>(6, activationFunction: new AiDotNet.ActivationFunctions.ReLUActivation<float>()),
                    new DenseLayer<float>(1, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<float>()),
                };
                var arch = new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional,
                    taskType: NeuralNetworkTaskType.Regression,
                    inputSize: inputDim,
                    outputSize: 1,
                    layers: layers);
                return new FeedForwardNeuralNetwork<float>(arch, optimizer: opt, lossFunction: new MeanSquaredErrorLoss<float>());
            }

            // Phase 1: BatchSize = 1 (8 steps in epoch 0) -> completes epoch 0 at globalStep = 8, samplesInEpoch = 8.
            var opt1 = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
                null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = 1e-2,
                    MaxIterations = 100,
                    BatchSize = 1,
                });
            var model1 = BuildMlp(opt1);
            var ckpt1 = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
            ckpt1.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 2, saveOnImprovement: false);
            var loader1 = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                totalSamples, (idx, _) => Task.FromResult((samplesX[idx], samplesY[idx])), batchSize: 1);

            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model1)
                .ConfigureOptimizer(opt1)
                .ConfigureDataLoader(loader1)
                .ConfigureCheckpointManager(ckpt1)
                .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = seed,
                    MaxSteps = 8,
                })
                .BuildAsync();

            // Phase 2: Resume with BatchSize = 4 (2 steps/epoch) and MaxSteps = 10 (2 remaining steps in epoch 1).
            var opt2 = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
                null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = 1e-2,
                    MaxIterations = 100,
                    BatchSize = 4,
                });
            var model2 = BuildMlp(opt2);
            var ckpt2 = new CheckpointManager<float, Tensor<float>, Tensor<float>>(ckptDir);
            ckpt2.ConfigureAutoCheckpointing(saveFrequency: 100, keepLast: 2, saveOnImprovement: false);
            var loader2 = new StreamingDataLoader<float, Tensor<float>, Tensor<float>>(
                totalSamples, (idx, _) => Task.FromResult((samplesX[idx], samplesY[idx])), batchSize: 4);
            var monitor = new RecordingMonitor();
            var callback = new RecordingCallback();

            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model2)
                .ConfigureOptimizer(opt2)
                .ConfigureDataLoader(loader2)
                .ConfigureCheckpointManager(ckpt2)
                .ConfigureTrainingMonitor(monitor)
                .ConfigureTrainingCallback(callback)
                .ConfigureStreamingTraining(new StreamingTrainingOptions<float, Tensor<float>, Tensor<float>>
                {
                    Seed = seed,
                    MaxSteps = 10,
                    MonitorEveryNSteps = 1,
                    ResumeFromLatestCheckpoint = true,
                })
                .BuildAsync();

            // Epoch 0 was skipped (all 8 samples already consumed); epoch 1 (1-based epoch 2) trained steps 9 and 10.
            var epochEntry = Assert.Single(callback.EpochHistory);
            Assert.Equal(1, epochEntry.Epoch);
            Assert.Equal(2, epochEntry.TotalEpochs);
            Assert.NotEmpty(monitor.ProgressHistory);
            Assert.All(monitor.ProgressHistory, p =>
            {
                Assert.True(p.CurrentEpoch <= p.TotalEpochs, $"CurrentEpoch {p.CurrentEpoch} exceeded TotalEpochs {p.TotalEpochs}.");
                Assert.True(p.CurrentStep <= p.TotalSteps, $"CurrentStep {p.CurrentStep} exceeded TotalSteps {p.TotalSteps}.");
                Assert.Equal(2, p.TotalEpochs);
                Assert.Equal(10, p.TotalSteps);
            });
        }
        finally
        {
            if (Directory.Exists(ckptDir))
                Directory.Delete(ckptDir, recursive: true);
        }
    }
}
