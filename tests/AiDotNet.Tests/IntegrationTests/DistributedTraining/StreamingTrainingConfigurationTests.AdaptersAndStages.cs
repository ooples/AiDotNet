using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.FineTuning;
using AiDotNet.Interfaces;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.LossFunctions;
using AiDotNet.MixedPrecision;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Regularization;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DistributedTraining;

/// <summary>
/// LoRA, fine-tuning and the unconfigured regularization on the streaming path (#2554).
/// </summary>
public sealed partial class StreamingTrainingConfigurationTests
{
    private static FeedForwardNeuralNetwork<float> CreateLazyMlp(
        IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> optimizer,
        int inputWidth)
    {
        return new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(
                inputType: InputType.OneDimensional,
                taskType: NeuralNetworkTaskType.Regression,
                inputSize: inputWidth,
                outputSize: OutDim,
                layers: new List<ILayer<float>>
                {
                    new DenseLayer<float>(outputSize: HiddenDim, activationFunction: new ReLUActivation<float>()),
                    new DenseLayer<float>(outputSize: OutDim, activationFunction: new IdentityActivation<float>()),
                }),
            optimizer: optimizer,
            lossFunction: new MeanSquaredErrorLoss<float>());
    }

    private static bool AdapterTrained(LoRAAdapterBase<float> adapter)
    {
        // A fresh adapter's B matrix is zero, so a B matrix away from zero is the mark of training.
        Matrix<float> matrixB = adapter.LoRALayer.GetMatrixB();
        return Enumerable.Range(0, matrixB.Rows).Any(r => Enumerable.Range(0, matrixB.Columns).Any(c => matrixB[r, c] != 0f));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LoRA_OnStreaming_LazyTargetsBehindAnUnfittedPipeline_AreSizedForTheTransformedInput(bool oneRankBackend)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 16, seed: 471);
        const int transformedWidth = InDim / 2;
        var optimizer = CreateAdam();
        var model = CreateLazyMlp(optimizer, transformedWidth);
        Assert.True(model.HasLazyUninitializedLayers(), "The layers must still be unsized, or there is no warm-up to test.");
        var pipeline = new FirstHalfOfFeatures();

        IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(6))
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigurePreprocessing(pipeline)
            .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true));

        var backend = new InMemoryCommunicationBackend<float>(rank: 0, worldSize: 1, "lora_pipeline_" + Guid.NewGuid().ToString("N"));
        try
        {
            if (oneRankBackend)
            {
                builder = builder.ConfigureDistributedTraining(backend, DistributedStrategy.DDP);
            }

            await builder.BuildAsync();
        }
        finally
        {
            Shutdown(new[] { backend });
        }

        Assert.True(pipeline.IsFitted, "The training loop did not fit the preprocessing pipeline.");
        LoRAAdapterBase<float>[] adapters = model.Layers.OfType<LoRAAdapterBase<float>>().ToArray();
        Assert.Equal(2, adapters.Length);

        // Sized on the raw sample, the first base layer would hold InDim * HiddenDim weights and no transformed batch
        // would fit it.
        Assert.Equal(transformedWidth * HiddenDim + HiddenDim, adapters[0].BaseLayer.GetParameters().Length);
        Assert.Equal(HiddenDim * OutDim + OutDim, adapters[1].BaseLayer.GetParameters().Length);
        Assert.All(adapters, adapter => Assert.True(AdapterTrained(adapter), "An adapter's B matrix is still zero."));
        Assert.False(float.IsNaN(model.GetLastLoss()), "Training on the transformed input produced no loss.");
    }

    // A transform whose output width depends on its fit batch: it keeps the columns that vary across that batch.
    private sealed class KeepsVaryingColumns : IDataTransformer<float, Tensor<float>, Tensor<float>>
    {
        private int[] _kept = Array.Empty<int>();

        public bool IsFitted { get; private set; }

        public int[]? ColumnIndices => null;

        public bool SupportsInverseTransform => false;

        public int KeptWidth => _kept.Length;

        public void Fit(Tensor<float> data)
        {
            int rows = data.Shape.Length == 1 ? 1 : data.Shape[0];
            int width = data.Shape[data.Shape.Length - 1];
            float At(int r, int c) => data.Shape.Length == 1 ? data[c] : data[r, c];
            _kept = Enumerable.Range(0, width).Where(c => Enumerable.Range(1, rows - 1).Any(r => At(r, c) != At(0, c))).ToArray();
            IsFitted = true;
        }

        public Tensor<float> Transform(Tensor<float> data)
        {
            if (data.Shape.Length == 1)
            {
                var sample = new Tensor<float>(new[] { _kept.Length });
                for (int k = 0; k < _kept.Length; k++) sample[k] = data[_kept[k]];
                return sample;
            }

            var batch = new Tensor<float>(new[] { data.Shape[0], _kept.Length });
            for (int r = 0; r < data.Shape[0]; r++)
            {
                for (int k = 0; k < _kept.Length; k++) batch[r, k] = data[r, _kept[k]];
            }

            return batch;
        }

        public Tensor<float> FitTransform(Tensor<float> data)
        {
            Fit(data);
            return Transform(data);
        }

        public Tensor<float> InverseTransform(Tensor<float> data) => throw new NotSupportedException();

        public string[] GetFeatureNamesOut(string[]? inputFeatureNames = null) => Array.Empty<string>();
    }

    // The model declares the raw width while the pipeline halves it. Sized for the declared width, every LoRA target
    // would be wrapped with adapters no transformed batch fits, and the first training step would fail inside an
    // adapter; the build must fail before training instead, naming both widths.
    [Fact(Timeout = 120000)]
    public async Task LoRA_OnStreaming_DeclaredInputWidthDisagreeingWithThePipelineOutput_FailsTheBuildNamingBothWidths()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 16, seed: 478);
        const int transformedWidth = InDim / 2;
        var optimizer = CreateAdam();
        var model = CreateLazyMlp(optimizer, InDim);

        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(2))
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigurePreprocessing(new FirstHalfOfFeatures())
            .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true));

        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => builder.BuildAsync());
        Assert.Contains($"input width of {InDim}", error.Message);
        Assert.Contains($"{transformedWidth} wide after preprocessing", error.Message);
        Assert.Contains($"inputSize: {transformedWidth}", error.Message);
    }

    // Two ranks of 4 over 8 samples: the training loop fits the pipeline on the shared global batch of all 8, where
    // column 0 varies; the first local batch alone (samples 0-3) holds it constant. The adapters must be sized from the
    // state training fits, so the first base layer takes all InDim columns and both ranks train without a width error.
    [Fact(Timeout = 120000)]
    public async Task LoRA_OnStreaming_TwoRanks_LazyTargetsAreSizedFromTheSamePipelineFitAsTraining()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 475);
        for (int i = 0; i < inputs.Length; i++)
        {
            inputs[i][0] = i < 4 ? 0f : 1f;
        }

        string session = "lora_fit_plan_" + Guid.NewGuid().ToString("N");
        var backends = new ICommunicationBackend<float>[]
        {
            new InMemoryCommunicationBackend<float>(0, 2, session),
            new InMemoryCommunicationBackend<float>(1, 2, session),
        };
        var models = new FeedForwardNeuralNetwork<float>[2];
        var pipelines = new KeepsVaryingColumns[2];
        try
        {
            await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var optimizer = CreateAdam();
                var model = CreateLazyMlp(optimizer, InDim);
                models[rank] = model;
                pipelines[rank] = new KeepsVaryingColumns();
                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(optimizer)
                    .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(2))
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigurePreprocessing(pipelines[rank])
                    .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true))
                    .ConfigureDistributedTraining(backends[rank], DistributedStrategy.DDP)
                    .BuildAsync();
            })));
        }
        finally
        {
            Shutdown(backends);
        }

        for (int rank = 0; rank < 2; rank++)
        {
            Assert.Equal(InDim, pipelines[rank].KeptWidth);
            var first = models[rank].Layers.OfType<LoRAAdapterBase<float>>().First();
            Assert.Equal(InDim * HiddenDim + HiddenDim, first.BaseLayer.GetParameters().Length);
        }

        Assert.True(MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters()) == 0.0, "The ranks diverged.");
    }

    // A run with a lazy LoRA target behind an unfitted pipeline, checkpointed every 2 steps, is resumed from its step-2
    // checkpoint by a fresh builder (new model, new unfitted pipeline). With no configured seed, the fit seed exists only
    // in the checkpoint: the warm-up must fit on that saved plan, so the resumed run trains on the same columns and
    // the same data order and ends where the uninterrupted run ended, bit for bit.
    [Fact(Timeout = 120000)]
    public async Task LoRA_OnStreaming_LazyTargetsBehindAnUnfittedPipeline_ResumeMatchesTheUninterruptedRun()
    {
        // Column 0 is constant in every sample, so whichever shuffled batch the fit plan picks, the pipeline drops it
        // and keeps InDim - 1 columns. (With a column that varied only in some batches, the kept width depended on the
        // fit seed, which with no configured seed is random per run, so the test was nondeterministic.) The transformed
        // width still differs from the raw width, so adapters sized from the raw sample would fail every run. The model
        // declares that transformed width, as a model behind a width-changing pipeline has to.
        var (inputs, targets) = CreateDataset(sampleCount: 16, seed: 477);
        for (int i = 0; i < inputs.Length; i++)
        {
            inputs[i][0] = 1f;
        }

        string directory = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "lora_resume_" + Guid.NewGuid().ToString("N"));
        StreamingTrainingOptions<float, Tensor<float>, Tensor<float>> Options(long steps, bool resume) => new()
        {
            MaxSteps = steps,
            ResumeFromLatestCheckpoint = resume,
        };

        async Task<(FeedForwardNeuralNetwork<float> Model, KeepsVaryingColumns Pipeline)> Run(long steps, bool resume, int saveFrequency)
        {
            var optimizer = CreateAdam();
            var model = CreateLazyMlp(optimizer, InDim - 1);
            var pipeline = new KeepsVaryingColumns();
            var checkpoints = new CheckpointManager<float, Tensor<float>, Tensor<float>>(directory);
            checkpoints.ConfigureAutoCheckpointing(saveFrequency: saveFrequency, keepLast: 10, saveOnImprovement: false);
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), Options(steps, resume))
                .ConfigureGpuAcceleration(CpuOnlyConfig())
                .ConfigurePreprocessing(pipeline)
                .ConfigureCheckpointManager(checkpoints)
                .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true))
                .BuildAsync();
            return (model, pipeline);
        }

        try
        {
            var (straight, straightPipeline) = await Run(steps: 4, resume: false, saveFrequency: 2);
            Vector<float> expected = straight.GetParameters();

            // Interrupt after step 2: drop every checkpoint past it.
            var manager = new CheckpointManager<float, Tensor<float>, Tensor<float>>(directory);
            while (manager.LoadLatestCheckpoint() is { } latest
                && Convert.ToInt64(latest.Metadata[AiModelBuilder<float, Tensor<float>, Tensor<float>>.StreamingGlobalStepKey],
                    System.Globalization.CultureInfo.InvariantCulture) > 2)
            {
                manager.DeleteCheckpoint(latest.CheckpointId);
            }

            var step2 = manager.LoadLatestCheckpoint();
            Assert.NotNull(step2);
            Assert.Equal(2L, Convert.ToInt64(step2!.Metadata[AiModelBuilder<float, Tensor<float>, Tensor<float>>.StreamingGlobalStepKey],
                System.Globalization.CultureInfo.InvariantCulture));

            var (resumed, resumedPipeline) = await Run(steps: 4, resume: true, saveFrequency: 100);

            Assert.Equal(InDim - 1, straightPipeline.KeptWidth);
            Assert.Equal(straightPipeline.KeptWidth, resumedPipeline.KeptWidth);
            double diff = MaxAbsDiff(expected, resumed.GetParameters());
            Assert.True(diff == 0.0, $"The resumed run differs from the uninterrupted run by {diff:R}.");
        }
        finally
        {
            try { System.IO.Directory.Delete(directory, recursive: true); } catch (System.IO.IOException) { }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(MixedPrecisionType.FP16)]
    [InlineData(MixedPrecisionType.BF16)]
    public async Task LoRA_OnStreaming_WithMixedPrecision_TrainsTheAdaptersAndLeavesTheBaseWeightsFrozen(MixedPrecisionType precision)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 24, seed: 481);
        var optimizer = CreateAdam();
        var model = CreateMlp(optimizer);
        model.SetParameters(CreateInitialWeights(model.GetParameters().Length, seed: 482));
        ILayer<float>[] denseLayers = model.Layers.Where(layer => layer is DenseLayer<float>).ToArray();
        Vector<float>[] baseBefore = denseLayers.Select(layer => layer.GetParameters().Clone()).ToArray();
        var probeInput = new Tensor<float>(new[] { 1, InDim });
        for (int d = 0; d < InDim; d++)
        {
            probeInput[0, d] = 0.1f * (d + 1);
        }

        Vector<float> predictionBefore = model.Predict(probeInput).ToVector();

        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(9))
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureMixedPrecision(new MixedPrecisionConfig { PrecisionType = precision })
            .ConfigureLoRA(new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true))
            .BuildAsync();

        LoRAAdapterBase<float>[] adapters = model.Layers.OfType<LoRAAdapterBase<float>>().ToArray();
        Assert.Equal(2, adapters.Length);
        for (int i = 0; i < adapters.Length; i++)
        {
            Assert.Same(denseLayers[i], adapters[i].BaseLayer);
            Assert.True(AdapterTrained(adapters[i]), $"{precision}: adapter {i}'s B matrix is still zero.");

            // The FP32 masters of the frozen base are bit for bit what they were: neither the low-precision working
            // copy nor the loss scale leaked into them.
            double baseDrift = MaxAbsDiff(baseBefore[i], adapters[i].BaseLayer.GetParameters());
            Assert.True(baseDrift == 0.0, $"{precision}: base layer {i} changed by {baseDrift:R} although LoRA froze it.");
        }

        Vector<float> predictionAfter = model.Predict(probeInput).ToVector();
        Assert.True(MaxAbsDiff(predictionBefore, predictionAfter) > 1e-4, $"{precision}: the model's output did not change.");
    }

    [Theory(Timeout = 120000)]
    [InlineData(DistributedStrategy.DDP)]
    [InlineData(DistributedStrategy.ZeRO1)]
    [InlineData(DistributedStrategy.ZeRO2)]
    [InlineData(DistributedStrategy.FSDP)]
    public async Task LoRA_OnStreaming_TwoRanks_AreBitIdenticalAndMatchOneProcessAccumulatingTheSameShards(DistributedStrategy strategy)
    {
        var (inputs, targets) = CreateDataset(sampleCount: 24, seed: 491);
        const long steps = 6;
        Vector<float> Initial(int length) => CreateInitialWeights(length, seed: 492);
        var lora = new Func<DefaultLoRAConfiguration<float>>(() => new DefaultLoRAConfiguration<float>(rank: 2, alpha: 2, freezeBaseLayer: true));

        // One process, two micro-batches of 4 per update: the shards the two ranks of 4 samples each reduce.
        var referenceOptimizer = CreateAdam();
        var reference = CreateMlp(referenceOptimizer, randomSeed: 493);
        reference.SetParameters(Initial(reference.GetParameters().Length));
        Vector<float> baseInitial = reference.GetParameters().Clone();
        var referenceOptions = StepOptions(steps);
        referenceOptions.GradientAccumulationSteps = 2;
        await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(reference)
            .ConfigureOptimizer(referenceOptimizer)
            .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), referenceOptions)
            .ConfigureGpuAcceleration(CpuOnlyConfig())
            .ConfigureLoRA(lora())
            .BuildAsync();
        LoRAAdapterBase<float>[] referenceAdapters = reference.Layers.OfType<LoRAAdapterBase<float>>().ToArray();
        Assert.Equal(2, referenceAdapters.Length);
        Assert.All(referenceAdapters, adapter => Assert.True(AdapterTrained(adapter), "The one-process reference did not train its adapters."));

        string session = "lora_ranks_" + Guid.NewGuid().ToString("N");
        var backends = new ICommunicationBackend<float>[]
        {
            new InMemoryCommunicationBackend<float>(0, 2, session),
            new InMemoryCommunicationBackend<float>(1, 2, session),
        };
        try
        {
            var models = new FeedForwardNeuralNetwork<float>[2];
            await Task.WhenAll(Enumerable.Range(0, 2).Select(rank => Task.Run(async () =>
            {
                var optimizer = CreateAdam();
                var model = CreateMlp(optimizer, randomSeed: 493);
                model.SetParameters(Initial(model.GetParameters().Length));
                models[rank] = model;
                await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                    .ConfigureModel(model)
                    .ConfigureOptimizer(optimizer)
                    .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(steps))
                    .ConfigureGpuAcceleration(CpuOnlyConfig())
                    .ConfigureDistributedTraining(backends[rank], strategy)
                    .ConfigureLoRA(lora())
                    .BuildAsync();
            })));

            for (int rank = 0; rank < 2; rank++)
            {
                LoRAAdapterBase<float>[] adapters = models[rank].Layers.OfType<LoRAAdapterBase<float>>().ToArray();
                Assert.Equal(2, adapters.Length);
                Assert.All(adapters, adapter => Assert.True(adapter.IsBaseLayerFrozen));
            }

            double ranks = MaxAbsDiff(models[0].GetParameters(), models[1].GetParameters());
            Assert.True(ranks == 0.0, $"{strategy}: the ranks diverged by {ranks:R}.");
            double diff = MaxAbsDiff(reference.GetParameters(), models[0].GetParameters());
            Assert.True(diff == 0.0,
                $"{strategy}: two ranks differ from one process accumulating the same two shards by {diff:R}.");

            // The frozen base layers are where they started on every rank.
            LoRAAdapterBase<float>[] rankAdapters = models[0].Layers.OfType<LoRAAdapterBase<float>>().ToArray();
            var baseAfter = new Vector<float>(rankAdapters.SelectMany(adapter => adapter.BaseLayer.GetParameters().ToArray()).ToArray());
            Assert.True(MaxAbsDiff(baseInitial, baseAfter) == 0.0, $"{strategy}: a frozen base layer moved.");
        }
        finally
        {
            Shutdown(backends);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task FineTuning_OnStreaming_FineTunesTheStreamTrainedModel()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 16, seed: 501);
        const long steps = 5;
        var fineTuneInputs = new Tensor<float>[6];
        var fineTuneOutputs = new Tensor<float>[6];
        for (int i = 0; i < fineTuneInputs.Length; i++)
        {
            fineTuneInputs[i] = inputs[i].Reshape(new[] { 1, InDim });
            fineTuneOutputs[i] = new Tensor<float>(new[] { 1, OutDim });
            for (int o = 0; o < OutDim; o++)
            {
                // Targets the stream never showed, so fine-tuning has somewhere to move the model.
                fineTuneOutputs[i][0, o] = targets[i][o] + 1.0f;
            }
        }

        var fineTuneData = new FineTuningData<float, Tensor<float>, Tensor<float>>
        {
            Inputs = fineTuneInputs,
            Outputs = fineTuneOutputs,
        };
        SupervisedFineTuning<float, Tensor<float>, Tensor<float>> CreateFineTuner() =>
            new SupervisedFineTuning<float, Tensor<float>, Tensor<float>>(new FineTuningOptions<float>
            {
                Epochs = 2,
                BatchSize = 3,
                LearningRate = 0.01,
                LoggingSteps = 1000,
                Seed = 7,
            });

        async Task<(FeedForwardNeuralNetwork<float> Streamed, IFullModel<float, Tensor<float>, Tensor<float>> Built)> TrainAsync(bool fineTune)
        {
            var optimizer = CreateAdam();
            var model = CreateMlp(optimizer);
            model.SetParameters(CreateInitialWeights(model.GetParameters().Length, seed: 502));
            IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 4), StepOptions(steps))
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (fineTune)
            {
                builder = builder.ConfigureFineTuning(new FineTuningConfiguration<float, Tensor<float>, Tensor<float>>
                {
                    Enabled = true,
                    Implementation = CreateFineTuner(),
                    TrainingData = fineTuneData,
                });
            }

            var result = await builder.BuildAsync();
            var built = (result.OptimizationResult ?? throw new InvalidOperationException("The build returned no optimization result."))
                .BestSolution ?? throw new InvalidOperationException("The build returned no model.");
            return (model, built);
        }

        var (streamOnly, _) = await TrainAsync(fineTune: false);
        Vector<float> initial = CreateInitialWeights(streamOnly.GetParameters().Length, seed: 502);
        Assert.True(MaxAbsDiff(initial, streamOnly.GetParameters()) > 1e-3, "The stream did not train the model.");

        // What fine-tuning the stream-trained model gives, computed outside the builder.
        var expected = await CreateFineTuner().FineTuneAsync(streamOnly, fineTuneData);
        Assert.True(MaxAbsDiff(streamOnly.GetParameters(), expected.GetParameters()) > 1e-4,
            "Fine-tuning did not move the stream-trained model, so the comparison proves nothing.");

        var (_, built) = await TrainAsync(fineTune: true);
        double diff = MaxAbsDiff(expected.GetParameters(), built.GetParameters());
        Assert.True(diff == 0.0, $"The built model is not the fine-tuned stream-trained model (largest difference {diff:R}).");
    }

    [Fact(Timeout = 120000)]
    public async Task Regularization_NotConfigured_NeuralNetworkTrainsWithoutAPenaltyInMemoryAsOnTheStream()
    {
        var (inputs, targets) = CreateDataset(sampleCount: 8, seed: 511);
        const double learningRate = 0.05;
        Vector<float>? start = null;

        // regularization: null leaves ConfigureRegularization uncalled.
        async Task<Vector<float>> TrainOneStepAsync(bool streaming, IRegularization<float, Tensor<float>, Tensor<float>>? regularization)
        {
            var optimizer = CreateSgd(learningRate);
            var model = CreateMlp(optimizer);
            start = CreateInitialWeights(model.GetParameters().Length, seed: 512);
            model.SetParameters(start.Clone());
            IAiModelBuilder<float, Tensor<float>, Tensor<float>> builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureOptimizer(optimizer)
                .ConfigureGpuAcceleration(CpuOnlyConfig());
            if (streaming)
            {
                builder = builder.ConfigureDataLoader(CreateLoader(inputs, targets, batchSize: 8), StepOptions(1));
            }
            else
            {
                var x = new Tensor<float>(new[] { inputs.Length, InDim });
                var y = new Tensor<float>(new[] { inputs.Length, OutDim });
                for (int i = 0; i < inputs.Length; i++)
                {
                    for (int d = 0; d < InDim; d++) x[i, d] = inputs[i][d];
                    for (int o = 0; o < OutDim; o++) y[i, o] = targets[i][o];
                }

                builder = builder.ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y));
            }

            if (regularization is not null)
            {
                builder = builder.ConfigureRegularization(regularization);
            }

            var result = await builder.BuildAsync();
            return ((result.OptimizationResult ?? throw new InvalidOperationException("The build returned no optimization result."))
                .BestSolution ?? throw new InvalidOperationException("The build returned no model.")).GetParameters();
        }

        foreach (bool streaming in new[] { false, true })
        {
            string path = streaming ? "streaming" : "in-memory";
            Vector<float> unconfigured = await TrainOneStepAsync(streaming, regularization: null);
            Vector<float> none = await TrainOneStepAsync(streaming, new NoRegularization<float, Tensor<float>, Tensor<float>>());
            Vector<float> optionsDefault = await TrainOneStepAsync(streaming, CreateL2(0.01));
            Vector<float> w0 = start ?? throw new InvalidOperationException("The training helper did not record the starting weights.");

            Assert.True(MaxAbsDiff(w0, none) > 1e-3, $"{path}: the run did not train.");
            // The options' default L2 (strength 0.01) is large enough to see, so equality with the unpenalised run
            // below shows it was not applied.
            Assert.True(MaxAbsDiff(none, optionsDefault) > 1e-5,
                $"{path}: this step cannot tell a 0.01 L2 penalty from none.");
            double diff = MaxAbsDiff(none, unconfigured);
            Assert.True(diff == 0.0,
                $"{path}: with no ConfigureRegularization the network trained {diff:R} away from the unpenalised run.");
        }
    }
}
