using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.UncertaintyQuantification.BayesianNeuralNetworks;
using AiDotNet.UncertaintyQuantification.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.UncertaintyQuantification;

/// <summary>
/// Review findings on the Monte Carlo networks (#2846): the encoder boundary over the architecture's own dropout
/// layers, the Bayesian encoder split after a mode change, a rejected EncoderLayerCount, and MC dropout's draw counter.
/// </summary>
public class UncertaintyNetworkReviewTests
{
    private static Tensor<double> Input()
    {
        var input = new Tensor<double>(new[] { 3, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i % 7) - 0.3;
        return input;
    }

    private static NeuralNetworkArchitecture<double> Architecture(List<ILayer<double>> layers) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2, layers: layers);

    [Fact]
    public void McDropout_EncoderBoundary_KeepsTheArchitecturesOwnEncoderDropoutDeterministic()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>?)null),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new MCDropoutLayer<double>(0.5, randomSeed: 3),
            new DenseLayer<double>(2, (IActivationFunction<double>?)null),
        };
        var model = new MCDropoutNeuralNetwork<double>(Architecture(layers),
            new MCDropoutNeuralNetworkOptions { EncoderLayerCount = 3, NumSamples = 8, Seed = 1 });

        // The only dropout layer sits inside the encoder, so every sample is the same pass.
        var result = model.PredictWithUncertainty(Input());
        Assert.All(result.Variance!.ToArray(), v => Assert.Equal(0.0, v, 12));
    }

    [Fact]
    public void McDropout_Answers_DoNotDependOnTheOrderOfTheRows()
    {
        var model = new MCDropoutNeuralNetwork<double>(McAllocationArchitecture(),
            new MCDropoutNeuralNetworkOptions { NumSamples = 8, Seed = 1 });
        var input = Input();
        var turned = new Tensor<double>(new[] { 3, 4 });
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++) turned[r * 4 + c] = input[(2 - r) * 4 + c];

        var answers = model.Predict(input).ToArray();
        var again = model.Predict(turned).ToArray();
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 2; c++) Assert.Equal(answers[r * 2 + c], again[(2 - r) * 2 + c], 10);
    }

    [Fact]
    public void Bayesian_RejectedEncoderLayerCount_LeavesTheArchitectureFreeForACorrectedModel()
    {
        var layers = new List<ILayer<double>>
        {
            new BayesianDenseLayer<double>(4, 8, randomSeed: 1),
            new BayesianDenseLayer<double>(8, 2, randomSeed: 2),
        };
        var architecture = Architecture(layers);

        Assert.Throws<ArgumentOutOfRangeException>(() => new BayesianNeuralNetwork<double>(architecture,
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 3 }));
        var corrected = new BayesianNeuralNetwork<double>(architecture,
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 1, NumSamples = 4, Seed = 1 });
        Assert.Equal(2, corrected.Layers.Count);
    }

    [Fact]
    public void Bayesian_EncoderSplit_IsReappliedToLayersInstalledLater()
    {
        var model = new BayesianNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2),
            new BayesianNeuralNetworkOptions { EncoderLayerCount = 1, NumSamples = 4, Seed = 1 });
        var encoder = Assert.IsType<BayesianDenseLayer<double>>(model.Layers[0]);
        encoder.UsePosteriorMeanOnly = false; // as a freshly restored layer would be

        model.SetTrainingMode(false);

        Assert.True(encoder.UsePosteriorMeanOnly);
        Assert.All(model.Layers.Skip(1).OfType<BayesianDenseLayer<double>>(), l => Assert.False(l.UsePosteriorMeanOnly));
    }

    [Fact]
    public void McDropoutLayer_DrawCounter_IsCheckpointable()
    {
        var layer = new MCDropoutLayer<double>(0.5, randomSeed: 4);
        Assert.Equal(0L, layer.StochasticDrawCounter);
        layer.SetTrainingMode(true);
        var x = new Tensor<double>(new[] { 2, 6 });
        for (int i = 0; i < x.Length; i++) x[i] = 1.0;
        var first = layer.Forward(x).ToArray();
        Assert.Equal(1L, layer.StochasticDrawCounter);

        // Restoring the counter replays the mask the run drew at that point.
        layer.StochasticDrawCounter = 0L;
        Assert.Equal(first, layer.Forward(x).ToArray());
    }

    [Fact]
    public void McDropout_EncoderDropoutBuiltInMonteCarloMode_StaysDeterministic()
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>?)null),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new MCDropoutLayer<double>(0.5, mcMode: true, randomSeed: 3),
            new DenseLayer<double>(2, (IActivationFunction<double>?)null),
        };
        var model = new MCDropoutNeuralNetwork<double>(Architecture(layers),
            new MCDropoutNeuralNetworkOptions { EncoderLayerCount = 3, NumSamples = 4, Seed = 1 });

        var first = model.Predict(Input()).ToArray();
        Assert.Equal(first, model.Predict(Input()).ToArray());
        Assert.All(model.PredictWithUncertainty(Input()).Variance!.ToArray(), v => Assert.Equal(0.0, v, 12));
    }

    [Fact]
    public void McDropout_RejectedEncoderLayerCount_LeavesTheArchitectureFreeForACorrectedModel()
    {
        var architecture = Architecture(new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>?)null),
            new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
            new DenseLayer<double>(2, (IActivationFunction<double>?)null),
        });

        Assert.Throws<ArgumentOutOfRangeException>(() => new MCDropoutNeuralNetwork<double>(architecture,
            new MCDropoutNeuralNetworkOptions { EncoderLayerCount = 4 }));
        var corrected = new MCDropoutNeuralNetwork<double>(architecture,
            new MCDropoutNeuralNetworkOptions { EncoderLayerCount = 1 });
        Assert.NotEmpty(corrected.Layers);
    }

    [Fact]
    public void Bayesian_SamplesAreIndependentCopies()
    {
        var model = new BayesianNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2),
            new BayesianNeuralNetworkOptions { NumSamples = 6, Seed = 2 });

        // Distinct weight samples give distinct outputs, so the spread is nonzero unless the samples alias one buffer.
        Assert.Contains(model.PredictWithUncertainty(Input()).Variance!.ToArray(), v => v > 0.0);
    }

    private sealed class CountingBayesianNetwork : BayesianNeuralNetwork<double>
    {
        public CountingBayesianNetwork()
            : base(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2),
                new BayesianNeuralNetworkOptions { Seed = 3 })
        {
        }

        public List<int?> Counts { get; } = new();

        protected override Tensor<double>? ConsumeAuxiliaryTapeLoss()
        {
            Counts.Add(AccumulationLogicalBatchExamples);
            return base.ConsumeAuxiliaryTapeLoss();
        }
    }

    [Fact]
    public void Bayesian_MicroBatchesShareTheLogicalBatchExampleCount()
    {
        static (Tensor<double>, Tensor<double>) Batch(int rows)
        {
            var x = new Tensor<double>(new[] { rows, 4 });
            for (int i = 0; i < x.Length; i++) x[i] = 0.05 * (i % 9) - 0.2;
            var y = new Tensor<double>(new[] { rows, 2 });
            for (int i = 0; i < y.Length; i++) y[i] = 0.5;
            return (x, y);
        }

        var model = new CountingBayesianNetwork();
        model.TrainWithTapeAccumulated(new[] { Batch(2), Batch(2), Batch(1) });

        // The model prepares its own inputs (it overrides PredictCore), yet every micro-batch divides by all 5 examples.
        Assert.NotEmpty(model.Counts);
        Assert.All(model.Counts, c => Assert.Equal(5, c));
    }

    private sealed class KlProbeNetwork : BayesianNeuralNetwork<double>
    {
        public KlProbeNetwork(int? trainingSetSize)
            : base(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2),
                new BayesianNeuralNetworkOptions { Seed = 9, TrainingSetSize = trainingSetSize })
        {
        }

        public double Complexity() => base.ConsumeAuxiliaryTapeLoss()!.ToArray()[0];

        public double TotalKl() => Layers.OfType<BayesianDenseLayer<double>>()
            .Where(l => !l.UsePosteriorMeanOnly).Sum(l => l.ComplexityCost().ToArray()[0]);

        // The KL one training-mode forward of a batch with this many rows contributes, scaled back to the epoch's
        // summed objective (the training loss is a per-example mean, so a batch carries its cost times its rows).
        public double EpochShare(int rows)
        {
            var x = new Tensor<double>(new[] { rows, 4 });
            for (int i = 0; i < x.Length; i++) x[i] = 0.05 * (i % 9) - 0.2;
            ForwardForTraining(x);
            return rows * Complexity();
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Bayesian_MinibatchAndFullBatchEpochs_CarryTheSameKl(bool fromOptions)
    {
        // A training set of 8: four minibatches of 2 against one full batch. Blundell et al. (2015, eq. 8) weight each
        // of M minibatches by KL/M, so an epoch carries the KL exactly once either way. N comes from the option, or
        // from the fitting optimizer's training set (the scope it sets around each batch step).
        double Epoch(int batch)
        {
            var model = new KlProbeNetwork(fromOptions ? 8 : null);
            model.SetTrainingMode(true);
            using var trainingSet = NeuralNetworkBase<double>.ScopeTrainingSetExamples(fromOptions ? null : 8);
            double total = 0.0;
            for (int seen = 0; seen < 8; seen += batch) total += model.EpochShare(batch);
            return total;
        }

        double minibatch = Epoch(2), fullBatch = Epoch(8);
        Assert.True(fullBatch > 0.0);
        Assert.Equal(fullBatch, minibatch, 9);
    }

    [Fact(Timeout = 180000)]
    public async System.Threading.Tasks.Task Bayesian_TwoRanksWithShardsOfFour_CarryTheKlOfOneRankWithEight()
    {
        await System.Threading.Tasks.Task.Yield();
        // Each rank's optimizer holds a shard of 4; the data-parallel training set is 8, so the KL per example is KL/8 and
        // the two ranks' epochs (two minibatches of 2 each) together carry the KL once, as one rank's epoch over 8 does.
        string session = "bnn_kl_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2)
            .Select(r => new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(r, 2, session)).ToArray();
        try
        {
            var tasks = Enumerable.Range(0, 2).Select(rank => System.Threading.Tasks.Task.Run(() =>
            {
                backends[rank].Initialize();
                var model = new KlProbeNetwork(null);
                model.DistributedCoordinator = new AiDotNet.DistributedTraining.DistributedTapeCoordinator<double>(
                    backends[rank], AiDotNet.Enums.DistributedStrategy.DDP);
                var fit = new object();
                using var shard = NeuralNetworkBase<double>.ScopeTrainingSetExamples(4, fit);

                // One real data-parallel step: the first step of the fit sums the shard sizes across the ranks.
                var x = new Tensor<double>(new[] { 2, 4 });
                for (int i = 0; i < x.Length; i++) x[i] = 0.05 * (i % 9) - 0.2 + 0.01 * rank;
                var y = new Tensor<double>(new[] { 2, 2 });
                for (int i = 0; i < y.Length; i++) y[i] = 0.5;
                model.Train(x, y);
                model.Train(x, y); // the same fit: the cached total is reused, so the ranks exchange it once

                model.SetTrainingMode(true);
                double share = model.EpochShare(2) + model.EpochShare(2);
                return (Global: model.StepTrainingSetExamples, Share: share, Kl: model.TotalKl());
            })).ToArray();
            Assert.True(System.Threading.Tasks.Task.WaitAll(tasks, TimeSpan.FromSeconds(150)), "a rank did not finish");
            var results = tasks.Select(t => t.Result).ToArray();

            Assert.All(results, r => Assert.Equal(8, r.Global));
            // The ranks hold the same synchronized weights, so the same KL; their epochs together carry it once.
            Assert.Equal(results[0].Kl, results[1].Kl, 9);
            Assert.Equal(results[0].Kl, results[0].Share + results[1].Share, 9);
        }
        finally
        {
            foreach (var backend in backends)
            {
                try { if (backend.IsInitialized) backend.Shutdown(); } catch (InvalidOperationException) { }
            }
        }
    }

    [Fact]
    public void Bayesian_CompiledComplexityCost_DividesByTheCurrentLogicalBatch()
    {
        // A cached plan replays for every logical batch whose micro-batches share its shapes (micro-batches [2, 2] and
        // later [2, 2, 2, 2]), so the KL divisor must be re-read on each replay, not frozen at the traced batch's.
        var layer = new BayesianDenseLayer<double>(4, 2, randomSeed: 1);
        layer.SetTrainingMode(true);
        var x = Input();
        layer.Forward(x);
        layer.ClearComplexityCost();
        var parameters = layer.GetTrainableParameters().ToArray();
        double kl = layer.ComplexityCost().ToArray()[0];
        Assert.True(kl > 0.0);

        int? logicalExamples = 4;
        AiDotNet.Tensors.Engines.Compilation.CompiledTrainingPlan<double> plan;
        using (var recording = AiDotNet.Training.CompiledStepRandom<double>.BeginRecording())
        {
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(parameters))
            {
                layer.Forward(x);
                plan = scope.CompileTraining(parameters, layer.TakeComplexityCost(() => logicalExamples)!);
            }
            AiDotNet.Training.CompiledStepRandom<double>.Attach(plan, recording);
        }

        using (plan)
        {
            plan.ConfigureOptimizer(AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD, learningRate: 0.0);
            double Replay(int? examples)
            {
                logicalExamples = examples;
                AiDotNet.Training.CompiledStepRandom<double>.RedrawFor(plan);
                return plan.Step().ToArray()[0];
            }

            Assert.Equal(kl / 8.0, Replay(8), 9);
            Assert.Equal(kl / 4.0, Replay(4), 9);
            // No logical batch: the traced forward's own 3 rows.
            Assert.Equal(kl / 3.0, Replay(null), 9);
        }
    }

    [Fact]
    public void MonteCarloSamples_ReleaseTheirScratchAfterEachPass()
    {
        // Every pass runs in its own arena: none of a pass's intermediates stay in the caller's arena, so the caller's
        // peak does not grow with the number of samples.
        var input = new Tensor<double>(new[] { 64, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.01 * (i % 13) - 0.06;

        long McPeak(int samples)
        {
            var layers = new List<ILayer<double>>
            {
                new DenseLayer<double>(256, (IActivationFunction<double>?)null),
                new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
                new MCDropoutLayer<double>(0.5, randomSeed: 3),
                new DenseLayer<double>(256, (IActivationFunction<double>?)null),
                new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
                new MCDropoutLayer<double>(0.5, randomSeed: 4),
                new DenseLayer<double>(2, (IActivationFunction<double>?)null),
            };
            var model = new MCDropoutNeuralNetwork<double>(Architecture(layers),
                new MCDropoutNeuralNetworkOptions { NumSamples = samples, Seed = 1 });
            model.Predict(input);
            using var outer = AiDotNet.Tensors.Helpers.TensorArena.Create();
            model.PredictWithUncertainty(input);
            return outer.PeakBackingBytes;
        }

        long BayesianPeak(int samples)
        {
            var layers = new List<ILayer<double>>
            {
                new BayesianDenseLayer<double>(4, 256, randomSeed: 1),
                new BayesianDenseLayer<double>(256, 256, randomSeed: 2),
                new BayesianDenseLayer<double>(256, 2, randomSeed: 3),
            };
            var model = new BayesianNeuralNetwork<double>(Architecture(layers),
                new BayesianNeuralNetworkOptions { NumSamples = samples, Seed = 1 });
            model.Predict(input);
            using var outer = AiDotNet.Tensors.Helpers.TensorArena.Create();
            model.PredictWithUncertainty(input);
            return outer.PeakBackingBytes;
        }

        // One pass's [64, 256] activations alone are 128 KB each; the statistics over the samples are a few KB.
        const long Slack = 96 * 1024;
        long mcFew = McPeak(2), mcMany = McPeak(16);
        Assert.True(mcMany <= mcFew + Slack, $"MC dropout: {mcMany} bytes for 16 samples against {mcFew} for 2.");
        long bayesFew = BayesianPeak(2), bayesMany = BayesianPeak(16);
        Assert.True(bayesMany <= bayesFew + Slack, $"Bayesian: {bayesMany} bytes for 16 samples against {bayesFew} for 2.");
    }

    // #1622: Predict only needs the predictive mean, so it streams the samples into a running sum instead of copying
    // every pass out and stacking them. The mean must be the one PredictWithUncertainty reports from the same seeded
    // samples.
    [Fact]
    public void McDropout_StreamedPredict_EqualsTheMeanOfTheSamples()
    {
        var model = new MCDropoutNeuralNetwork<double>(McAllocationArchitecture(),
            new MCDropoutNeuralNetworkOptions { NumSamples = 8, Seed = 5 });
        var input = McAllocationInput();

        double[] predicted = model.Predict(input).ToArray();
        var withUncertainty = model.PredictWithUncertainty(input);
        double[] mean = withUncertainty.Prediction.ToArray();

        Assert.Equal(mean.Length, predicted.Length);
        for (int i = 0; i < mean.Length; i++)
            Assert.Equal(mean[i], predicted[i], 10);
        // The samples really differ, so the equality above compares a mean over distinct passes.
        var variance = withUncertainty.Variance ?? throw new InvalidOperationException("No variance was reported.");
        Assert.Contains(variance.ToArray(), v => v > 0.0);
    }

#if NET8_0_OR_GREATER
    // #1622: the model performance census measured MCDropoutNeuralNetwork's managed allocations at 2.6x their earlier
    // level once Predict began averaging NumSamples passes. Each pass copied both [64, 256] dropout masks into vectors
    // nobody read and copied its output out for a stack of every sample. A further sample must now cost less heap than
    // one of those masks.
    [Fact]
    public void McDropout_Predict_HeapPerExtraSample_IsBelowOneMask()
    {
        var input = McAllocationInput();
        long Allocated(int samples)
        {
            var model = new MCDropoutNeuralNetwork<double>(McAllocationArchitecture(),
                new MCDropoutNeuralNetworkOptions { NumSamples = samples, Seed = 1 });
            model.Predict(input);
            long before = GC.GetAllocatedBytesForCurrentThread();
            model.Predict(input);
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }

        long few = Allocated(2), many = Allocated(18);
        double perExtraSample = (many - few) / 16.0;
        const double OneMaskBytes = 64 * 256 * sizeof(double);
        Assert.True(perExtraSample < OneMaskBytes,
            $"Each extra Monte Carlo sample allocated {perExtraSample:F0} bytes ({few} for 2 samples, {many} for 18).");
    }
#endif

    private static NeuralNetworkArchitecture<double> McAllocationArchitecture() => Architecture(new List<ILayer<double>>
    {
        new DenseLayer<double>(256, (IActivationFunction<double>?)null),
        new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
        new MCDropoutLayer<double>(0.5, randomSeed: 3),
        new DenseLayer<double>(256, (IActivationFunction<double>?)null),
        new ActivationLayer<double>((IActivationFunction<double>)new ReLUActivation<double>()),
        new MCDropoutLayer<double>(0.5, randomSeed: 4),
        new DenseLayer<double>(2, (IActivationFunction<double>?)null),
    });

    private static Tensor<double> McAllocationInput()
    {
        var input = new Tensor<double>(new[] { 64, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.01 * (i % 13) - 0.06;
        return input;
    }
}
