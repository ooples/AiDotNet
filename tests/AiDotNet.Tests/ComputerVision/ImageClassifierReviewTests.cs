using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

public class ImageClassifierReviewTests
{
    private static MobileNetV2Options SmallNetwork() => new()
    {
        WidthMultiplier = MobileNetV2WidthMultiplier.Alpha035,
        NumClasses = 5,
        InputHeight = 32,
        InputWidth = 32
    };

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Optimizer(MobileNetV2Network<double> model)
        => (GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>)model.ResolveTrainingOptimizer();

    [Fact]
    public void ResumedOptimizer_KeepsBothBatchRatesWhenExtendingTheSchedule()
    {
        var original = Optimizer(new MobileNetV2Network<double>(SmallNetwork()));
        original.BeginTrainingRun(64, 2);
        original.FitRecipeRateToBatch(32);
        var restored = Optimizer(new MobileNetV2Network<double>(SmallNetwork()));
        restored.Deserialize(original.Serialize());

        foreach (var optimizer in new[] { original, restored })
        {
            optimizer.BeginTrainingRun(96, 3);
            optimizer.FitRecipeRateToBatch(32);
            Assert.Null(optimizer.UseRateForBatch(32));
            Assert.Equal(0.015, optimizer.GetCurrentLearningRate(), 12);
            var restore = optimizer.UseRateForBatch(3);
            Assert.Equal(0.00140625, optimizer.GetCurrentLearningRate(), 12);
            Assert.NotNull(restore);
            restore!();
            Assert.Equal(0.015, optimizer.GetCurrentLearningRate(), 12);
        }
    }

    [Fact]
    public void MobileNetBlockClone_PreservesReferenceBeforeResolvingShapes()
    {
        foreach (var reference in new[] { InvertedResidualReference.MobileNetV2, InvertedResidualReference.MobileNetV3 })
        {
            var block = new InvertedResidualBlock<double>(outChannels: 8, expansionRatio: 2, useSE: true)
            {
                Reference = reference
            };
            block.ResolveFromShape(new[] { 8, 8, 8 });
            var copy = Assert.IsType<InvertedResidualBlock<double>>(block.Clone());
            Assert.Equal(reference, copy.Reference);
            Assert.Equal(block.GetParameters().ToArray(), copy.GetParameters().ToArray());
        }
    }

    [Fact]
    public void MobileNetV3GateClone_PreservesTheScaledHardSigmoid()
    {
        var gate = SqueezeAndExcitationLayer<double>.ForMobileNetV3(8, 3);
        var input = new Tensor<double>(new[] { 1, 8 });
        for (int i = 0; i < input.Length; i++) input[0, i] = 0.1 * (i + 1);
        var expected = gate.Forward(input).ToArray();
        Assert.Equal(expected, gate.Clone().Forward(input).ToArray());
    }

    [Fact]
    public void PatchProjection_UsesArchitectureSeedAndAbsoluteTruncation()
    {
        static double[] Projection(int optionSeed)
        {
            var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
                taskType: NeuralNetworkTaskType.MultiClassClassification, inputSize: 16,
                inputHeight: 4, inputWidth: 4, inputDepth: 1, outputSize: 5, layers: null) { RandomSeed = 79 };
            var network = new VisionTransformer<double>(architecture, options: new VisionTransformerOptions
            {
                ImageHeight = 4, ImageWidth = 4, InputChannels = 1, PatchSize = 1, HiddenDim = 128,
                NumLayers = 1, NumHeads = 4, MlpDim = 64, NumClasses = 5, Seed = optionSeed
            });
            return network.Layers[0].GetParameters().ToArray();
        }
        var first = Projection(1);
        Assert.Equal(first, Projection(2));
        Assert.Equal(256, first.Length); // 128 one-input weights and 128 biases
        Assert.Contains(first.Take(128), x => x != 0);
        Assert.All(first.Skip(128), x => Assert.Equal(0.0, x));
        Assert.All(first, x => Assert.InRange(x, -2.0, 2.0));
    }

    private static VisionTransformer<double> SmallTransformer() => new(options: new VisionTransformerOptions
    {
        ImageHeight = 4, ImageWidth = 4, InputChannels = 1, PatchSize = 2, HiddenDim = 16,
        NumLayers = 1, NumHeads = 2, MlpDim = 16, NumClasses = 3, DropoutRate = 0.5, Seed = 7
    });

    [Fact]
    public void PositionalDropout_IsOneOfTheCheckpointedStreams()
    {
        var input = new Tensor<double>(new[] { 2, 1, 4, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);
        var target = new Tensor<double>(new[] { 2, 3 });
        target[0, 0] = target[1, 2] = 1;
        var model = SmallTransformer();
        model.Train(input, target);

        var insideLayers = model.CollectStochasticLayers(includeExtraRoots: false);
        var dropout = Assert.IsType<DropoutLayer<double>>(
            Assert.Single(model.CollectStochasticLayers().Except(insideLayers)));
        long? drawn = dropout.StochasticDrawCounter;
        Assert.True(drawn > 0);

        var ones = new Tensor<double>(new[] { 1, 64 });
        for (int i = 0; i < ones.Length; i++) ones[i] = 1;
        dropout.SetTrainingMode(true);
        var next = dropout.Forward(ones).ToArray();
        Assert.NotEqual(next, dropout.Forward(ones).ToArray());
        dropout.StochasticDrawCounter = drawn; // what resuming from a checkpoint does
        Assert.Equal(next, dropout.Forward(ones).ToArray());
    }

    private sealed class RepeatingNetwork : MobileNetV2Network<double>
    {
        public RepeatingNetwork() : base(SmallNetwork()) { }
        protected override int OptimizerStepsPerTrainCall => 10;
    }

    [Fact]
    public void Settling_CountsTheRepeatsOnlyWhenTheRunCallsTrain()
    {
        var model = new RepeatingNetwork();
        AiDotNet.Interfaces.IOwnTrainingSetup<double> setup = model;
        long steps = setup.StatisticsSettlingSteps;
        Assert.True(steps > 10);
        Assert.Equal((steps + 9) / 10, AiModelBuilder<double, Tensor<double>, Tensor<double>>.SettlingEpochs(setup, 1, callsTrain: true));
        Assert.Equal(steps, AiModelBuilder<double, Tensor<double>, Tensor<double>>.SettlingEpochs(setup, 1, callsTrain: false));
    }

    [Fact]
    public void CanceledTraining_PutsTheRateOfTheFullBatchBack()
    {
        var model = new MobileNetV2Network<double>(SmallNetwork());
        var optimizer = Optimizer(model);
        optimizer.FitRecipeRateToBatch(32);
        double full = optimizer.GetCurrentLearningRate();
        var restore = optimizer.UseRateForBatch(3);
        Assert.NotEqual(full, optimizer.GetCurrentLearningRate());
        restore!();

        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        using (AiDotNet.Helpers.BuildCancellation.Enter(canceled.Token))
            Assert.ThrowsAny<OperationCanceledException>(() =>
                model.Train(new Tensor<double>(new[] { 3, 3, 32, 32 }), new Tensor<double>(new[] { 3, 5 })));
        Assert.Equal(full, optimizer.GetCurrentLearningRate());
        // Nothing was trained, so the loss may still be chosen.
        model.SetLossFunction(new MeanSquaredErrorLoss<double>());
    }

    [Fact]
    public void CanceledFirstTraining_LeavesThePublishedRate()
    {
        var model = new MobileNetV2Network<double>(SmallNetwork());
        double published = Optimizer(model).GetCurrentLearningRate();
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();
        using (AiDotNet.Helpers.BuildCancellation.Enter(canceled.Token))
            Assert.ThrowsAny<OperationCanceledException>(() =>
                model.Train(new Tensor<double>(new[] { 3, 3, 32, 32 }), new Tensor<double>(new[] { 3, 5 })));
        Assert.Equal(published, Optimizer(model).GetCurrentLearningRate());
    }

    // Splits its batch, and lets another thread start accumulating at the moment its own step is handed over.
    private sealed class SplittingNetwork : VGGNetwork<float>
    {
        public SplittingNetwork() : base(new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = 5, InputHeight = 32, InputWidth = 32 })
            => typeof(NeuralNetworkBase<float>).GetField("_memoryLeversForced",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.SetValue(this, true);

        internal Exception? OtherThread { get; private set; }

        public override void TrainWithGradientAccumulation(Tensor<float> input, Tensor<float> target, int batchSize)
        {
            var other = new Thread(() => OtherThread = Record.Exception(() => base.TrainWithGradientAccumulation(input, target, batchSize)));
            other.Start();
            other.Join();
            throw new OperationCanceledException();
        }
    }

    [Fact]
    public void AnotherThread_CannotTakeOverTheStepOfASplitBatch()
    {
        var model = new SplittingNetwork();
        Assert.Throws<OperationCanceledException>(() =>
            model.Train(new Tensor<float>(new[] { 9, 3, 32, 32 }), new Tensor<float>(new[] { 9, 5 })));
        Assert.IsType<InvalidOperationException>(model.OtherThread);
    }

    private sealed class HeldNetwork : MobileNetV2Network<double>
    {
        public HeldNetwork() : base(SmallNetwork()) { }
        internal readonly TaskCompletionSource<bool> Entered = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal readonly ManualResetEventSlim Release = new();

        protected override void OnTrainingStepStarting(Tensor<double> input, Tensor<double> target)
        {
            Entered.TrySetResult(true);
            if (!Release.Wait(TimeSpan.FromSeconds(15))) throw new TimeoutException();
            throw new OperationCanceledException();
        }
    }

    [Fact]
    public async Task ConcurrentTraining_IsRejectedBeforeTheSecondBatchEntersTheStep()
    {
        var model = new HeldNetwork();
        var target = new Tensor<double>(new[] { 1, 5 });
        var first = Task.Run(() => Assert.Throws<OperationCanceledException>(() =>
            model.Train(new Tensor<double>(new[] { 1, 3, 32, 32 }), target)));
        try
        {
            Assert.Same(model.Entered.Task, await Task.WhenAny(model.Entered.Task, Task.Delay(TimeSpan.FromSeconds(15))));
            Assert.Throws<InvalidOperationException>(() =>
                model.Train(new Tensor<double>(new[] { 3, 3, 32, 32 }), new Tensor<double>(new[] { 3, 5 })));
        }
        finally
        {
            model.Release.Set();
            await first;
            model.Release.Dispose();
        }
    }
}
