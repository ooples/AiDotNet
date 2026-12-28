using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Enums;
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
            // The patch layer learns its channels from the first image, and shows its weights from then on.
            network.Predict(new Tensor<double>(new[] { 1, 1, 4, 4 }));
            return network.Layers[0].GetParameters().ToArray();
        }
        var first = Projection(1);
        Assert.Equal(first, Projection(2));
        Assert.Contains(first, x => x != 0);
        Assert.All(first, x => Assert.InRange(x, -2.0, 2.0));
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
