using System;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// TEMPORARY diagnostic (remove once read): OneFormer and ODISESegmentation stall at the same memorization loss
/// (1.385068) while Mask2Former, the same network, passes. For the first three Train steps of each model, built as
/// its generated fixture builds it, this logs the loss Train reports, the declared objective, the set-prediction
/// loss, the cross-entropy of the Predict probabilities read as logits, and whether the custom-objective step ran
/// (fused or eager), so the loss the memorization probe reads can be attributed. It only logs; it always passes.
/// </summary>
public class SegmentationObjectiveDiagnosticTests
{
    private const int Size = 32;
    private const int Classes = 4;
    private readonly ITestOutputHelper _output;

    public SegmentationObjectiveDiagnosticTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void Diag_OneFormer_Double() => Run<double, OneFormer<double>>("OneFormer<double>", BuildOneFormer<double>, (m, x, y) => m.SetPredictionLoss(x, y));

    [Fact]
    public void Diag_OneFormer_Float() => Run<float, OneFormer<float>>("OneFormer<float>", BuildOneFormer<float>, (m, x, y) => m.SetPredictionLoss(x, y));

    [Fact]
    public void Diag_ODISESegmentation_Double()
        => Run<double, ODISESegmentation<double>>("ODISESegmentation<double>", BuildOdise<double>, (m, x, y) => m.SetPredictionLoss(x, y));

    [Fact]
    public void Diag_Mask2Former_Double() => Run<double, Mask2Former<double>>("Mask2Former<double>", BuildMask2Former<double>, (m, x, y) => m.SetPredictionLoss(x, y));

    [Fact]
    public void Diag_Mask2Former_Float() => Run<float, Mask2Former<float>>("Mask2Former<float>", BuildMask2Former<float>, (m, x, y) => m.SetPredictionLoss(x, y));

    private static NeuralNetworkArchitecture<T> Architecture<T>(NeuralNetworkTaskType task)
        => new NeuralNetworkArchitecture<T>(inputType: InputType.ThreeDimensional, taskType: task,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: Classes);

    // The generated fixtures' constructors (TestScaffoldGenerator: OneFormer, ODISESegmentation, Mask2Former).
    private static OneFormer<T> BuildOneFormer<T>()
        => new OneFormer<T>(Architecture<T>(NeuralNetworkTaskType.ImageSegmentation), options: new OneFormerOptions
        {
            NumClasses = 4, NumQueries = 4, DropRate = 0.0,
            ChannelDimensions = new[] { 8, 16, 32, 64 }, StageDepths = new[] { 1, 1, 1, 1 },
            AttentionHeads = new[] { 1, 2, 4, 8 }, DecoderDimension = 16,
            WindowSize = 4, PatchSize = 4, MlpRatio = 2,
        });

    private static ODISESegmentation<T> BuildOdise<T>()
        => new ODISESegmentation<T>(Architecture<T>(NeuralNetworkTaskType.ImageSegmentation), options: new ODISESegmentationOptions
        {
            NumClasses = 4, DropRate = 0.0,
            ImageSize = 64, VaeBaseChannels = 32, VaeChannelMultipliers = new[] { 1, 1, 1, 1 },
            UNetBaseChannels = 32, UNetChannelMultipliers = new[] { 1, 1, 1, 1 }, UNetAttentionHeads = 4, ContextDimension = 32,
            ClipImageSize = 28, ClipPatchSize = 14, ClipHiddenDimension = 32, ClipLayers = 1, ClipHeads = 4,
            ClipIntermediateDimension = 64, ClipEmbeddingDimension = 32, ProjectionDimension = 128, HiddenDimension = 32,
            NumQueries = 4, DecoderLayers = 2, DecoderFeedForwardDimension = 64, PixelDecoderLayers = 1,
            PixelDecoderFeedForwardDimension = 64,
        });

    private static Mask2Former<T> BuildMask2Former<T>()
        => new Mask2Former<T>(Architecture<T>(NeuralNetworkTaskType.MultiClassClassification), options: new Mask2FormerOptions
        {
            NumClasses = 4, NumQueries = 5,
            ArchitectureOverride = new Mask2FormerNetworkConfiguration
            {
                Backbone = MultiScaleBackboneConfiguration.Swin(8, new[] { 1, 1, 2, 1 }, new[] { 1, 2, 2, 4 }, 2, Size, Size, 0.0),
                Dim = 16, EncoderLayers = 2, EncoderFeedForward = 24, FeedForward = 32, DecoderLayers = 3, Queries = 5, Classes = 4,
            },
        });

    private void Run<T, TModel>(string name, Func<TModel> build, Func<TModel, Tensor<T>, Tensor<T>, Tensor<T>> setPrediction)
        where TModel : NeuralNetworkBase<T>
    {
        try
        {
            RunCore(name, build, setPrediction);
        }
        catch (Exception ex)
        {
            Log($"[DIAG {name}] threw {ex.GetType().Name}: {ex.Message}");
        }
    }

    private void RunCore<T, TModel>(string name, Func<TModel> build, Func<TModel, Tensor<T>, Tensor<T>, Tensor<T>> setPrediction)
        where TModel : NeuralNetworkBase<T>
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var rng = new Random(42);
        var input = new Tensor<T>(new[] { 3, Size, Size },
            new Vector<T>(Enumerable.Range(0, 3 * Size * Size).Select(_ => ops.FromDouble(rng.NextDouble() * 2 - 1)).ToArray()));
        // A one-hot [K, H, W] class map with a random class at every pixel, as SegmentationTestBase builds it.
        var labels = Enumerable.Range(0, Size * Size).Select(_ => rng.Next(Classes)).ToArray();
        var oneHot = new T[Classes * Size * Size];
        for (int p = 0; p < labels.Length; p++) oneHot[labels[p] * Size * Size + p] = ops.One;
        var target = new Tensor<T>(new[] { Classes, Size, Size }, new Vector<T>(oneHot));

        using var model = build();
        Log($"[DIAG {name}] provider={model is ITrainingObjectiveProvider<T>} loss={model.DefaultLossFunction?.GetType().Name}");
        for (int step = 1; step <= 3; step++)
        {
            double setBefore = SetPrediction(model, input, target, setPrediction);
            double ceBefore = ProbabilityCrossEntropy(model, input, labels);
            int fusedBefore = model.CustomFusedStepCount, eagerBefore = model.CustomEagerStepCount;
            model.Train(input, target);
            double last = ops.ToDouble(model.GetLastLoss());
            int fused = model.CustomFusedStepCount - fusedBefore, eager = model.CustomEagerStepCount - eagerBefore;
            double objective = model is ITrainingObjectiveProvider<T> provider
                ? ops.ToDouble(provider.EvaluateTrainingObjective(input, target))
                : ops.ToDouble(model.EvaluateTrainingObjective(input, target));
            string path = fused + eager > 0 ? $"custom-objective (fused {fused}, eager {eager})" : "generic (no custom-objective step)";
            string matches = Math.Abs(last - setBefore) < Math.Abs(last - ceBefore) ? "set-prediction" : "probability CE";
            Log($"[DIAG {name}] step {step}: (a) GetLastLoss={last:R} (b) EvaluateTrainingObjective={objective:R} " +
                $"(c) CE(Predict probabilities)={ceBefore:R} setPrediction(before step)={setBefore:R} (d) path={path}; " +
                $"GetLastLoss is closer to {matches}");
        }
    }

    private static double SetPrediction<T, TModel>(TModel model, Tensor<T> input, Tensor<T> target,
        Func<TModel, Tensor<T>, Tensor<T>, Tensor<T>> setPrediction)
        where TModel : NeuralNetworkBase<T>
    {
        bool training = model.IsTrainingMode;
        model.SetTrainingMode(false);
        try
        {
            using var noGradient = new NoGradScope<T>();
            return MathHelper.GetNumericOperations<T>().ToDouble(setPrediction(model, input, target)[0]);
        }
        finally
        {
            model.SetTrainingMode(training);
        }
    }

    // Softmax cross-entropy over the class axis of Predict's [K, H, W] scores, the scores read as logits.
    private static double ProbabilityCrossEntropy<T>(NeuralNetworkBase<T> model, Tensor<T> input, int[] labels)
    {
        var scores = model.Predict(input).Cast<double>().ToArray();
        int plane = Size * Size, k = scores.Length / plane;
        double sum = 0;
        for (int p = 0; p < plane; p++)
        {
            double max = double.NegativeInfinity;
            for (int c = 0; c < k; c++) max = Math.Max(max, scores[c * plane + p]);
            double z = 0;
            for (int c = 0; c < k; c++) z += Math.Exp(scores[c * plane + p] - max);
            sum += max + Math.Log(z) - scores[labels[p] * plane + p];
        }
        return sum / plane;
    }

    private void Log(string line)
    {
        _output.WriteLine(line);
        Console.WriteLine(line);
    }
}
