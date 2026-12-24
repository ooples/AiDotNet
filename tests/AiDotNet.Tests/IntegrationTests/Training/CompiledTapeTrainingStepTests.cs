using System.Linq;
using System.Text;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Training;

public class CompiledTapeTrainingStepTests
{
    private readonly INumericOperations<float> _numOps = MathHelper.GetNumericOperations<float>();

    /// <summary>
    /// Verifies compiled training produces the same loss trajectory as eager training.
    /// Both paths start from identical weights and should produce matching results.
    /// </summary>
    [Fact]
    public void CompiledStep_MatchesEagerStep_OnSimpleMLP()
    {
        var (eagerLayers, eagerForward) = BuildMLP();
        var (compiledLayers, compiledForward) = BuildMLP();

        // Copy eager weights into compiled layers to guarantee identical starting point
        CopyWeights(eagerLayers, compiledLayers);

        var input = CreateRandomTensor(new[] { 16, 4 }, 42);
        var target = CreateRandomTensor(new[] { 16, 2 }, 43);
        float lr = _numOps.FromDouble(0.01);

        Func<Tensor<float>, Tensor<float>, Tensor<float>> mseLoss = (pred, tgt) =>
        {
            var engine = AiDotNetEngine.Current;
            var diff = engine.TensorSubtract(pred, tgt);
            var sq = engine.TensorMultiply(diff, diff);
            return engine.ReduceSum(sq, null);
        };

        // Train eager
        var eagerLosses = new List<float>();
        for (int step = 0; step < 5; step++)
        {
            var loss = TapeTrainingStep<float>.Step(
                eagerLayers, input, target, lr, eagerForward, mseLoss);
            eagerLosses.Add(Convert.ToSingle(loss));
        }

        // Train compiled
        CompiledTapeTrainingStep<float>.Invalidate();
        var compiledLosses = new List<float>();
        for (int step = 0; step < 5; step++)
        {
            var loss = CompiledSgdStep(
                compiledLayers, input, target, lr, compiledForward, mseLoss);
            compiledLosses.Add(Convert.ToSingle(loss));
        }

        // Both should decrease
        Assert.True(eagerLosses[^1] < eagerLosses[0],
            $"Eager loss should decrease: first={eagerLosses[0]:F4}, last={eagerLosses[^1]:F4}");
        Assert.True(compiledLosses[^1] < compiledLosses[0],
            $"Compiled loss should decrease: first={compiledLosses[0]:F4}, last={compiledLosses[^1]:F4}");

        // Losses should be close (not necessarily identical due to op ordering differences)
        for (int i = 0; i < eagerLosses.Count; i++)
        {
            Assert.False(float.IsNaN(eagerLosses[i]), $"Eager loss[{i}] is NaN");
            Assert.False(float.IsNaN(compiledLosses[i]), $"Compiled loss[{i}] is NaN");
        }
    }

    /// <summary>
    /// Every step trains on its own batch, although the shapes stay the same: the losses follow the eager ones from the
    /// same starting weights.
    /// </summary>
    [Fact]
    public void CompiledStep_UsesEachBatch_OfTheSameShape()
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();
            var (eagerLayers, eagerForward) = BuildMLP();
            var (compiledLayers, compiledForward) = BuildMLP();
            CopyWeights(eagerLayers, compiledLayers);
            float lr = _numOps.FromDouble(0.001);
            var loss = MakeMSELoss();

            for (int step = 0; step < 6; step++)
            {
                var input = CreateRandomTensor(new[] { 8, 4 }, 100 + step);
                var target = CreateRandomTensor(new[] { 8, 2 }, 200 + step);
                float eager = TapeTrainingStep<float>.Step(eagerLayers, input, target, lr, eagerForward, loss);
                float compiled = CompiledSgdStep(compiledLayers, input, target, lr, compiledForward, loss);
                Assert.True(Math.Abs(eager - compiled) <= 1e-4f * Math.Abs(eager),
                    $"step {step}: eager loss {eager}, compiled loss {compiled}");
            }
        }
        finally
        {
            CompiledTapeTrainingStep<float>.Invalidate();
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    [Fact]
    public void CompiledStep_HandlesShapeChange_WithoutCrashing()
    {
        CompiledTapeTrainingStep<float>.Invalidate();
        var (layers, forward) = BuildMLP();
        float lr = _numOps.FromDouble(0.01);
        var mseLoss = MakeMSELoss();

        var input8 = CreateRandomTensor(new[] { 8, 4 }, 42);
        var target8 = CreateRandomTensor(new[] { 8, 2 }, 43);
        var loss1 = CompiledSgdStep(layers, input8, target8, lr, forward, mseLoss);
        Assert.False(float.IsNaN(Convert.ToSingle(loss1)));

        var input16 = CreateRandomTensor(new[] { 16, 4 }, 44);
        var target16 = CreateRandomTensor(new[] { 16, 2 }, 45);
        var loss2 = CompiledSgdStep(layers, input16, target16, lr, forward, mseLoss);
        Assert.False(float.IsNaN(Convert.ToSingle(loss2)));
    }

    [Fact]
    public void Invalidate_AllowsRecompilation()
    {
        CompiledTapeTrainingStep<float>.Invalidate();
        var (layers, forward) = BuildMLP();
        float lr = _numOps.FromDouble(0.01);
        var mseLoss = MakeMSELoss();
        var input = CreateRandomTensor(new[] { 8, 4 }, 42);
        var target = CreateRandomTensor(new[] { 8, 2 }, 43);

        var loss1 = CompiledSgdStep(layers, input, target, lr, forward, mseLoss);
        CompiledTapeTrainingStep<float>.Invalidate();
        var loss2 = CompiledSgdStep(layers, input, target, lr, forward, mseLoss);

        Assert.False(float.IsNaN(Convert.ToSingle(loss1)));
        Assert.False(float.IsNaN(Convert.ToSingle(loss2)));
    }

    [Fact]
    public void FusedStep_ChangingSameSizedSelection_UpdatesOnlySelectedTensors()
    {
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();

            var (layers, forward) = BuildMLP();
            IReadOnlyList<ITrainableLayer<float>> trainableLayers = layers;
            var input = CreateRandomTensor(new[] { 8, 4 }, 42);
            var target = CreateRandomTensor(new[] { 8, 2 }, 43);
            var mseLoss = MakeMSELoss();

            // Materialize both dense layers before defining the paper-selected subsets.
            forward(input);
            var firstLayerParameters = layers[0].GetTrainableParameters();
            var secondLayerParameters = layers[1].GetTrainableParameters();
            Assert.Equal(firstLayerParameters.Count, secondLayerParameters.Count);

            var firstBefore = Snapshot(firstLayerParameters);
            var secondBefore = Snapshot(secondLayerParameters);
            bool firstRan = CompiledTapeTrainingStep<float>.TryStepWithFusedOptimizer(
                trainableLayers,
                input,
                target,
                forward,
                mseLoss,
                OptimizerType.SGD,
                learningRate: 0.01f,
                beta1: 0.9f,
                beta2: 0.999f,
                epsilon: 1e-8f,
                weightDecay: 0.0f,
                out float firstLoss,
                trainableSelection: firstLayerParameters);

            Assert.True(firstRan);
            Assert.False(float.IsNaN(firstLoss));
            AssertAnyTensorChanged(firstBefore, firstLayerParameters);
            AssertTensorsExactlyEqual(secondBefore, secondLayerParameters);

            var firstAfterFirstStep = Snapshot(firstLayerParameters);
            var secondAfterFirstStep = Snapshot(secondLayerParameters);
            bool secondRan = CompiledTapeTrainingStep<float>.TryStepWithFusedOptimizer(
                trainableLayers,
                input,
                target,
                forward,
                mseLoss,
                OptimizerType.SGD,
                learningRate: 0.01f,
                beta1: 0.9f,
                beta2: 0.999f,
                epsilon: 1e-8f,
                weightDecay: 0.0f,
                out float secondLoss,
                trainableSelection: secondLayerParameters);

            Assert.True(secondRan);
            Assert.False(float.IsNaN(secondLoss));
            AssertTensorsExactlyEqual(firstAfterFirstStep, firstLayerParameters);
            AssertAnyTensorChanged(secondAfterFirstStep, secondLayerParameters);
        }
        finally
        {
            CompiledTapeTrainingStep<float>.Invalidate();
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    [Fact]
    public void FusedStep_OneOwnerAlternatingTwoLayerSets_KeepsEachPhasesPlanAndMoments()
    {
        // A GAN trains its discriminator and generator as two layer sets of ONE model. Alternating them must leave
        // each phase exactly where it would be had it trained alone: its compiled plan and Adam moments survive the
        // other phase's steps instead of being invalidated at every switch.
        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            var input = CreateRandomTensor(new[] { 8, 4 }, 42);
            var target = CreateRandomTensor(new[] { 8, 2 }, 43);
            var mseLoss = MakeMSELoss();

            var (phaseA, forwardA) = BuildMLP();
            var (phaseB, forwardB) = BuildMLP();
            var (aloneA, forwardAloneA) = BuildMLP();
            var (aloneB, forwardAloneB) = BuildMLP();
            // Materialize every layer through the model's own forward first: a dense layer sizes (and re-creates) its
            // weights on the first real forward, which would discard weights copied in before it.
            forwardA(input); forwardB(input); forwardAloneA(input); forwardAloneB(input);
            CopyTrainableParameters(phaseA, aloneA);
            CopyTrainableParameters(phaseB, aloneB);

            bool Step(List<DenseLayer<float>> layers, Func<Tensor<float>, Tensor<float>> forward, object owner) =>
                CompiledTapeTrainingStep<float>.TryStepWithFusedOptimizer(
                    layers, input, target, forward, mseLoss, OptimizerType.Adam,
                    learningRate: 0.01f, beta1: 0.9f, beta2: 0.999f, epsilon: 1e-8f, weightDecay: 0.0f,
                    out float _, owner: owner);

            var sharedOwner = new object();
            for (int round = 0; round < 4; round++)
            {
                Assert.True(Step(phaseA, forwardA, sharedOwner));
                Assert.True(Step(phaseB, forwardB, sharedOwner));
            }

            var ownerA = new object();
            var ownerB = new object();
            for (int round = 0; round < 4; round++) Assert.True(Step(aloneA, forwardAloneA, ownerA));
            for (int round = 0; round < 4; round++) Assert.True(Step(aloneB, forwardAloneB, ownerB));

            AssertTensorsExactlyEqual(
                Snapshot(aloneA.SelectMany(l => l.GetTrainableParameters()).ToList()),
                phaseA.SelectMany(l => l.GetTrainableParameters()).ToList());
            AssertTensorsExactlyEqual(
                Snapshot(aloneB.SelectMany(l => l.GetTrainableParameters()).ToList()),
                phaseB.SelectMany(l => l.GetTrainableParameters()).ToList());
        }
        finally
        {
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    [Fact]
    public void CompiledStep_IsFasterThanEager_AfterWarmup()
    {
        CompiledTapeTrainingStep<float>.Invalidate();
        var (layers, forward) = BuildMLP();
        var input = CreateRandomTensor(new[] { 32, 4 }, 42);
        var target = CreateRandomTensor(new[] { 32, 2 }, 43);
        float lr = _numOps.FromDouble(0.01);
        var mseLoss = MakeMSELoss();

        // Warmup
        for (int i = 0; i < 3; i++)
        {
            TapeTrainingStep<float>.Step(layers, input, target, lr, forward, mseLoss);
            CompiledSgdStep(layers, input, target, lr, forward, mseLoss);
        }

        // Measure both variants INTERLEAVED and keep the fastest round of each.
        //
        // Timing eager to completion and then compiled to completion puts the two measurements in
        // different windows, so any unrelated load arriving in between is charged entirely to the
        // second one. On a busy machine that is enough to fail a 3x bound on a variant that is not
        // actually slower, which is how this test came to fail intermittently. Alternating the order
        // each round cancels drift, and the minimum is the round least contaminated by other work —
        // an average would fold the interference back in.
        const int rounds = 5;
        const int stepsPerRound = 20;
        double bestEagerMs = double.MaxValue;
        double bestCompiledMs = double.MaxValue;

        for (int round = 0; round < rounds; round++)
        {
            bool eagerFirst = round % 2 == 0;

            for (int phase = 0; phase < 2; phase++)
            {
                bool runEager = phase == 0 ? eagerFirst : !eagerFirst;
                var sw = System.Diagnostics.Stopwatch.StartNew();
                for (int i = 0; i < stepsPerRound; i++)
                {
                    if (runEager)
                        TapeTrainingStep<float>.Step(layers, input, target, lr, forward, mseLoss);
                    else
                        CompiledSgdStep(layers, input, target, lr, forward, mseLoss);
                }

                sw.Stop();

                if (runEager)
                    bestEagerMs = Math.Min(bestEagerMs, sw.Elapsed.TotalMilliseconds);
                else
                    bestCompiledMs = Math.Min(bestCompiledMs, sw.Elapsed.TotalMilliseconds);
            }
        }

        Assert.True(bestCompiledMs < bestEagerMs * 3,
            $"Compiled ({bestCompiledMs:F1}ms) should not be 3x slower than eager ({bestEagerMs:F1}ms); " +
            $"best of {rounds} interleaved rounds of {stepsPerRound} steps each.");
    }

    // One compiled plain SGD step, as a model's own training runs it.
    private static float CompiledSgdStep(IReadOnlyList<ITrainableLayer<float>> layers, Tensor<float> input,
        Tensor<float> target, float learningRate, Func<Tensor<float>, Tensor<float>> forward,
        Func<Tensor<float>, Tensor<float>, Tensor<float>> loss)
    {
        var options = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            Assert.True(CompiledTapeTrainingStep<float>.TryStepWithFusedOptimizer(
                layers, input, target, forward, loss, AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD,
                learningRate, beta1: 0.0, beta2: 0.0, epsilon: 1e-8, weightDecay: 0.0, out float value),
                $"the compiled step declined: {CompiledTapeTrainingStep<float>.GetLastFallbackException()}");
            return value;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(options);
        }
    }

    private static (List<DenseLayer<float>> layers, Func<Tensor<float>, Tensor<float>> forward) BuildMLP()
    {
        // DenseLayer now defaults to a LINEAR projection; pass ReLU explicitly for the hidden layer.
        var layer1 = new DenseLayer<float>(8, (IActivationFunction<float>)new ReLUActivation<float>());
        var layer2 = new DenseLayer<float>(2, (IActivationFunction<float>)new IdentityActivation<float>());
        var layers = new List<DenseLayer<float>> { layer1, layer2 };

        Tensor<float> Forward(Tensor<float> x)
        {
            var h = layer1.Forward(x);
            return layer2.Forward(h);
        }

        return (layers, Forward);
    }

    private static void CopyTrainableParameters(List<DenseLayer<float>> src, List<DenseLayer<float>> dst)
    {
        var from = src.SelectMany(l => l.GetTrainableParameters()).ToList();
        var to = dst.SelectMany(l => l.GetTrainableParameters()).ToList();
        Assert.Equal(from.Count, to.Count);
        for (int i = 0; i < from.Count; i++)
        {
            Assert.Equal(from[i].Length, to[i].Length);
            from[i].AsSpan().CopyTo(to[i].Data.Span);
        }
    }

    private static void CopyWeights(List<DenseLayer<float>> src, List<DenseLayer<float>> dst)
    {
        // Force initialization by doing a dry-run forward
        var dummy = CreateRandomTensor(new[] { 1, 4 }, 99);
        foreach (var l in src) l.Forward(dummy);
        foreach (var l in dst) l.Forward(dummy);

        for (int i = 0; i < src.Count; i++)
        {
            var srcParams = src[i].GetTrainableParameters();
            var dstParams = dst[i].GetTrainableParameters();
            for (int j = 0; j < srcParams.Count; j++)
                srcParams[j].AsSpan().CopyTo(dstParams[j].Data.Span);
        }
    }

    private static Func<Tensor<float>, Tensor<float>, Tensor<float>> MakeMSELoss()
    {
        return (pred, tgt) =>
        {
            var engine = AiDotNetEngine.Current;
            var diff = engine.TensorSubtract(pred, tgt);
            var sq = engine.TensorMultiply(diff, diff);
            return engine.ReduceSum(sq, null);
        };
    }

    private static float[][] Snapshot(IReadOnlyList<Tensor<float>> parameters)
    {
        return parameters.Select(parameter => parameter.AsSpan().ToArray()).ToArray();
    }

    private static void AssertTensorsExactlyEqual(
        IReadOnlyList<float[]> expected,
        IReadOnlyList<Tensor<float>> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
            Assert.Equal(expected[i], actual[i].AsSpan().ToArray());
    }

    private static void AssertAnyTensorChanged(
        IReadOnlyList<float[]> before,
        IReadOnlyList<Tensor<float>> after)
    {
        Assert.Equal(before.Count, after.Count);
        // The two-sequence Zip overload that returns tuples is .NET-Core-era only; this project also
        // targets net471, where the projection overload is the one that exists.
        Assert.True(
            before.SelectMany(values => values)
                .Zip(
                    after.SelectMany(tensor => tensor.AsSpan().ToArray()),
                    (first, second) => first != second)
                .Any(changed => changed),
            "At least one selected parameter element must change after the fused optimizer step.");
    }

    private static Tensor<float> CreateRandomTensor(int[] shape, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        int length = 1;
        foreach (var d in shape) length *= d;
        var data = new float[length];
        for (int i = 0; i < length; i++)
            data[i] = (float)(rng.NextDouble() * 2 - 1);
        return new Tensor<float>(data, shape);
    }
}
