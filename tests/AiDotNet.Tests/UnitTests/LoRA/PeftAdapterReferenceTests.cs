using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.LoRA;

/// <summary>
/// Reference behaviour of PEFT adapters against the papers / peft (issues #2911 and #2941): identity at
/// init, merged layer equal to the adapter's forward, trainable sizes, and the LoRA+ learning-rate ratio on
/// the standard NeuralNetwork training path.
/// </summary>
public class PeftAdapterReferenceTests
{
    private const int In = 8;
    private const int Out = 4;

    private static DenseLayer<double> Dense(int inputs, int outputs, int seed = 3)
    {
        var layer = new DenseLayer<double>(outputs, (IActivationFunction<double>)new IdentityActivation<double>());
        layer.ResolveFromShape(new[] { inputs });
        var rng = new Random(seed);
        var p = layer.GetParameters();
        var values = new double[p.Length];
        for (int i = 0; i < values.Length; i++) values[i] = rng.NextDouble() * 2 - 1;
        layer.SetParameters(new Vector<double>(values));
        return layer;
    }

    private static Tensor<double> Input(int inputs, int rows = 3, int seed = 11)
    {
        var rng = new Random(seed);
        var values = new double[rows * inputs];
        for (int i = 0; i < values.Length; i++) values[i] = rng.NextDouble() * 2 - 1;
        return new Tensor<double>(new[] { rows, inputs }, new Vector<double>(values));
    }

    private static double MaxAbsDiff(Tensor<double> a, Tensor<double> b)
    {
        Assert.Equal(a.Length, b.Length);
        var x = a.ToArray();
        var y = b.ToArray();
        double max = 0;
        for (int i = 0; i < x.Length; i++) max = Math.Max(max, Math.Abs(x[i] - y[i]));
        return max;
    }

    private static void Perturb(LoRAAdapterBase<double> adapter, int seed = 5, double amount = 0.3)
    {
        var rng = new Random(seed);
        var p = adapter.GetParameters().ToArray();
        for (int i = 0; i < p.Length; i++) p[i] += amount * (rng.NextDouble() * 2 - 1);
        adapter.SetParameters(new Vector<double>(p));
    }

    [Fact]
    public void LoHa_TrainsTwoRankRFactorPairs_And_StartsAsTheBaseLayer()
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var yBase = dense.Forward(x);
        var adapter = new LoHaAdapter<double>(dense, rank: 2, alpha: 4);

        // peft LoHaConfig: 2 r (in + out) = 48 trainable values for 8 -> 4 at r = 2 (was 2 r in out = 128).
        var shapes = adapter.GetTrainableParameters().Select(t => string.Join("x", t.Shape.ToArray())).ToArray();
        Assert.Equal(new[] { "8x2", "8x2", "2x4", "2x4" }, shapes);
        Assert.Equal(48, adapter.GetParameters().Length);
        Assert.True(MaxAbsDiff(adapter.Forward(x), yBase) < 1e-12);
    }

    [Fact]
    public void LoHa_MergedLayerMatchesTheAdapterAndTheHadamardFormula()
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var adapter = new LoHaAdapter<double>(dense, rank: 2, alpha: 4);
        Perturb(adapter);

        var y = adapter.Forward(x);
        Assert.True(MaxAbsDiff(y, adapter.MergeToOriginalLayer().Forward(x)) < 1e-12);

        // Reference: y = x W + b + x ((A1 B1) ⊙ (A2 B2)) * alpha / r.
        var f = adapter.GetTrainableParameters().Select(t => t.ToArray()).ToArray(); // A1 [8x2], A2 [8x2], B1 [2x4], B2 [2x4]
        var delta = new double[In * Out];
        for (int i = 0; i < In; i++)
            for (int o = 0; o < Out; o++)
            {
                double first = 0, second = 0;
                for (int r = 0; r < 2; r++)
                {
                    first += f[0][i * 2 + r] * f[2][r * Out + o];
                    second += f[1][i * 2 + r] * f[3][r * Out + o];
                }
                delta[i * Out + o] = first * second * 4.0 / 2;
            }
        var xs = x.ToArray();
        var expected = dense.Forward(x).ToArray();
        for (int row = 0; row < 3; row++)
            for (int o = 0; o < Out; o++)
                for (int i = 0; i < In; i++)
                    expected[row * Out + o] += xs[row * In + i] * delta[i * Out + o];
        Assert.True(MaxAbsDiff(y, new Tensor<double>(new[] { 3, Out }, new Vector<double>(expected))) < 1e-12);
    }

    [Theory]
    [InlineData(4, 2)]
    [InlineData(4, 16)]
    [InlineData(8, 16)]
    public void QaLora_MergedLayerComputesTheAdapterFunction(int bits, int groupSize)
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var adapter = new QALoRAAdapter<double>(dense, rank: 2, quantizationBits: bits, groupSize: groupSize, alpha: 4);
        Perturb(adapter);

        // Before the fix the merge quantized W + delta while the forward never quantized W:
        // gaps of 0.108, 0.191 and 0.013 for these three settings.
        Assert.True(MaxAbsDiff(adapter.Forward(x), adapter.MergeToOriginalLayer().Forward(x)) < 1e-10);
    }

    [Fact]
    public void QaLora_ForwardUsesTheGroupQuantizedBaseWeights()
    {
        const int group = 4;
        var dense = Dense(In, Out);
        var x = Input(In);
        var weights = dense.GetTrainableParameters()[0].ToArray(); // [in, out]
        var bias = dense.GetTrainableParameters()[1].ToArray();
        var adapter = new QALoRAAdapter<double>(dense, rank: 2, quantizationBits: 4, groupSize: group, alpha: 4);

        // Reference: asymmetric min-max 4-bit per output unit and per group of 4 input rows; B = 0 at init. A group
        // of 4 has interior values that 16 levels cannot represent, so skipping the quantization cannot pass.
        var q = new double[weights.Length];
        for (int start = 0; start < In; start += group)
            for (int o = 0; o < Out; o++)
            {
                double lo = double.MaxValue, hi = double.MinValue;
                for (int i = start; i < start + group; i++)
                {
                    lo = Math.Min(lo, weights[i * Out + o]);
                    hi = Math.Max(hi, weights[i * Out + o]);
                }

                double scale = (hi - lo) / 15;
                for (int i = start; i < start + group; i++)
                    q[i * Out + o] = Math.Round((weights[i * Out + o] - lo) / scale, MidpointRounding.ToEven) * scale + lo;
            }

        var xs = x.ToArray();
        var expected = new double[3 * Out];
        for (int r = 0; r < 3; r++)
            for (int o = 0; o < Out; o++)
            {
                double sum = bias[o];
                for (int i = 0; i < In; i++) sum += xs[r * In + i] * q[i * Out + o];
                expected[r * Out + o] = sum;
            }

        var expectedTensor = new Tensor<double>(new[] { 3, Out }, new Vector<double>(expected));
        Assert.True(MaxAbsDiff(dense.Forward(x), expectedTensor) > 1e-4, "The fixture's quantization error is too small to detect.");
        Assert.True(MaxAbsDiff(adapter.Forward(x), expectedTensor) < 1e-12);
    }

    [Fact]
    public void QaLora_AppliesTheCorrectionInsideTheBaseActivation()
    {
        // ReLU base, weights [0, 0.1, 1], bias -0.5, input [0, 1, 0], 2 bits, one group of 3, B = 0. Quantization
        // maps 0.1 to 0, so the merged layer computes relu(0 - 0.5) = 0. Adding the correction -0.1 after the ReLU
        // gave -0.1.
        var dense = new DenseLayer<double>(1, (IActivationFunction<double>)new ReLUActivation<double>());
        dense.ResolveFromShape(new[] { 3 });
        dense.SetParameters(new Vector<double>(new[] { 0.0, 0.1, 1.0, -0.5 }));
        var adapter = new QALoRAAdapter<double>(dense, rank: 1, quantizationBits: 2, groupSize: 3, alpha: 1);
        var x = new Tensor<double>(new[] { 1, 3 }, new Vector<double>(new[] { 0.0, 1.0, 0.0 }));

        Assert.Equal(0.0, adapter.Forward(x).ToArray()[0], 12);
        Assert.Equal(0.0, adapter.MergeToOriginalLayer().Forward(x).ToArray()[0], 12);
    }

    [Fact]
    public void LoraPlus_TrainMovesBRatioTimesFartherThanStandardLora()
    {
        var x = Input(In);
        var target = Input(Out, seed: 23);
        var changes = new List<(double[] A, double[] B)>();
        foreach (bool plus in new[] { false, true })
        {
            var dense = Dense(In, Out);
            LoRAAdapterBase<double> adapter = plus
                ? new LoRAPlusAdapter<double>(dense, 2, 4, learningRateRatio: 16.0)
                : new StandardLoRAAdapter<double>(dense, 2, 4);
            var loraValues = new double[adapter.LoRALayer.GetParameters().Length];
            for (int i = 0; i < loraValues.Length; i++) loraValues[i] = 0.1 * Math.Sin(i + 1.0);
            adapter.LoRALayer.SetParameters(new Vector<double>(loraValues));
            int aLength = adapter.LoRALayer.GetMatrixA().Rows * adapter.LoRALayer.GetMatrixA().Columns;

            var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: In, outputSize: Out, layers: new List<ILayer<double>> { adapter });
            var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.01 });
            new NeuralNetwork<double>(arch, sgd).Train(x, target);

            var after = adapter.LoRALayer.GetParameters().ToArray();
            var delta = after.Select((v, i) => v - loraValues[i]).ToArray();
            changes.Add((delta.Take(aLength).ToArray(), delta.Skip(aLength).ToArray()));
        }

        var (aStd, bStd) = changes[0];
        var (aPlus, bPlus) = changes[1];
        Assert.Contains(bStd, v => Math.Abs(v) > 1e-6);
        for (int i = 0; i < aStd.Length; i++) Assert.Equal(aStd[i], aPlus[i], 12);
        for (int i = 0; i < bStd.Length; i++) Assert.Equal(16.0 * bStd[i], bPlus[i], 10);
    }

    [Fact]
    public void Rosa_StartsAsTheBaseLayer()
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var yBase = dense.Forward(x);
        var adapter = new RoSAAdapter<double>(dense, rank: 2, alpha: 4);

        // RoSA (Nikdan et al. 2024) starts the sparse values at zero (was a 0.021 gap).
        Assert.True(MaxAbsDiff(adapter.Forward(x), yBase) < 1e-12);
    }

    [Fact]
    public void LoraXs_StartsAsTheBaseLayerAfterSvdInitialization()
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var yBase = dense.Forward(x);
        var adapter = new LoRAXSAdapter<double>(dense, rank: 2, alpha: 2);
        adapter.InitializeFromSVD(dense.GetTrainableParameters()[0].ToMatrix().Transpose());

        // R = I added the top-r principal component a second time (max change 1.21).
        Assert.True(MaxAbsDiff(adapter.Forward(x), yBase) < 1e-12);
    }

    [Fact]
    public void Mora_StartsAsTheBaseLayer()
    {
        var dense = Dense(8, 8);
        var x = Input(8);
        var yBase = dense.Forward(x);
        var adapter = new MoRAAdapter<double>(dense, rank: 2, alpha: 4);

        // MoRA's reference zero-initializes M (was a 3.85 gap).
        Assert.True(MaxAbsDiff(adapter.Forward(x), yBase) < 1e-12);
    }

    [Fact]
    public void DyLora_SetTrainingModeFalse_UsesTheDeterministicDeploymentRank()
    {
        var dense = Dense(In, Out);
        var x = Input(In);
        var adapter = new DyLoRAAdapter<double>(dense, maxRank: 4, activeRanks: new[] { 1, 2, 4 }, alpha: 4);
        Perturb(adapter);

        adapter.SetTrainingMode(false);

        Assert.False(adapter.IsTraining);
        var first = adapter.Forward(x);
        for (int i = 0; i < 8; i++) Assert.True(MaxAbsDiff(first, adapter.Forward(x)) < 1e-15);
        Assert.True(MaxAbsDiff(first, adapter.MergeToOriginalLayer().Forward(x)) < 1e-12);

        adapter.Train();
        Assert.True(adapter.IsTraining);
    }

    [Fact]
    public void TiedLora_SharedFactorsAreTrainableAndTheAdapterLearns()
    {
        TiedLoRAAdapter<double>.ResetSharedMatrices();
        TiedLoRAAdapter<double>.InitializeSharedMatrices(In, Out, 2, seed: 1);
        try
        {
            var dense = Dense(In, Out);
            var x = Input(In);
            var yBase = dense.Forward(x);
            var adapter = new TiedLoRAAdapter<double>(dense, rank: 2, layerIndex: 0, alpha: 4);
            var second = new TiedLoRAAdapter<double>(Dense(In, Out, seed: 9), rank: 2, layerIndex: 1, alpha: 4);

            // A (8x2), B (2x4) and the per-layer scale are on the tape; the tied factors are the same objects.
            var ps = adapter.GetTrainableParameters();
            Assert.Equal(3, ps.Count);
            Assert.Same(ps[0], second.GetTrainableParameters()[0]);
            Assert.Same(ps[1], second.GetTrainableParameters()[1]);

            var engine = AiDotNetEngine.Current;
            for (int step = 0; step < 50; step++)
            {
                TapeTrainingStepper<double>.EagerSgdObjectiveStep(
                    () => adapter.GetTrainableParameters(),
                    () =>
                    {
                        var y = adapter.Forward(x);
                        return engine.ReduceSum(engine.TensorMultiply(y, y), new[] { 0, 1 }, false);
                    },
                    0.01);
            }

            // Before the fix nothing reached the tape: the output never moved (0 vs 2.44 for standard LoRA).
            Assert.True(MaxAbsDiff(adapter.Forward(x), yBase) > 1e-2);
        }
        finally
        {
            TiedLoRAAdapter<double>.ResetSharedMatrices();
        }
    }
}
