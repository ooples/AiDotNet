using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Attention;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// The attention-sink-free sigmoid output gate (Qiu et al., NeurIPS 2025, arXiv:2505.06708, variant G1) on
/// <see cref="AttentionLayer{T}"/>, <see cref="GroupedQueryAttentionLayer{T}"/> and
/// <see cref="GatedDeltaProductLayer{T}"/>: off changes nothing, on adds the documented weights, the tape gradient
/// of the gate weights and of the input matches central differences, the gate never amplifies, and the flag
/// survives cloning.
/// </summary>
public class AttentionSinkFreeSigmoidGateTests
{
    private const int Batch = 2;
    private const int Seq = 3;

    private static IEngine Engine => AiDotNetEngine.Current;

    public enum Kind { Attention, GroupedQuery, GatedDeltaProduct }

    private static int ModelDim(Kind kind) => kind == Kind.Attention ? 5 : 8;

    private static LayerBase<double> Create(Kind kind) => kind switch
    {
        Kind.Attention => new AttentionLayer<double>(4, (IActivationFunction<double>?)null),
        Kind.GroupedQuery => new GroupedQueryAttentionLayer<double>(Seq, 8, numHeads: 4, numKVHeads: 2),
        _ => new GatedDeltaProductLayer<double>(Seq, modelDimension: 8, numHeads: 2, numHouseholders: 2),
    };

    private static void SetGate(LayerBase<double> layer, bool on) =>
        ((IAttentionSinkFreeGatedLayer)layer).UseAttentionSinkFreeSigmoidGate = on;

    /// <summary>The tensor the gate multiplies by: W_θ, or for Gated DeltaProduct its existing output-gate weight.</summary>
    private static Tensor<double> GateWeights(LayerBase<double> layer, Kind kind)
    {
        string field = kind switch
        {
            Kind.Attention => "_Wg",
            Kind.GroupedQuery => "_sinkFreeGateWeights",
            _ => "_outputGateWeights",
        };
        var info = layer.GetType().GetField(field, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(info);
        var value = info?.GetValue(layer) as Tensor<double>;
        Assert.NotNull(value);
        return value ?? throw new InvalidOperationException(field);
    }

    private static Tensor<double> RandomTensor(int[] shape, int seed, double scale = 1.0)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        return t;
    }

    private static Tensor<double> Input(Kind kind, int seed) => RandomTensor(new[] { Batch, Seq, ModelDim(kind) }, seed);

    private static void Randomize(LayerBase<double> layer, int seed)
    {
        var p = layer.GetParameters();
        var rng = RandomHelper.CreateSeededRandom(seed);
        var span = p.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = (rng.NextDouble() * 2.0 - 1.0) * 0.5;
        layer.SetParameters(p);
    }

    private static double[] Values(Tensor<double> t) => Enumerable.Range(0, t.Length).Select(t.GetFlat).ToArray();

    [Theory]
    [InlineData(Kind.Attention)]
    [InlineData(Kind.GroupedQuery)]
    [InlineData(Kind.GatedDeltaProduct)]
    public void GateOff_IsTheDefault_AndTogglingBackOffChangesNothing(Kind kind)
    {
        var reference = Create(kind);
        Assert.False(((IAttentionSinkFreeGatedLayer)reference).UseAttentionSinkFreeSigmoidGate);
        var x = Input(kind, 11);
        _ = reference.Forward(x);
        Randomize(reference, 3);

        var toggled = Create(kind);
        _ = toggled.Forward(x);
        toggled.SetParameters(reference.GetParameters());
        SetGate(toggled, true);
        _ = toggled.Forward(x);
        SetGate(toggled, false);

        Assert.Equal(reference.ParameterCount, toggled.ParameterCount);
        Assert.Equal(Values(reference.Forward(x)), Values(toggled.Forward(x)));
        Assert.False(reference.GetMetadata().ContainsKey(AttentionSinkFreeOutputGate.MetadataKey));
    }

    [Fact]
    public void GateOff_ParameterCountsMatchTheUngatedLayouts()
    {
        var attention = Create(Kind.Attention);
        _ = attention.Forward(Input(Kind.Attention, 1));
        Assert.Equal(4 * 4 * 5, attention.ParameterCount); // Wq, Wk, Wv [4,5] and Wo [5,4]

        var gqa = Create(Kind.GroupedQuery);
        // Q [8,8] + K,V [8,4] + O [8,8] + output bias 8.
        Assert.Equal(64 + 32 + 32 + 64 + 8, gqa.ParameterCount);
    }

    [Theory]
    [InlineData(Kind.Attention, 5 * 4)]
    [InlineData(Kind.GroupedQuery, 8 * 8)]
    [InlineData(Kind.GatedDeltaProduct, 0)]
    public void GateOn_AddsExactlyTheGateWeights(Kind kind, int added)
    {
        var layer = Create(kind);
        var x = Input(kind, 5);
        _ = layer.Forward(x);
        long before = layer.ParameterCount;

        SetGate(layer, true);
        var y = layer.Forward(x);

        Assert.Equal(before + added, layer.ParameterCount);
        Assert.Equal(layer.ParameterCount, layer.GetParameters().Length);
        Assert.All(Values(y), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v)));
        Assert.Equal(bool.TrueString, layer.GetMetadata()[AttentionSinkFreeOutputGate.MetadataKey]);
    }

    [Fact]
    public void AttentionLayer_GateSetBeforeTheFirstForward_IsAllocatedOnResolution()
    {
        var layer = new AttentionLayer<double>(4, (IActivationFunction<double>?)null) { UseAttentionSinkFreeSigmoidGate = true };
        _ = layer.Forward(Input(Kind.Attention, 2));
        Assert.Equal(4 * 4 * 5 + 5 * 4, layer.ParameterCount);
    }

    [Fact]
    public void GroupedQuery_DeferredAllocation_AllocatesTheGateWithTheOtherWeights()
    {
        var layer = new GroupedQueryAttentionLayer<double>(Seq, 8, numHeads: 4, numKVHeads: 2, deferAllocation: true)
        {
            UseAttentionSinkFreeSigmoidGate = true
        };
        var y = layer.Forward(Input(Kind.GroupedQuery, 4));
        Assert.Equal(64 + 32 + 32 + 64 + 8 + 64, layer.ParameterCount);
        Assert.All(Values(y), v => Assert.False(double.IsNaN(v)));
    }

    [Theory]
    [InlineData(Kind.Attention, true)]
    [InlineData(Kind.GroupedQuery, true)]
    [InlineData(Kind.GatedDeltaProduct, true)]
    public void GateOn_TapeGradientsOfGateWeightsAndInput_MatchCentralDifferences(Kind kind, bool gateOn)
    {
        var layer = Create(kind);
        SetGate(layer, gateOn);
        var x = Input(kind, 21);
        _ = layer.Forward(x);
        Randomize(layer, 9);

        var gate = gateOn ? GateWeights(layer, kind) : x;
        var cotangent = RandomTensor(layer.Forward(x)._shape, 33);

        Tensor<double>? gateGrad;
        Tensor<double>? inputGrad;
        using (var tape = new GradientTape<double>())
        {
            var y = layer.Forward(x);
            var loss = Engine.ReduceSum(Engine.TensorMultiply(y, cotangent), Enumerable.Range(0, y.Rank).ToArray(), keepDims: false);
            var grads = tape.ComputeGradients(loss, gateOn ? new[] { gate, x } : new[] { x });
            grads.TryGetValue(gate, out gateGrad);
            grads.TryGetValue(x, out inputGrad);
        }

        // AttentionLayer's own forward does not carry an input gradient on the tape through its Q/K/V path (with
        // the gate off the input receives none at all), so for it only the gate weights are checked here; the gate's
        // input path is the shared helper also checked through GroupedQueryAttention and GatedDeltaProduct.
        bool checkInput = kind != Kind.Attention;
        Assert.NotNull(gateGrad);
        if (checkInput) Assert.NotNull(inputGrad);
        if (gateGrad is null) return;

        double Objective()
        {
            var y = layer.Forward(x);
            double total = 0;
            for (int i = 0; i < y.Length; i++) total += y.GetFlat(i) * cotangent.GetFlat(i);
            return total;
        }

        void Check(Tensor<double> target, Tensor<double> analytic, string label)
        {
            const double eps = 1e-5;
            var span = target.AsWritableSpan();
            int stride = Math.Max(1, span.Length / 7);
            for (int i = 0; i < span.Length; i += stride)
            {
                double original = span[i];
                span[i] = original + eps;
                target.IncrementVersion();
                Engine.InvalidatePersistentTensor(target);
                double up = Objective();
                span[i] = original - eps;
                target.IncrementVersion();
                Engine.InvalidatePersistentTensor(target);
                double down = Objective();
                span[i] = original;
                target.IncrementVersion();
                Engine.InvalidatePersistentTensor(target);

                double numeric = (up - down) / (2 * eps);
                double tapeValue = analytic.GetFlat(i);
                double error = Math.Abs(numeric - tapeValue);
                double scale = Math.Max(Math.Abs(numeric), Math.Abs(tapeValue));
                Assert.True(error <= 1e-6 || error <= 1e-4 * scale,
                    $"{kind} {label}[{i}]: tape {tapeValue:G10}, central difference {numeric:G10}");
            }
        }

        if (gateOn) Check(gate, gateGrad, "gate weights");
        if (checkInput && inputGrad is not null) Check(x, inputGrad, "input");
    }

    [Fact]
    public void Gate_NeverAmplifies_AndMatchesTheClosedForm()
    {
        var y = RandomTensor(new[] { 6, 8 }, 1, scale: 3.0);
        var x = RandomTensor(new[] { 6, 5 }, 2);
        var w = RandomTensor(new[] { 5, 8 }, 3, scale: 2.0);
        var b = RandomTensor(new[] { 8 }, 4);

        var gated = AttentionSinkFreeOutputGate.Apply(Engine, y, x, w, b);

        for (int n = 0; n < 6; n++)
        {
            for (int f = 0; f < 8; f++)
            {
                double logit = b.GetFlat(f);
                for (int d = 0; d < 5; d++) logit += x.GetFlat(n * 5 + d) * w.GetFlat(d * 8 + f);
                double expected = y.GetFlat(n * 8 + f) / (1.0 + Math.Exp(-logit));
                double actual = gated.GetFlat(n * 8 + f);
                Assert.Equal(expected, actual, 10);
                Assert.True(Math.Abs(actual) <= Math.Abs(y.GetFlat(n * 8 + f)));
            }
        }
    }

    [Fact]
    public void Gate_RejectsMismatchedShapes()
    {
        var y = new Tensor<double>(new[] { 4, 8 });
        Assert.Throws<ArgumentException>(() =>
            AttentionSinkFreeOutputGate.Apply(Engine, y, new Tensor<double>(new[] { 4, 5 }), new Tensor<double>(new[] { 5, 7 })));
        Assert.Throws<ArgumentException>(() =>
            AttentionSinkFreeOutputGate.Apply(Engine, y, new Tensor<double>(new[] { 3, 5 }), new Tensor<double>(new[] { 5, 8 })));
    }

    [Theory]
    [InlineData(Kind.Attention)]
    [InlineData(Kind.GroupedQuery)]
    [InlineData(Kind.GatedDeltaProduct)]
    public void GatedLayer_CloneKeepsTheGateAndItsWeights(Kind kind)
    {
        var layer = Create(kind);
        SetGate(layer, true);
        var x = Input(kind, 41);
        _ = layer.Forward(x);
        Randomize(layer, 17);
        var expected = Values(layer.Forward(x));

        var clone = layer.Clone();

        Assert.True(((IAttentionSinkFreeGatedLayer)clone).UseAttentionSinkFreeSigmoidGate);
        Assert.Equal(layer.ParameterCount, clone.ParameterCount);
        Assert.Equal(expected, Values(clone.Forward(x)));
    }

    [Fact]
    public void GatedDeltaProduct_SigmoidGateChangesTheOutputButNotTheParameters()
    {
        var layer = Create(Kind.GatedDeltaProduct);
        var x = Input(Kind.GatedDeltaProduct, 7);
        Randomize(layer, 5);
        var before = layer.GetParameters().ToArray();
        var swish = Values(layer.Forward(x));

        SetGate(layer, true);
        var sigmoid = Values(layer.Forward(x));

        Assert.Equal(before, layer.GetParameters().ToArray());
        Assert.NotEqual(swish, sigmoid);
    }
}
