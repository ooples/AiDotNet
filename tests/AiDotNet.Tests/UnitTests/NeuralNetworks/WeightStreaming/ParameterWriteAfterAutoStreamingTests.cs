using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.WeightStreaming;

/// <summary>
/// #3005 item 7: after automatic weight streaming chose a read-only reduced-precision store on the
/// first Predict, SetParameters / UpdateParameters threw. They must behave like PyTorch's
/// load_state_dict (the values written are the values read back), and a double model must not run
/// inference on bf16-rounded weights. The auto-streaming threshold is lowered per instance through
/// ApplyAutoDetectThresholdOverride (the hook WeightStreamingConfig.ThresholdParameters drives), so a
/// tiny network takes the same path a 109M-parameter one does.
/// </summary>
[Collection("WeightStreaming-Singleton")]
public class ParameterWriteAfterAutoStreamingTests : IDisposable
{
    public ParameterWriteAfterAutoStreamingTests()
    {
        NeuralNetworkBase<float>.ResetWeightStreamingForTests();
    }

    public void Dispose()
    {
        NeuralNetworkBase<float>.ResetWeightStreamingForTests();
    }

    private static FeedForwardNeuralNetwork<T> Build<T>()
    {
        var architecture = new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 8,
            outputSize: 3,
            layers: new List<ILayer<T>>
            {
                new DenseLayer<T>(outputSize: 16),
                new DenseLayer<T>(outputSize: 3),
            });
        return new FeedForwardNeuralNetwork<T>(architecture);
    }

    private static Tensor<T> Input<T>(Func<double, T> convert)
    {
        var input = new Tensor<T>(new[] { 1, 8 });
        var span = input.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = convert(0.1 * (i + 1) - 0.35);
        return input;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Float_SetParametersAfterAutoStreamedPredict_WritesExactValues()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Build<float>();
        model.ApplyAutoDetectThresholdOverride(1);
        var input = Input(v => (float)v);
        model.Predict(input);
        Assert.True(model.WeightStreamingAutoDetected, "The lowered threshold must engage automatic streaming.");

        // Distinct values that bf16 cannot represent (1 + 2^-20 needs 20 significand bits).
        var original = model.GetParameters();
        var written = new Vector<float>(original.Length);
        for (int i = 0; i < written.Length; i++) written[i] = 1f + (i + 1) * (1f / (1 << 20));

        model.SetParameters(written);   // threw InvalidOperationException before the fix
        var readBack = model.GetParameters();
        for (int i = 0; i < written.Length; i++) Assert.Equal(written[i], readBack[i]);

        model.UpdateParameters(original);
        model.Predict(input);
        var restored = model.GetParameters();
        for (int i = 0; i < original.Length; i++) Assert.Equal(original[i], restored[i]);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Double_AutoStreamedPredict_MatchesTheInMemoryModelExactly()
    {
        await System.Threading.Tasks.Task.Yield();
        var streamed = Build<double>();
        var reference = Build<double>();
        reference.DisableAutoStreaming();
        reference.SetParameters(streamed.GetParameters());
        streamed.ApplyAutoDetectThresholdOverride(1);

        var input = Input(v => v);
        var expected = reference.Predict(input).ToArray();
        var actual = streamed.Predict(input).ToArray();
        Assert.True(streamed.WeightStreamingAutoDetected, "The lowered threshold must engage automatic streaming.");

        // bf16 rounding of the weights would perturb the output at about 1e-3 relative.
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);

        streamed.SetParameters(reference.GetParameters());
        Assert.Equal(reference.GetParameters().ToArray(), streamed.GetParameters().ToArray());
    }

    [Fact]
    public void Double_ResolveInferenceStoreDtype_KeepsFullPrecisionWhileFp64Fits()
    {
        const long GiB = 1024L * 1024 * 1024;
        // 1B double params = 8 GB of fp64 weights, inside an 11 GB budget.
        Assert.Equal(StreamingStoreDtype.FullPrecision,
            NeuralNetworkBase<double>.ResolveInferenceStoreDtype(1_000_000_000L, 11 * GiB, sizeof(double)));
        // 2B double params = 16 GB of fp64: no longer fits, so the reduced-precision ladder applies.
        Assert.Equal(StreamingStoreDtype.Bf16,
            NeuralNetworkBase<double>.ResolveInferenceStoreDtype(2_000_000_000L, 11 * GiB, sizeof(double)));
        // fp32 models keep the documented #1622 ladder.
        Assert.Equal(StreamingStoreDtype.Bf16,
            NeuralNetworkBase<float>.ResolveInferenceStoreDtype(1_000_000_000L, 11 * GiB));
    }
}
