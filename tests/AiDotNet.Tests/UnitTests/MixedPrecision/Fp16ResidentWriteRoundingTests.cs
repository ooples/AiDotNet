using System;
using AiDotNet.ActivationFunctions;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MixedPrecision;

/// <summary>
/// Every write into an fp16-resident weight master must store the binary16 value, whichever path writes it.
/// On net471 <c>System.Half</c> is a polyfill that keeps the full float, so the bulk <c>ToHalfSpan</c> writes
/// (slot <c>CopyFrom</c> and the first <c>UpcastResidentWeight</c> downcast) stored unrounded values while the
/// scalar <c>WriteScalar</c> rounded: the same weight read back differently by write path, and a
/// <c>SetParameters(GetParameters())</c> round trip could change resident weights. On net10.0 these pass
/// trivially through the framework's own Half.
/// </summary>
public sealed class Fp16ResidentWriteRoundingTests
{
    // Not representable in fp16; the expected values are the nearest binary16 values, written out.
    private static readonly float[] Raw = { 1.0001f, -3.0004f, 0.1f };
    private static readonly float[] Rounded = { 1f, -3f, 0.0999755859375f };

    private static LayerBase<float>.TrainableParameterValueSlot NewResidentSlot()
        => new LayerBase<float>.TrainableParameterValueSlot(null, new Tensor<Half>(new[] { Raw.Length }));

    private static void AssertRounded(LayerBase<float>.TrainableParameterValueSlot slot)
    {
        for (int i = 0; i < Raw.Length; i++)
            Assert.Equal(Rounded[i], slot.ReadScalar(i));
    }

    [Fact]
    public void CopyFromSpan_StoresFp16Values()
    {
        var slot = NewResidentSlot();
        slot.CopyFrom(new ReadOnlySpan<float>(Raw));
        AssertRounded(slot);
    }

    [Fact]
    public void CopyFromTensor_StoresFp16Values()
    {
        var slot = NewResidentSlot();
        slot.CopyFrom(new Tensor<float>((float[])Raw.Clone(), new[] { Raw.Length }));
        AssertRounded(slot);
    }

    [Fact]
    public void WriteScalar_StoresFp16Values()
    {
        var slot = NewResidentSlot();
        for (int i = 0; i < Raw.Length; i++) slot.WriteScalar(i, Raw[i]);
        AssertRounded(slot);
    }

    [Fact]
    public void ResidentDowncast_StoresFp16Values_AndParameterRoundTripIsStable()
    {
        var layer = new DenseLayer<float>(64, (AiDotNet.Interfaces.IActivationFunction<float>)new IdentityActivation<float>());
        var input = new Tensor<float>(new[] { 1, 4 });
        layer.Forward(input); // sizes the lazy weights

        var raw = new Vector<float>(checked((int)layer.ParameterCount));
        for (int i = 0; i < raw.Length; i++) raw[i] = Raw[i % Raw.Length];
        layer.SetParameters(raw);

        // The next forward downcasts the weights into the resident fp16 master (UpcastResidentWeight).
        layer.LowPrecisionResident = true;
        layer.Forward(input);

        var resident = layer.GetParameters();
        int rounded = 0;
        for (int i = 0; i < resident.Length; i++)
        {
            float expectedRounded = Rounded[i % Raw.Length];
            Assert.True(resident[i] == raw[i] || resident[i] == expectedRounded,
                $"parameter {i}: {resident[i]} is neither the written {raw[i]} nor its fp16 value {expectedRounded}");
            if (resident[i] == expectedRounded) rounded++;
        }
        // The 4x64 weight matrix is resident; the biases may stay full precision.
        Assert.True(rounded >= 4 * 64, $"only {rounded} parameters hold their fp16 value after the resident downcast");

        // A round trip must not move any resident weight, and a raw restore must land on the same values.
        layer.SetParameters(resident);
        var afterRoundTrip = layer.GetParameters();
        layer.SetParameters(raw);
        var afterRawRestore = layer.GetParameters();
        for (int i = 0; i < resident.Length; i++)
        {
            Assert.Equal(resident[i], afterRoundTrip[i]);
            Assert.Equal(resident[i], afterRawRestore[i]);
        }
    }
}
