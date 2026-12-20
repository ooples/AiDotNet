using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

public sealed class LayerParameterRoundTripTests
{
    [Fact]
    public async Task SetParameters_ConcreteRegistryWithDeferredInput_RoundTripsWithoutGrowing()
    {
        await Task.Yield();

        var layer = new DuelingCombinationLayer<double>(featureDim: 8, actionSize: 3, seed: 17);
        var original = layer.GetParameters();

        layer.SetParameters(original);
        var firstRoundTrip = layer.GetParameters();
        layer.SetParameters(firstRoundTrip);
        var secondRoundTrip = layer.GetParameters();

        Assert.Equal(original.Length, firstRoundTrip.Length);
        Assert.Equal(original.Length, secondRoundTrip.Length);
        Assert.Equal(original.Length, layer.ParameterCount);
        Assert.Equal(original.ToArray(), secondRoundTrip.ToArray());
    }

    [Fact]
    public void ShapePreservingLayer_DeserializeRestoresBothResolvedShapes()
    {
        var source = new ActivationLayer<double>(
            (IActivationFunction<double>)new IdentityActivation<double>());
        source.ResolveFromShape([3, 5]);
        int[] expectedInputShape = source.GetInputShape();
        int[] expectedOutputShape = source.GetOutputShape();
        Assert.Equal(expectedInputShape, expectedOutputShape);
        Assert.All(expectedInputShape, dimension => Assert.True(dimension > 0));

        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            source.Serialize(writer);
            writer.Flush();
        }

        var restored = new ActivationLayer<double>(
            (IActivationFunction<double>)new IdentityActivation<double>());
        stream.Position = 0;
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        restored.Deserialize(reader);

        Assert.Equal(expectedInputShape, restored.GetInputShape());
        Assert.Equal(expectedOutputShape, restored.GetOutputShape());
        Assert.Equal(stream.Length, stream.Position);
    }

    // A clone's fresh copy resolves its convolution against a small shape probe while the source resolved
    // against the real input. Restoring the source into it must move the output extent with the input, or
    // the copy is a mixed-shape node and the copy-on-write clone rejects it.
    [Fact]
    public void Convolution_DeserializedAtADifferentResolution_TakesTheSourcesInputAndOutputShapes()
    {
        var identity = (IActivationFunction<double>)new IdentityActivation<double>();
        var source = new ConvolutionalLayer<double>(4, 3, 2, 1, identity);
        source.RandomSeed = 11;
        var input = Tensor<double>.CreateRandom(1, 3, 20, 24);
        var expected = source.Forward(input);

        var restored = new ConvolutionalLayer<double>(4, 3, 2, 1, identity);
        restored.RandomSeed = 29;
        restored.Forward(Tensor<double>.CreateRandom(1, 3, 8, 8));
        Assert.NotEqual(source.GetOutputShape(), restored.GetOutputShape());

        Deserialize(restored, Serialize(source));

        Assert.Equal(source.GetInputShape(), restored.GetInputShape());
        Assert.Equal(source.GetOutputShape(), restored.GetOutputShape());
        Assert.Equal(source.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(expected.ToArray(), restored.Forward(input).ToArray());
    }

    [Fact]
    public void FloatLayer_SerializesParametersAsDoubles_AndRestoresThemBitExactly()
    {
        // #1622: parameter values are written and read a 4096-value block at a time. The payload must still be the
        // per-value double format (an int count, then each value widened to a little-endian double), and every value
        // must come back bit-exactly, across block boundaries and for signed zero, subnormal and extreme values.
        var source = new DenseLayer<float>(outputSize: 80);
        source.Forward(new AiDotNet.Tensors.LinearAlgebra.Tensor<float>(new[] { 2, 70 }));
        var values = source.GetParameters().ToArray();
        Assert.True(values.Length > 4096, "the layer must span more than one block");
        var specials = new[] { -0f, float.Epsilon, float.MaxValue, -float.MaxValue, 1e-40f, 0.1f, -3.3e-39f };
        for (int i = 0; i < specials.Length; i++) values[4093 + i] = specials[i];
        source.SetParameters(AiDotNet.Tensors.LinearAlgebra.Vector<float>.FromArray(values));
        values = source.GetParameters().ToArray();

        var bytes = Serialize(source);
        var expected = new List<byte>(BitConverter.GetBytes(values.Length));
        foreach (var v in values) expected.AddRange(BitConverter.GetBytes((double)v));
        Assert.True(Contains(bytes, expected.ToArray()), "the payload must hold the count and every value as a double");

        var restored = new DenseLayer<float>(outputSize: 80);
        Deserialize(restored, bytes);
        var back = restored.GetParameters().ToArray();
        Assert.Equal(values.Length, back.Length);
        for (int i = 0; i < values.Length; i++)
            Assert.Equal(BitConverter.ToInt32(BitConverter.GetBytes(values[i]), 0), BitConverter.ToInt32(BitConverter.GetBytes(back[i]), 0));
    }

    [Fact]
    public void DoubleLayer_SerializesParametersAsDoubles_AndRestoresThemBitExactly()
    {
        var source = new DenseLayer<double>(outputSize: 80);
        source.Forward(new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 2, 70 }));
        var values = source.GetParameters().ToArray();
        var specials = new[] { -0d, double.Epsilon, double.MaxValue, -double.MaxValue, 1e-310, 0.1 };
        for (int i = 0; i < specials.Length; i++) values[4094 + i] = specials[i];
        source.SetParameters(AiDotNet.Tensors.LinearAlgebra.Vector<double>.FromArray(values));
        values = source.GetParameters().ToArray();

        var bytes = Serialize(source);
        var expected = new List<byte>(BitConverter.GetBytes(values.Length));
        foreach (var v in values) expected.AddRange(BitConverter.GetBytes(v));
        Assert.True(Contains(bytes, expected.ToArray()), "the payload must hold the count and every value as a double");

        var restored = new DenseLayer<double>(outputSize: 80);
        Deserialize(restored, bytes);
        var back = restored.GetParameters().ToArray();
        Assert.Equal(values.Length, back.Length);
        for (int i = 0; i < values.Length; i++)
            Assert.Equal(BitConverter.DoubleToInt64Bits(values[i]), BitConverter.DoubleToInt64Bits(back[i]));
    }

    // A restore marks only the layer it is about to overwrite (#1622): a layer it is not restoring keeps drawing its
    // initial values, and an inactive (default) scope must not clear a mark an outer scope set.
    [Fact]
    public void RestoreScope_MarksOnlyTheLayerBeingRestored()
    {
        var restoring = new DenseLayer<double>(4);
        var other = new DenseLayer<double>(4);

        using (AiDotNet.Helpers.DeserializationHelper.InitializationOverwrittenByRestore(restoring))
        {
            Assert.True(AiDotNet.Helpers.DeserializationHelper.IsInitializationOverwrittenByRestore(restoring));
            Assert.False(AiDotNet.Helpers.DeserializationHelper.IsInitializationOverwrittenByRestore(other));

            using (default(AiDotNet.Helpers.DeserializationHelper.InitializationOverwrittenByRestoreScope))
            {
            }

            Assert.True(AiDotNet.Helpers.DeserializationHelper.IsInitializationOverwrittenByRestore(restoring));
        }

        Assert.False(AiDotNet.Helpers.DeserializationHelper.IsInitializationOverwrittenByRestore(restoring));
    }

    // The opted-in layers skip their random draw while a restore builds them, so the restore alone must supply every
    // value: a layer restored into a fresh, unresolved instance has to match its source bit for bit, in parameters and
    // in its forward pass.
    [Fact]
    public void DenseAndConvolution_RestoredIntoFreshLayers_MatchTheirSourcesExactly()
    {
        var dense = new DenseLayer<double>(6);
        dense.RandomSeed = 5;
        var denseInput = Tensor<double>.CreateRandom(2, 7);
        var denseExpected = dense.Forward(denseInput);
        var restoredDense = new DenseLayer<double>(6);
        Deserialize(restoredDense, Serialize(dense));
        Assert.Equal(dense.GetParameters().ToArray(), restoredDense.GetParameters().ToArray());
        Assert.Equal(denseExpected.ToArray(), restoredDense.Forward(denseInput).ToArray());

        var identity = (IActivationFunction<double>)new IdentityActivation<double>();
        var convolution = new ConvolutionalLayer<double>(4, 3, 1, 1, identity);
        convolution.RandomSeed = 7;
        var convolutionInput = Tensor<double>.CreateRandom(1, 2, 6, 6);
        var convolutionExpected = convolution.Forward(convolutionInput);
        var restoredConvolution = new ConvolutionalLayer<double>(4, 3, 1, 1, identity);
        Deserialize(restoredConvolution, Serialize(convolution));
        Assert.Equal(convolution.GetParameters().ToArray(), restoredConvolution.GetParameters().ToArray());
        Assert.Equal(convolutionExpected.ToArray(), restoredConvolution.Forward(convolutionInput).ToArray());
    }

    private static byte[] Serialize(LayerBase<float> layer) => SerializeCore(layer.Serialize);

    private static byte[] Serialize(LayerBase<double> layer) => SerializeCore(layer.Serialize);

    private static byte[] SerializeCore(Action<BinaryWriter> serialize)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            serialize(writer);
            writer.Flush();
        }
        return stream.ToArray();
    }

    private static void Deserialize<T>(LayerBase<T> layer, byte[] bytes)
    {
        using var stream = new MemoryStream(bytes);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        layer.Deserialize(reader);
        Assert.Equal(stream.Length, stream.Position);
    }

    private static bool Contains(byte[] haystack, byte[] needle)
    {
        for (int start = 0; start + needle.Length <= haystack.Length; start++)
        {
            int i = 0;
            while (i < needle.Length && haystack[start + i] == needle[i]) i++;
            if (i == needle.Length) return true;
        }
        return false;
    }
}
