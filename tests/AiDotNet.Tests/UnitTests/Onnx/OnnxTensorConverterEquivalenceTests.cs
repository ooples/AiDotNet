using System;
using System.Linq;
using AiDotNet.Onnx;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Onnx;

/// <summary>
/// The ONNX tensor converters now convert whole buffers in one call. These round-trip float, double, long and int
/// tensors (and the batch-dimension helpers) for float and double element types.
/// </summary>
public class OnnxTensorConverterEquivalenceTests
{
    private static readonly double[] Values = { 1.5, -2.0, 0.25, 3.0, -0.5, 4.0 };

    [Fact]
    public void RoundTrip_Double() => AssertRoundTrip<double>(v => v);

    [Fact]
    public void RoundTrip_Float() => AssertRoundTrip<float>(v => (float)v);

    private static void AssertRoundTrip<T>(Func<double, T> convert)
    {
        var tensor = new Tensor<T>(Values.Select(convert).ToArray(), new[] { 2, 3 });

        var asFloat = OnnxTensorConverter.ToOnnxFloat(tensor);
        Assert.Equal(Values.Select(v => (float)v).ToArray(), asFloat.Buffer.ToArray());
        AssertSame(Values, OnnxTensorConverter.FromOnnxFloat<T>(asFloat), new[] { 2, 3 });

        var asDouble = OnnxTensorConverter.ToOnnxDouble(tensor);
        Assert.Equal(Values, asDouble.Buffer.ToArray());
        AssertSame(Values, OnnxTensorConverter.FromOnnxDouble<T>(asDouble), new[] { 2, 3 });

        var asLong = OnnxTensorConverter.ToOnnxLong(tensor);
        Assert.Equal(Values.Select(v => (long)v).ToArray(), asLong.Buffer.ToArray());
        AssertSame(Values.Select(v => (double)(long)v).ToArray(), OnnxTensorConverter.FromOnnxLong<T>(asLong), new[] { 2, 3 });

        var asInt = OnnxTensorConverter.ToOnnxInt(tensor);
        Assert.Equal(Values.Select(v => (int)v).ToArray(), asInt.Buffer.ToArray());
        AssertSame(Values.Select(v => (double)(int)v).ToArray(), OnnxTensorConverter.FromOnnxInt<T>(asInt), new[] { 2, 3 });

        var batched = OnnxTensorConverter.ToOnnxFloatWithBatch(tensor);
        Assert.Equal(new[] { 1, 2, 3 }, batched.Dimensions.ToArray());
        AssertSame(Values, OnnxTensorConverter.FromOnnxFloatRemoveBatch<T>(batched), new[] { 2, 3 });
    }

    private static void AssertSame<T>(double[] expected, Tensor<T> actual, int[] shape)
    {
        Assert.Equal(shape, actual.Shape.ToArray());
        var values = actual.ToArray();
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], Convert.ToDouble(values[i]));
        }
    }
}
