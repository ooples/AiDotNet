using System;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.FrameInterpolation;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.FrameInterpolation;

public class FrameInterpolationPairInputTests
{
    private static NeuralNetworkArchitecture<float> CreateArchitecture(int height = 16, int width = 16, int channels = 3) =>
        new(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputDepth: channels,
            inputHeight: height,
            inputWidth: width,
            outputSize: channels * height * width);

    private static Tensor<float> CreateDeterministicTensor(int[] shape, float seedOffset = 0.0f)
    {
        var tensor = new Tensor<float>(shape);
        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = ((i % 29) / 29.0f) + seedOffset;
        }
        return tensor;
    }

    private static void AssertAllFinite(Tensor<float> tensor)
    {
        var span = tensor.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            Assert.False(float.IsNaN(span[i]), $"Element {i} is NaN.");
            Assert.False(float.IsInfinity(span[i]), $"Element {i} is Infinity.");
        }
    }

    private static void AssertTensorsClose(Tensor<float> expected, Tensor<float> actual, float tolerance = 1e-5f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(
                Math.Abs(e[i] - a[i]) <= tolerance,
                $"Mismatch at index {i}: expected {e[i]}, actual {a[i]} (diff={Math.Abs(e[i] - a[i])}).");
        }
    }

    [Fact]
    public void UPRNet_Predict_SingleBatchedPairConcat_MatchesInterpolate()
    {
        var model = new UPRNet<float>(CreateArchitecture(16, 16), new UPRNetOptions { NumPyramidLevels = 2 });
        var input = CreateDeterministicTensor([1, 6, 16, 16]);

        var predicted = model.Predict(input);

        Assert.Equal(new[] { 1, 3, 16, 16 }, predicted.Shape.ToArray());
        AssertAllFinite(predicted);

        var frame0 = new Tensor<float>([1, 3, 16, 16]);
        var frame1 = new Tensor<float>([1, 3, 16, 16]);
        int frameLen = 3 * 16 * 16;
        input.AsSpan().Slice(0, frameLen).CopyTo(frame0.AsWritableSpan());
        input.AsSpan().Slice(frameLen, frameLen).CopyTo(frame1.AsWritableSpan());

        var direct = model.Interpolate(frame0, frame1, t: 0.5);
        AssertTensorsClose(direct, predicted);
    }

    [Fact]
    public void UPRNet_Predict_MultiBatchedPairConcat_MatchesPerItemPrediction()
    {
        var model = new UPRNet<float>(CreateArchitecture(16, 16), new UPRNetOptions { NumPyramidLevels = 2 });
        var batchInput = CreateDeterministicTensor([2, 6, 16, 16]);

        var batchOut = model.Predict(batchInput);

        Assert.Equal(new[] { 2, 3, 16, 16 }, batchOut.Shape.ToArray());
        AssertAllFinite(batchOut);

        int inItemLen = 6 * 16 * 16;
        int outItemLen = 3 * 16 * 16;
        for (int b = 0; b < 2; b++)
        {
            var singleIn = new Tensor<float>([1, 6, 16, 16]);
            batchInput.AsSpan().Slice(b * inItemLen, inItemLen).CopyTo(singleIn.AsWritableSpan());
            var singleOut = model.Predict(singleIn);

            var batchSlice = new Tensor<float>([1, 3, 16, 16]);
            batchOut.AsSpan().Slice(b * outItemLen, outItemLen).CopyTo(batchSlice.AsWritableSpan());
            AssertTensorsClose(singleOut, batchSlice, tolerance: 1e-4f);
        }
    }

    [Fact]
    public void UPRNet_Predict_BatchedPairConcat_SurvivesSerializeAndDeserialize()
    {
        var original = new UPRNet<float>(CreateArchitecture(16, 16), new UPRNetOptions { NumPyramidLevels = 2 });
        var input = CreateDeterministicTensor([1, 6, 16, 16]);
        var before = original.Predict(input);

        byte[] bytes = original.Serialize();
        var reloaded = new UPRNet<float>(CreateArchitecture(16, 16), new UPRNetOptions { NumPyramidLevels = 2 });
        reloaded.Deserialize(bytes);

        var after = reloaded.Predict(input);
        AssertTensorsClose(before, after, tolerance: 1e-6f);
    }

    [Fact]
    public void UPRNet_Predict_Rank4FrameSequence_StillInterpolatesSequence()
    {
        var model = new UPRNet<float>(CreateArchitecture(16, 16), new UPRNetOptions { NumPyramidLevels = 2 });
        var sequence = CreateDeterministicTensor([2, 3, 16, 16]);

        var output = model.Predict(sequence);

        Assert.Equal(new[] { 3, 3, 16, 16 }, output.Shape.ToArray());
        AssertAllFinite(output);
    }

    [Fact]
    public void VFIMamba_SixChannelSequence_InterpolatesAdjacentFrames()
    {
        var model = new VFIMamba<float>(CreateArchitecture(channels: 6));
        var sequence = CreateDeterministicTensor([2, 6, 16, 16]);
        var output = model.Predict(sequence);

        Assert.Equal(new[] { 3, 6, 16, 16 }, output.Shape.ToArray());
        AssertAllFinite(output);
    }

    [Fact]
    public void VFIMamba_Predict_BatchedPairConcat_InheritsBaseSupport()
    {
        var model = new VFIMamba<float>(
            CreateArchitecture(16, 16),
            new VFIMambaOptions { NumFeatures = 8, NumMambaBlocks = 1, StateDim = 4 });
        var single = CreateDeterministicTensor([1, 6, 16, 16]);
        var batch = CreateDeterministicTensor([2, 6, 16, 16]);

        var singleOut = model.Predict(single);
        var batchOut = model.Predict(batch);

        Assert.Equal(new[] { 1, 3, 16, 16 }, singleOut.Shape.ToArray());
        Assert.Equal(new[] { 2, 3, 16, 16 }, batchOut.Shape.ToArray());
        AssertAllFinite(singleOut);
        AssertAllFinite(batchOut);
    }
}
