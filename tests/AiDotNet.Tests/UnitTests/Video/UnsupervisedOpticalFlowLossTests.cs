using System;
using System.Collections.Generic;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using AiDotNet.Video.Motion;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video;

public class UnsupervisedOpticalFlowLossTests
{
    private const int Channels = 3;
    private const int Height = 16;
    private const int Width = 16;

    private static NeuralNetworkArchitecture<double> CreateFlowArchitecture(int height = Height, int width = Width)
        => new(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: height,
            inputWidth: width,
            inputDepth: Channels * 2,
            outputSize: 2);

    /// <summary>
    /// Creates a smooth textured RGB frame with a centered Gaussian blob plus spatial sine waves,
    /// shifted by (shiftX, shiftY) pixels: frame(x + shiftX, y + shiftY) == baseFrame(x, y).
    /// </summary>
    private static Tensor<double> CreateShiftedFrame(int channels, int height, int width, double shiftX, double shiftY)
    {
        var frame = new Tensor<double>([channels, height, width]);
        double cx = (width - 1) * 0.5 + shiftX;
        double cy = (height - 1) * 0.5 + shiftY;
        double sigmaSq = 2.0 * 3.0 * 3.0;

        for (int c = 0; c < channels; c++)
        {
            double phase = c * 0.7;
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    double dx = x - cx;
                    double dy = y - cy;
                    double blob = Math.Exp(-(dx * dx + dy * dy) / sigmaSq);
                    double wave = 0.25 * Math.Sin(0.45 * (x - shiftX) + phase) * Math.Cos(0.45 * (y - shiftY));
                    frame[c, y, x] = 0.5 + 0.4 * blob + wave;
                }
            }
        }

        return frame;
    }

    private static Tensor<double> CreateConstantFlow(int height, int width, double dx, double dy)
    {
        var flow = new Tensor<double>([2, height, width]);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                flow[0, y, x] = dx;
                flow[1, y, x] = dy;
            }
        }

        return flow;
    }

    private static Tensor<double> StackPair(Tensor<double> frame0, Tensor<double> frame1)
    {
        int c = frame0.Shape[0];
        int h = frame0.Shape[1];
        int w = frame0.Shape[2];
        var stacked = new Tensor<double>([2 * c, h, w]);
        for (int ch = 0; ch < c; ch++)
        {
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    stacked[ch, y, x] = frame0[ch, y, x];
                    stacked[c + ch, y, x] = frame1[ch, y, x];
                }
            }
        }

        return stacked;
    }

    private static List<Tensor<double>> CreateSyntheticClip(int numFrames = 3)
    {
        var frames = new List<Tensor<double>>(numFrames);
        for (int t = 0; t < numFrames; t++)
        {
            frames.Add(CreateShiftedFrame(Channels, Height, Width, shiftX: t * 1.0, shiftY: t * 0.5));
        }

        return frames;
    }

    private static OpticalFlowBase<double> CreateModelByName(string modelName)
    {
        var arch = CreateFlowArchitecture();
        return modelName switch
        {
            nameof(DKM<double>) => new DKM<double>(arch, new DKMOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(DPFlow<double>) => new DPFlow<double>(arch, new DPFlowOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(FlowDiffuser<double>) => new FlowDiffuser<double>(arch, new FlowDiffuserOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(FlowFormerPlusPlus<double>) => new FlowFormerPlusPlus<double>(arch, new FlowFormerPlusPlusOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(MemFlow<double>) => new MemFlow<double>(arch, new MemFlowOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(RPKNet<double>) => new RPKNet<double>(arch, new RPKNetOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(UniMatch<double>) => new UniMatch<double>(arch, new UniMatchOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(VideoFlow<double>) => new VideoFlow<double>(arch, new VideoFlowOptions { NumFeatures = 8, NumLayers = 1 }),
            nameof(RoMa<double>) => new RoMa<double>(arch, new RoMaOptions { NumFeatures = 8, NumLayers = 1 }),
            _ => throw new ArgumentOutOfRangeException(nameof(modelName), modelName, "Unknown optical flow model.")
        };
    }

    public static IEnumerable<object[]> AllNineOpticalFlowModels()
    {
        yield return [nameof(DKM<double>)];
        yield return [nameof(DPFlow<double>)];
        yield return [nameof(FlowDiffuser<double>)];
        yield return [nameof(FlowFormerPlusPlus<double>)];
        yield return [nameof(MemFlow<double>)];
        yield return [nameof(RPKNet<double>)];
        yield return [nameof(UniMatch<double>)];
        yield return [nameof(VideoFlow<double>)];
        yield return [nameof(RoMa<double>)];
    }

    [Fact]
    public void ComputePhotometricFlowLoss_IsDifferentiableWithFiniteGradients()
    {
        var model = CreateModelByName(nameof(DKM<double>));
        var frame0 = CreateShiftedFrame(Channels, Height, Width, shiftX: 0.0, shiftY: 0.0);
        var frame1 = CreateShiftedFrame(Channels, Height, Width, shiftX: 1.5, shiftY: -1.0);
        var predictedFlow = CreateConstantFlow(Height, Width, dx: 0.25, dy: -0.25);

        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            loss = model.ComputePhotometricFlowLoss(frame0, frame1, predictedFlow, smoothnessWeight: 0.1, edgeWeight: 10.0);
            grads = tape.ComputeGradients(loss, [predictedFlow]);
        }

        Assert.Equal(1, loss.Length);
        Assert.False(double.IsNaN(loss[0]), "Loss must not be NaN.");
        Assert.False(double.IsInfinity(loss[0]), "Loss must not be Infinity.");
        Assert.True(loss[0] > 0.0, "Photometric loss for mismatched flow must be positive.");

        Assert.True(grads.TryGetValue(predictedFlow, out var flowGrad), "Gradient wrt predictedFlow must be computed.");
        Assert.NotNull(flowGrad);
        Assert.Equal(predictedFlow.Length, flowGrad.Length);

        double gradNormSq = 0.0;
        for (int i = 0; i < flowGrad.Length; i++)
        {
            double g = flowGrad.AsSpan()[i];
            Assert.False(double.IsNaN(g), $"Gradient element {i} is NaN.");
            Assert.False(double.IsInfinity(g), $"Gradient element {i} is Infinity.");
            gradNormSq += g * g;
        }

        Assert.True(gradNormSq > 1e-12, "Gradient norm wrt predictedFlow must be non-zero.");
    }

    [Fact]
    public void ComputePhotometricFlowLoss_KnownShiftYieldsLowerLossThanZeroOrWrongShift()
    {
        var model = CreateModelByName(nameof(DKM<double>));
        const double trueDx = 2.0;
        const double trueDy = 1.0;

        var frame0 = CreateShiftedFrame(Channels, Height, Width, shiftX: 0.0, shiftY: 0.0);
        var frame1 = CreateShiftedFrame(Channels, Height, Width, shiftX: trueDx, shiftY: trueDy);

        var trueFlow = CreateConstantFlow(Height, Width, dx: trueDx, dy: trueDy);
        var zeroFlow = CreateConstantFlow(Height, Width, dx: 0.0, dy: 0.0);
        var wrongFlow = CreateConstantFlow(Height, Width, dx: -trueDx, dy: -trueDy);

        double lossTrue = model.ComputePhotometricFlowLoss(frame0, frame1, trueFlow, smoothnessWeight: 0.0)[0];
        double lossZero = model.ComputePhotometricFlowLoss(frame0, frame1, zeroFlow, smoothnessWeight: 0.0)[0];
        double lossWrong = model.ComputePhotometricFlowLoss(frame0, frame1, wrongFlow, smoothnessWeight: 0.0)[0];

        Assert.True(lossTrue < lossZero, $"Expected true-shift loss ({lossTrue}) < zero-shift loss ({lossZero}).");
        Assert.True(lossTrue < lossWrong, $"Expected true-shift loss ({lossTrue}) < wrong-shift loss ({lossWrong}).");
    }

    [Fact]
    public void ComputePhotometricFlowLoss_SmoothnessPenalizesSpatialDiscontinuities()
    {
        var model = CreateModelByName(nameof(DKM<double>));
        var frame0 = CreateShiftedFrame(Channels, Height, Width, shiftX: 0.0, shiftY: 0.0);
        var constantFlow = CreateConstantFlow(Height, Width, dx: 0.0, dy: 0.0);
        var noisyFlow = CreateConstantFlow(Height, Width, dx: 0.0, dy: 0.0);

        for (int y = 0; y < Height; y++)
        {
            for (int x = 0; x < Width; x++)
            {
                noisyFlow[0, y, x] = ((x + y) % 2 == 0) ? 0.5 : -0.5;
            }
        }

        double lossConst = model.ComputePhotometricFlowLoss(frame0, frame0, constantFlow, smoothnessWeight: 0.5)[0];
        double lossNoisy = model.ComputePhotometricFlowLoss(frame0, frame0, noisyFlow, smoothnessWeight: 0.5)[0];

        Assert.True(lossConst < lossNoisy, $"Expected constant flow loss ({lossConst}) < noisy flow loss ({lossNoisy}).");
    }

    [Theory]
    [MemberData(nameof(AllNineOpticalFlowModels))]
    public void TrainUnsupervisedClip_AllNineOpticalFlowModels_ProduceFiniteLossAndUpdateParameters(string modelName)
    {
        var model = CreateModelByName(modelName);
        var clip = CreateSyntheticClip(numFrames: 3);

        // Warm up lazy layers so parameter vector is materialized before measuring delta.
        var initialFlow = model.EstimateFlow(clip[0], clip[1]);
        Assert.Equal([2, Height, Width], initialFlow.Shape.ToArray());

        var paramsBefore = model.GetParameters().Clone();

        // Train on unlabeled 3-frame clip (2 consecutive pairs) + stacked pair overload.
        double clipLoss = model.TrainUnsupervisedClip(clip, smoothnessWeight: 0.1, edgeWeight: 10.0);
        double pairLoss = model.TrainUnsupervised(StackPair(clip[0], clip[1]), smoothnessWeight: 0.1, edgeWeight: 10.0);

        Assert.False(double.IsNaN(clipLoss) || double.IsInfinity(clipLoss), $"{modelName}: clipLoss was {clipLoss}.");
        Assert.False(double.IsNaN(pairLoss) || double.IsInfinity(pairLoss), $"{modelName}: pairLoss was {pairLoss}.");
        Assert.True(clipLoss > 0.0, $"{modelName}: clipLoss must be positive.");
        Assert.True(pairLoss > 0.0, $"{modelName}: pairLoss must be positive.");

        var paramsAfter = model.GetParameters();
        Assert.Equal(paramsBefore.Length, paramsAfter.Length);

        double maxParamDelta = 0.0;
        for (int i = 0; i < paramsAfter.Length; i++)
        {
            double afterVal = paramsAfter[i];
            Assert.False(double.IsNaN(afterVal) || double.IsInfinity(afterVal), $"{modelName}: parameter {i} became non-finite.");
            double delta = Math.Abs(afterVal - paramsBefore[i]);
            if (delta > maxParamDelta) maxParamDelta = delta;
        }

        Assert.True(maxParamDelta > 0.0, $"{modelName}: unsupervised training did not update any parameters.");

        var postFlow = model.EstimateFlow(clip[0], clip[1]);
        for (int i = 0; i < postFlow.Length; i++)
        {
            double v = postFlow.AsSpan()[i];
            Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"{modelName}: post-training flow[{i}] is non-finite.");
        }
    }

    [Theory]
    [InlineData(nameof(DKM<double>))]
    [InlineData(nameof(UniMatch<double>))]
    [InlineData(nameof(FlowFormerPlusPlus<double>))]
    [InlineData(nameof(RoMa<double>))]
    public void TrainUnsupervisedClip_SaveReloadParity_PreservesPredictedFlow(string modelName)
    {
        var model = CreateModelByName(modelName);
        var clip = CreateSyntheticClip(numFrames: 3);

        double loss = model.TrainUnsupervisedClip(clip, smoothnessWeight: 0.1, edgeWeight: 10.0);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));

        model.SetTrainingMode(false);
        var expectedFlow = model.EstimateFlow(clip[0], clip[1]);

        byte[] serialized = model.Serialize();
        var reloaded = CreateModelByName(modelName);
        reloaded.Deserialize(serialized);
        reloaded.SetTrainingMode(false);

        var actualFlow = reloaded.EstimateFlow(clip[0], clip[1]);
        Assert.Equal(expectedFlow.Shape.ToArray(), actualFlow.Shape.ToArray());

        for (int i = 0; i < expectedFlow.Length; i++)
        {
            Assert.Equal(expectedFlow.AsSpan()[i], actualFlow.AsSpan()[i], precision: 10);
        }
    }
}
