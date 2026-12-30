using System;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralRadianceFields.Models;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision;

/// <summary>
/// Verifies compiled-tape multi-step training + reload parity for PointTransformerV3, Concerto, Sonata
/// (CrossEntropyWithLogitsLoss CPU replay) and two-mode [N, 6] / [1, 13] Predict + Train + reload parity
/// for GaussianSplatting.
/// </summary>
public sealed class PointCloudSegmentationAndSplattingTests
{
    private static NeuralNetworkArchitecture<float> PointCloudArch() =>
        new(InputType.TwoDimensional, NeuralNetworkTaskType.ImageSegmentation,
            inputHeight: 16, inputWidth: 9, outputSize: 16)
        { RandomSeed = 42 };

    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> CompactAdam() =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.001,
            BatchSize = 2,
            Seed = 42
        });

    private static Tensor<float> MakePointCloudBatch(int batch, int points, int channels)
    {
        var rng = new Random(42);
        var data = new float[batch * points * channels];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return new Tensor<float>(new[] { batch, points, channels }, new Vector<float>(data));
    }

    private static Tensor<float> MakeOneHotTarget(int[] shape)
    {
        int total = 1;
        foreach (int d in shape) total *= d;
        int classes = shape[shape.Length - 1];
        int rows = total / Math.Max(1, classes);
        var data = new float[total];
        for (int r = 0; r < rows; r++)
            data[r * classes + (r % classes)] = 1.0f;
        return new Tensor<float>(shape, new Vector<float>(data));
    }

    [Fact]
    public void PointTransformerV3_MultiStepCompiledTapeTrain_AndReloadParity()
    {
        var options = new PointTransformerV3Options
        {
            Seed = 42,
            InputChannels = 6,
            EncoderDepths = new[] { 1, 1 },
            EncoderChannels = new[] { 16, 32 },
            EncoderNumHeads = new[] { 2, 4 },
            EncoderPatchSizes = new[] { 8, 8 },
            DecoderDepths = new[] { 1 },
            DecoderChannels = new[] { 16 },
            DecoderNumHeads = new[] { 2 },
            DecoderPatchSizes = new[] { 8 },
            NumClasses = 3,
            Strides = new[] { 2 }
        };
        using var model = new PointTransformerV3<float>(PointCloudArch(), CompactAdam(), null, options);
        var input = MakePointCloudBatch(batch: 2, points: 16, channels: 9);
        var probe = model.Predict(input);
        var target = MakeOneHotTarget(probe.Shape.ToArray());

        // Three steps ensure compiled-tape compilation on step 1 and replay on steps 2-3.
        var paramsBefore = model.GetParameters().ToArray();
        for (int step = 0; step < 3; step++)
            model.Train(input, target);
        var paramsAfter = model.GetParameters().ToArray();
        Assert.Equal(paramsBefore.Length, paramsAfter.Length);
        Assert.Contains(System.Linq.Enumerable.Zip(paramsBefore, paramsAfter, (a, b) => a != b), changed => changed);

        model.SetTrainingMode(false);
        var before = model.Predict(input).ToArray();
        Assert.NotEmpty(before);
        Assert.All(before, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        var bytes = model.Serialize();
        Assert.NotEmpty(bytes);

        using var reloaded = new PointTransformerV3<float>(PointCloudArch(), CompactAdam(), null, options);
        reloaded.Deserialize(bytes);
        reloaded.SetTrainingMode(false);
        var after = reloaded.Predict(input).ToArray();
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], precision: 5);
    }

    [Fact]
    public void Concerto_MultiStepCompiledTapeTrain_AndReloadParity()
    {
        var options = new ConcertoOptions
        {
            Seed = 42,
            InputChannels = 6,
            EncoderDepths = new[] { 1, 1 },
            EncoderChannels = new[] { 16, 32 },
            EncoderNumHeads = new[] { 2, 4 },
            EncoderPatchSizes = new[] { 8, 8 },
            DecoderDepths = new[] { 1 },
            DecoderChannels = new[] { 16 },
            DecoderNumHeads = new[] { 2 },
            DecoderPatchSizes = new[] { 8 },
            NumClasses = 3,
            Strides = new[] { 2 }
        };
        using var model = new Concerto<float>(PointCloudArch(), CompactAdam(), null, options);
        var input = MakePointCloudBatch(batch: 2, points: 16, channels: 6);
        var probe = model.Predict(input);
        var target = MakeOneHotTarget(probe.Shape.ToArray());

        var paramsBefore = model.GetParameters().ToArray();
        for (int step = 0; step < 3; step++)
            model.Train(input, target);
        var paramsAfter = model.GetParameters().ToArray();
        Assert.Equal(paramsBefore.Length, paramsAfter.Length);
        Assert.Contains(System.Linq.Enumerable.Zip(paramsBefore, paramsAfter, (a, b) => a != b), changed => changed);

        model.SetTrainingMode(false);
        var before = model.Predict(input).ToArray();
        Assert.NotEmpty(before);
        Assert.All(before, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        var bytes = model.Serialize();
        Assert.NotEmpty(bytes);

        using var reloaded = new Concerto<float>(PointCloudArch(), CompactAdam(), null, options);
        reloaded.Deserialize(bytes);
        reloaded.SetTrainingMode(false);
        var after = reloaded.Predict(input).ToArray();
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], precision: 5);
    }

    [Fact]
    public void Sonata_MultiStepCompiledTapeTrain_AndReloadParity()
    {
        var options = new SonataOptions
        {
            Seed = 42,
            InputChannels = 6,
            EncoderDepths = new[] { 1, 1 },
            EncoderChannels = new[] { 16, 32 },
            EncoderNumHeads = new[] { 2, 4 },
            EncoderPatchSizes = new[] { 8, 8 },
            DecoderDepths = new[] { 1 },
            DecoderChannels = new[] { 16 },
            DecoderNumHeads = new[] { 2 },
            DecoderPatchSizes = new[] { 8 },
            NumClasses = 3,
            UpCastLevel = 1,
            Strides = new[] { 2 }
        };
        using var model = new Sonata<float>(PointCloudArch(), CompactAdam(), null, options);
        var input = MakePointCloudBatch(batch: 2, points: 16, channels: 6);
        var probe = model.Predict(input);
        var target = MakeOneHotTarget(probe.Shape.ToArray());

        var paramsBefore = model.GetParameters().ToArray();
        for (int step = 0; step < 3; step++)
            model.Train(input, target);
        var paramsAfter = model.GetParameters().ToArray();
        Assert.Equal(paramsBefore.Length, paramsAfter.Length);
        Assert.Contains(System.Linq.Enumerable.Zip(paramsBefore, paramsAfter, (a, b) => a != b), changed => changed);

        model.SetTrainingMode(false);
        var before = model.Predict(input).ToArray();
        Assert.NotEmpty(before);
        Assert.All(before, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        var bytes = model.Serialize();
        Assert.NotEmpty(bytes);

        using var reloaded = new Sonata<float>(PointCloudArch(), CompactAdam(), null, options);
        reloaded.Deserialize(bytes);
        reloaded.SetTrainingMode(false);
        var after = reloaded.Predict(input).ToArray();
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], precision: 5);
    }

    [Fact]
    public void GaussianSplatting_RayModeAndCameraMode_TrainPredictAndReloadParity()
    {
        // 1. Ray mode [N, 6]
        var pts = new Matrix<float>(8, 3);
        var colors = new Matrix<float>(8, 3);
        for (int i = 0; i < 8; i++)
        {
            pts[i, 0] = (i % 2) * 0.4f - 0.2f;
            pts[i, 1] = ((i / 2) % 2) * 0.4f - 0.2f;
            pts[i, 2] = 2.0f + (i / 4) * 0.4f;
            colors[i, 0] = 0.7f;
            colors[i, 1] = 0.4f;
            colors[i, 2] = 0.2f;
        }

        using var model = new GaussianSplatting<float>(pts, colors);
        var rays = new Tensor<float>(new[] { 4, 6 }, new Vector<float>(new float[]
        {
            0f, 0f, 0f, 0f, 0f, 1f,
            0.1f, 0f, 0f, 0f, 0f, 1f,
            0f, 0.1f, 0f, 0f, 0f, 1f,
            -0.1f, -0.1f, 0f, 0f, 0f, 1f
        }));
        var rayTargets = new Tensor<float>(new[] { 4, 3 }, new Vector<float>(new float[]
        {
            0.5f, 0.3f, 0.2f,
            0.6f, 0.3f, 0.2f,
            0.5f, 0.4f, 0.2f,
            0.4f, 0.3f, 0.3f
        }));

        model.Train(rays, rayTargets);
        var rayPredBefore = model.Predict(rays).ToArray();
        Assert.Equal(4 * 4, rayPredBefore.Length);
        Assert.All(rayPredBefore, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        // 2. Camera mode [1, 13] (position[3] + identity rotation[9] + focal[1])
        var camera = new Tensor<float>(new[] { 1, 13 }, new Vector<float>(new float[]
        {
            0f, 0f, 0f,
            1f, 0f, 0f,
            0f, 1f, 0f,
            0f, 0f, 1f,
            8f
        }));
        var camPredInitial = model.Predict(camera);
        Assert.Equal(new[] { 8, 8, 3 }, camPredInitial.Shape.ToArray());
        Assert.All(camPredInitial.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        var targetImg = new Tensor<float>(new[] { 8, 8, 3 });
        for (int i = 0; i < targetImg.Length; i++) targetImg[i] = 0.5f;
        model.Train(camera, targetImg);

        var rayPredBeforeSave = model.Predict(rays).ToArray();
        var camPredBefore = model.Predict(camera).ToArray();
        Assert.Equal(8 * 8 * 3, camPredBefore.Length);
        Assert.All(camPredBefore, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));

        // 3. Serialize + Deserialize parity across both [N, 6] and [1, 13]
        var bytes = model.Serialize();
        Assert.NotEmpty(bytes);
        using var reloaded = new GaussianSplatting<float>(pts, colors);
        reloaded.Deserialize(bytes);

        var rayPredAfter = reloaded.Predict(rays).ToArray();
        Assert.Equal(rayPredBeforeSave.Length, rayPredAfter.Length);
        for (int i = 0; i < rayPredBeforeSave.Length; i++)
            Assert.Equal(rayPredBeforeSave[i], rayPredAfter[i], precision: 5);

        var camPredAfter = reloaded.Predict(camera).ToArray();
        Assert.Equal(camPredBefore.Length, camPredAfter.Length);
        for (int i = 0; i < camPredBefore.Length; i++)
            Assert.Equal(camPredBefore[i], camPredAfter[i], precision: 5);
    }
}
