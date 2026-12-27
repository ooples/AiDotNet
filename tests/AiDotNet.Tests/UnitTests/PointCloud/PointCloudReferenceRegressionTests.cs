using System.Reflection;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.PointCloud.Layers;
using AiDotNet.PointCloud.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>
/// Regression tests for issue #3008: PointNet T-Net gradients, identity init and orthogonality regularizer,
/// PointNet++ sampling on xyz at every level, and DGCNN's self-loop.
/// </summary>
public class PointCloudReferenceRegressionTests
{
    private static Tensor<double> Cloud(int points, int seed)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { points, 3 });
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble() * 2 - 1;
        return t;
    }

    [Fact]
    public void TNet_StartsAtIdentity()
    {
        // Reference transform_nets.py: zero weights and an identity bias in the last FC, so A = I at init.
        var tnet = new TNetLayer<double>(3, 3, new[] { 16, 32 }, new[] { 16 });
        var x = Cloud(64, 1);
        var y = tnet.Forward(x);
        for (int i = 0; i < x.Length; i++) Assert.Equal(x[i], y[i], 12);
    }

    [Fact]
    public void TNet_OrthogonalityRegularizer_IsFrobeniusDeviation()
    {
        var tnet = new TNetLayer<double>(3, 3, new[] { 8 }, new[] { 8 });
        // Warm-up forward first: the final regressor resolves its input width lazily, so before it the parameter
        // vector does not contain its weights and perturbing it would leave A at the identity (zero penalty).
        tnet.Forward(Cloud(32, 2));
        _ = tnet.TakeOrthogonalityRegularizer();
        var p = tnet.GetParameters();
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(4);
        for (int i = 0; i < p.Length; i++) p[i] = r.NextDouble() - 0.5;
        tnet.SetParameters(p);
        tnet.SetTrainingMode(true);
        tnet.Forward(Cloud(32, 2));

        var a = tnet.LastTransform ?? throw new InvalidOperationException("no transform");
        double expected = 0;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
            {
                double g = 0;
                for (int k = 0; k < 3; k++) g += a[i, k] * a[j, k];
                double d = (i == j ? 1.0 : 0.0) - g;
                expected += d * d;
            }

        var term = tnet.TakeOrthogonalityRegularizer() ?? throw new InvalidOperationException("no regularizer");
        Assert.True(expected > 1e-6);
        Assert.Equal(expected, term.GetFlat(0), 10);
        Assert.Equal(0.001, new PointNetOptions().FeatureTransformRegularizationWeight);
    }

    [Fact]
    public void PointNet_TrainStep_UpdatesTNetsAndInputMlp()
    {
        var opts = new PointNetOptions
        {
            NumClasses = 4, InputMlpChannels = new[] { 16, 16 }, FeatureMlpChannels = new[] { 16, 32 },
            ClassifierChannels = new[] { 16 }, InputTransformMlpChannels = new[] { 16, 32 }, InputTransformFcChannels = new[] { 16 },
            FeatureTransformMlpChannels = new[] { 16, 32 }, FeatureTransformFcChannels = new[] { 16 }
        };
        var pn = new PointNet<double>(opts);
        var x = Cloud(64, 1);
        var target = new Tensor<double>(new[] { 1, 4 });
        target[2] = 1;
        pn.Predict(x);
        var before = pn.Layers.Select(l => l.GetParameters().ToArray()).ToList();

        pn.Train(x, target);

        // The input T-Net, the input MLP and the feature T-Net: all changed by 0 before. The activations have no weights.
        int featureTNet = pn.Layers.FindLastIndex(l => l is TNetLayer<double>);
        Assert.Equal(new[] { 2, 2, 2 }, new[]
        {
            pn.Layers.OfType<TNetLayer<double>>().Count(),
            pn.Layers.Take(featureTNet).OfType<PointConvolutionLayer<double>>().Count(),
            pn.Layers.Take(featureTNet).OfType<BatchNormalizationLayer<double>>().Count(),
        });
        for (int layer = 0; layer <= featureTNet; layer++)
        {
            if (pn.Layers[layer] is ActivationLayer<double>) continue;
            var after = pn.Layers[layer].GetParameters().ToArray();
            double delta = 0;
            for (int i = 0; i < after.Length; i++) delta = Math.Max(delta, Math.Abs(after[i] - before[layer][i]));
            Assert.True(delta > 0, $"Layer {layer} ({pn.Layers[layer].GetType().Name}) did not train.");
        }
    }

    [Fact]
    public void PointNetPlusPlus_LaterLevelsSampleOnXyz()
    {
        var pp = new PointNetPlusPlus<double>(new PointNetPlusPlusOptions
        {
            NumClasses = 4, SamplingRates = new[] { 16, 4 }, SearchRadii = new[] { 0.5, 1.0 }, NeighborSamples = new[] { 8, 8 },
            MlpDimensions = new[] { new[] { 8, 8 }, new[] { 16, 16 } }, ClassifierChannels = new[] { 16 }
        });
        pp.SetTrainingMode(false);
        var x = Cloud(64, 1);
        pp.Predict(x);

        var sa2 = pp.Layers.OfType<SetAbstractionLayer<double>>().ElementAt(1);
        var centroids = sa2.CentroidCoordinates ?? throw new InvalidOperationException("no centroids");
        Assert.Equal(4 * 3, centroids.Length);
        for (int c = 0; c < 4; c++)
        {
            bool found = false;
            for (int p = 0; p < 64 && !found; p++)
                found = Math.Abs(x[p, 0] - centroids[3 * c]) < 1e-12 && Math.Abs(x[p, 1] - centroids[3 * c + 1]) < 1e-12
                        && Math.Abs(x[p, 2] - centroids[3 * c + 2]) < 1e-12;
            Assert.True(found, $"SA2 centroid {c} is not one of the input points' xyz.");
        }
    }

    [Fact]
    public void PointNetPlusPlus_ConvenienceConstructor_SupportsAnyDepth()
    {
        var pp = new PointNetPlusPlus<double>(4, new[] { 16, 4 }, new[] { 0.5, 1.0 }, new[] { new[] { 8, 8 }, new[] { 16, 16 } });
        pp.SetTrainingMode(false);
        Assert.Equal(4, pp.Predict(Cloud(64, 3)).Shape[^1]);
    }

    [Fact]
    public void PointNetPlusPlus_Clone_KeepsEveryOption()
    {
        var pp = new PointNetPlusPlus<double>(new PointNetPlusPlusOptions
        {
            NumClasses = 4,
            SamplingRates = new[] { 16, 4 },
            SearchRadii = new[] { 0.5, 1.0 },
            NeighborSamples = new[] { 5, 3 },
            MlpDimensions = new[] { new[] { 8, 8 }, new[] { 16, 16 } },
            ClassifierChannels = new[] { 12 },
            UseMultiScaleGrouping = true,
            UseDropout = false,
            DropoutRate = 0.1,
            LearningRate = 5e-4
        });
        pp.SetTrainingMode(false);
        var x = Cloud(64, 3);
        var expected = pp.Predict(x);

        var clone = Assert.IsType<PointNetPlusPlus<double>>(pp.Clone());
        var options = Assert.IsType<PointNetPlusPlusOptions>(clone.GetOptions());

        // The constructor taking arrays has more parameters, but none for these options.
        Assert.Equal(new[] { 5, 3 }, options.NeighborSamples);
        Assert.Equal(new[] { 12 }, options.ClassifierChannels);
        Assert.True(options.UseMultiScaleGrouping);
        Assert.False(options.UseDropout);
        Assert.Equal(0.1, options.DropoutRate);
        Assert.Equal(5e-4, options.LearningRate);
        Assert.Equal(pp.Layers.Count, clone.Layers.Count);
        Assert.Equal(expected.ToArray(), clone.Predict(x).ToArray());
    }

    [Fact]
    public void DGCNN_KnnGraph_IncludesSelfLoop()
    {
        var layer = new EdgeConvLayer<double>(3, 5, 4);
        var method = typeof(EdgeConvLayer<double>).GetMethod("BuildKNNGraph", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(method);
        var knn = (int[,])(method?.Invoke(layer, new object[] { Cloud(24, 5), 4 }) ?? throw new InvalidOperationException());
        for (int i = 0; i < 24; i++) Assert.Equal(i, knn[i, 0]);
    }
}
