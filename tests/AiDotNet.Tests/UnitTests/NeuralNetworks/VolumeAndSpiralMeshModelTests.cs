using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Regression tests for UNet3D's multi-class output axis and SpiralNet's mesh pooling.
/// </summary>
public class VolumeAndSpiralMeshModelTests
{
    private static Tensor<double> Ramp(int[] shape, double scale)
    {
        int length = shape.Aggregate(1, (a, b) => a * b);
        var data = new double[length];
        for (int i = 0; i < length; i++)
        {
            data[i] = scale * Math.Sin(0.37 * i + 0.11 * (i % 7));
        }

        return new Tensor<double>(data, shape);
    }

    [Fact]
    public void UNet3D_MultiClass_SoftmaxIsOverTheClassAxis()
    {
        // 3D U-Net (Cicek et al. 2016) segments with torch.softmax(logits, dim=1): every voxel's class
        // probabilities sum to 1. The head used to normalize the last (W) axis instead.
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 8, inputWidth: 8, inputDepth: 8, outputSize: 3);
        var net = new UNet3D<double>(architecture, null, null,
            new UNet3DOptions { VoxelResolution = 8, NumEncoderBlocks = 2, BaseFilters = 4 });

        var y = net.Predict(Ramp(new[] { 2, 1, 8, 8, 8 }, 1.0));

        Assert.Equal(new[] { 2, 3, 8, 8, 8 }, y.Shape.ToArray());
        double maxClassAxisError = 0;
        double maxWAxisError = 0;
        for (int b = 0; b < 2; b++)
        {
            for (int d = 0; d < 8; d++)
            {
                for (int h = 0; h < 8; h++)
                {
                    for (int w = 0; w < 8; w++)
                    {
                        double sum = 0;
                        for (int c = 0; c < 3; c++)
                        {
                            double p = y[b, c, d, h, w];
                            Assert.True(p > 0 && p < 1, $"probability {p} outside (0, 1)");
                            sum += p;
                        }

                        maxClassAxisError = Math.Max(maxClassAxisError, Math.Abs(sum - 1));
                    }

                    for (int c = 0; c < 3; c++)
                    {
                        double rowSum = 0;
                        for (int w = 0; w < 8; w++) rowSum += y[b, c, d, h, w];
                        maxWAxisError = Math.Max(maxWAxisError, Math.Abs(rowSum - 1));
                    }
                }
            }
        }

        Assert.True(maxClassAxisError < 1e-12, $"class-axis sums deviate from 1 by {maxClassAxisError}");
        Assert.True(maxWAxisError > 1e-3, "the W axis must not be the normalized axis");
    }

    private static SpiralNet<double> CreateSpiralNet(double[] poolRatios) => new(new SpiralNetOptions
    {
        NumClasses = 3,
        NumVertices = 10,
        SpiralLength = 4,
        ConvChannels = new[] { 4, 4 },
        PoolRatios = poolRatios,
        FullyConnectedSizes = new[] { 4 },
        DropoutRate = 0,
        Seed = 1,
    });

    [Fact]
    public void SpiralNet_PoolRatios_DownSampleTheMeshBetweenSpiralBlocks()
    {
        // SpiralNet++ / CoMA: Pool(x, down_transform) after each spiral block keeps ceil(ratio * V) vertices.
        var x = Ramp(new[] { 10, 3 }, 0.5);

        var half = CreateSpiralNet(new[] { 0.5, 0.5 });
        var activations = half.GetNamedLayerActivations(x);
        var convShapes = activations
            .Where(kv => kv.Key.EndsWith("SpiralConvLayer`1", StringComparison.Ordinal))
            .OrderBy(kv => int.Parse(kv.Key.Split('_')[1]))
            .Select(kv => kv.Value.Shape.ToArray())
            .ToArray();
        Assert.Equal(2, convShapes.Length);
        Assert.Equal(new[] { 10, 4 }, convShapes[0]); // level 0: all 10 vertices
        Assert.Equal(new[] { 5, 4 }, convShapes[1]);  // after pool 0: ceil(0.5 * 10) = 5

        var skewed = CreateSpiralNet(new[] { 0.9, 0.1 });
        var skewedShapes = skewed.GetNamedLayerActivations(x)
            .Where(kv => kv.Key.EndsWith("SpiralConvLayer`1", StringComparison.Ordinal))
            .OrderBy(kv => int.Parse(kv.Key.Split('_')[1]))
            .Select(kv => kv.Value.Shape.ToArray())
            .ToArray();
        Assert.Equal(new[] { 9, 4 }, skewedShapes[1]); // ceil(0.9 * 10) = 9

        // Same seed, same weights: only the pooling differs, so the predictions must differ.
        var a = half.Predict(x).ToArray();
        var b = skewed.Predict(x).ToArray();
        double maxDiff = a.Zip(b, (p, q) => Math.Abs(p - q)).Max();
        Assert.True(maxDiff > 1e-9, "PoolRatios had no effect on the prediction.");
    }

    [Fact]
    public void SpiralNet_PoolRatios_AreValidated()
    {
        Assert.Throws<ArgumentException>(() => CreateSpiralNet(new[] { 0.5, 0.5, 0.5 }));
        Assert.Throws<ArgumentException>(() => CreateSpiralNet(new[] { 0.0 }));
        Assert.Throws<ArgumentException>(() => CreateSpiralNet(new[] { 1.5 }));
    }

    private static int[][] SpiralConvShapes(SpiralNet<double> net, Tensor<double> x) => net.GetNamedLayerActivations(x)
        .Where(kv => kv.Key.EndsWith("SpiralConvLayer`1", StringComparison.Ordinal))
        .OrderBy(kv => int.Parse(kv.Key.Split('_')[1]))
        .Select(kv => kv.Value.Shape.ToArray())
        .ToArray();

    private static int[,] RingSpirals(int vertices, int length)
    {
        var table = new int[vertices, length];
        for (int v = 0; v < vertices; v++)
        {
            for (int s = 0; s < length; s++) table[v, s] = (v + s) % vertices;
        }

        return table;
    }

    [Fact]
    public void SpiralNet_DefaultPoolSchedule_FitsASingleSpiralBlock()
    {
        // The default PoolRatios has two entries; a one-block network that never set it must still construct.
        var net = new SpiralNet<double>(new SpiralNetOptions
        {
            NumClasses = 3,
            NumVertices = 10,
            SpiralLength = 4,
            ConvChannels = new[] { 8 },
            FullyConnectedSizes = new[] { 4 },
            DropoutRate = 0,
            Seed = 1,
        });
        var x = Ramp(new[] { 10, 3 }, 0.5);
        net.SetSpiralIndices(RingSpirals(10, 4));
        var output = net.Predict(x);
        Assert.Equal(3, output.Shape[output.Shape.Length - 1]);
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v)));

        // An explicit schedule longer than the block list is still rejected.
        Assert.Throws<ArgumentException>(() => new SpiralNet<double>(new SpiralNetOptions
        {
            NumClasses = 3,
            ConvChannels = new[] { 8 },
            PoolRatios = new[] { 0.5, 0.75 },
        }));
    }

    [Fact]
    public void SpiralNet_PoolRatios_AreSnapshottedAtConstruction()
    {
        // Mutating the caller's ratio array afterwards changed the next level's vertex count only when the
        // hierarchy happened to be rebuilt (same table re-set: 9 vertices; cache hit: 5).
        var ratios = new[] { 0.5, 0.5 };
        var net = CreateSpiralNet(ratios);
        var table = RingSpirals(10, 4);
        var x = Ramp(new[] { 10, 3 }, 0.5);
        net.SetSpiralIndices(table);
        Assert.Equal(new[] { 5, 4 }, SpiralConvShapes(net, x)[1]);

        ratios[0] = 0.9;
        Assert.Equal(new[] { 5, 4 }, SpiralConvShapes(net, x)[1]);
        net.SetSpiralIndices(table);
        Assert.Equal(new[] { 5, 4 }, SpiralConvShapes(net, x)[1]);
        Assert.Equal(new[] { 0.5, 0.5 }, (double[])net.GetModelMetadata().AdditionalInfo["PoolRatios"]);
    }

    [Fact]
    public void SpiralNet_PoolKeepingEveryVertex_PreservesTheSpiralTable()
    {
        // Two vertices, spiral length 3: row [0, 1, 0] repeats vertex 0. A ratio-1 pool keeps the mesh, so the next
        // block must read the same table (coarsening rewrote it to [0, 1, -1], a zero neighbor). Same seed and
        // weights: the ratio-1 network must match the network with no pool at all.
        SpiralNet<double> Create(double[] poolRatios) => new(new SpiralNetOptions
        {
            NumClasses = 3,
            NumVertices = 2,
            SpiralLength = 3,
            ConvChannels = new[] { 4, 4 },
            PoolRatios = poolRatios,
            FullyConnectedSizes = new[] { 4 },
            DropoutRate = 0,
            Seed = 1,
        });

        var table = new int[,] { { 0, 1, 0 }, { 1, 0, 1 } };
        var x = Ramp(new[] { 2, 3 }, 0.5);
        var pooled = Create(new[] { 1.0 });
        var unpooled = Create(Array.Empty<double>());
        pooled.SetSpiralIndices(table);
        unpooled.SetSpiralIndices(table);

        var a = pooled.Predict(x).ToArray();
        var b = unpooled.Predict(x).ToArray();
        for (int i = 0; i < a.Length; i++) Assert.Equal(b[i], a[i], 12);
    }

    [Fact]
    public void SpiralNet_SettingSpiralIndices_AdvancesTheLayerStructureVersion()
    {
        // The accelerated-inference memo and compiled plans are keyed on the layer-structure version; a new
        // topology that left it unchanged replayed the previous topology's output for identical input values.
        var net = CreateSpiralNet(new[] { 0.5, 0.5 });
        int before = net.LayerStructureVersion;
        net.SetSpiralIndices(RingSpirals(10, 4));
        int afterSingle = net.LayerStructureVersion;
        Assert.True(afterSingle > before);

        net.SetMultiResolutionSpiralIndices(new System.Collections.Generic.List<int[,]> { RingSpirals(10, 4) });
        Assert.True(net.LayerStructureVersion > afterSingle);
    }
}
