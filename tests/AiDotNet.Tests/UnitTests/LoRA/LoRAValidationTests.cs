using System.Linq;
using System;
using AiDotNet.LinearAlgebra;
using AiDotNet.LoRA;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Interfaces;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNetTests.UnitTests.LoRA;

/// <summary>
/// Validation tests for LoRA module to verify production bug fixes.
/// </summary>
public class LoRAValidationTests
{
    #region LoRALayer Input/Output Validation Tests

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidInputSize_Zero_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 0, outputSize: 10, rank: 4));

        Assert.Contains("Input size", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidInputSize_Negative_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: -5, outputSize: 10, rank: 4));

        Assert.Contains("Input size", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidOutputSize_Zero_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 10, outputSize: 0, rank: 4));

        Assert.Contains("Output size", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidOutputSize_Negative_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 10, outputSize: -5, rank: 4));

        Assert.Contains("Output size", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidRank_Zero_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 10, outputSize: 10, rank: 0));

        Assert.Contains("Rank", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidRank_Negative_ThrowsArgumentOutOfRangeException()
    {
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 10, outputSize: 10, rank: -4));

        Assert.Contains("Rank", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_InvalidRank_ExceedsMinDimension_ThrowsArgumentOutOfRangeException()
    {
        // Rank cannot exceed min(inputSize, outputSize)
        // Arrange & Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new LoRALayer<double>(inputSize: 5, outputSize: 10, rank: 6)); // rank > min(5, 10) = 5

        Assert.Contains("cannot exceed", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task LoRALayer_ValidParameters_CreatesSuccessfully()
    {
        // Arrange & Act
        var layer = new LoRALayer<double>(inputSize: 10, outputSize: 8, rank: 4);

        // Assert
        Assert.Equal(4, layer.Rank);
        Assert.True(layer.SupportsTraining);
    }

    #endregion

    #region AdaLoRAAdapter PruningInterval Validation Tests

    [Fact(Timeout = 60000)]
    public async Task AdaLoRAAdapter_InvalidPruningInterval_Zero_ThrowsArgumentOutOfRangeException()
    {
        // Arrange
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new AdaLoRAAdapter<double>(baseLayer, maxRank: 4, alpha: 4, freezeBaseLayer: true,
                rankPruningThreshold: 0.1, minRank: 1, pruningInterval: 0));

        Assert.Contains("Pruning interval", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task AdaLoRAAdapter_InvalidPruningInterval_Negative_ThrowsArgumentOutOfRangeException()
    {
        // Arrange
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act & Assert
        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new AdaLoRAAdapter<double>(baseLayer, maxRank: 4, alpha: 4, freezeBaseLayer: true,
                rankPruningThreshold: 0.1, minRank: 1, pruningInterval: -10));

        Assert.Contains("Pruning interval", ex.Message);
    }

    [Fact(Timeout = 60000)]
    public async Task AdaLoRAAdapter_ValidPruningInterval_CreatesSuccessfully()
    {
        // Arrange
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act
        var adapter = new AdaLoRAAdapter<double>(baseLayer, maxRank: 4, alpha: 4, freezeBaseLayer: true,
            rankPruningThreshold: 0.1, minRank: 1, pruningInterval: 100);

        // Assert
        Assert.NotNull(adapter);
    }

    [Fact(Timeout = 60000)]
    public async Task DirectAdapter_UnresolvedBase_ReportsShapeDeferredInsteadOfGuessing()
    {
        var baseLayer = new DenseLayer<double>(5);

        var error = Assert.Throws<InvalidOperationException>(() =>
            new StandardLoRAAdapter<double>(baseLayer, rank: 4));

        Assert.Contains("ShapeDeferred", error.Message, StringComparison.Ordinal);
        Assert.Equal(-1, baseLayer.GetInputShape()[0]);
    }

    #endregion

    #region DefaultLoRAConfiguration CreateAdapter Tests

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_StandardLoRAAdapter_CreatesSuccessfully()
    {
        // Arrange
        var config = new DefaultLoRAConfiguration<double>(rank: 4, alpha: 4, freezeBaseLayer: true);
        var baseLayer = new DenseLayer<double>(5);
        // ApplyLoRA wraps shape-RESOLVED layers only: lazy layers are skipped by
        // design (AiDotNet#1345 guard; AiModelBuilder runs a warmup forward to
        // resolve them before the LoRA pass, and review #1368 rejected sizing
        // adapters from heuristic dims as silent fabrication). Materialize the
        // dense's input dim the way the production pipeline would.
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act
        var adaptedLayer = config.ApplyLoRA(baseLayer);

        // Assert
        Assert.IsType<StandardLoRAAdapter<double>>(adaptedLayer);
    }

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_LazyUnresolvedLayer_ReturnsUnchanged()
    {
        // Pins the lazy-shape design decision: a shape-UNRESOLVED layer must pass
        // through ApplyLoRA untouched rather than be wrapped from fabricated dims
        // (#1345 guard + review #1368). The production pipeline resolves shapes
        // via the warmup forward / TryDeclareShape oracle before wrapping.
        // Arrange
        var config = new DefaultLoRAConfiguration<double>(rank: 4, alpha: 4, freezeBaseLayer: true);
        var lazyLayer = new DenseLayer<double>(5); // input dim unknown until first forward

        // Act
        var result = config.ApplyLoRA(lazyLayer);

        // Assert - same instance, not wrapped
        Assert.Same(lazyLayer, result);
    }

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_DoRAAdapter_CreatesSuccessfully()
    {
        // Arrange - DoRA has matching constructor signature (ILayer<T>, int, double, bool)
        var prototypeBase = new DenseLayer<double>(5);
        prototypeBase.ResolveFromShape(new[] { 10 });
        var doraAdapter = new DoRAAdapter<double>(prototypeBase, rank: 4, alpha: 4, freezeBaseLayer: true);
        var config = new DefaultLoRAConfiguration<double>(rank: 4, alpha: 4, freezeBaseLayer: true, loraAdapter: doraAdapter);
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act
        var adaptedLayer = config.ApplyLoRA(baseLayer);

        // Assert
        Assert.IsType<DoRAAdapter<double>>(adaptedLayer);
    }

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_AdaLoRAAdapter_CreatesSuccessfully()
    {
        // Arrange - AdaLoRA has compatible constructor (4th param is bool, rest have defaults)
        var prototypeBase = new DenseLayer<double>(5);
        prototypeBase.ResolveFromShape(new[] { 10 });
        var adaloraAdapter = new AdaLoRAAdapter<double>(prototypeBase, maxRank: 4);
        var config = new DefaultLoRAConfiguration<double>(rank: 4, alpha: 4, freezeBaseLayer: true, loraAdapter: adaloraAdapter);
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        // Act
        var adaptedLayer = config.ApplyLoRA(baseLayer);

        // Assert
        Assert.IsType<AdaLoRAAdapter<double>>(adaptedLayer);
    }

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_QLoRAAdapter_WrapsDenseLayersWithItsSettings()
    {
        await Task.Yield();
        var prototypeBase = new DenseLayer<double>(5);
        prototypeBase.ResolveFromShape(new[] { 10 });
        var example = new QLoRAAdapter<double>(prototypeBase, rank: 4, quantizationType: QLoRAAdapter<double>.QuantizationType.INT4,
            useDoubleQuantization: false, quantizationBlockSize: 16);
        var config = new DefaultLoRAConfiguration<double>(rank: 4, alpha: 4, freezeBaseLayer: true, loraAdapter: example);
        var baseLayer = new DenseLayer<double>(5);
        baseLayer.ResolveFromShape(new[] { 10 });

        var adapter = Assert.IsType<QLoRAAdapter<double>>(config.ApplyLoRA(baseLayer));
        Assert.Equal(QLoRAAdapter<double>.QuantizationType.INT4, adapter.Quantization);
        Assert.False(adapter.UsesDoubleQuantization);
        Assert.Equal(16, adapter.BlockSize);
        Assert.True(adapter.IsBaseLayerFrozen);
        // Each block of 16 weights has at most 16 different values: 4 bits. Here a block is a run of the output-major weights.
        var weights = baseLayer.GetParameters().ToArray();
        var outputMajor = Enumerable.Range(0, 50).Select(k => weights[k % 10 * 5 + k / 10]).ToArray();
        double span = outputMajor.Take(16).Max() - outputMajor.Take(16).Min();
        Assert.All(outputMajor.Take(16), weight =>
        {
            double steps = (weight - outputMajor.Take(16).Min()) / (span / 15);
            Assert.Equal(Math.Round(steps), steps, 6);
        });
    }

    /// <summary>NF4 rounds to one of 16 levels between -1 and 1 times the largest weight of a block (Dettmers et al., 2023).</summary>
    [Fact(Timeout = 60000)]
    public async Task QLoRAAdapter_NormalFloat_UsesNegativeAndPositiveLevels()
    {
        await Task.Yield();
        var layer = new DenseLayer<double>(8);
        layer.ResolveFromShape(new[] { 8 });
        var before = Enumerable.Range(0, layer.GetParameters().Length).Select(k => Math.Sin(1.7 * k)).ToArray();
        layer.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(before));
        _ = new QLoRAAdapter<double>(layer, rank: 2, useDoubleQuantization: false, quantizationBlockSize: 64);
        var after = layer.GetParameters().ToArray();
        double largest = before.Take(64).Max(Math.Abs);
        for (int k = 0; k < 64; k++)
        {
            // The widest gap between two levels is 0.304.
            Assert.True(Math.Abs(after[k] - before[k]) <= 0.1525 * largest, $"{before[k]} became {after[k]}");
        }

        Assert.InRange(after.Take(64).Distinct().Count(), 12, 16);
        Assert.Equal(before.Skip(64), after.Skip(64));   // the bias isn't rounded
    }

    [Fact(Timeout = 60000)]
    public async Task QLoRAAdapter_KeepsTheActivationAndAcceptsSequences()
    {
        await Task.Yield();
        var layer = new DenseLayer<double>(3, new AiDotNet.ActivationFunctions.ReLUActivation<double>() as IActivationFunction<double>);
        layer.ResolveFromShape(new[] { 4 });
        var adapter = new QLoRAAdapter<double>(layer, rank: 2);   // a new adapter adds zero
        var input = new Tensor<double>(Enumerable.Range(0, 24).Select(k => Math.Sin(k)).ToArray(), new[] { 2, 3, 4 });
        var output = adapter.Forward(input);
        Assert.Equal(new[] { 2, 3, 3 }, output.Shape.ToArray());
        Assert.Equal(layer.Forward(input).ToArray(), output.ToArray());
        Assert.All(output.ToArray(), value => Assert.True(value >= 0));
    }

    [Fact(Timeout = 60000)]
    public async Task DefaultLoRAConfiguration_NonAdaptableLayers_PassThrough()
    {
        // Layers without trainable weights should pass through unchanged
        // Arrange
        var config = new DefaultLoRAConfiguration<double>(rank: 4);
        var poolingLayer = new MaxPoolingLayer<double>(poolSize: 2, stride: 2);

        // Act
        var result = config.ApplyLoRA(poolingLayer);

        // Assert - should be same instance, not wrapped
        Assert.Same(poolingLayer, result);
    }

    #endregion

    #region Matrix Indexing Bug Fix Verification Tests

    [Fact(Timeout = 60000)]
    public async Task LoRAAdapterBase_MergeWeights_ReturnsCorrectShape()
    {
        // Verify that MergeWeights() returns [inputSize, outputSize]
        // Arrange
        int inputSize = 10;
        int outputSize = 5;
        int rank = 4;
        var layer = new LoRALayer<double>(inputSize, outputSize, rank);

        // Act
        var merged = layer.MergeWeights();

        // Assert - shape should be [inputSize, outputSize]
        Assert.Equal(inputSize, merged.Rows);
        Assert.Equal(outputSize, merged.Columns);
    }

    [Fact(Timeout = 60000)]
    public async Task StandardLoRAAdapter_MergeToOriginalLayer_DoesNotThrow()
    {
        // This tests that the matrix indexing fix works correctly
        // Before the fix, this would throw IndexOutOfRangeException when outputSize > inputSize
        // Arrange
        int inputSize = 5; // Smaller than outputSize to catch the bug
        int outputSize = 10;
        int rank = 4;
        var baseLayer = new DenseLayer<double>(outputSize);
        baseLayer.ResolveFromShape(new[] { inputSize }); // materialize [5 -> 10] weights so merge has a real base
        var adapter = new StandardLoRAAdapter<double>(baseLayer, rank: rank, alpha: rank, freezeBaseLayer: true);

        // Act & Assert - should not throw
        var merged = adapter.MergeToOriginalLayer();
        Assert.NotNull(merged);
    }

    [Fact(Timeout = 60000)]
    public async Task DoRAAdapter_MergeToOriginalLayer_DoesNotThrow()
    {
        // This tests that the matrix indexing fix works correctly
        // Arrange
        int inputSize = 5;
        int outputSize = 10;
        int rank = 4;
        var baseLayer = new DenseLayer<double>(outputSize);
        baseLayer.ResolveFromShape(new[] { inputSize }); // materialize [5 -> 10] weights so merge has a real base
        var adapter = new DoRAAdapter<double>(baseLayer, rank: rank, alpha: rank, freezeBaseLayer: true);

        // Act & Assert - should not throw
        var merged = adapter.MergeToOriginalLayer();
        Assert.NotNull(merged);
    }

    [Fact(Timeout = 60000)]
    public async Task QLoRAAdapter_MergeToOriginalLayer_DoesNotThrow()
    {
        // This tests that the matrix indexing fix works correctly
        // Arrange
        int inputSize = 5;
        int outputSize = 10;
        int rank = 4;
        var baseLayer = new DenseLayer<double>(outputSize);
        baseLayer.ResolveFromShape(new[] { inputSize }); // materialize [5 -> 10] weights so QLoRA can quantize a real base
        var adapter = new QLoRAAdapter<double>(baseLayer, rank: rank, alpha: rank, freezeBaseLayer: true);

        // Act & Assert - should not throw
        var merged = adapter.MergeToOriginalLayer();
        Assert.NotNull(merged);
    }

    [Fact(Timeout = 60000)]
    public async Task VeRAAdapter_MergeToOriginalLayer_DoesNotThrow()
    {
        // This tests that VeRA's matrix indexing is correct
        // Arrange
        int inputSize = 5;
        int outputSize = 10;
        int rank = 4;

        // Initialize shared matrices first (required for VeRA)
        VeRAAdapter<double>.InitializeSharedMatrices(inputSize, outputSize, rank, seed: 42);

        try
        {
            var baseLayer = new DenseLayer<double>(outputSize);
            // Materialize [5 -> 10] weights: VeRA validates its shared matrices
            // against the base layer's REAL input dim, so an unresolved base would
            // be sized from the outSize*2 heuristic (20) and reject the shared A
            // initialized for inputSize=5 above.
            baseLayer.ResolveFromShape(new[] { inputSize });
            var adapter = new VeRAAdapter<double>(baseLayer, rank: rank, alpha: rank, freezeBaseLayer: true);

            // Act & Assert - should not throw
            var merged = adapter.MergeToOriginalLayer();
            Assert.NotNull(merged);
        }
        finally
        {
            // Clean up shared matrices
            VeRAAdapter<double>.ResetSharedMatrices();
        }
    }

    #endregion

    #region DoRAAdapter Forward Pass Bug Fix Verification Tests

    [Fact(Timeout = 60000)]
    public async Task DoRAAdapter_Forward_DoesNotThrowWithAsymmetricDimensions()
    {
        // This tests that the matrix indexing fix in Forward() works correctly
        // Before the fix, this would throw IndexOutOfRangeException when outputSize > inputSize
        // Arrange
        int inputSize = 5;
        int outputSize = 10;
        int rank = 4;
        int batchSize = 2;
        var baseLayer = new DenseLayer<double>(outputSize);
        baseLayer.ResolveFromShape(new[] { inputSize }); // the [2, 5] input below must match the adapter's real input dim
        var adapter = new DoRAAdapter<double>(baseLayer, rank: rank, alpha: rank, freezeBaseLayer: true);

        // Create input tensor [batchSize, inputSize]
        var inputData = new double[batchSize * inputSize];
        for (int i = 0; i < inputData.Length; i++)
        {
            inputData[i] = 0.1 * i;
        }
        var input = new Tensor<double>(new[] { batchSize, inputSize }, new Vector<double>(inputData));

        // Act & Assert - should not throw
        var output = adapter.Forward(input);
        Assert.NotNull(output);
        Assert.Equal(batchSize, output.Shape[0]);
        Assert.Equal(outputSize, output.Shape[1]);
    }

    #endregion
}
