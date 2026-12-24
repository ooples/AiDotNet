using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Interfaces;
using AiDotNet.Diffusion.Schedulers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// Comprehensive unit tests for <see cref="DDPMModel{T}"/>.
/// </summary>
public class DDPMModelTests : DiffusionUnitTestBase
{
    #region Construction Tests

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithDefaultParameters_CreatesModel()
    {
        // Arrange & Act
        var model = new DDPMModel<double>();

        // Assert
        Assert.NotNull(model);
        Assert.NotNull(model.Scheduler);
        // Per Ho et al. 2020, DDPM uses a U-Net noise predictor with learnable parameters
        Assert.True(model.ParameterCount > 0, "DDPM should have learnable parameters from the U-Net noise predictor.");
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithScheduler_UsesProvidedScheduler()
    {
        // Arrange
        var config = SchedulerConfig<double>.CreateStableDiffusion();
        var scheduler = new DDIMScheduler<double>(config);

        // Act
        var model = new DDPMModel<double>(scheduler);

        // Assert
        Assert.Same(scheduler, model.Scheduler);
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithNullScheduler_UsesDefaultScheduler()
    {
        // Arrange & Act
        // Scheduler is nullable and defaults to DDIM scheduler if null
        var model = new DDPMModel<double>(options: null, scheduler: null);

        // Assert - model should use a default scheduler
        Assert.NotNull(model.Scheduler);
        Assert.IsType<DDIMScheduler<double>>(model.Scheduler);
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithNoisePredictor_UsesProvidedPredictor()
    {
        // Arrange
        var scheduler = new DDIMScheduler<double>(SchedulerConfig<double>.CreateDefault());
        bool predictorCalled = false;
        Func<Tensor<double>, int, Tensor<double>> predictor = (input, timestep) =>
        {
            predictorCalled = true;
            return new Tensor<double>(input.Shape.ToArray(), new Vector<double>(input.ToVector().Length));
        };

        // Act
        var model = new DDPMModel<double>(scheduler, predictor);
        var sample = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));
        model.PredictNoise(sample, 500);

        // Assert
        Assert.True(predictorCalled);
    }

    [Fact(Timeout = 120000)]
    public async Task Constructor_WithSeed_ProducesReproducibleResults()
    {
        // Arrange
        int seed = 42;
        var model1 = new DDPMModel<double>(seed: seed);
        var model2 = new DDPMModel<double>(seed: seed);
        var shape = new[] { 1, 3, 8, 8 };

        // Act
        var result1 = model1.Generate(shape, numInferenceSteps: 5, seed: seed);
        var result2 = model2.Generate(shape, numInferenceSteps: 5, seed: seed);

        // Assert - Same seed should produce same results
        var vec1 = result1.ToVector();
        var vec2 = result2.ToVector();
        for (int i = 0; i < vec1.Length; i++)
        {
            Assert.Equal(vec1[i], vec2[i], precision: 10);
        }
    }

    #endregion

    #region PredictNoise Tests

    /// <summary>One image is predicted as a batch of one is, and keeps its own shape.</summary>
    [Fact]
    public void PredictNoise_OfOneImage_EqualsABatchOfOne()
    {
        var model = SmallModel();
        // The U-Net starts with a zero output layer, so give every weight a value first.
        model.PredictNoise(Images(1, 3, 8, 8), 500);
        var random = new Random(3);
        model.SetParameters(new Vector<double>(
            Enumerable.Range(0, (int)model.ParameterCount).Select(_ => 0.02 * (random.NextDouble() - 0.5)).ToArray()));

        var batch = model.PredictNoise(Images(1, 3, 8, 8), 500);
        var one = model.PredictNoise(Images(3, 8, 8), 500);

        Assert.Equal(new[] { 3, 8, 8 }, one.Shape.ToArray());
        Assert.Contains(batch.ToArray(), value => value != 0.0);
        Assert.Equal(batch.ToArray(), one.ToArray());
    }

    /// <summary>A sample the U-Net cannot take is an error that names both shapes, not a prediction of zero noise.</summary>
    [Theory]
    [InlineData(2, 3)]
    [InlineData(4, 8, 8)]
    [InlineData(1, 4, 8, 8)]
    [InlineData(1, 1, 3, 8, 8)]
    public void PredictNoise_OfAnotherShape_Throws(params int[] shape)
    {
        var model = SmallModel();

        var error = Assert.Throws<ArgumentException>(() => model.PredictNoise(Images(shape), 500));

        Assert.Contains("[batch, 3, height, width]", error.Message);
        Assert.Contains("[" + string.Join(", ", shape) + "]", error.Message);
    }

    /// <summary>One image trains the network with one timestep; its channels are not separate samples.</summary>
    [Fact]
    public void Train_OnOneImage_ChangesTheNetwork()
    {
        var model = SmallModel();
        model.PredictNoise(Images(3, 8, 8), 500);
        var before = model.GetParameters().ToArray();

        model.Train(Images(3, 8, 8), Images(3, 8, 8));

        Assert.NotEqual(before, model.GetParameters().ToArray());
    }

    private static DDPMModel<double> SmallModel() => new(
        unet: new UNetNoisePredictor<double>(
            inputChannels: 3, outputChannels: 3, baseChannels: 32, channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: Array.Empty<int>(), contextDim: 0, numHeads: 1, inputHeight: 8, seed: 1),
        seed: 2);

    private static Tensor<double> Images(params int[] shape) => new(
        shape,
        new Vector<double>(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => Math.Sin(i)).ToArray()));

    [Fact(Timeout = 120000)]
    public async Task PredictNoise_WithNullInput_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.PredictNoise(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>(), 500));
    }

    [Fact(Timeout = 120000)]
    public async Task PredictNoise_WithCustomPredictor_CallsPredictor()
    {
        // Arrange
        int capturedTimestep = -1;
        Tensor<double>? capturedInput = null;

        var scheduler = new DDIMScheduler<double>(SchedulerConfig<double>.CreateDefault());
        var model = new DDPMModel<double>(scheduler, (input, timestep) =>
        {
            capturedInput = input;
            capturedTimestep = timestep;
            // Return input scaled by 0.5
            var vec = input.ToVector();
            var result = new Vector<double>(vec.Length);
            for (int i = 0; i < vec.Length; i++)
                result[i] = vec[i] * 0.5;
            return new Tensor<double>(input.Shape.ToArray(), result);
        });

        var sample = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 1.0, 2.0, 3.0, 4.0 }));

        // Act
        var result = model.PredictNoise(sample, 750);

        // Assert
        Assert.Equal(750, capturedTimestep);
        Assert.NotNull(capturedInput);

        var resultVec = result.ToVector();
        Assert.Equal(0.5, resultVec[0]);
        Assert.Equal(1.0, resultVec[1]);
        Assert.Equal(1.5, resultVec[2]);
        Assert.Equal(2.0, resultVec[3]);
    }

    #endregion

    #region Generate Tests

    [Fact(Timeout = 120000)]
    public async Task Generate_WithValidShape_ReturnsCorrectShape()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var shape = new[] { 1, 3, 8, 8 };

        // Act
        var result = model.Generate(shape, numInferenceSteps: 10);

        // Assert
        Assert.Equal(shape, result.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Generate_ReturnsFiniteValues()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var shape = new[] { 1, 3, 8, 8 };

        // Act
        var result = model.Generate(shape, numInferenceSteps: 10, seed: 42);

        // Assert
        var vec = result.ToVector();
        foreach (var v in vec)
        {
            Assert.False(double.IsNaN(v), "Generated sample contains NaN");
            Assert.False(double.IsInfinity(v), "Generated sample contains Infinity");
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Generate_WithNullShape_ThrowsArgumentException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentException>(() => model.Generate(global::AiDotNet.Tests.TestNull.Of<int[]>()));
    }

    [Fact(Timeout = 120000)]
    public async Task Generate_WithEmptyShape_ThrowsArgumentException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentException>(() => model.Generate(Array.Empty<int>()));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void Generate_WithInvalidInferenceSteps_ThrowsArgumentOutOfRangeException(int invalidSteps)
    {
        // Arrange
        var model = new DDPMModel<double>();
        var shape = new[] { 1, 3, 8, 8 };

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            model.Generate(shape, numInferenceSteps: invalidSteps));
    }

    [Theory]
    [InlineData(5)]
    [InlineData(20)]
    [InlineData(50)]
    public void Generate_WithVariousInferenceSteps_Succeeds(int steps)
    {
        // Arrange
        var model = new DDPMModel<double>();
        var shape = new[] { 1, 3, 8, 8 };

        // Act
        var result = model.Generate(shape, numInferenceSteps: steps, seed: 123);

        // Assert
        Assert.Equal(shape, result.Shape.ToArray());
        var vec = result.ToVector();
        foreach (var v in vec)
        {
            Assert.False(double.IsNaN(v));
            Assert.False(double.IsInfinity(v));
        }
    }

    #endregion

    #region ComputeLoss Tests

    [Fact(Timeout = 120000)]
    public async Task ComputeLoss_WithValidInputs_ReturnsFiniteLoss()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var cleanSamples = Images(2, 3, 8, 8);
        var noise = new Tensor<double>(
            new[] { 2, 3, 8, 8 }, new Vector<double>(Enumerable.Range(0, 384).Select(i => Math.Cos(i)).ToArray()));
        var timesteps = new[] { 500 };

        // Act
        var loss = model.ComputeLoss(cleanSamples, noise, timesteps);

        // Assert
        Assert.False(double.IsNaN(loss));
        Assert.False(double.IsInfinity(loss));
        Assert.True(loss >= 0, "Loss should be non-negative");
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeLoss_WithNullCleanSamples_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var noise = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));
        var timesteps = new[] { 500 };

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.ComputeLoss(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>(), noise, timesteps));
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeLoss_WithNullNoise_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var cleanSamples = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));
        var timesteps = new[] { 500 };

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.ComputeLoss(cleanSamples, global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>(), timesteps));
    }

    [Fact(Timeout = 120000)]
    public async Task ComputeLoss_WithEmptyTimesteps_ThrowsArgumentException()
    {
        // Arrange
        var model = new DDPMModel<double>();
        var cleanSamples = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));
        var noise = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));

        // Act & Assert
        Assert.Throws<ArgumentException>(() => model.ComputeLoss(cleanSamples, noise, Array.Empty<int>()));
    }

    #endregion

    #region Parameter Management Tests

    [Fact(Timeout = 120000)]
    public async Task GetParameters_ReturnsUNetParameters_OnDefaultConstruction()
    {
        // Arrange — default DDPMModel constructs a U-Net noise predictor (per Ho et al. 2020),
        // so GetParameters must return the U-Net's full parameter vector, not an empty one.
        var model = new DDPMModel<double>();

        // Act
        var parameters = model.GetParameters();

        // Assert — non-empty, and length matches ParameterCount.
        Assert.NotNull(parameters);
        Assert.True(parameters.Length > 0,
            "Default DDPM should expose the U-Net's parameter vector via GetParameters().");
        Assert.Equal(model.ParameterCount, parameters.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task SetParameters_ThenGetParameters_ReturnsSetParameters()
    {
        // Arrange — build a parameter vector matching the model's actual ParameterCount
        // (defaults to the U-Net size). Use ParameterCount rather than
        // GetParameters().Length to avoid allocating and copying the full U-Net
        // parameter vector just to size this test buffer.
        var model = new DDPMModel<double>();
        var parameters = new Vector<double>((int)model.ParameterCount);
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] = (i % 7) * 0.01;

        // Act
        model.SetParameters(parameters);
        var retrieved = model.GetParameters();

        // Assert
        Assert.Equal(parameters.Length, retrieved.Length);
        for (int i = 0; i < parameters.Length; i++)
        {
            Assert.Equal(parameters[i], retrieved[i]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SetParameters_WithNull_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.SetParameters(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Vector<double>>()));
    }

    [Fact(Timeout = 120000)]
    public async Task GetParameters_ReturnsCopy_NotReference()
    {
        // Arrange — same size-matching pattern as SetParameters_ThenGetParameters above;
        // ParameterCount avoids the full GetParameters() copy for sizing.
        var model = new DDPMModel<double>();
        var parameters = new Vector<double>((int)model.ParameterCount);
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] = (i % 5) + 1.0;
        model.SetParameters(parameters);

        // Act
        var retrieved1 = model.GetParameters();
        var retrieved2 = model.GetParameters();

        // Assert - Modifications to one copy should not affect the other
        retrieved1[0] = 999.0;
        Assert.NotEqual(retrieved1[0], retrieved2[0]);
    }

    #endregion

    #region State Persistence Tests

    [Fact(Timeout = 120000)]
    public async Task SaveState_ThenLoadState_RestoresModel()
    {
        // Arrange — populate the U-Net with a deterministic parameter pattern sized
        // to the actual ParameterCount, so SaveState/LoadState round-trips a vector
        // whose shape matches the underlying network. ParameterCount is used instead
        // of GetParameters().Length to avoid the full vector allocation for sizing.
        var model = new DDPMModel<double>();
        var parameters = new Vector<double>((int)model.ParameterCount);
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] = (i % 11) * 0.0125;
        model.SetParameters(parameters);

        using var stream = new MemoryStream();

        // Act
        model.SaveState(stream);
        stream.Position = 0;

        var loadedModel = new DDPMModel<double>();
        loadedModel.LoadState(stream);

        // Assert — full vector round-trip with bit-exact precision.
        var loadedParams = loadedModel.GetParameters();
        Assert.Equal(parameters.Length, loadedParams.Length);
        for (int i = 0; i < parameters.Length; i++)
        {
            Assert.Equal(parameters[i], loadedParams[i], precision: 10);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SaveState_WithNullStream_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.SaveState(global::AiDotNet.Tests.TestNull.Of<System.IO.Stream>()));
    }

    [Fact(Timeout = 120000)]
    public async Task LoadState_WithNullStream_ThrowsArgumentNullException()
    {
        // Arrange
        var model = new DDPMModel<double>();

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => model.LoadState(global::AiDotNet.Tests.TestNull.Of<System.IO.Stream>()));
    }

    [Fact(Timeout = 120000)]
    public async Task SaveState_WithNonWritableStream_ThrowsArgumentException()
    {
        // Arrange
        var model = new DDPMModel<double>();
        using var stream = new MemoryStream();
        stream.Close(); // Closed stream is not writable

        // Act & Assert
        Assert.Throws<ArgumentException>(() => model.SaveState(stream));
    }

    #endregion

    #region Clone Tests

    [Fact(Timeout = 120000)]
    public async Task Clone_ReturnsNewInstance()
    {
        // Arrange — use the actual U-Net parameter size; the previous 3-element
        // vector mismatched ParameterCount on the new default U-Net contract.
        var model = new DDPMModel<double>();
        var seed = model.GetParameters();
        var parameters = new Vector<double>(seed.Length);
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] = (i % 4) + 1.0;
        model.SetParameters(parameters);

        // Act
        var clone = model.Clone();

        // Assert
        Assert.NotSame(model, clone);
    }

    [Fact(Timeout = 120000)]
    public async Task Clone_CopiesParameters()
    {
        // Arrange — full-size parameter vector for round-trip via Clone.
        var model = new DDPMModel<double>();
        var seed = model.GetParameters();
        var parameters = new Vector<double>(seed.Length);
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] = (i % 4) + 1.0;
        model.SetParameters(parameters);

        // Act
        var clone = model.Clone();

        // Assert
        var cloneParams = clone.GetParameters();
        Assert.Equal(parameters.Length, cloneParams.Length);
        for (int i = 0; i < parameters.Length; i++)
        {
            Assert.Equal(parameters[i], cloneParams[i]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Clone_IsIndependent()
    {
        // Arrange — full-size vectors for both the original and the clone overwrite,
        // since SetParameters now validates against the U-Net's ParameterCount.
        var model = new DDPMModel<double>();
        var seed = model.GetParameters();
        var originalValues = new Vector<double>(seed.Length);
        var cloneOverride = new Vector<double>(seed.Length);
        for (int i = 0; i < seed.Length; i++)
        {
            originalValues[i] = (i % 4) + 1.0;
            cloneOverride[i] = 9.0;
        }
        model.SetParameters(originalValues);

        // Act
        var clone = model.Clone();
        clone.SetParameters(cloneOverride);

        // Assert - Original should be unchanged
        var originalParams = model.GetParameters();
        for (int i = 0; i < Math.Min(3, originalParams.Length); i++)
            Assert.Equal(originalValues[i], originalParams[i]);
    }

    #endregion

    #region Factory Method Tests

    [Fact(Timeout = 120000)]
    public async Task Create_WithDefaultConfig_ReturnsWorkingModel()
    {
        // Arrange & Act
        var model = DDPMModel<double>.Create(SchedulerConfig<double>.CreateDefault());

        // Assert
        Assert.NotNull(model);
        Assert.NotNull(model.Scheduler);
    }

    [Fact(Timeout = 120000)]
    public async Task Create_WithStableDiffusionConfig_ReturnsWorkingModel()
    {
        // Arrange & Act
        var model = DDPMModel<double>.Create(SchedulerConfig<double>.CreateStableDiffusion());

        // Assert
        Assert.NotNull(model);
        var result = model.Generate(new[] { 1, 3, 8, 8 }, numInferenceSteps: 5, seed: 42);
        Assert.Equal(3 * 8 * 8, result.ToVector().Length);
    }

    [Fact(Timeout = 120000)]
    public async Task Create_WithCustomPredictor_UsesPredictor()
    {
        // Arrange
        bool predictorCalled = false;
        Func<Tensor<double>, int, Tensor<double>> predictor = (input, timestep) =>
        {
            predictorCalled = true;
            return new Tensor<double>(input.Shape.ToArray(), new Vector<double>(input.ToVector().Length));
        };

        // Act
        var model = DDPMModel<double>.Create(SchedulerConfig<double>.CreateDefault(), predictor);
        var sample = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new double[] { 0.1, 0.2, 0.3, 0.4 }));
        model.PredictNoise(sample, 500);

        // Assert
        Assert.True(predictorCalled);
    }

    #endregion

    #region Integration with Different Schedulers

    [Fact(Timeout = 120000)]
    public async Task Generate_WithDDIMScheduler_Succeeds()
    {
        // Arrange
        var scheduler = new DDIMScheduler<double>(SchedulerConfig<double>.CreateDefault());
        var model = new DDPMModel<double>(scheduler);
        var shape = new[] { 1, 3, 4, 4 };

        // Act
        var result = model.Generate(shape, numInferenceSteps: 10, seed: 42);

        // Assert
        Assert.Equal(shape, result.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Generate_WithPNDMScheduler_Succeeds()
    {
        // Arrange
        var scheduler = new PNDMScheduler<double>(SchedulerConfig<double>.CreateDefault());
        var model = new DDPMModel<double>(scheduler);
        var shape = new[] { 1, 3, 4, 4 };

        // Act
        var result = model.Generate(shape, numInferenceSteps: 20, seed: 42);

        // Assert
        Assert.Equal(shape, result.Shape.ToArray());
    }

    #endregion

    #region Float Type Tests

    [Fact(Timeout = 120000)]
    public async Task DDPMModel_WithFloatType_Works()
    {
        // Arrange & Act
        var model = new DDPMModel<float>();
        var result = model.Generate(new[] { 1, 3, 4, 4 }, numInferenceSteps: 5, seed: 42);

        // Assert
        Assert.Equal(48, result.ToVector().Length);
        var vec = result.ToVector();
        foreach (var v in vec)
        {
            Assert.False(float.IsNaN(v));
            Assert.False(float.IsInfinity(v));
        }
    }

    #endregion
}
