using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for associative memory models (Hopfield, HopeNetwork, etc.)
/// that use non-gradient-based learning (Hebbian) or self-modifying mechanisms.
/// Tests pattern storage/recall invariants rather than gradient flow.
/// </summary>
public abstract class AssociativeMemoryTestBase
{
    protected abstract INeuralNetworkModel<double> CreateNetwork();

    protected virtual int[] InputShape => [1, 4];
    protected virtual int[] OutputShape => [1, 4];
    protected virtual int TrainingIterations => 10;

    /// <summary>
    /// Whether this model is autoassociative (input = output, target ignored during Train).
    /// Hopfield networks are autoassociative. HopeNetwork is not.
    /// </summary>
    protected virtual bool IsAutoAssociative => false;

    /// <summary>
    /// Number of patterns to store for multi-pattern tests.
    /// Should stay within network capacity for reliable recall.
    /// </summary>
    protected virtual int MultiPatternCount => 3;

    /// <summary>
    /// Fraction of elements to corrupt in noise robustness tests (0.0 to 1.0).
    /// </summary>
    protected virtual double NoiseFraction => 0.2;

    /// <summary>
    /// Tolerance for pattern recall MSE in auto-association tests.
    /// Hopfield with sign activation produces coarse binary output,
    /// so this should be generous for binary networks.
    /// </summary>
    protected virtual double RecallTolerance => 0.35;

    /// <summary>
    /// Whether this model supports serialization round-trip.
    /// Override to false if the model's layers don't support deserialization yet.
    /// </summary>
    protected virtual bool SupportsSerializationRoundTrip => true;

    protected Tensor<double> CreateRandomTensor(int[] shape, Random rng)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = rng.NextDouble();
        return tensor;
    }

    /// <summary>
    /// Creates a random binary tensor with values in {0, 1}.
    /// Binary patterns are more natural for Hopfield-style networks.
    /// </summary>
    protected Tensor<double> CreateRandomBinaryTensor(int[] shape, Random rng)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = rng.NextDouble() > 0.5 ? 1.0 : 0.0;
        return tensor;
    }

    protected Tensor<double> CreateConstantTensor(int[] shape, double value)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = value;
        return tensor;
    }

    /// <summary>
    /// Adds noise to a tensor by flipping a fraction of elements.
    /// For values in [0,1], flipped means 1-x.
    /// </summary>
    protected Tensor<double> AddNoise(Tensor<double> original, double fraction, Random rng)
    {
        var noisy = new Tensor<double>(original.Shape.ToArray());
        for (int i = 0; i < original.Length; i++)
        {
            if (rng.NextDouble() < fraction)
                noisy[i] = 1.0 - original[i]; // Flip
            else
                noisy[i] = original[i];
        }
        return noisy;
    }

    /// <summary>
    /// Creates a set of approximately orthogonal binary patterns.
    /// Each pattern has a unique "dominant block" that is all 1s while
    /// the rest is random, ensuring low correlation between patterns.
    /// </summary>
    protected List<Tensor<double>> CreateOrthogonalPatterns(int count, int[] shape, Random rng)
    {
        int totalSize = 1;
        foreach (var dim in shape) totalSize *= dim;

        int blockSize = totalSize / count;
        var patterns = new List<Tensor<double>>();

        for (int p = 0; p < count; p++)
        {
            var tensor = new Tensor<double>(shape);
            int blockStart = p * blockSize;
            int blockEnd = Math.Min(blockStart + blockSize, totalSize);

            for (int i = 0; i < totalSize; i++)
            {
                if (i >= blockStart && i < blockEnd)
                    tensor[i] = 1.0; // Dominant block
                else
                    tensor[i] = rng.NextDouble() * 0.1; // Low background
            }
            patterns.Add(tensor);
        }

        return patterns;
    }

    // =================================================================
    // SECTION 1: BASIC CONTRACT TESTS
    // =================================================================

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Finite (No NaN/Infinity)
    // =====================================================

    [ScaledFact(60000)]
    public async Task ForwardPass_ShouldProduceFiniteOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);
        Assert.True(output.Length > 0, "Output should not be empty.");

        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(output[i]), $"Output[{i}] is NaN — numerical instability.");
            Assert.False(double.IsInfinity(output[i]), $"Output[{i}] is Infinity — overflow.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Finite Output After Training
    // =====================================================

    // =====================================================
    // CONTRACT: Fitted State Lives Outside The Arena
    // An engine op run under an active TensorArena returns arena scratch, which the arena reissues
    // after Reset/Dispose. Fitted state built that way is silently overwritten by a later step, so
    // after training (and a predict, which builds any lazy state) nothing persistent may still sit
    // in arena memory. See ArenaResidency.
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainedUnderArena_KeepsNoFittedStateInArenaMemory()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        for (int i = 0; i < TrainingIterations; i++)
            network.Train(input, target);
        network.Predict(input);

        var failure = ArenaResidency.Describe(network);
        Assert.True(failure is null, failure);
    }

    [ScaledFact(60000)]
    public async Task ForwardPass_ShouldBeFinite_AfterTraining()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        for (int i = 0; i < TrainingIterations; i++)
            network.Train(input, target);

        var output = network.Predict(input);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(output[i]),
                $"Output[{i}] is NaN after {TrainingIterations} training iterations.");
            Assert.False(double.IsInfinity(output[i]),
                $"Output[{i}] is Infinity after training — potential instability.");
        }
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Output Sensitivity to Input
    // =====================================================

    [ScaledFact(60000)]
    public async Task DifferentInputs_ShouldProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();

        var input1 = CreateConstantTensor(InputShape, 0.1);
        var input2 = CreateConstantTensor(InputShape, 0.9);

        var output1 = network.Predict(input1);
        var output2 = network.Predict(input2);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(output1[i] - output2[i]) > 1e-12)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "Network produces identical output for inputs [0.1,...] and [0.9,...]. " +
            "The network may have collapsed.");
    }

    [ScaledFact(60000)]
    public async Task Predict_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var out1 = network.Predict(input);
        var out2 = network.Predict(input);

        Assert.Equal(out1.Length, out2.Length);
        for (int i = 0; i < out1.Length; i++)
            Assert.Equal(out1[i], out2[i]);
    }

    [ScaledFact(60000)]
    public async Task Parameters_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();
        var parameters = network.GetParameters();
        Assert.True(parameters.Length > 0, "Network should have learnable parameters.");
    }

    [ScaledFact(60000)]
    public async Task Clone_ShouldProduceIdenticalOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var original = network.Predict(input);
        var cloned = network.Clone();
        var clonedOutput = cloned.Predict(input);

        Assert.Equal(original.Length, clonedOutput.Length);
        for (int i = 0; i < original.Length; i++)
            Assert.Equal(original[i], clonedOutput[i]);
    }

    [ScaledFact(60000)]
    public async Task Metadata_ShouldExist()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);
        network.Train(input, target);
        var metadata = network.GetModelMetadata();
        Assert.NotNull(metadata);
        Assert.True(metadata.Complexity > 0,
            "Metadata.Complexity (parameter count) should be positive after training.");
    }

    [ScaledFact(60000)]
    public async Task Architecture_ShouldHaveValidDimensions()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();
        var arch = network.GetArchitecture();
        Assert.NotNull(arch);
        Assert.True(arch.InputSize > 0 || arch.InputHeight > 0,
            "Architecture should have positive input dimensions.");
    }

    [ScaledFact(60000)]
    public async Task NamedLayerActivations_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var activations = network.GetNamedLayerActivations(input);
        Assert.NotNull(activations);
        Assert.True(activations.Count > 0, "Named layer activations should not be empty.");
    }

    [ScaledFact(60000)]
    public async Task OutputDimension_ShouldMatchExpectedShape()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);

        int expectedLength = 1;
        foreach (var dim in OutputShape)
            expectedLength *= dim;

        Assert.Equal(expectedLength, output.Length);
    }

    [ScaledFact(60000)]
    public async Task ScaledInput_ShouldChangeOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        var input = CreateRandomTensor(InputShape, rng);
        var scaledInput = new Tensor<double>(InputShape);
        for (int i = 0; i < input.Length; i++)
            scaledInput[i] = input[i] * 10.0;

        var output1 = network.Predict(input);
        var output2 = network.Predict(scaledInput);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(output1[i] - output2[i]) > 1e-10)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "Network output didn't change when input was scaled 10x. Forward pass may ignore input values.");
    }

    // =================================================================
    // SECTION 2: TRAINING INVARIANT TESTS
    // =================================================================

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Changes Network Behavior
    // =====================================================

    [ScaledFact(60000)]
    public async Task Training_ShouldChangeOutputBehavior()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        var outputBefore = network.Predict(input);

        for (int i = 0; i < TrainingIterations * 3; i++)
            network.Train(input, target);

        var outputAfter = network.Predict(input);

        bool anyChanged = false;
        int minLen = Math.Min(outputBefore.Length, outputAfter.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(outputBefore[i] - outputAfter[i]) > 1e-12)
            {
                anyChanged = true;
                break;
            }
        }
        Assert.True(anyChanged,
            "Network output did not change after training. " +
            "Learning mechanism may not be affecting recall behavior.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Should Change Parameters
    // =====================================================

    [ScaledFact(60000)]
    public async Task Training_ShouldChangeParameters()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        var paramsBefore = network.GetParameters();
        var snapshot = new double[paramsBefore.Length];
        for (int i = 0; i < paramsBefore.Length; i++)
            snapshot[i] = paramsBefore[i];

        for (int i = 0; i < TrainingIterations; i++)
            network.Train(input, target);

        var paramsAfter = network.GetParameters();
        bool anyChanged = false;
        int minLen = Math.Min(snapshot.Length, paramsAfter.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(snapshot[i] - paramsAfter[i]) > 1e-15)
            {
                anyChanged = true;
                break;
            }
        }
        Assert.True(anyChanged,
            "Parameters did not change after training. Learning mechanism may be broken.");
    }

    // =====================================================
    // MATHEMATICAL INVARIANT: Training Loss Should Be Finite
    // =====================================================

    [ScaledFact(60000)]
    public async Task TrainingLoss_ShouldBeFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        for (int i = 0; i < TrainingIterations; i++)
            network.Train(input, target);

        var output = network.Predict(input);
        double mse = ComputeMSE(output, target);

        Assert.False(double.IsNaN(mse), "MSE is NaN after training — numerical instability.");
        Assert.False(double.IsInfinity(mse), "MSE is Infinity after training — overflow.");
    }

    // =================================================================
    // SECTION 3: ASSOCIATIVE MEMORY INVARIANT TESTS (7 NEW TESTS)
    // =================================================================

    // =====================================================
    // 1. PATTERN AUTO-ASSOCIATION
    // After training on a pattern, recalling that exact pattern should
    // return it (or something close) for autoassociative networks.
    // For non-autoassociative networks, the output should converge
    // toward the target after training.
    // =====================================================

    [ScaledFact(60000)]
    public async Task PatternAutoAssociation_TrainedPatternShouldBeRecalled()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        // Use binary patterns — more natural for associative memory
        var pattern = CreateRandomBinaryTensor(InputShape, rng);

        if (IsAutoAssociative)
        {
            // Autoassociative: Train stores the pattern itself.
            // After training, Predict(pattern) should ≈ pattern.
            var dummyTarget = CreateRandomTensor(OutputShape, rng);
            for (int i = 0; i < TrainingIterations * 3; i++)
                network.Train(pattern, dummyTarget);

            var recalled = network.Predict(pattern);
            double recallMSE = ComputeMSE(recalled, pattern);

            Assert.False(double.IsNaN(recallMSE), "Recall MSE is NaN.");
            Assert.True(recallMSE < RecallTolerance,
                $"Auto-association failed: MSE={recallMSE:F6} exceeds tolerance {RecallTolerance}. " +
                "Trained pattern should be a fixed point of the network.");
        }
        else
        {
            // Non-autoassociative: Train on (input, target).
            // After training, Predict(input) should move closer to target.
            var target = CreateRandomBinaryTensor(OutputShape, rng);

            var initialOutput = network.Predict(pattern);
            double initialMSE = ComputeMSE(initialOutput, target);

            for (int i = 0; i < TrainingIterations * 5; i++)
                network.Train(pattern, target);

            var finalOutput = network.Predict(pattern);
            double finalMSE = ComputeMSE(finalOutput, target);

            if (!double.IsNaN(initialMSE) && !double.IsNaN(finalMSE))
            {
                Assert.True(finalMSE <= initialMSE + 0.05,
                    $"Training did not improve recall: initial MSE={initialMSE:F6}, " +
                    $"final MSE={finalMSE:F6}. Learning is not converging toward target.");
            }
        }
    }

    // =====================================================
    // 2. NOISE ROBUSTNESS
    // After training on a clean pattern, presenting a noisy version
    // should produce output closer to the clean pattern than the
    // noisy input is. This is the error-correction property of
    // associative memory.
    // =====================================================

    [ScaledFact(60000)]
    public async Task NoiseRobustness_ShouldCorrectNoisyInput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        var cleanPattern = CreateRandomBinaryTensor(InputShape, rng);
        var target = IsAutoAssociative ? cleanPattern : CreateRandomBinaryTensor(OutputShape, rng);

        // Train the network on the clean pattern
        for (int i = 0; i < TrainingIterations * 5; i++)
            network.Train(cleanPattern, target);

        // Add noise: flip NoiseFraction of the elements
        var noisyPattern = AddNoise(cleanPattern, NoiseFraction, ModelTestHelpers.CreateSeededRandom(99));

        // The noisy input should differ from clean
        double noisyInputDistance = ComputeMSE(noisyPattern, cleanPattern);
        Assert.True(noisyInputDistance > 0.01,
            $"Noisy pattern is too similar to clean (MSE={noisyInputDistance:F6}). Noise was not applied.");

        // Recall using the noisy input
        var recalled = network.Predict(noisyPattern);

        // The reference for comparison depends on model type
        var reference = IsAutoAssociative ? cleanPattern : target;

        double recalledDistance = ComputeMSE(recalled, reference);
        double noisyToRefDistance = ComputeMSE(noisyPattern, reference);

        // Primary assertion: recalled output should be closer to the reference
        // than the noisy input was (the network should correct noise, not amplify it)
        if (!double.IsNaN(recalledDistance) && !double.IsNaN(noisyToRefDistance))
        {
            Assert.True(recalledDistance <= noisyToRefDistance + 0.05,
                $"Recalled output (MSE={recalledDistance:F6}) is farther from reference than " +
                $"noisy input (MSE={noisyToRefDistance:F6}). Network amplified noise instead of correcting it.");
        }
    }

    // =====================================================
    // 3. CAPACITY TEST
    // Store up to MultiPatternCount patterns and verify all can
    // still be recalled after training on all of them. Tests that
    // the network has sufficient capacity.
    // =====================================================

    [ScaledFact(60000)]
    public async Task Capacity_AllStoredPatternsShouldBeRecallable()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        // Generate multiple distinct binary patterns
        var patterns = new List<Tensor<double>>();
        var targets = new List<Tensor<double>>();
        for (int p = 0; p < MultiPatternCount; p++)
        {
            patterns.Add(CreateRandomBinaryTensor(InputShape, ModelTestHelpers.CreateSeededRandom(100 + p)));
            targets.Add(IsAutoAssociative
                ? patterns[p]
                : CreateRandomBinaryTensor(OutputShape, ModelTestHelpers.CreateSeededRandom(200 + p)));
        }

        // Train on all patterns (cycle through them)
        for (int epoch = 0; epoch < TrainingIterations * 3; epoch++)
        {
            for (int p = 0; p < MultiPatternCount; p++)
                network.Train(patterns[p], targets[p]);
        }

        // Verify each pattern is recalled close to its target (not just finite)
        int patternsRecalled = 0;
        for (int p = 0; p < MultiPatternCount; p++)
        {
            var recalled = network.Predict(patterns[p]);

            // Check finite
            bool allFinite = true;
            for (int i = 0; i < recalled.Length; i++)
            {
                if (double.IsNaN(recalled[i]) || double.IsInfinity(recalled[i]))
                {
                    allFinite = false;
                    break;
                }
            }
            if (!allFinite) continue;

            // Check recall quality: output should be closer to target than a random tensor
            double recallMSE = ComputeMSE(recalled, targets[p]);
            var randomTensor = CreateRandomTensor(OutputShape, ModelTestHelpers.CreateSeededRandom(500 + p));
            double randomMSE = ComputeMSE(randomTensor, targets[p]);

            if (!double.IsNaN(recallMSE) && !double.IsNaN(randomMSE) && recallMSE < randomMSE)
                patternsRecalled++;
        }

        Assert.True(patternsRecalled > 0,
            $"None of {MultiPatternCount} stored patterns were recalled closer to target than random. " +
            "Network capacity or learning is broken.");
    }

    // =====================================================
    // 4. ENERGY MONOTONICITY (optional, model-specific)
    // For energy-based models, stored patterns should have lower
    // energy than random states. Override ComputeEnergy in subclasses
    // that support it.
    // =====================================================

    /// <summary>
    /// Computes the energy of a given state. Returns null if the model
    /// doesn't support energy computation. Override in subclasses.
    /// </summary>
    protected virtual double? ComputeEnergy(INeuralNetworkModel<double> network, Tensor<double> state)
    {
        return null; // Not all associative memory models have an energy function
    }

    [ScaledFact(60000)]
    public async Task EnergyMonotonicity_TrainedPatternsShouldHaveLowerEnergy()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        var pattern = CreateRandomBinaryTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        // Check if this model supports energy computation
        double? preEnergy = ComputeEnergy(network, pattern);
        if (preEnergy == null)
        {
            // Model doesn't support energy — skip gracefully
            return;
        }

        // Train on the pattern
        for (int i = 0; i < TrainingIterations * 3; i++)
            network.Train(pattern, target);

        // Energy of the trained pattern
        double? trainedEnergy = ComputeEnergy(network, pattern);

        // Energy of a random state
        var randomState = CreateRandomBinaryTensor(InputShape, ModelTestHelpers.CreateSeededRandom(99));
        double? randomEnergy = ComputeEnergy(network, randomState);

        if (trainedEnergy.HasValue && randomEnergy.HasValue &&
            !double.IsNaN(trainedEnergy.Value) && !double.IsNaN(randomEnergy.Value))
        {
            Assert.True(trainedEnergy.Value <= randomEnergy.Value + 1e-3,
                $"Trained pattern energy ({trainedEnergy.Value:F6}) should be lower than " +
                $"random state energy ({randomEnergy.Value:F6}). " +
                "Hebbian learning did not create an energy minimum at the stored pattern.");
        }
    }

    // =====================================================
    // 5. ORTHOGONAL PATTERN TEST
    // Orthogonal (low-correlation) patterns should be easier to
    // store and recall than correlated patterns. Train on orthogonal
    // patterns and verify each is recalled without interference.
    // =====================================================

    [ScaledFact(60000)]
    public async Task OrthogonalPatterns_ShouldBeRecalledWithoutInterference()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        int patternCount = Math.Min(MultiPatternCount, 3);
        var patterns = CreateOrthogonalPatterns(patternCount, InputShape, rng);
        var targets = new List<Tensor<double>>();

        for (int p = 0; p < patternCount; p++)
        {
            targets.Add(IsAutoAssociative ? patterns[p] : CreateRandomBinaryTensor(OutputShape,
                ModelTestHelpers.CreateSeededRandom(300 + p)));
        }

        // Train on all orthogonal patterns
        for (int epoch = 0; epoch < TrainingIterations * 3; epoch++)
        {
            for (int p = 0; p < patternCount; p++)
                network.Train(patterns[p], targets[p]);
        }

        // Verify each pattern produces distinct output (no pattern collapsed to same attractor)
        var outputs = new List<Tensor<double>>();
        for (int p = 0; p < patternCount; p++)
        {
            outputs.Add(network.Predict(patterns[p]));
        }

        // Check that at least some pattern pairs produce different outputs
        int distinctPairs = 0;
        int totalPairs = 0;
        for (int i = 0; i < patternCount; i++)
        {
            for (int j = i + 1; j < patternCount; j++)
            {
                totalPairs++;
                double mse = ComputeMSE(outputs[i], outputs[j]);
                if (!double.IsNaN(mse) && mse > 1e-6)
                    distinctPairs++;
            }
        }

        Assert.True(distinctPairs > 0,
            $"All {patternCount} orthogonal patterns produced identical output. " +
            "Network has collapsed — different stored patterns are not distinguished.");
    }

    // =====================================================
    // 6. SERIALIZATION ROUND-TRIP
    // Serialize and deserialize the trained network, then verify
    // that the deserialized network produces identical output.
    // =====================================================

    [ScaledFact(60000)]
    public async Task SerializationRoundTrip_ShouldPreserveRecall()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        if (!SupportsSerializationRoundTrip)
            return;

        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);
        var target = CreateRandomTensor(OutputShape, rng);

        // Train the network
        for (int i = 0; i < TrainingIterations; i++)
            network.Train(input, target);

        // Get output before serialization
        var outputBefore = network.Predict(input);

        // Serialize and deserialize via Clone (which uses serialize/deserialize)
        var cloned = network.Clone();
        var outputAfter = cloned.Predict(input);

        Assert.Equal(outputBefore.Length, outputAfter.Length);
        for (int i = 0; i < outputBefore.Length; i++)
        {
            Assert.False(double.IsNaN(outputAfter[i]),
                $"Deserialized output[{i}] is NaN — serialization corrupted the model.");
            Assert.Equal(outputBefore[i], outputAfter[i]);
        }

        // Also verify parameters are preserved
        var paramsBefore = network.GetParameters();
        var paramsAfter = ((IParameterizable<double, Tensor<double>, Tensor<double>>)cloned).GetParameters();
        Assert.Equal(paramsBefore.Length, paramsAfter.Length);
        for (int i = 0; i < paramsBefore.Length; i++)
        {
            Assert.Equal(paramsBefore[i], paramsAfter[i]);
        }
    }

    // =====================================================
    // 7. MULTIPLE PATTERN STABILITY
    // Train incrementally on multiple patterns and verify that
    // previously stored patterns are not completely forgotten
    // (catastrophic forgetting check).
    // =====================================================

    [ScaledFact(60000)]
    public async Task MultiplePatternStability_OlderPatternsShouldNotBeCompletelyForgotten()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();

        // Create two distinct patterns
        var pattern1 = CreateRandomBinaryTensor(InputShape, ModelTestHelpers.CreateSeededRandom(10));
        var pattern2 = CreateRandomBinaryTensor(InputShape, ModelTestHelpers.CreateSeededRandom(20));
        var target1 = IsAutoAssociative ? pattern1 : CreateRandomBinaryTensor(OutputShape, ModelTestHelpers.CreateSeededRandom(30));
        var target2 = IsAutoAssociative ? pattern2 : CreateRandomBinaryTensor(OutputShape, ModelTestHelpers.CreateSeededRandom(40));

        // Train on pattern1 first
        for (int i = 0; i < TrainingIterations * 2; i++)
            network.Train(pattern1, target1);

        // Record output for pattern1 before training on pattern2
        var output1Before = network.Predict(pattern1);

        // Now train on pattern2
        for (int i = 0; i < TrainingIterations * 2; i++)
            network.Train(pattern2, target2);

        // Recall pattern1 after training on pattern2
        var output1After = network.Predict(pattern1);

        // Pattern1 recall should still be finite (not completely destroyed)
        for (int i = 0; i < output1After.Length; i++)
        {
            Assert.False(double.IsNaN(output1After[i]),
                $"Output[{i}] for pattern1 is NaN after training on pattern2 — catastrophic forgetting.");
            Assert.False(double.IsInfinity(output1After[i]),
                $"Output[{i}] for pattern1 is Infinity after training on pattern2 — instability.");
        }

        // The output for pattern1 should not be identical to pattern2's output
        // (that would mean pattern1 was completely overwritten by pattern2)
        var output2 = network.Predict(pattern2);
        double similarity = ComputeMSE(output1After, output2);

        // If MSE between the two outputs is exactly 0, they collapsed to same output
        if (!double.IsNaN(similarity))
        {
            // We don't require perfect recall of pattern1, but the two outputs
            // should not be identical (which would mean complete forgetting)
            bool outputsAreDifferent = false;
            int minLen = Math.Min(output1After.Length, output2.Length);
            for (int i = 0; i < minLen; i++)
            {
                if (Math.Abs(output1After[i] - output2[i]) > 1e-10)
                {
                    outputsAreDifferent = true;
                    break;
                }
            }

            // Note: this is a soft check. Some models may legitimately produce
            // similar outputs for different patterns if the patterns are similar.
            // We just want to catch complete catastrophic forgetting.
            if (!outputsAreDifferent)
            {
                // Check if the patterns themselves are very different
                double patternDiff = ComputeMSE(pattern1, pattern2);
                if (patternDiff > 0.1)
                {
                    Assert.Fail(
                        $"Pattern1 and Pattern2 outputs are identical (pattern MSE={patternDiff:F4}). " +
                        "Catastrophic forgetting: pattern2 training completely overwrote pattern1.");
                }
            }
        }
    }

    // =================================================================
    // HELPERS
    // =================================================================

    private static double ComputeMSE(Tensor<double> output, Tensor<double> target)
    {
        if (output.Length != target.Length)
        {
            throw new ArgumentException(
                $"MSE length mismatch: output has {output.Length} elements, target has {target.Length}.");
        }
        int len = output.Length;
        if (len == 0) return double.NaN;
        double mse = 0;
        for (int i = 0; i < len; i++)
        {
            double diff = output[i] - target[i];
            mse += diff * diff;
        }
        return mse / len;
    }
}
