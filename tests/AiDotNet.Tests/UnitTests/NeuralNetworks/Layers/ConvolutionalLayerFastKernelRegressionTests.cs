using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

public class ConvolutionalLayerFastKernelRegressionTests
{
    [Fact(Timeout = 120000)]
    public async Task ExactInference_ThreeByThreeElu_PromotesFastKernelAndReplaysBitwise()
    {
        await Task.Yield();

        var input = CreateInput([1, 3, 8, 8]);
        var layer = CreateInitializedLayer(input, inputDepth: 3, outputDepth: 4);
        layer.SetTrainingMode(false);

        var first = layer.Forward(input);
        var firstSnapshot = first.AsSpan().ToArray();

        AssertOptimizedRouteMatch(layer, input, expected: true,
            "AiDotNet.Tensors 0.129.7 must make the exact and optimized convolution routes " +
            "bitwise-equal; a slow reference fallback only hides the PatchGAN regression.");
        for (int replay = 0; replay < 32; replay++)
            Assert.Equal(firstSnapshot, layer.Forward(input).AsSpan().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ExactInference_AlternatingBatchShapes_KeepBothVerdictsAndReplayBitwise()
    {
        // The route verdict is kept per input shape. A cache of one shape would pass the single-shape tests while
        // verifying again (or serving the other shape's verdict) every time the batch size alternates.
        await Task.Yield();

        var one = CreateInput([1, 3, 8, 8]);
        var two = CreateInput([2, 3, 8, 8]);
        var layer = CreateInitializedLayer(one, inputDepth: 3, outputDepth: 4);
        layer.SetTrainingMode(false);

        var oneSnapshot = layer.Forward(one).AsSpan().ToArray();
        var twoSnapshot = layer.Forward(two).AsSpan().ToArray();
        AssertOptimizedRouteMatch(layer, one, expected: true, "The batch-1 verdict must survive a batch-2 forward.");
        AssertOptimizedRouteMatch(layer, two, expected: true, "The batch-2 verdict must be recorded as well.");

        for (int replay = 0; replay < 8; replay++)
        {
            Assert.Equal(oneSnapshot, layer.Forward(one).AsSpan().ToArray());
            Assert.Equal(twoSnapshot, layer.Forward(two).AsSpan().ToArray());
        }

        AssertOptimizedRouteMatch(layer, one, expected: true, "Alternating shapes must not drop the batch-1 verdict.");
        AssertOptimizedRouteMatch(layer, two, expected: true, "Alternating shapes must not drop the batch-2 verdict.");
    }

    [Fact(Timeout = 120000)]
    public async Task ExactInference_ThreeByThreeRelu_PromotesFastKernelAndReplaysBitwise()
    {
        await Task.Yield();

        var input = CreateInput([1, 3, 8, 8]);
        var layer = CreateInitializedLayer(
            input,
            inputDepth: 3,
            outputDepth: 4,
            activationFunction: new ReLUActivation<float>());
        layer.SetTrainingMode(false);

        var first = layer.Forward(input);
        var firstSnapshot = first.AsSpan().ToArray();

        AssertOptimizedRouteMatch(layer, input, expected: true,
            "The fused ReLU route must be bitwise-equal on every platform after the Tensors " +
            "upgrade; retaining the old Windows fallback would preserve a performance regression.");
        for (int replay = 0; replay < 32; replay++)
            Assert.Equal(firstSnapshot, layer.Forward(input).AsSpan().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task TapeTraining_ThreeByThreeElu_KernelAndBiasGradientsMatchFiniteDifferences()
    {
        await Task.Yield();

        var input = CreateInput([1, 1, 5, 5]);
        var layer = CreateInitializedLayer(input, inputDepth: 1, outputDepth: 1);
        layer.SetTrainingMode(true);
        var parameters = layer.GetTrainableParameters();
        Assert.Equal(2, parameters.Count);

        IReadOnlyDictionary<Tensor<float>, Tensor<float>> gradients;
        using (var tape = new GradientTape<float>())
        {
            var objective = SquaredLoss(layer.Forward(input));
            gradients = tape.ComputeGradients(objective, parameters);
        }

        AssertFiniteDifferenceGradient(layer, input, parameters[0], gradients, index: 4);
        AssertFiniteDifferenceGradient(layer, input, parameters[1], gradients, index: 0);
    }

    [Fact(Timeout = 120000)]
    public async Task CompiledTraining_ThreeByThreeElu_MatchesEagerAcrossTraceAndReplay()
    {
        await Task.Yield();

        var originalOptions = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            CompiledTapeTrainingStep<float>.Invalidate();

            var input = CreateInput([1, 1, 5, 5]);
            var target = new Tensor<float>([1, 1, 5, 5]);
            var eagerLayer = CreateInitializedLayer(input, inputDepth: 1, outputDepth: 1);
            var compiledLayer = CreateInitializedLayer(input, inputDepth: 1, outputDepth: 1);
            CopyParameters(eagerLayer, compiledLayer);
            eagerLayer.SetTrainingMode(true);
            compiledLayer.SetTrainingMode(true);

            IReadOnlyList<ITrainableLayer<float>> eagerLayers = [eagerLayer];
            IReadOnlyList<ITrainableLayer<float>> compiledLayers = [compiledLayer];
            Func<Tensor<float>, Tensor<float>, Tensor<float>> loss =
                (prediction, expected) => SquaredLoss(AiDotNetEngine.Current.TensorSubtract(prediction, expected));

            for (int step = 0; step < 2; step++)
            {
                float eagerLoss = TapeTrainingStep<float>.Step(
                    eagerLayers, input, target, 0.002f, eagerLayer.Forward, loss);
                float compiledLoss = CompiledSgdStep(
                    compiledLayers, input, target, 0.002f, compiledLayer.Forward, loss);

                Assert.InRange(Math.Abs(eagerLoss - compiledLoss), 0f, 2e-5f);
                AssertParametersClose(eagerLayer, compiledLayer, tolerance: 2e-5f);
            }

            AssertCompiledTrainingPlanCached();
        }
        finally
        {
            CompiledTapeTrainingStep<float>.Invalidate();
            TensorCodecOptions.SetCurrent(originalOptions);
        }
    }

    // One compiled plain SGD step, as a model's own training runs it.
    private static float CompiledSgdStep(IReadOnlyList<ITrainableLayer<float>> layers, Tensor<float> input,
        Tensor<float> target, float learningRate, Func<Tensor<float>, Tensor<float>> forward,
        Func<Tensor<float>, Tensor<float>, Tensor<float>> loss)
    {
        var options = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = true });
            Assert.True(CompiledTapeTrainingStep<float>.TryStepWithFusedOptimizer(
                layers, input, target, forward, loss, AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD,
                learningRate, beta1: 0.0, beta2: 0.0, epsilon: 1e-8, weightDecay: 0.0, out float value),
                $"the compiled step declined: {CompiledTapeTrainingStep<float>.GetLastFallbackException()}");
            return value;
        }
        finally
        {
            TensorCodecOptions.SetCurrent(options);
        }
    }

    private static ConvolutionalLayer<float> CreateInitializedLayer(
        Tensor<float> input,
        int inputDepth,
        int outputDepth,
        IActivationFunction<float>? activationFunction = null)
    {
        var layer = ConvolutionalLayer<float>.WithInputDepth(
            inputDepth,
            outputDepth,
            kernelSize: 3,
            stride: 1,
            padding: 1,
            activationFunction: activationFunction ?? new ELUActivation<float>());
        layer.SetTrainingMode(false);
        _ = layer.Forward(input);

        var parameters = layer.GetTrainableParameters();
        Assert.Equal(2, parameters.Count);
        for (int parameterIndex = 0; parameterIndex < parameters.Count; parameterIndex++)
        {
            var parameter = parameters[parameterIndex];
            for (int i = 0; i < parameter.Length; i++)
                parameter[i] = (float)(((i + parameterIndex * 3) % 11) - 5) * 0.025f;
        }

        return layer;
    }

    private static void AssertOptimizedRouteMatch(
        ConvolutionalLayer<float> layer,
        Tensor<float> input,
        bool expected,
        string message)
    {
        bool actual = layer.OptimizedRouteMatchesReference(input);
        Assert.True(actual == expected, $"{message} Expected match={expected}, actual={actual}.");
    }

    private static Tensor<float> CreateInput(int[] shape)
    {
        var input = new Tensor<float>(shape);
        for (int i = 0; i < input.Length; i++)
            input[i] = (float)(0.35 * Math.Sin(i * 0.19) - 0.2 * Math.Cos(i * 0.07));
        return input;
    }

    private static Tensor<float> SquaredLoss(Tensor<float> value)
    {
        var squared = AiDotNetEngine.Current.TensorMultiply(value, value);
        return AiDotNetEngine.Current.ReduceSum(squared, null);
    }

    private static void AssertFiniteDifferenceGradient(
        ConvolutionalLayer<float> layer,
        Tensor<float> input,
        Tensor<float> parameter,
        IReadOnlyDictionary<Tensor<float>, Tensor<float>> gradients,
        int index)
    {
        Assert.True(gradients.TryGetValue(parameter, out var analytical),
            "The optimized convolution must remain connected to every trainable parameter.");
        Assert.All(analytical.AsSpan().ToArray(), value =>
            Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));

        const float epsilon = 1e-3f;
        float original = parameter[index];
        parameter[index] = original + epsilon;
        float plus = SquaredLoss(layer.Forward(input))[0];
        parameter[index] = original - epsilon;
        float minus = SquaredLoss(layer.Forward(input))[0];
        parameter[index] = original;

        double numerical = (plus - minus) / (2.0 * epsilon);
        double expected = analytical[index];
        double relativeError = Math.Abs(expected - numerical) /
            Math.Max(1e-3, Math.Abs(expected) + Math.Abs(numerical));
        Assert.True(relativeError < 0.03,
            $"Gradient differs at parameter index {index}: analytical={expected:E6}, " +
            $"numerical={numerical:E6}, relative error={relativeError:F4}.");
    }

    private static void CopyParameters(
        ConvolutionalLayer<float> source,
        ConvolutionalLayer<float> destination)
    {
        var sourceParameters = source.GetTrainableParameters();
        var destinationParameters = destination.GetTrainableParameters();
        Assert.Equal(sourceParameters.Count, destinationParameters.Count);
        for (int i = 0; i < sourceParameters.Count; i++)
            sourceParameters[i].AsSpan().CopyTo(destinationParameters[i].Data.Span);
    }

    private static void AssertCompiledTrainingPlanCached()
    {
        const System.Reflection.BindingFlags flags =
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic;
        // The plan cache of the model this thread last stepped (training state is kept per model).
        var cacheField = typeof(CompiledTapeTrainingStep<float>).GetProperty("_cache", flags);
        Assert.NotNull(cacheField);
        var cache = cacheField.GetValue(null);
        Assert.NotNull(cache);

        var plansField = cache.GetType().GetField(
            "_trainingPlans",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(plansField);
        var plans = plansField.GetValue(cache);
        Assert.NotNull(plans);
        // PrecisionCache (Tensors 0.155.0) keeps Count internal; the earlier Dictionary exposed it publicly.
        var countProperty = plans.GetType().GetProperty(
            "Count",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(countProperty);
        Assert.True((int)(countProperty.GetValue(plans) ?? throw new InvalidOperationException("countProperty.GetValue(plans) is null where it is required.")) > 0,
            "Compiled training must cache a real graph plan; eager fallback does not prove graph replay.");
    }

    private static void AssertParametersClose(
        ConvolutionalLayer<float> expected,
        ConvolutionalLayer<float> actual,
        float tolerance)
    {
        var expectedParameters = expected.GetTrainableParameters();
        var actualParameters = actual.GetTrainableParameters();
        Assert.Equal(expectedParameters.Count, actualParameters.Count);
        for (int parameterIndex = 0; parameterIndex < expectedParameters.Count; parameterIndex++)
        {
            for (int i = 0; i < expectedParameters[parameterIndex].Length; i++)
            {
                Assert.InRange(
                    Math.Abs(expectedParameters[parameterIndex][i] - actualParameters[parameterIndex][i]),
                    0f,
                    tolerance);
            }
        }
    }
}
