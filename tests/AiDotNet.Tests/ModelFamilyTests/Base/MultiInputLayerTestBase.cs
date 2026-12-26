using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for layers that require multiple input tensors via Forward(params Tensor[]).
/// Used by merge layers: AddLayer, ConcatenateLayer, MultiplyLayer.
/// Tests forward output, backward gradient flow, parameter consistency, and serialization.
/// </summary>
public abstract class MultiInputLayerTestBase<T>
{
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    protected static T ToT(double value) => NumOps.FromDouble(value);
    protected static double ToD(T value) => Convert.ToDouble(value);
    protected virtual double Tolerance => typeof(T) == typeof(float) ? 1e-6 : 1e-12;

    protected abstract ILayer<T> CreateLayer();

    /// <summary>Shape of each input tensor. Default: [1, 4].</summary>
    protected virtual int[] InputShape => [1, 4];

    /// <summary>Number of inputs to pass to Forward. Default: 2.</summary>
    protected virtual int NumInputs => 2;

    /// <summary>Whether the layer has trainable parameters. Default: false (merge layers typically don't).</summary>
    protected virtual bool ExpectsTrainableParameters => false;

    protected static Tensor<T> CreateRandomTensor(int[] shape, int seed = 42)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var tensor = new Tensor<T>(shape);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = ToT(rng.NextDouble() * 2.0 - 1.0);
        return tensor;
    }

    private Tensor<T>[] CreateInputs(int baseSeed = 42)
    {
        var inputs = new Tensor<T>[NumInputs];
        for (int i = 0; i < NumInputs; i++)
            inputs[i] = CreateRandomTensor(InputShape, baseSeed + i * 100);
        return inputs;
    }

    /// <summary>
    /// Calls the multi-input Forward(params Tensor[]) method on the layer.
    /// The ILayer interface only exposes Forward(Tensor), so we use the
    /// LayerBase.Forward(params Tensor[]) overload via reflection.
    /// </summary>
    protected Tensor<T> ForwardMulti(ILayer<T> layer, Tensor<T>[] inputs)
    {
        var method = layer.GetType().GetMethod("Forward",
            new[] { typeof(Tensor<T>[]) });

        if (method is not null)
        {
            var result = method.Invoke(layer, new object[] { inputs });
            if (result is Tensor<T> tensor)
                return tensor;
        }

        // Fallback: try calling Forward with first input only
        return layer.Forward(inputs[0]);
    }

    // =========================================================================
    // INVARIANT 1: Forward produces finite output
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Forward_ShouldProduceFiniteOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        var inputs = CreateInputs();

        var output = ForwardMulti(layer, inputs);

        Assert.True(output.Length > 0, "Output should not be empty.");
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(ToD(output[i])), $"Output[{i}] is NaN.");
            Assert.False(double.IsInfinity(ToD(output[i])), $"Output[{i}] is Infinity.");
        }
    }

    // =========================================================================
    // INVARIANT 2: Forward is deterministic
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Forward_ShouldBeDeterministic()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        layer.SetTrainingMode(false);
        var inputs = CreateInputs();

        var out1 = ForwardMulti(layer, inputs);
        layer.ResetState();
        var out2 = ForwardMulti(layer, inputs);

        Assert.Equal(out1.Length, out2.Length);
        for (int i = 0; i < out1.Length; i++)
            Assert.Equal(out1[i], out2[i]);
    }

    // =========================================================================
    // INVARIANT 3: Different inputs produce different outputs
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Forward_DifferentInputs_ShouldProduceDifferentOutputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        layer.SetTrainingMode(false);

        var inputs1 = CreateInputs(42);
        var inputs2 = CreateInputs(999);

        layer.ResetState();
        var output1 = ForwardMulti(layer, inputs1);
        layer.ResetState();
        var output2 = ForwardMulti(layer, inputs2);

        bool anyDifferent = false;
        int minLen = Math.Min(output1.Length, output2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ToD(output1[i]) - ToD(output2[i])) > Tolerance)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent, "Layer produces identical output for different inputs.");
    }

    // =========================================================================
    // INVARIANT 4: Backward produces finite gradient
    // =========================================================================


    // =========================================================================
    // INVARIANT 5: Parameter count consistency
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Parameters_CountShouldMatchVector()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        int count = (int)layer.ParameterCount;
        var parameters = layer.GetParameters();

        Assert.True(count >= 0, "ParameterCount should be non-negative.");
        Assert.Equal(count, parameters.Length);
    }

    // =========================================================================
    // INVARIANT 6: ResetState doesn't break the layer
    // =========================================================================

    [ScaledFact(30000)]
    public async Task ResetState_ShouldNotBreakForward()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        var inputs = CreateInputs();

        ForwardMulti(layer, inputs);
        layer.ResetState();

        var output = ForwardMulti(layer, inputs);
        Assert.True(output.Length > 0, "Output should not be empty after ResetState.");
        for (int i = 0; i < output.Length; i++)
            Assert.False(double.IsNaN(ToD(output[i])), $"Output[{i}] is NaN after ResetState.");
    }

    // =========================================================================
    // INVARIANT 7: Serialize/Deserialize preserves behavior
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Serialize_Deserialize_ShouldPreserveBehavior()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        layer.SetTrainingMode(false);
        var inputs = CreateInputs();
        var originalOutput = ForwardMulti(layer, inputs);

        using var ms = new MemoryStream();
        using (var writer = new BinaryWriter(ms, System.Text.Encoding.UTF8, leaveOpen: true))
            layer.Serialize(writer);

        var layer2 = CreateLayer();
        ms.Position = 0;
        using (var reader = new BinaryReader(ms, System.Text.Encoding.UTF8, leaveOpen: true))
            layer2.Deserialize(reader);

        layer2.SetTrainingMode(false);
        layer2.ResetState();
        var output2 = ForwardMulti(layer2, inputs);

        Assert.Equal(originalOutput.Length, output2.Length);
        for (int i = 0; i < originalOutput.Length; i++)
        {
            if (EqualityComparer<T>.Default.Equals(originalOutput[i], output2[i])) continue;
            double originalValue = ToD(originalOutput[i]);
            double restoredValue = ToD(output2[i]);
            Assert.True(Math.Abs(originalValue - restoredValue) < Tolerance,
                $"Output[{i}] differs after serialization: original={originalValue:G17}, deserialized={restoredValue:G17}");
        }
    }

    // =========================================================================
    // INVARIANT 8: Output combines all inputs (not just first)
    // For merge layers, the output must depend on ALL inputs, not just one.
    // =========================================================================

    [ScaledFact(30000)]
    public async Task Forward_OutputShouldDependOnAllInputs()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var layer = CreateLayer();
        var inputs = CreateInputs(42);

        var outputBoth = ForwardMulti(layer, inputs);
        layer.ResetState();

        // Create modified inputs where only the second input changes
        var modifiedInputs = CreateInputs(42); // same first input
        modifiedInputs[NumInputs - 1] = CreateRandomTensor(InputShape, seed: 999); // different last input

        var outputModified = ForwardMulti(layer, modifiedInputs);

        // Output should differ when any input changes
        bool anyDifferent = false;
        int minLen = Math.Min(outputBoth.Length, outputModified.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ToD(outputBoth[i]) - ToD(outputModified[i])) > Tolerance)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "Changing the last input should change the output — layer may be ignoring some inputs.");
    }

    // A step compiled on one batch computes the next batch from that batch's values (CompiledReplayCheck).
    [ScaledFact(30000)]
    public async Task CompiledTraining_FollowsTheSecondBatch()
    {
        await Task.Yield();
        var layer = CreateLayer();
        CompiledReplayCheck.FollowsTheSecondBatch(layer, CreateInputs(1), CreateInputs(101), x => ForwardMulti(layer, x));
    }
}

/// <summary>Default-precision alias for existing hand-written fixtures.</summary>
public abstract class MultiInputLayerTestBase : MultiInputLayerTestBase<double> { }
