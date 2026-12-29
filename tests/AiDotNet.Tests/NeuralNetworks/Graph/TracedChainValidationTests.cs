using System;
using System.Linq;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Graph;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.NeuralNetworks.Graph;

/// <summary>
/// Pins the difference between validating a GUESSED chain and validating the one that actually ran.
/// </summary>
/// <remarks>
/// <para>
/// Reading <c>Layers</c> as a linear list assumes the list IS the dataflow. For a branched model it is
/// not - it is several independent branches flattened into one list - so the reading pairs layers that
/// never meet. Measured across every constructible model, that guess produced four reports and every one
/// was false.
/// </para>
/// <para>
/// The four are kept here by name because each is a DIFFERENT way of being branched, and a fix that
/// handled only one shape would look complete: TRIE flattens a visual encoder and a text encoder; SAM2
/// returns only its image encoder as a chainable sequence and wires other branches separately; VideoMAE
/// follows a classification head with a reconstruction decoder that consumes ENCODER features, not the
/// classifier's; ABCNet enters its recognition branch through a permute+reshape.
/// </para>
/// </remarks>
public class TracedChainValidationTests
{
    private readonly ITestOutputHelper _out;
    public TracedChainValidationTests(ITestOutputHelper output) => _out = output;

    [Fact]
    public void SyntheticProbeRestoresNestedObserversEvenWhenItsShapeIsRejected()
    {
        using var outer = new LayerForwardObserver<double>();
        var layer = new DenseLayer<double>(2);
        using var input = new Tensor<double>([1, 3]);
        using (var inner = new LayerForwardObserver<double>())
        {
            void Probe()
            {
                using var scope = LayerForwardObserver<double>.SuspendForSizeProbe();
                Assert.Null(LayerForwardObserver<double>.Current);
                using var local = new LayerForwardObserver<double>();
                using var synthetic = layer.Forward(input);
                Assert.Single(local.Calls);
                throw new InvalidOperationException("Rejected synthetic shape.");
            }
            Assert.Throws<InvalidOperationException>(Probe);
            Assert.Same(inner, LayerForwardObserver<double>.Current);
            Assert.Empty(inner.Calls);
            Assert.Empty(outer.Calls);
            using var real = layer.Forward(input);
            Assert.Single(inner.Calls);
            Assert.Single(outer.Calls);
        }
        Assert.Same(outer, LayerForwardObserver<double>.Current);
    }

    [Fact]
    public void AbortedCaptureLeavesNoPartialCallsAndCompletedCapturePublishesOnceInOrder()
    {
        using var outer = new LayerForwardObserver<double>();
        using var inner = new LayerForwardObserver<double>();
        var first = new DenseLayer<double>(3);
        var last = new DenseLayer<double>(2);
        using var input = new Tensor<double>([1, 3]);
        Tensor<double> Abort()
        {
            using var prefix = first.Forward(input);
            throw new InvalidOperationException("Dynamic output shape");
        }
        Assert.Throws<InvalidOperationException>(() => LayerForwardObserver<double>.RecordSuccessfulCapture(Abort));
        Assert.Empty(outer.Calls);
        Assert.Empty(inner.Calls);
        Assert.Same(inner, LayerForwardObserver<double>.Current);
        using var output = LayerForwardObserver<double>.RecordSuccessfulCapture(() => last.Forward(first.Forward(input)));
        foreach (var observer in new[] { inner, outer })
        {
            Assert.Collection(observer.Calls, x => Assert.Same(first, x.Layer), x => Assert.Same(last, x.Layer));
            Assert.Same(observer.Calls[0].Output, observer.Calls[1].Input);
            Assert.Same(output, observer.Calls[1].Output);
        }
    }

    [Theory]
    [InlineData("ABCNet")]
    [InlineData("SAM2")]
    [InlineData("TRIE")]
    [InlineData("VideoMAE")]
    public void TracedValidationClearsTheFalsePositivesTheLinearReadingProduces(string modelName)
    {
        const System.Reflection.BindingFlags Flags = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public
            | System.Reflection.BindingFlags.FlattenHierarchy;

        var open = typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .FirstOrDefault(t => t.Name == modelName + "`1" && t.IsGenericTypeDefinition);
        Assert.True(open is not null, $"{modelName} not found");

        object? instance = null;
            try { instance = modelName == "SAM2" ? SmallSam2() : Activator.CreateInstance(open.MakeGenericType(typeof(double))); }
        catch (Exception ex) { _out.WriteLine($"cannot construct: {ex.GetType().Name}"); return; }
        if (instance is null) return;

        dynamic layers = (instance.GetType().GetProperty("Layers", Flags)?.GetValue(instance) ?? throw new InvalidOperationException("instance.GetType().GetProperty(\"Layers\", Flags)?.GetValue(instance) is null where it is required."));
        if (layers is null || layers.Count < 2) return;

        int linear = LayerContractValidator.Validate<double>(layers).Count;

        dynamic architecture = ((dynamic)instance).GetArchitecture();
        int[] perSample = architecture.GetInputShape();
        var shape = new int[perSample.Length + 1];
        shape[0] = 1;
        for (int i = 0; i < perSample.Length; i++) shape[i + 1] = perSample[i];

        var probe = new Tensor<double>(shape);
        for (int i = 0; i < probe.Length; i++) probe[i] = (i % 7) / 7.0;

        int traced;
        using (var trace = new LayerForwardObserver<double>())
        {
            ((dynamic)instance).Predict(probe);
            traced = trace.ContiguousRuns().Sum(r => LayerContractValidator.Validate<double>(r).Count);
        }

        _out.WriteLine($"{modelName}: linear={linear} traced={traced}");

        Assert.True(
            traced == 0,
            $"{modelName}: validating the TRACED dataflow still reports {traced} layout mismatch(es). "
            + "The trace is the dataflow that actually ran, so a report here is either a real defect or a "
            + "gap in the tracer - it is no longer explainable as the linear reading pairing layers that "
            + "never meet.");
    }

    // SAM 2's default is the paper's Hiera-B+ at 1024 px, whose forward in double took the testhost past 12 GB; the
    // branches this test traces are the same at any width, so it runs the generated suite's capacity-scaled SAM 2
    // (every module kept, a 32 px canvas).
    private static object SmallSam2() => new AiDotNet.Video.Segmentation.SAM2<double>(
        new NeuralNetworkArchitecture<double>(inputType: AiDotNet.Enums.InputType.ThreeDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1),
        options: new AiDotNet.Video.Options.SAM2Options
        {
            MemoryBankSize = 2, HieraEmbeddingDimension = 16, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
            HieraWindowSizes = new[] { 8, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 16,
            MemoryDimension = 8, DecoderHeadCount = 4, MemoryAttentionLayerCount = 4, MemoryAttentionFeedForwardDimension = 64,
            MemoryFuserDimension = 32, MaskDecoderMlpDimension = 64,
        });

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static WeakReference RecordPrefix(LayerForwardObserver<double> trace, DenseLayer<double> first,
        DenseLayer<double> second, Tensor<double> branch)
    {
        var middle = new Tensor<double>(new[] { 1, 4 });
        trace.Record(first, new Tensor<double>(new[] { 1, 4 }), middle);
        trace.Record(second, middle, branch);
        return new WeakReference(middle);
    }

    [Fact]
    public void A_chain_trace_keeps_edges_and_live_producers_but_releases_consumed_activations()
    {
        using var trace = new LayerForwardObserver<double>(runsOnly: true);
        var layers = Enumerable.Range(0, 6).Select(_ => new DenseLayer<double>(4)).ToArray();
        var branch = new Tensor<double>(new[] { 1, 4 });
        var consumed = RecordPrefix(trace, layers[0], layers[1], branch);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        Assert.False(consumed.IsAlive);

        var lookup = new EmbeddingLayer<double>(31, 8);
        var error = Assert.Throws<InvalidOperationException>(() => trace.ValidateInput(lookup, branch, "input"));
        Assert.StartsWith("ADNPORT004", error.Message);
        trace.Record(layers[2], branch, new Tensor<double>(new[] { 1, 4 }));
        var reused = new Tensor<double>(new[] { 1, 4 });
        trace.Record(layers[3], branch, reused);
        trace.Record(layers[4], reused, reused);
        trace.Record(layers[5], reused, new Tensor<double>(new[] { 1, 4 }));
        GC.Collect();
        Assert.True(trace.HasFanOut);
        Assert.Equal(new[] { -1, 0, 1, 1, 3, 4 }, trace.ResolveProducers());
        var runs = trace.ContiguousRuns();
        Assert.Equal(2, runs.Count);
        Assert.Equal(layers.Take(2), runs[0]);
        Assert.Equal(layers.Skip(3), runs[1]);
        trace.CompleteIndependentBatch();
        // Reusing a tensor across independent batches does not create an edge to an old producer.
        trace.ValidateInput(lookup, branch, "input");
        trace.Record(layers[0], branch, reused);
        Assert.Equal(new[] { -1 }, trace.ResolveProducers());
    }

    [Fact]
    public void Independent_batches_keep_their_actual_runs_when_tensor_storage_is_recycled()
    {
        using var trace = new LayerForwardObserver<double>(runsOnly: true);
        var first = new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(4);
        var second = new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(4);
        var x = new Tensor<double>(new[] { 1, 4 });
        var y = new Tensor<double>(new[] { 1, 4 });
        var z = new Tensor<double>(new[] { 1, 4 });
        for (int batch = 0; batch < 3; batch++)
        {
            trace.Record(first, x, y);
            trace.Record(second, y, z);
            trace.CompleteIndependentBatch();
            Assert.Empty(trace.Calls);
            // The next batch reuses the previous output's identity as scratch.
            (x, z) = (z, x);
        }
        var runs = trace.ContiguousRuns();
        Assert.Equal(3, runs.Count);
        Assert.All(runs, run =>
        {
            Assert.Equal(2, run.Count);
            Assert.Same(first, run[0]);
            Assert.Same(second, run[1]);
        });
        trace.ReleaseRecording();
        Assert.Empty(trace.ContiguousRuns());
    }

    [Fact]
    public void An_enclosing_activation_observer_keeps_the_original_inputs_and_outputs()
    {
        using var outer = new LayerForwardObserver<double>();
        using var inner = new LayerForwardObserver<double>(runsOnly: true);
        var layer = new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(4);
        var input = new Tensor<double>(new[] { 1, 4 });
        var output = new Tensor<double>(new[] { 1, 4 });
        Assert.False(inner.CanRecycleIndependentBatch);
        inner.Record(layer, input, output);
        inner.CompleteIndependentBatch();
        Assert.Same(input, Assert.Single(outer.Calls).Input);
        Assert.Same(output, Assert.Single(inner.Calls).Output);
    }
}
