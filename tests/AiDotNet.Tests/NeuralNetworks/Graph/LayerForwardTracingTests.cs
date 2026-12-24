using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Graph;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.NeuralNetworks.Graph;

/// <summary>
/// Proves a model's dataflow can be RECOVERED from one forward pass, with no declaration.
/// </summary>
/// <remarks>
/// <para>
/// The point of tracing is to stop asking models to declare their topology. Chain validation reading
/// <c>Layers</c> as a linear list pairs layers that never meet — measured across every constructible
/// model, that produced four reports and not one was a real defect, all four being branched models whose
/// branches had been flattened into a single list.
/// </para>
/// </remarks>
public class LayerForwardTracingTests
{
    private readonly ITestOutputHelper _out;
    public LayerForwardTracingTests(ITestOutputHelper output) => _out = output;

    private static Tensor<double> Image(int c, int h, int w)
    {
        var t = new Tensor<double>(new[] { c, h, w });
        for (int i = 0; i < t.Length; i++) t[i] = ((i * 23) % 19) / 19.0;
        return t;
    }

    [Fact]
    public void ObserverRecordsNothingWhenNotTracing()
    {
        // The wrapper must be inert by default. A framework that records on every forward in production
        // has bought diagnostics with a permanent tax.
        Assert.Null(LayerForwardObserver<double>.Current);

        var layer = new ConvolutionalLayer<double>(outputDepth: 4, kernelSize: 3, stride: 1, padding: 1);
        layer.Forward(Image(3, 8, 8));

        Assert.Null(LayerForwardObserver<double>.Current);
    }

    [Fact]
    public void TracingRecordsEveryMigratedLayerCall()
    {
        using var trace = new LayerForwardObserver<double>();
        var layer = new ConvolutionalLayer<double>(outputDepth: 4, kernelSize: 3, stride: 1, padding: 1);
        var input = Image(3, 8, 8);

        var output = layer.Forward(input);

        Assert.Single(trace.Calls);
        Assert.Same(layer, trace.Calls[0].Layer);
        Assert.Same(input, trace.Calls[0].Input);
        Assert.Same(output, trace.Calls[0].Output);
    }

    [Fact]
    public void EdgesComeFromTensorIdentity_SoAChainIsRecoveredWithoutBeingDeclared()
    {
        using var trace = new LayerForwardObserver<double>();
        var first = new ConvolutionalLayer<double>(outputDepth: 4, kernelSize: 3, stride: 1, padding: 1);
        var second = new ConvolutionalLayer<double>(outputDepth: 2, kernelSize: 3, stride: 1, padding: 1);

        var mid = first.Forward(Image(3, 8, 8));
        second.Forward(mid);

        var producers = trace.ResolveProducers();

        Assert.Equal(-1, producers[0]);   // came from outside the traced layers
        Assert.Equal(0, producers[1]);    // second consumed first's output
        Assert.False(trace.HasFanOut);
    }

    [Fact]
    public void FanOutIsDetectedWithoutAnyDeclaration()
    {
        // One tensor feeding two layers. A flat list cannot express this; identity makes it obvious.
        using var trace = new LayerForwardObserver<double>();
        var trunk = new ConvolutionalLayer<double>(outputDepth: 8, kernelSize: 3, stride: 1, padding: 1);
        var headA = new ConvolutionalLayer<double>(outputDepth: 1, kernelSize: 1, stride: 1, padding: 0);
        var headB = new ConvolutionalLayer<double>(outputDepth: 3, kernelSize: 1, stride: 1, padding: 0);

        var features = trunk.Forward(Image(3, 8, 8));
        headA.Forward(features);
        headB.Forward(features);

        var producers = trace.ResolveProducers();

        Assert.Equal(0, producers[1]);
        Assert.Equal(0, producers[2]);   // BOTH heads read the trunk, not each other
        Assert.True(trace.HasFanOut);

        // And the runs break at the branch, so no validator pairs headA with headB.
        Assert.DoesNotContain(trace.ContiguousRuns(), run => run.Contains(headA) && run.Contains(headB));
    }

}
