using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>
/// TEMPORARY diagnostic for TransUNet's NonDeterministic option-probe verdict: the first control build of every option
/// test fingerprints differently from the second, while later untrained builds agree. This mirrors the option test's
/// sequence (an unseeded fixture build, the seeded source build, then two seeded clone-plan rebuilds that are observed
/// and trained) and logs, for each step, the output and parameter fingerprints, the layers that differ from a reference
/// build, and the thread's initialization-seed state. It only logs; remove it once read.
/// </summary>
public class SegmentationTransUNetDiagnosticTests
{
    private const int Seed = 1337;
    private readonly ITestOutputHelper _output;

    public SegmentationTransUNetDiagnosticTests(ITestOutputHelper output) => _output = output;

    private void Log(string line)
    {
        _output.WriteLine(line);
        Console.WriteLine("[TransUNetDiag] " + line);
    }

    // The generated fixture's constructor (TestScaffoldGenerator, ClassName == "TransUNet").
    private static TransUNet<double> Create() => new(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4),
        options: new TransUNetOptions { NumClasses = 4, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });

    // OptionSensitivityHarness.Seeded.
    private static TResult Seeded<TResult>(Func<TResult> build)
    {
        int? previousFallback = LayerInitializationSeedScope.AmbientFallbackSeed;
        var previousScope = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.AmbientFallbackSeed = Seed;
            LayerInitializationSeedScope.ResetForModelConstruction(Seed);
            return build();
        }
        finally
        {
            LayerInitializationSeedScope.AmbientFallbackSeed = previousFallback;
            LayerInitializationSeedScope.RestoreScope(previousScope);
        }
    }

    // OptionSensitivityHarness.Rebuild without a perturbation: a seeded shell, its options pinned, a seeded clone-plan copy.
    private static TransUNet<double> Rebuild()
    {
        var shell = Seeded(Create);
        try
        {
            if (shell.GetOptions() is TransUNetOptions held && held.Seed is null) held.Seed = Seed;
            return Seeded(() => (TransUNet<double>)CloneEngine.CopyConfiguration(shell));
        }
        finally
        {
            shell.Dispose();
        }
    }

    private static long Hash(IEnumerable<double> values)
    {
        unchecked
        {
            long h = (long)14695981039346656037UL;
            foreach (var v in values) h = (h ^ BitConverter.DoubleToInt64Bits(v)) * 1099511628211L;
            return h;
        }
    }

    private sealed record Observation(long Output, long Parameters, long[] Layers, string[] Names);

    private static Observation Observe(TransUNet<double> model, Tensor<double> input)
    {
        model.SetTrainingMode(false);
        var output = Seeded(() => model.Predict(input));
        var layers = model.Layers.Select(l => Hash(l.GetParameters().ToArray())).ToArray();
        var names = model.Layers.Select((l, i) => $"{i}:{l.GetType().Name}(seed {(l as LayerBase<double>)?.RandomSeed?.ToString() ?? "none"})").ToArray();
        return new Observation(Hash(output.ToArray()), Hash(model.GetParameters().ToArray()), layers, names);
    }

    private string State()
    {
        var position = LayerInitializationSeedScope.Position;
        return $"seedScope gen={position.Generation} drawn={position.SeedsDrawn} sequence={(LayerInitializationSeedScope.CurrentSequence is null ? "null" : "set")} "
            + $"ambient={LayerInitializationSeedScope.AmbientFallbackSeed?.ToString() ?? "null"} "
            + $"deterministic={AiDotNet.Tensors.Engines.AiDotNetEngine.DeterministicMode}";
    }

    private void Report(string step, Observation o, Observation? reference)
    {
        Log($"{step}: output {o.Output} parameters {o.Parameters} | {State()}");
        if (reference is null) return;
        var differing = Enumerable.Range(0, Math.Min(o.Layers.Length, reference.Layers.Length))
            .Where(i => o.Layers[i] != reference.Layers[i]).Select(i => o.Names[i]).ToList();
        Log($"  vs reference: output {(o.Output == reference.Output ? "same" : "DIFFERS")}, parameters "
            + $"{(o.Parameters == reference.Parameters ? "same" : "DIFFER")}, layers differing {differing.Count}/{o.Layers.Length}"
            + (differing.Count > 0 ? ": " + string.Join(", ", differing.Take(20)) : string.Empty));
    }

    private void Train(TransUNet<double> model, Tensor<double> input, Tensor<double> target)
    {
        model.SetTrainingMode(true);
        for (int i = 0; i < 2; i++) Seeded(() => { model.Train(input, target); return 0; });
        model.SetTrainingMode(false);
    }

    [Fact]
    public void Diag_TransUNet_OptionProbeBuildSequence()
    {
        var random = new Random(42);
        var input = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < input.Length; i++) input[i] = random.NextDouble();
        var target = new Tensor<double>(new[] { 1, 32, 32 });
        for (int i = 0; i < target.Length; i++) target[i] = random.Next(4);
        Log("start: " + State());

        // (5) a seeded rebuild with no unseeded build before it in this test.
        Observation reference;
        using (var model = Rebuild()) reference = Observe(model, input);
        Report("(5) rebuild, no shapeProbe", reference, null);

        // (1) the option test's shapeProbe: an unseeded CreateNetwork, its target and control group read from it.
        using (var shapeProbe = Create())
        {
            Report("(1) unseeded shapeProbe", Observe(shapeProbe, input), reference);
        }

        // (4) a seeded rebuild right after the unseeded build.
        using (var model = Rebuild()) Report("(4) rebuild after shapeProbe", Observe(model, input), reference);

        // The harness's seeded source build (options discovery), disposed unobserved.
        Seeded(Create).Dispose();

        // (2) the first control: rebuilt, observed, trained.
        using (var first = Rebuild())
        {
            Report("(2) first control", Observe(first, input), reference);
            Train(first, input, target);
            Report("(2) first control after training", Observe(first, input), null);
        }

        // (3) the second control: rebuilt, observed, trained.
        using (var second = Rebuild())
        {
            Report("(3) second control", Observe(second, input), reference);
            Train(second, input, target);
        }

        // Replays: two fresh rebuilds after the trained controls.
        using (var a = Rebuild()) Report("replay a", Observe(a, input), reference);
        using (var b = Rebuild()) Report("replay b", Observe(b, input), reference);

        // A second unseeded shapeProbe, then a rebuild: does the unseeded build reset what the first control saw?
        using (var shapeProbe = Create()) Observe(shapeProbe, input);
        using (var model = Rebuild()) Report("(4b) rebuild after a second shapeProbe", Observe(model, input), reference);
        Log("end: " + State());
    }
}
