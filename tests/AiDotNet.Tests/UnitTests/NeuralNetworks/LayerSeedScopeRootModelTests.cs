using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Every model that builds layers without deriving from <see cref="NeuralNetworkBase{T}"/> must arm the thread's
/// <see cref="LayerInitializationSeedScope"/> from its own seed before its first layer exists.
/// </summary>
/// <remarks>
/// The scope is thread-static and stays armed after a construction, so a model that never resets it hands its layers
/// seeds from whatever model was built last on the same xUnit worker thread: equal seeds then give run-order-dependent
/// weights (the TabR leave-one-out test failed on CI that way, with a head ReLU dead on every row). NeuralNetworkBase
/// arms the scope in its constructor; any other model has to do it itself.
/// </remarks>
public class LayerSeedScopeRootModelTests
{
    // Public components that build layers but are only ever constructed inside a model whose constructor has already
    // armed the scope from that model's seed. Each entry names the owners; a component that gains a standalone use
    // must arm the scope itself instead of staying here.
    private static readonly Dictionary<string, string> ComponentsBuiltInsideArmedModels = new()
    {
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv8Neck`1"] = "YOLOv8, YOLOv10 (ObjectDetectorBase)",
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv9Neck`1"] = "YOLOv9 (ObjectDetectorBase)",
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv11Neck`1"] = "YOLOv11 (ObjectDetectorBase)",
        ["AiDotNet.Diffusion.Control.ControlNetEncoder`1"] = "the ControlNet diffusion models (DiffusionModelBase)",
        ["AiDotNet.Diffusion.Control.ImageEncoder`1"] = "IPAdapterModel, Zero123Model (DiffusionModelBase)",
        ["AiDotNet.Diffusion.Control.ImageProjector`1"] = "IPAdapterModel (DiffusionModelBase)",
        ["AiDotNet.Diffusion.ThreeD.CameraPoseEncoder`1"] = "Zero123Model (DiffusionModelBase)",
        ["AiDotNet.Diffusion.ThreeD.NeRFNetwork`1"] = "DreamFusionModel (DiffusionModelBase)",
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN.RPN`1"] =
            "FasterRCNN, CascadeRCNN (ObjectDetectorBase); MaskRCNN (InstanceSegmenterBase); CUPS's CascadeMaskRCNNHead (NeuralNetworkBase)",
        ["AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.MaskHead`1"] =
            "MaskRCNN (InstanceSegmenterBase); CUPS's CascadeMaskRCNNHead (NeuralNetworkBase)",
        ["AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.PrototypeMaskHead`1"] = "YOLOSeg (InstanceSegmenterBase)",
    };

    [Fact]
    public void EveryPublicNonNetworkModelThatBuildsLayers_ArmsTheSeedScopeBeforeItsFirstLayer()
    {
        var analysis = new ConstructorAnalysis(typeof(NeuralNetworkBase<>).Assembly);
        var offenders = new List<string>();
        foreach (var type in analysis.Types.Where(analysis.IsRootCandidate).OrderBy(t => t.FullName))
        {
            if (ComponentsBuiltInsideArmedModels.ContainsKey(type.FullName!)) continue;
            foreach (var constructor in type.GetConstructors(
                         BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                string? firstLayer = analysis.FirstLayerBeforeScopeReset(constructor);
                if (firstLayer is not null)
                {
                    offenders.Add($"{type.FullName}: builds {firstLayer} before LayerInitializationSeedScope." +
                                  "ResetForModelConstruction");
                    break;
                }
            }
        }

        Assert.True(offenders.Count == 0,
            "Models outside NeuralNetworkBase must call LayerInitializationSeedScope.ResetForModelConstruction(seed) " +
            "before building any layer:\n" + string.Join("\n", offenders));
    }

    [Fact]
    public void TheAllowedComponentsStillExistAndStillBuildLayers()
    {
        // Keeps the allow-list exact: a renamed or reworked component must leave it rather than hide a new type.
        var analysis = new ConstructorAnalysis(typeof(NeuralNetworkBase<>).Assembly);
        foreach (var name in ComponentsBuiltInsideArmedModels.Keys)
        {
            var type = analysis.Types.SingleOrDefault(t => t.FullName == name);
            Assert.True(type is not null, $"{name} no longer exists; remove it from the allow-list.");
            Assert.True(analysis.IsRootCandidate(type!), $"{name} no longer builds layers unarmed; remove it from the allow-list.");
        }
    }

    [Fact]
    public void TheCheckSeesALayerBuiltBeforeTheReset()
    {
        // The analysis itself: a model that resets first passes, one that builds first is caught.
        var analysis = new ConstructorAnalysis(typeof(NeuralNetworkBase<>).Assembly, typeof(LayerSeedScopeRootModelTests).Assembly);
        Assert.Null(analysis.FirstLayerBeforeScopeReset(typeof(ResetsFirst).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(BuildsFirst).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(BuildsThroughHelper).GetConstructors().Single()));
    }

    public static IEnumerable<object[]> TabularFamilies()
    {
        // Every tabular family outside NeuralNetworkBase, at its default options with a seed
        yield return Family("AutoInt", seed => new AutoIntRegression<double>(3, options: new AutoIntOptions<double> { Seed = seed }).GetParameters());
        yield return Family("FTTransformer",
            seed => new FTTransformerRegression<double>(3, options: new FTTransformerOptions<double> { Seed = seed }).GetParameters());
        yield return Family("GANDALF", seed => new GANDALFRegression<double>(3, options: new GANDALFOptions<double> { Seed = seed }).GetParameters());
        yield return Family("Mambular", seed => new MambularRegression<double>(3, options: new MambularOptions<double> { Seed = seed }).GetParameters());
        yield return Family("NODE", seed => new NODERegression<double>(3, options: new NODEOptions<double> { Seed = seed }).GetParameters());
        yield return Family("SAINT", seed => new SAINTRegression<double>(3, options: new SAINTOptions<double> { Seed = seed }).GetParameters());
        yield return Family("TabDPT", seed => new TabDPTRegression<double>(3, options: new TabDPTOptions<double> { Seed = seed }).GetParameters());
        yield return Family("TabM", seed => new TabMRegression<double>(3, options: new TabMOptions<double> { Seed = seed }).GetParameters());
        yield return Family("TabNet", seed =>
        {
            // TabNet's hidden layers resolve their input width on the first forward, so read the weights after one
            var model = new TabNetRegression<double>(3, new TabNetOptions<double> { Seed = seed });
            model.Predict(new Tensor<double>(new[] { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }, new[] { 2, 3 }));
            return model.GetParameters();
        });
        yield return Family("TabPFN", seed => new TabPFNRegression<double>(3, options: new TabPFNOptions<double> { Seed = seed }).GetParameters());
        yield return Family("TabTransformer",
            seed => new TabTransformerRegression<double>(3, options: new TabTransformerOptions<double> { Seed = seed }).GetParameters());
        yield return Family("TabR", seed => new TabRRegression<double>(3, options: new TabROptions<double> { Seed = seed }).GetParameters());
    }

    private static object[] Family(string name, Func<int, Vector<double>> build) => new object[] { name, build };

    [Theory]
    [MemberData(nameof(TabularFamilies))]
    public void TabularModel_SameSeed_InitializesIdentically_WhateverSeedScopeAnEarlierModelLeftOnTheThread(
        string family, Func<int, Vector<double>> build)
    {
        var alone = build(3).ToArray();
        var captured = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResetForModelConstruction(987654);
            var afterAnotherModel = build(3).ToArray();
            Assert.True(alone.SequenceEqual(afterAnotherModel), $"{family}: equal seeds gave different initial parameters.");
            Assert.False(alone.SequenceEqual(build(4).ToArray()), $"{family}: the seed reached no parameter.");
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(captured);
        }
    }

    private sealed class ResetsFirst
    {
        public ResetsFirst()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = new DenseLayer<double>(2);
        }
    }

    private sealed class BuildsFirst
    {
        public BuildsFirst()
        {
            _ = new DenseLayer<double>(2);
            LayerInitializationSeedScope.ResetForModelConstruction(1);
        }
    }

    private sealed class BuildsThroughHelper
    {
        public BuildsThroughHelper()
        {
            Build();
            LayerInitializationSeedScope.ResetForModelConstruction(1);
        }

        private static void Build() => _ = new DenseLayer<double>(2);
    }

    /// <summary>
    /// Walks constructor IL in order, following calls into the type's own chain, static helpers and constructors of the
    /// analysed assemblies, and reports the first layer constructed before a scope reset.
    /// </summary>
    private sealed class ConstructorAnalysis
    {
        private const int MaxDepth = 8;
        private static readonly Dictionary<short, OpCode> OpCodesByValue = typeof(OpCodes)
            .GetFields(BindingFlags.Public | BindingFlags.Static)
            .Select(f => (OpCode)f.GetValue(null)!)
            .ToDictionary(o => o.Value);

        private readonly HashSet<Module> _modules;
        private readonly Type _layerInterface = typeof(ILayer<>);
        private readonly Type _networkBase = typeof(NeuralNetworkBase<>);
        private readonly MethodInfo _reset = typeof(LayerInitializationSeedScope).GetMethod(
            nameof(LayerInitializationSeedScope.ResetForModelConstruction),
            BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;

        public ConstructorAnalysis(params Assembly[] assemblies)
        {
            _modules = new HashSet<Module>(assemblies.Select(a => a.ManifestModule));
            Types = LoadableTypes(assemblies[0]);
        }

        public Type[] Types { get; }

        // A public, concrete, non-layer, non-network class some constructor of which reaches a layer before a reset
        public bool IsRootCandidate(Type type) =>
            type.IsClass && !type.IsAbstract && (type.IsPublic || type.IsNestedPublic)
            && !IsLayer(type) && !Derives(type, _networkBase) && !type.Name.Contains("<")
            && type.GetConstructors(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                .Any(c => FirstLayerBeforeScopeReset(c) is not null);

        public string? FirstLayerBeforeScopeReset(ConstructorInfo constructor)
        {
            var result = FirstEvent(constructor, constructor.DeclaringType!, 0, new HashSet<MethodBase>());
            return result == ResetMarker ? null : result;
        }

        private const string ResetMarker = "\0reset";

        // ResetMarker when a reset comes first, a layer type name when a layer does, null when neither is reached
        private string? FirstEvent(MethodBase method, Type root, int depth, HashSet<MethodBase> onPath)
        {
            if (depth > MaxDepth || !onPath.Add(method)) return null;
            try
            {
                foreach (var (opCode, token) in Instructions(method))
                {
                    if (opCode != OpCodes.Call && opCode != OpCodes.Callvirt && opCode != OpCodes.Newobj) continue;
                    MethodBase? callee;
                    try
                    {
                        var declaring = method.DeclaringType;
                        callee = method.Module.ResolveMethod(token,
                            declaring is { IsGenericType: true } ? declaring.GetGenericArguments() : null,
                            method.IsGenericMethod ? method.GetGenericArguments() : null);
                    }
                    catch (Exception e) when (e is ArgumentException or BadImageFormatException or TypeLoadException
                                                  or System.IO.FileNotFoundException) { continue; }

                    if (callee is null) continue;
                    if (callee.Name == _reset.Name && callee.DeclaringType == _reset.DeclaringType) return ResetMarker;
                    var calleeType = callee.DeclaringType;
                    if (calleeType is null) continue;
                    if (opCode == OpCodes.Newobj && IsLayer(calleeType)) return Definition(calleeType).Name;
                    if (!_modules.Contains(calleeType.Module) || !Follows(callee, opCode, root)) continue;
                    var nested = FirstEvent(callee, root, depth + 1, onPath);
                    if (nested is not null) return nested;
                }

                return null;
            }
            finally
            {
                onPath.Remove(method);
            }
        }

        // Constructors (own chain, or a component being built), statics and the root's own instance methods run
        // during construction exactly as written; another type's virtual call could dispatch anywhere, so it is not
        // followed.
        private bool Follows(MethodBase callee, OpCode opCode, Type root)
        {
            if (callee.IsConstructor || callee.IsStatic) return !IsLayer(callee.DeclaringType!);
            var declaring = Definition(callee.DeclaringType!);
            for (var t = root; t is not null; t = t.BaseType)
            {
                var d = Definition(t);
                if (d == declaring || declaring.DeclaringType is { } outer && Definition(outer) == d) return true;
            }

            return false;
        }

        private bool IsLayer(Type type) =>
            Definition(type).GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == _layerInterface);

        private static bool Derives(Type type, Type genericBase)
        {
            for (var t = type; t is not null; t = t.BaseType)
                if (Definition(t) == genericBase) return true;
            return false;
        }

        private static Type Definition(Type type) => type.IsGenericType ? type.GetGenericTypeDefinition() : type;

        private static Type[] LoadableTypes(Assembly assembly)
        {
            try { return assembly.GetTypes(); }
            catch (ReflectionTypeLoadException e) { return e.Types.Where(t => t is not null).ToArray()!; }
        }

        private static IEnumerable<(OpCode OpCode, int Token)> Instructions(MethodBase method)
        {
            byte[]? il;
            try { il = method.GetMethodBody()?.GetILAsByteArray(); }
            catch (InvalidOperationException) { yield break; }
            catch (BadImageFormatException) { yield break; }
            if (il is null) yield break;

            int i = 0;
            while (i < il.Length)
            {
                short value = il[i++];
                if (value == 0xFE) value = (short)(0xFE00 | il[i++]);
                if (!OpCodesByValue.TryGetValue(value, out var opCode)) yield break;
                int size = opCode.OperandType switch
                {
                    OperandType.InlineNone => 0,
                    OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                    OperandType.InlineVar => 2,
                    OperandType.InlineI8 or OperandType.InlineR => 8,
                    OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(il, i),
                    _ => 4
                };
                int token = size == 4 && opCode.OperandType != OperandType.InlineSwitch ? BitConverter.ToInt32(il, i) : 0;
                i += size;
                yield return (opCode, token);
            }
        }
    }
}
