using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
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
    private static readonly Lazy<SeedScopeAnalysis> Library =
        new(() => new SeedScopeAnalysis(typeof(NeuralNetworkBase<>).Assembly));

    // Public components that build layers but do not arm the scope, because they are built inside a model whose own
    // sequence is armed (arming would restart that model's sequence mid-construction). Each entry names the owners;
    // EveryLayerBuildingComponent_IsBuiltOnlyWhileAModelsSequenceIsArmed checks that every place the library builds
    // them is armed, and the stale check below removes an entry that no longer applies.
    private static readonly Dictionary<string, string> ComponentsBuiltInsideArmedModels = new()
    {
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv8Neck`1"] = "YOLOv8, YOLOv10 (ObjectDetectorBase)",
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv9Neck`1"] = "YOLOv9 (ObjectDetectorBase)",
        ["AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO.YOLOv11Neck`1"] = "YOLOv11 (ObjectDetectorBase)",
        ["AiDotNet.Diffusion.Control.ImageEncoder`1"] = "IPAdapterModel, Zero123Model (DiffusionModelBase)",
        ["AiDotNet.Diffusion.Control.ImageProjector`1"] = "IPAdapterModel (DiffusionModelBase)",
        ["AiDotNet.Diffusion.ThreeD.Zero123CameraProjection`1"] = "Zero123Model (DiffusionModelBase)",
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
        var offenders = Library.Value.Builders
            .Where(t => t.IsVisible && !ComponentsBuiltInsideArmedModels.ContainsKey(t.FullName!))
            .Select(t => t.FullName + ": builds " + t.GetConstructors(BindingFlags.Instance | BindingFlags.Public |
                    BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                .Select(c => Library.Value.FirstLayerBeforeScopeReset(c)).First(l => l is not null)
                + " before LayerInitializationSeedScope.ResetForModelConstruction")
            .OrderBy(s => s, StringComparer.Ordinal)
            .ToList();

        Assert.True(offenders.Count == 0,
            "Models outside NeuralNetworkBase must call LayerInitializationSeedScope.ResetForModelConstruction(seed) " +
            "before building any layer:\n" + string.Join("\n", offenders));
    }

    [Fact]
    public void EveryLayerBuildingComponent_IsBuiltOnlyWhileAModelsSequenceIsArmed()
    {
        // Internal components (and the allowed public ones) take their layer seeds from whatever sequence is armed when
        // they are built: inside a model's construction, or inside BuildFromConstructionSequence for one built later.
        // Built anywhere else they draw from the model constructed last on the thread.
        var offenders = Library.Value.Builders
            .Where(t => !t.IsVisible || ComponentsBuiltInsideArmedModels.ContainsKey(t.FullName!))
            .SelectMany(t => Library.Value.UnarmedConstructionSites(t)
                .Where(p => !(string.Equals(t.FullName, "AiDotNet.NeuralNetworks.VisionTower`1", StringComparison.Ordinal)
                    && string.Equals(p, "never constructed in the assembly", StringComparison.Ordinal)))
                .Select(p => $"{t.FullName}: {p}"))
            .OrderBy(s => s, StringComparer.Ordinal)
            .ToList();

        Assert.True(offenders.Count == 0,
            "Components that build layers must be constructed while a model's seed sequence is armed (wrap a build " +
            "after construction in BuildFromConstructionSequence):\n" + string.Join("\n", offenders));
    }

    [Fact]
    public void TheAllowedComponentsStillExistAndStillBuildLayers()
    {
        // Keeps the allow-list exact: a renamed or reworked component must leave it rather than hide a new type.
        foreach (var name in ComponentsBuiltInsideArmedModels.Keys)
        {
            var type = Library.Value.Types.SingleOrDefault(t => t.FullName == name);
            Assert.True(type is not null, $"{name} no longer exists; remove it from the allow-list.");
            Assert.True(Library.Value.Builders.Contains(type!), $"{name} no longer builds layers unarmed; remove it from the allow-list.");
            Assert.True(type!.IsVisible, $"{name} is no longer public; the internal-component check covers it, remove it.");
        }
    }

    [Fact]
    public void TheAnalysisSeesWhereLayersAreBuilt()
    {
        var analysis = new SeedScopeAnalysis(typeof(LayerSeedScopeRootModelTests).Assembly,
            t => t.DeclaringType == typeof(LayerSeedScopeRootModelTests) || t.DeclaringType?.DeclaringType == typeof(LayerSeedScopeRootModelTests));

        // Constructor order: a model that resets first passes, one that builds first is caught, also through a helper
        Assert.Null(analysis.FirstLayerBeforeScopeReset(typeof(ResetsFirst).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(BuildsFirst).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(BuildsThroughHelper).GetConstructors().Single()));

        // Construction sites: a component built in an armed constructor or in a resumed sequence is fine; one built
        // lazily outside both is reported
        Assert.Contains(typeof(Component), analysis.Builders);
        var problems = analysis.UnarmedConstructionSites(typeof(Component));
        Assert.Single(problems);
        Assert.Contains("LazyModel.BuildLater", problems[0]);
    }

    [Fact]
    public void TheAnalysisFollowsEachCallPathToAComponent()
    {
        var analysis = FixtureAnalysis();

        // One static helper builds the component for an armed constructor and for a lazy method: the armed caller does
        // not hide the lazy one
        var shared = analysis.UnarmedConstructionSites(typeof(SharedComponent));
        Assert.Single(shared);
        Assert.Contains("SharedLazyModel.BuildLater", shared[0]);
        Assert.DoesNotContain("SharedArmedModel", shared[0]);

        // A wrapper that restores the enclosing scope before invoking its callback does not arm it
        var afterRestore = analysis.UnarmedConstructionSites(typeof(AfterRestoreComponent));
        Assert.Single(afterRestore);
        Assert.Contains("RestoresBeforeBuildModel", afterRestore[0]);
    }

    [Fact]
    public void TheAnalysisFollowsABuilderHandedToTheBaseConstructor()
    {
        var analysis = FixtureAnalysis();

        // The base resets and then invokes the builder: armed. A base that invokes it first is caught.
        Assert.Null(analysis.FirstLayerBeforeScopeReset(typeof(HandsBuilderToArmedBase).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(HandsBuilderToUnarmedBase).GetConstructors().Single()));

        // So is a base that lets a helper invoke it first, and an object on the way to the base that invokes it.
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(HandsBuilderToHelperFirstBase).GetConstructors().Single()));
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(HandsBuilderToEagerObject).GetConstructors().Single()));
    }

    [Fact]
    public void TheAnalysisReportsAComponentBuiltForANetworksBaseConstructor()
    {
        // The network base resets the scope: a component built for its arguments comes before that, one built in the
        // body after it. That nothing here calls either public constructor must not hide the first.
        var problems = FixtureAnalysis().UnarmedConstructionSites(typeof(NetworkComponent));
        Assert.Single(problems);
        Assert.Contains(nameof(BuildsForItsBaseNetwork), problems[0]);
    }

    [Fact]
    public void TheAnalysisReportsAPathThatSkipsTheReset()
    {
        var analysis = FixtureAnalysis();

        // A reset only some paths run (no seed, no reset) leaves the layer after it unarmed on the others
        Assert.Equal("DenseLayer`1", analysis.FirstLayerBeforeScopeReset(typeof(ResetsOnlyWhenSeeded).GetConstructors().Single()));
        Assert.Contains(typeof(ResetsOnlyWhenSeeded), analysis.Builders);
        Assert.Null(analysis.FirstLayerBeforeScopeReset(typeof(ResetsFirst).GetConstructors().Single()));
    }

    [Fact]
    public void TheAnalysisReportsACallChainTooDeepToFollow_RatherThanPassingIt()
    {
        var analysis = FixtureAnalysis();

        // The chain before the layer runs one call past MaxDepth: the reset comes later, but the walk cannot tell
        Assert.Equal(SeedScopeAnalysis.IncompleteMessage,
            analysis.FirstLayerBeforeScopeReset(typeof(BuildsBeyondTheWalk).GetConstructors().Single()));
        Assert.Contains(typeof(BuildsBeyondTheWalk), analysis.Builders);

        // One caller past MaxDepth above the construction site: the armed constructor at the top is out of reach
        var deep = analysis.UnarmedConstructionSites(typeof(DeepComponent));
        Assert.Single(deep);
        Assert.Contains(SeedScopeAnalysis.IncompleteMessage, deep[0]);
    }

    private static SeedScopeAnalysis FixtureAnalysis() =>
        new(typeof(LayerSeedScopeRootModelTests).Assembly,
            t => t.DeclaringType == typeof(LayerSeedScopeRootModelTests) || t.DeclaringType?.DeclaringType == typeof(LayerSeedScopeRootModelTests));

    [Fact]
    public void ContrastivePretraining_SameSeed_ReproducesItsTrajectory_AndAnotherSeedChangesIt()
    {
        static double[] Trajectory(int seed)
        {
            var module = new ContrastivePretraining<double>(4, 3, projectionDim: 2, corruptionRate: 0.5, temperature: 0.1, seed: seed);
            var input = new Tensor<double>(Enumerable.Range(0, 24).Select(i => 0.1 * i).ToArray(), new[] { 8, 3 });
            var embeddings = new Tensor<double>(Enumerable.Range(0, 32).Select(i => Math.Sin(i)).ToArray(), new[] { 8, 4 });
            var trajectory = new List<double>();
            for (int step = 0; step < 3; step++)
            {
                trajectory.AddRange(module.CorruptSamples(input).ToArray());
                trajectory.AddRange(module.GetCorruptionMask(8).ToArray());
            }

            trajectory.Add(module.ComputeContrastiveLoss(embeddings, embeddings));
            return trajectory.ToArray();
        }

        Assert.Equal(Trajectory(5), Trajectory(5));
        Assert.NotEqual(Trajectory(5), Trajectory(6));
    }

    [Fact]
    public void InContextLearning_SameSeed_DrawsTheSameContextSubsamples_AndAnotherSeedChangesThem()
    {
        static double[] Subsamples(int seed)
        {
            var learner = new InContextLearning<double>(seed);
            var features = new Tensor<double>(Enumerable.Range(0, 120).Select(i => (double)i).ToArray(), new[] { 40, 3 });
            var labels = new Tensor<double>(Enumerable.Range(0, 40).Select(i => (double)i).ToArray(), new[] { 40, 1 });
            var drawn = new List<double>();
            for (int draw = 0; draw < 3; draw++)
            {
                learner.SetContext(features, labels, maxContextSamples: 6);
                drawn.AddRange(learner.GetContextLabels()!.ToArray());
            }

            return drawn.ToArray();
        }

        Assert.Equal(Subsamples(5), Subsamples(5));
        Assert.NotEqual(Subsamples(5), Subsamples(6));
    }

    public static IEnumerable<object[]> TabularFamilies()
    {
        // Every tabular family outside NeuralNetworkBase, at its default options with a seed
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
        yield return Family("TabTransformer categorical", seed =>
        {
            // Only categorical features create the categorical and column embeddings, which lead the parameter vector
            var options = new TabTransformerOptions<double> { Seed = seed, CategoricalCardinalities = new[] { 5, 3 } };
            var parameters = new TabTransformerRegression<double>(3, options: options).GetParameters().ToArray();
            int categorical = (5 + 3 + 2) * options.EmbeddingDimension;
            Assert.True(parameters.Length > categorical, "TabTransformer: the categorical embeddings are missing.");
            return new Vector<double>(parameters.Take(categorical).ToArray());
        });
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

    private abstract class InvokesAfterReset
    {
        protected InvokesAfterReset(Func<object> build)
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = build();
        }
    }

    private sealed class HandsBuilderToArmedBase : InvokesAfterReset
    {
        public HandsBuilderToArmedBase(int width) : base(() => new DenseLayer<double>(width)) { }
    }

    private abstract class LetsAHelperInvokeBeforeReset
    {
        protected LetsAHelperInvokeBeforeReset(Func<object> build)
        {
            Run(build);
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = build();
        }

        private static void Run(Func<object> build) => _ = build();
    }

    private sealed class HandsBuilderToHelperFirstBase : LetsAHelperInvokeBeforeReset
    {
        public HandsBuilderToHelperFirstBase(int width) : base(() => new DenseLayer<double>(width)) { }
    }

    private sealed class Eager
    {
        public Eager(Func<object> build) => _ = build();
    }

    private abstract class TakesAnObjectAndABuilder
    {
        protected TakesAnObjectAndABuilder(Eager eager, Func<object> build)
        {
            _ = eager;
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = build();
        }
    }

    private sealed class HandsBuilderToEagerObject : TakesAnObjectAndABuilder
    {
        public HandsBuilderToEagerObject(int width) : base(new Eager(() => new DenseLayer<double>(width)), () => new object()) { }
    }

    private abstract class InvokesBeforeReset
    {
        protected InvokesBeforeReset(Func<object> build)
        {
            _ = build();
            LayerInitializationSeedScope.ResetForModelConstruction(1);
        }
    }

    private sealed class HandsBuilderToUnarmedBase : InvokesBeforeReset
    {
        public HandsBuilderToUnarmedBase(int width) : base(() => new DenseLayer<double>(width)) { }
    }

    private sealed class NetworkComponent
    {
        public NetworkComponent() => _ = new DenseLayer<double>(2);
    }

    public sealed class BuildsForItsBaseNetwork : NeuralNetwork<double>
    {
        public BuildsForItsBaseNetwork(NeuralNetworkArchitecture<double> architecture) : base(After(new NetworkComponent(), architecture)) { }

        private static NeuralNetworkArchitecture<double> After(object component, NeuralNetworkArchitecture<double> architecture)
        {
            _ = component;
            return architecture;
        }
    }

    public sealed class BuildsAfterItsBaseNetwork : NeuralNetwork<double>
    {
        public BuildsAfterItsBaseNetwork(NeuralNetworkArchitecture<double> architecture) : base(architecture) => _ = new NetworkComponent();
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

    // A component: builds a layer and leaves the scope alone
    private sealed class Component
    {
        public Component() => _ = new DenseLayer<double>(2);
    }

    private sealed class ArmedModel
    {
        public ArmedModel()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = new Component();
        }
    }

    private sealed class LazyModel
    {
        public LazyModel() => LayerInitializationSeedScope.ResetForModelConstruction(1);

        public void BuildLater() => _ = new Component();
    }

    private sealed class ResumingModel
    {
        private readonly Random? _sequence;

        public ResumingModel()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _sequence = LayerInitializationSeedScope.CurrentSequence;
        }

        public void BuildLater() => Resume(() => _ = new Component());

        private void Resume(Action build)
        {
            var enclosing = LayerInitializationSeedScope.CaptureScope();
            LayerInitializationSeedScope.ResumeSequence(_sequence);
            try { build(); }
            finally { LayerInitializationSeedScope.RestoreScope(enclosing); }
        }
    }

    private sealed class SharedComponent
    {
        public SharedComponent() => _ = new DenseLayer<double>(2);
    }

    private static class SharedFactory
    {
        public static object BuildComponent() => new SharedComponent();
    }

    private sealed class SharedArmedModel
    {
        public SharedArmedModel()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _ = SharedFactory.BuildComponent();
        }
    }

    private sealed class SharedLazyModel
    {
        public SharedLazyModel() => LayerInitializationSeedScope.ResetForModelConstruction(1);

        public void BuildLater() => _ = SharedFactory.BuildComponent();
    }

    private sealed class AfterRestoreComponent
    {
        public AfterRestoreComponent() => _ = new DenseLayer<double>(2);
    }

    // Resumes its sequence, but invokes the callback only after the finally has put the enclosing scope back
    private sealed class RestoresBeforeBuildModel
    {
        private readonly Random? _sequence;
        private int _resumes;

        public RestoresBeforeBuildModel()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            _sequence = LayerInitializationSeedScope.CurrentSequence;
        }

        public void BuildLater() => Resume(() => _ = new AfterRestoreComponent());

        private void Resume(Action build)
        {
            var enclosing = LayerInitializationSeedScope.CaptureScope();
            LayerInitializationSeedScope.ResumeSequence(_sequence);
            try { _resumes++; }
            finally { LayerInitializationSeedScope.RestoreScope(enclosing); }
            build();
        }
    }

    private sealed class ResetsOnlyWhenSeeded
    {
        public ResetsOnlyWhenSeeded(int? seed)
        {
            if (seed.HasValue) LayerInitializationSeedScope.ResetForModelConstruction(seed);
            _ = new DenseLayer<double>(2);
        }
    }

    private sealed class BuildsBeyondTheWalk
    {
        public BuildsBeyondTheWalk()
        {
            DeepChain.Level0();
            LayerInitializationSeedScope.ResetForModelConstruction(1);
        }
    }

    private sealed class DeepComponent
    {
        public DeepComponent() => _ = new DenseLayer<double>(2);
    }

    private sealed class DeepArmedModel
    {
        public DeepArmedModel()
        {
            LayerInitializationSeedScope.ResetForModelConstruction(1);
            DeepChain.Level0();
        }
    }

    // Called from a constructor, Level24 runs at depth MaxDepth + 1; Level0 is MaxDepth + 1 callers above Level25's site
    private static class DeepChain
    {
        public static void Level0() => Level1();
        public static void Level1() => Level2();
        public static void Level2() => Level3();
        public static void Level3() => Level4();
        public static void Level4() => Level5();
        public static void Level5() => Level6();
        public static void Level6() => Level7();
        public static void Level7() => Level8();
        public static void Level8() => Level9();
        public static void Level9() => Level10();
        public static void Level10() => Level11();
        public static void Level11() => Level12();
        public static void Level12() => Level13();
        public static void Level13() => Level14();
        public static void Level14() => Level15();
        public static void Level15() => Level16();
        public static void Level16() => Level17();
        public static void Level17() => Level18();
        public static void Level18() => Level19();
        public static void Level19() => Level20();
        public static void Level20() => Level21();
        public static void Level21() => Level22();
        public static void Level22() => Level23();
        public static void Level23() => Level24();
        public static void Level24() => Level25();
        public static void Level25() => _ = new DeepComponent();
    }
}
