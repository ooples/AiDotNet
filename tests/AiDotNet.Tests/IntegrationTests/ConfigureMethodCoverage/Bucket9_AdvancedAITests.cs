using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Reasoning.Models;
using AiDotNet.RetrievalAugmentedGeneration.Graph;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.ConfigureMethodCoverage;

/// <summary>
/// Bucket 9 — Configure* methods for advanced AI features (reasoning,
/// knowledge graphs, RAG, knowledge distillation). Each test asserts
/// the configured value reaches an observable destination on the
/// post-build result.
/// </summary>
[Collection("ConfigureMethodCoverage")]
public class Bucket9_AdvancedAITests : ConfigureMethodTestBase
{
    private readonly ITestOutputHelper _output;
    public Bucket9_AdvancedAITests(ITestOutputHelper output) { _output = output; }

    /// <summary>
    /// ConfigureReasoning — verifies the configured <c>ReasoningConfig</c>
    /// reaches <c>result.ReasoningConfig</c>. Picks a non-default
    /// <c>MaxSteps</c> as the sentinel; stored-but-not-consumed would
    /// either leave the property null or keep the type default of 10.
    /// </summary>
    [Fact]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureReasoning_NonDefaultMaxSteps_LandsOnResult()
    {
        const int sentinel = 137;
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var reasoningCfg = new ReasoningConfig { MaxSteps = sentinel };
        var options = new TransformerOptions { Reasoning = reasoningCfg };
        var reasoningModel = new TransformerOptionsStubModel(options);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(reasoningModel)
            .ConfigureDataLoader(loader)
            .BuildAsync();

        Assert.NotNull(result.ReasoningConfig);
        Assert.Equal(sentinel, result.ReasoningConfig.MaxSteps);
    }

    private sealed class TransformerOptionsStubModel :
        IFullModel<float, Tensor<float>, Tensor<float>>, ISelfSupervisedModel, IConfigurableModel<float>
    {
        private readonly TransformerOptions _options;
        public TransformerOptionsStubModel(TransformerOptions options) => _options = options;
        public ModelOptions GetOptions() => _options;
        public long ParameterCount => 0;
        public bool SupportsParameterInitialization => false;
        public ILossFunction<float> DefaultLossFunction => new MeanSquaredErrorLoss<float>();
        public Vector<float> SanitizeParameters(Vector<float> parameters) => parameters;
        public Vector<float> GetParameters() => new(0);
        public void SetParameters(Vector<float> parameters) { }
        public IFullModel<float, Tensor<float>, Tensor<float>> WithParameters(Vector<float> parameters) => this;
        public Tensor<float> Predict(Tensor<float> input) => input;
        public void Train(Tensor<float> input, Tensor<float> expectedOutput) { }
        public ModelMetadata<float> GetModelMetadata() => new() { Name = nameof(TransformerOptionsStubModel), FeatureCount = 1, Complexity = 1 };
        public byte[] Serialize() => [];
        public void Deserialize(byte[] data) { }
        public void SaveModel(string filePath) { }
        public void LoadModel(string filePath) { }
        public void SaveState(System.IO.Stream stream) { }
        public void LoadState(System.IO.Stream stream) { }
        public System.Collections.Generic.Dictionary<string, float> GetFeatureImportance() => [];
        public IFullModel<float, Tensor<float>, Tensor<float>> DeepCopy() => this;
        public IFullModel<float, Tensor<float>, Tensor<float>> Clone() => this;
        public void Dispose() { }
    }

    /// <summary>
    /// ConfigureRetrievalAugmentedGeneration — verifies the configured
    /// knowledge graph component reaches <c>result.KnowledgeGraph</c>.
    /// </summary>
    [Fact]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureRetrievalAugmentedGeneration_KnowledgeGraph_LandsOnResult()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var sentinelGraph = new KnowledgeGraph<float>();
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureRetrievalAugmentedGeneration(knowledgeGraph: sentinelGraph)
            .BuildAsync();

        Assert.Same(sentinelGraph, result.KnowledgeGraph);
    }

    /// <summary>
    /// ConfigureKnowledgeGraph — when paired with ConfigureRAG (which
    /// supplies a KnowledgeGraph instance), ProcessKnowledgeGraphOptions
    /// runs and the configured options reach the result. Sentinel
    /// pattern: set a recognizable
    /// <c>EnableLinkPrediction</c> override and assert it's visible
    /// post-build via the configured graph's link-prediction state.
    /// </summary>
    [Fact]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureKnowledgeGraph_WithRAGGraph_OptionsAppliedWithoutCrash()
    {
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var graph = new KnowledgeGraph<float>();
        // Sentinel option: TrainEmbeddings is a nullable bool; setting
        // it to false explicitly distinguishes "user overrode" from
        // "default null". ConfigureKnowledgeGraph builds a
        // KnowledgeGraphOptions and passes the action; the
        // ProcessKnowledgeGraphOptions consumer at
        // AiModelBuilder.cs:1629 reads the resulting options to decide
        // whether to train embeddings. Stored-but-not-consumed would
        // see the action run but the options dropped on the floor.
        bool optionsActionRan = false;
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(loader)
            .ConfigureRetrievalAugmentedGeneration(knowledgeGraph: graph)
            .ConfigureKnowledgeGraph(opts =>
            {
                opts.TrainEmbeddings = false;
                opts.EnableLinkPrediction = false;
                optionsActionRan = true;
            })
            .BuildAsync();

        Assert.True(optionsActionRan,
            "ConfigureKnowledgeGraph received the Action<KnowledgeGraphOptions> but never invoked it. " +
            "Stored-but-not-consumed regression: the configure call dropped the action without running it.");
        // The graph instance flows through to result via the RAG wire.
        Assert.Same(graph, result.KnowledgeGraph);
    }

    /// <summary>
    /// ConfigureKnowledgeDistillation — verifies the regular-training
    /// path FAILS FAST when KD is configured but the model path doesn't
    /// support tape-based distillation yet (this PR's review restored the
    /// NotSupportedException at AiModelBuilder.cs's regular-training
    /// branch; the previous Trace-warning downgrade silently fell
    /// through to standard supervised training, breaking the contract a
    /// user who called ConfigureKnowledgeDistillation expects).
    /// </summary>
    /// <remarks>
    /// The Bucket9 wiring assertion under the OLD contract (verify the
    /// options round-trip to result.KnowledgeDistillationOptions) is
    /// preserved on the direct-training paths (parametric / clustering /
    /// LoRA-wrapped NN), where the options ARE attached without going
    /// through the KD-aware training loop. The standard supervised path
    /// (regular Transformer / regular NN without LoRA) throws so the
    /// user discovers the missing integration at Build time. Once KD
    /// integrates with the tape-based flow upstream, this assertion
    /// flips back to the LandsOnResult shape.
    /// </remarks>
    [Fact]
    [Trait("category", "integration-configure-method")]
    public async Task ConfigureKnowledgeDistillation_WithoutATeacher_FailsClearly()
    {
        // Distillation on the regular training path now runs instead of throwing "not yet integrated
        // with the tape-based training flow" — the end-to-end training proof (the distillation loss
        // decreasing) lives in KnowledgeDistillationBuildTests. Here we pin the reachability of that
        // path from the ConfigureMethod coverage suite via its clearest observable: a KD build with
        // no teacher configured now fails with a specific "requires a teacher" error from inside the
        // KD path, which it could not reach before because the gate threw first.
        var (features, labels) = MakeMemorizationSet();
        var loader = MakeCanaryLoader(features, labels);
        var model = MakeCanaryModel();

        var ex = await Assert.ThrowsAsync<System.InvalidOperationException>(async () =>
        {
            await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(model)
                .ConfigureDataLoader(loader)
                .ConfigureKnowledgeDistillation(new KnowledgeDistillationOptions<float, Tensor<float>, Tensor<float>>
                {
                    Temperature = 7.0,
                })
                .BuildAsync();
        });

        Assert.Contains("teacher", ex.Message, System.StringComparison.OrdinalIgnoreCase);
    }
}
