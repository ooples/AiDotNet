global using Newtonsoft.Json;
global using Formatting = Newtonsoft.Json.Formatting;
using System.Linq;
using System.Runtime.CompilerServices;
using AiDotNet.AdversarialRobustness.Safety;
using AiDotNet.Benchmarking;
using AiDotNet.Benchmarking.Models;
using AiDotNet.CheckpointManagement;
using AiDotNet.Configuration;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Data.Structures;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Export;
using AiDotNet.Deployment.Export.Onnx;
using AiDotNet.Deployment.Mobile.CoreML;
using AiDotNet.Deployment.Mobile.TensorFlowLite;
using AiDotNet.Deployment.Runtime;
using AiDotNet.Deployment.TensorRT;
using AiDotNet.Diagnostics;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.ExperimentTracking;
using AiDotNet.Helpers;
using AiDotNet.Preprocessing;
using AiDotNet.Inference;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability;
using AiDotNet.Interpretability.Explainers;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.Agentic.Models;
using AiDotNet.Agentic.Models.Connectors;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.PromptEngineering;
using AiDotNet.PromptEngineering.Analysis;
using AiDotNet.PromptEngineering.Compression;
using AiDotNet.Reasoning;
using AiDotNet.Reasoning.Models;
using AiDotNet.RetrievalAugmentedGeneration.Graph;
using AiDotNet.Serialization;
using AiDotNet.Tokenization.Configuration;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.TrainingMonitoring;
using AiDotNet.Validation;

namespace AiDotNet.Models.Results;

/// <summary>
/// Represents a complete predictive model with its optimization results, normalization information, and metadata.
/// This class implements the IPredictiveModel interface and provides serialization capabilities.
/// </summary>
/// <remarks>
/// <para>
/// This class encapsulates a trained predictive model along with all the information needed to use it for making 
/// predictions on new data. It includes the model itself, the results of the optimization process that created the 
/// model, normalization information for preprocessing input data and postprocessing predictions, and metadata about 
/// the model. The class also provides methods for serializing and deserializing the model, allowing it to be saved 
/// to and loaded from files.
/// </para>
/// <para><b>For Beginners:</b> This class represents a complete, ready-to-use predictive model.
/// 
/// When working with machine learning models:
/// - You need to store not just the model itself, but also how to prepare data for it
/// - You want to keep track of how the model was created and how well it performs
/// - You need to be able to save the model and load it later
/// 
/// This class handles all of that by storing:
/// - The actual model that makes predictions
/// - Information about how the model was optimized
/// - How to normalize/scale input data before making predictions
/// - Metadata about the model (like feature names, creation date, etc.)
/// 
/// It also provides methods to:
/// - Make predictions on new data
/// - Save the model to a file
/// - Load a model from a file
/// 
/// This makes it easy to train a model once and then use it many times in different applications.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
/// <typeparam name="TInput">The type of input data the model consumes, for example <c>Matrix&lt;T&gt;</c> or <c>Tensor&lt;T&gt;</c>.</typeparam>
/// <typeparam name="TOutput">The type of output the model produces, for example <c>Vector&lt;T&gt;</c> or <c>Tensor&lt;T&gt;</c>.</typeparam>
[Serializable]
[ModelMetadataExempt]
public partial class AiModelResult<T, TInput, TOutput> : IFullModel<T, TInput, TOutput>
{
    // Engine choice and native handles belong to this process. Never serialize them with the weights.
    [NonSerialized, Newtonsoft.Json.JsonIgnore]
    private AiDotNet.Engines.ModelEngineLease? _modelEngine;
    [NonSerialized, Newtonsoft.Json.JsonIgnore]
    private bool _trainingOnlyGpu;

    internal void BindModelEngine(AiDotNet.Engines.ModelEngineLease lease, bool enableForInference = true)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(AiModelResult<T, TInput, TOutput>));
        var retained = lease.Retain();
        _trainingOnlyGpu = !enableForInference;
        System.Threading.Interlocked.Exchange(ref _modelEngine, retained)?.Dispose();
    }

    /// <summary>Lets go of the engine without disposing the model, for a result that no caller receives.</summary>
    internal void ReleaseModelEngine()
        => System.Threading.Interlocked.Exchange(ref _modelEngine, null)?.Dispose();

    internal IDisposable? EnterModelEngine(bool training = false)
    {
        var engine = System.Threading.Volatile.Read(ref _modelEngine);
        ThrowIfModelDisposed();
        if (!training && _trainingOnlyGpu)
            return AiDotNet.Engines.ModelEngineLease.EnterCpu();
        return engine?.Enter();
    }

    private void ThrowIfModelDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(AiModelResult<T, TInput, TOutput>));
    }

    private void CopyModelEngineTo(AiModelResult<T, TInput, TOutput> result)
    {
        if (_modelEngine is { } engine)
            result.BindModelEngine(engine, !_trainingOnlyGpu);
    }

    // Manually populated results and meta-learners can have a different or absent
    // best solution. Keep their optimization history, but release any separate
    // copy of that solution before installing the copy of the active model.
    private OptimizationResult<T, TInput, TOutput> CopyOptimizationMetadata()
    {
        var copy = OptimizationResult.DeepCopy();
        if (copy.BestSolution is { } unused && !ReferenceEquals(unused, OptimizationResult.BestSolution)
            && !ReferenceEquals(unused, Model))
        {
            AiDotNet.Helpers.DisposeOnceGuard.TryDispose(unused);
        }
        copy.BestSolution = null;
        return copy;
    }

    /// <summary>
    /// Gets or sets the underlying model used for making predictions.
    /// </summary>
    /// <value>An implementation of IFullModel&lt;T&gt; representing the trained model.</value>
    /// <remarks>
    /// <para>
    /// This property contains the actual model that is used to make predictions. The model implements the IFullModel&lt;T&gt; 
    /// interface, which provides methods for predicting outputs based on input features. The specific implementation could 
    /// be a linear regression model, a polynomial model, a neural network, or any other type of model that implements the 
    /// interface. This property is marked as nullable, but must be initialized before the model can be used for predictions.
    /// </para>
    /// <para><b>For Beginners:</b> This is the actual trained model that makes predictions.
    /// 
    /// The model:
    /// - Contains the mathematical formula or algorithm for making predictions
    /// - Is the core component that transforms input data into predictions
    /// - Could be a linear model, polynomial model, neural network, etc.
    /// 
    /// This property is marked as nullable (with the ? symbol) because:
    /// - When deserializing a model from storage, it might not be immediately available
    /// - The default constructor creates an empty object that will be populated later
    /// 
    /// However, the model must be initialized before you can use the Predict method,
    /// or you'll get an InvalidOperationException.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal IFullModel<T, TInput, TOutput>? Model { get; set; }

    /// <summary>
    /// The fitted text vectorizer, when the model was trained on text via <c>ConfigureTextVectorizer(...)</c>.
    /// Enables <see cref="PredictText"/> to convert raw strings into features the same way training did.
    /// </summary>
    [JsonIgnore]
    internal ITextVectorizer<T>? TextVectorizer { get; private set; }

    /// <summary>
    /// The embedding model configured via <c>ConfigureEmbeddingModel(...)</c>, or <c>null</c> when none was.
    /// </summary>
    /// <remarks>
    /// <para>
    /// An embedding model turns text into dense vectors — a preprocessing/transform step, not a trainable
    /// predictive model. The result surfaces it so callers can embed new text at inference time
    /// (<c>Embed</c>/<c>EmbedBatch</c>) consistently with how features were prepared.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public Interfaces.IEmbeddingModel<T>? EmbeddingModel { get; private set; }

    /// <summary>
    /// Gets how training went, for a model that trains in rounds and reports it: how many rounds it took, whether it
    /// converged, why it stopped and how its objective changed. Null for every other model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the trained model's own report. The model saves it, so it is the same after this result is saved and
    /// loaded.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public Interfaces.IFitReport<T>? FitReport => Model as Interfaces.IFitReport<T>;

    /// <summary>
    /// Gets the options used to create this model result.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This stores the full configuration options used when building the model,
    /// including TTA configuration, preprocessing settings, and other optional features.
    /// May be null when deserialized from storage (legacy models without options).
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal AiModelResultOptions<T, TInput, TOutput>? Options { get; private set; }

    /// <summary>
    /// Gets the segmentation-overlay defaults configured when this result was built.
    /// </summary>
    /// <value>
    /// The configured visualization settings, or <see langword="null"/> when segmentation
    /// visualization was not configured.
    /// </value>
    /// <remarks>
    /// Pass this value to <see cref="SegmentationRenderer.Render{T}(Tensor{T}, SegmentationOutput{T}, SegmentationVisualizationConfig?)"/>
    /// to render predictions with the builder's defaults. The same reference is preserved across
    /// <see cref="WithParameters"/> and <see cref="DeepCopy"/> because it is immutable configuration
    /// from the result's perspective.
    /// </remarks>
    [JsonProperty]
    public SegmentationVisualizationConfig? SegmentationVisualization { get; internal set; }

    /// <summary>
    /// Writes a compact text view of a segmentation prediction for terminals and CI logs.
    /// </summary>
    /// <param name="output">The segmentation prediction to display.</param>
    /// <param name="title">Optional heading written above the visualization.</param>
    /// <param name="maxWidth">Maximum number of character cells used for one output row.</param>
    /// <param name="writer">Destination writer. When omitted, output is written to the console.</param>
    /// <remarks>
    /// <para>
    /// This facade method keeps the dashboard implementation private while giving callers one stable
    /// result-oriented API for inspecting a prediction.
    /// </para>
    /// <para><b>For Beginners:</b> Call this when you want to quickly inspect which class or instance
    /// owns each part of an image without creating an image file.</para>
    /// </remarks>
    public void RenderSegmentationAscii(
        SegmentationOutput<T> output,
        string? title = null,
        int maxWidth = 80,
        TextWriter? writer = null) =>
        new SegmentationVisualizer().RenderAsciiOverlay(output, title, maxWidth, writer);

    /// <summary>
    /// Creates a self-contained HTML page containing a rendered segmentation overlay and legend.
    /// </summary>
    /// <param name="image">Source image shaped [3,H,W], or [H,W] for greyscale.</param>
    /// <param name="output">The segmentation prediction to visualize.</param>
    /// <param name="config">
    /// Optional per-call settings. When omitted, <see cref="SegmentationVisualization"/> is used;
    /// if neither was configured, the standard visualization defaults are applied.
    /// </param>
    /// <param name="title">Heading placed in the generated page.</param>
    /// <returns>A complete HTML document whose image is embedded as a data URI.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Configuration supplied to <c>ConfigureSegmentationVisualization</c>
    /// automatically becomes the default here, so it does not need to be repeated for every result.
    /// </remarks>
    public string GenerateSegmentationHtmlOverlay(
        Tensor<T> image,
        SegmentationOutput<T> output,
        SegmentationVisualizationConfig? config = null,
        string title = "Segmentation Overlay") =>
        new SegmentationVisualizer().GenerateHtmlOverlay(
            image,
            output,
            config ?? SegmentationVisualization,
            title);

    /// <summary>
    /// Gets the model, throwing if it has not been set.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when Model has not been initialized.</exception>
    private IFullModel<T, TInput, TOutput> EnsureModel =>
        Model ?? throw new InvalidOperationException(
            "Model has not been initialized. Ensure the model was properly built or loaded before calling prediction methods.");

    /// <summary>
    /// Gets the serialized model payload for the facade-hidden <see cref="Model"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is stored separately from the <see cref="Model"/> instance so we can persist models using
    /// their own binary serializer (<see cref="IModelSerializer"/>), while keeping the public-facing
    /// surface area of the result object stable and IP-conscious.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This is the saved "snapshot" of the model itself. When loading, we recreate
    /// the model object and then restore it from these bytes.
    /// </para>
    /// </remarks>
    [JsonProperty]
    internal byte[] SerializedModelData { get; private set; } = [];

    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal string? SerializedSeriesRecipe { get; private set; }

    /// <summary>
    /// The neural network's forward as an embedded AiDotNet.Tensors program package (portable program, parameters by
    /// shape only, plus compiled plans for the devices it ran on), so a loaded model predicts compiled from its first
    /// call. Empty when compilation is off, <see cref="AiDotNet.Configuration.JitCompilationConfig.PersistCompiledProgram"/>
    /// is off, or the network could not be traced.
    /// </summary>
    [JsonProperty]
    internal byte[] CompiledProgram { get; private set; } = [];

    // Compiled inference for a neural model (created on first prediction), and a package loaded with the model.
    [JsonIgnore] private AiDotNet.Inference.CompiledNeuralPredictor<T>? _compiledPredictor;
    [JsonIgnore] private AiDotNet.Tensors.Engines.Export.ProgramPackage? _loadedProgram;
    [JsonIgnore] private readonly object _compiledPredictorGate = new();

    /// <summary>
    /// True when this model, loaded from a file, compiled plans for hardware the file had none for. Saving the model
    /// again stores them, so the next load on this machine starts compiled.
    /// </summary>
    public bool CompiledPlansChanged => _compiledPredictor?.HasNewCompiledTargets == true;

    /// <summary>
    /// Gets or sets the results of the optimization process that created the model.
    /// </summary>
    /// <value>An OptimizationResult&lt;T&gt; object containing detailed optimization information.</value>
    /// <remarks>
    /// <para>
    /// This property contains the results of the optimization process that was used to create the model. It includes 
    /// information such as the best fitness score achieved, the number of iterations performed, the history of fitness 
    /// scores during optimization, and detailed performance metrics on training, validation, and test datasets. This 
    /// information is useful for understanding how the model was created and how well it performs on different datasets.
    /// </para>
    /// <para><b>For Beginners:</b> This contains information about how the model was created and how well it performs.
    /// 
    /// The optimization result:
    /// - Records how the model was trained/optimized
    /// - Includes performance metrics on different datasets
    /// - Stores information about feature selection
    /// - Contains analysis of potential issues like overfitting
    /// 
    /// This information is valuable because:
    /// - It helps you understand the model's strengths and limitations
    /// - It provides context for interpreting predictions
    /// - It can guide decisions about when to retrain the model
    /// 
    /// For example, you might check the R-squared value on the test dataset
    /// to understand how well the model is likely to perform on new data.
    /// </para>
    /// </remarks>
    [JsonProperty]
    internal OptimizationResult<T, TInput, TOutput> OptimizationResult { get; private set; }

    /// <summary>
    /// Gets or sets the preprocessing information for data transformation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property stores the fitted preprocessing pipeline used during training so that new input data
    /// can be transformed the same way. It replaces the legacy NormalizationInfo pattern with a more
    /// flexible, composable pipeline approach supporting scalers, encoders, imputers, and feature generators.
    /// </para>
    /// <para><b>For Beginners:</b> This remembers all the data transformations applied during training:
    /// - Scaling (StandardScaler, MinMaxScaler, etc.)
    /// - Encoding (OneHotEncoder, LabelEncoder, etc.)
    /// - Missing value handling (SimpleImputer, KNNImputer, etc.)
    /// - Feature generation (PolynomialFeatures, SplineTransformer, etc.)
    ///
    /// When you make predictions on new data, it applies the same transformations so the model
    /// understands the input correctly.
    /// </para>
    /// </remarks>
    [JsonProperty]
    internal PreprocessingInfo<T, TInput, TOutput>? PreprocessingInfo { get; private set; }

    /// <summary>
    /// Postprocessing pipeline configured via
    /// <see cref="AiModelBuilder{T,TInput,TOutput}.ConfigurePostprocessing(AiDotNet.Postprocessing.PostprocessingPipeline{T,TOutput,TOutput})"/>.
    /// Applied inside <see cref="Predict(TInput)"/> after the model produces its
    /// raw output. Stored-but-not-consumed regression on this surface was
    /// detected by AiDotNet#1345 Bucket6 pre/post tests; wiring added here
    /// so the configured pipeline actually runs against predictions.
    /// </summary>
    /// <remarks>
    /// The pipeline is typed as <c>TOutput → TOutput</c>, matching the
    /// existing <c>ConfigurePostprocessing</c> overload signatures on
    /// <c>IAiModelBuilder</c>. This means the pipeline can transform
    /// the output in-place (softmax, threshold, clamp) but cannot
    /// change the output TYPE (e.g. <c>logits → label string</c>).
    /// Use cases that need a type-changing postprocessor must apply
    /// the transformation themselves on the value returned by
    /// <c>Predict</c>, or wait for a future widened API.
    /// </remarks>
    [JsonIgnore]
    internal AiDotNet.Postprocessing.PostprocessingPipeline<T, TOutput, TOutput>? PostprocessingPipeline { get; private set; }

    /// <summary>
    /// Knowledge-distillation options configured via
    /// <see cref="AiModelBuilder{T,TInput,TOutput}.ConfigureKnowledgeDistillation"/>.
    /// Carried on the result for downstream consumers that drive
    /// distillation post-build via a teacher-aware loss function.
    /// </summary>
    [JsonIgnore]
    internal AiDotNet.Models.Options.KnowledgeDistillationOptions<T, TInput, TOutput>? KnowledgeDistillationOptions { get; private set; }

    /// <summary>
    /// Gets or sets the metadata associated with the model.
    /// </summary>
    /// <value>A ModelMetaData&lt;T&gt; object containing descriptive information about the model.</value>
    /// <remarks>
    /// <para>
    /// This property contains metadata about the model, such as the names of the input features, the name of the target
    /// variable, the date and time the model was created, the type of model, and any additional descriptive information.
    /// This metadata is useful for understanding what the model does and how it should be used, without having to examine
    /// the model itself. It can also be used for documentation, versioning, and tracking purposes.
    /// </para>
    /// <para><b>For Beginners:</b> This contains descriptive information about the model.
    ///
    /// The model metadata:
    /// - Stores information like feature names and target variable name
    /// - Records when the model was created
    /// - Describes what type of model it is
    /// - May include additional descriptive information
    ///
    /// This information is useful because:
    /// - It helps you understand what the model is predicting and what inputs it needs
    /// - It provides documentation for the model
    /// - It can help with versioning and tracking different models
    ///
    /// For example, the metadata might tell you that this model predicts "house_price"
    /// based on features like "square_footage", "num_bedrooms", and "location_score".
    /// </para>
    /// </remarks>
    // LoadModel reads metadata first. Keep the potentially large binary snapshot after it.
    [JsonProperty(Order = -1)]
    internal ModelMetadata<T> ModelMetaData { get; private set; }

    /// <summary>
    /// Gets or sets the bias detector used for ethical AI evaluation.
    /// </summary>
    /// <value>An implementation of IBiasDetector&lt;T&gt; for detecting bias in model predictions, or null if not configured.</value>
    internal IBiasDetector<T>? BiasDetector { get; private set; }

    /// <summary>
    /// Gets or sets the fairness evaluator used for ethical AI evaluation.
    /// </summary>
    /// <value>An implementation of IFairnessEvaluator&lt;T&gt; for evaluating fairness metrics, or null if not configured.</value>
    internal IFairnessEvaluator<T>? FairnessEvaluator { get; private set; }

    /// <summary>
    /// Gets or sets the interpretability options for model explanation methods.
    /// </summary>
    /// <value>The configured interpretability options, or null if not configured.</value>
    internal InterpretabilityOptions? InterpretabilityOptions { get; private set; }

    /// <summary>
    /// Gets or sets the tokenizer used for text processing.
    /// </summary>
    /// <value>An implementation of ITokenizer for encoding/decoding text, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The tokenizer converts text into tokens (numbers) that the model can process.
    ///
    /// When working with text-based models:
    /// - Text must be tokenized before being fed into the model
    /// - The tokenizer stores the vocabulary mapping between tokens and IDs
    /// - Use the Tokenize() method to convert text to tokens for inference
    ///
    /// Example usage:
    /// <code>
    /// var result = modelResult.Tokenize("Hello world");
    /// // result contains token IDs, attention masks, etc.
    /// </code>
    /// </para>
    /// </remarks>
    internal ITokenizer? Tokenizer { get; private set; }

    /// <summary>
    /// The token ids that end <see cref="GenerateText(string, AiDotNet.NeuralNetworks.Generation.TextGenerationOptions)"/> by default, in addition to the tokenizer's EOS token:
    /// every <c>eos_token_id</c> the loaded checkpoint's config declares (Llama 3 lists both
    /// <c>&lt;|end_of_text|&gt;</c> and <c>&lt;|eot_id|&gt;</c>). Empty when the model was not loaded from a config.
    /// </summary>
    internal IReadOnlyList<int> GenerationStopTokenIds { get; private set; } = Array.Empty<int>();

    /// <summary>
    /// Gets or sets the tokenization configuration.
    /// </summary>
    internal TokenizationConfig? TokenizationConfig { get; private set; }

    /// <summary>
    /// Gets or sets the retriever used for RAG document retrieval during inference.
    /// </summary>
    /// <value>An implementation of IRetriever&lt;T&gt; for retrieving documents, or null if RAG is not configured.</value>
    internal IRetriever<T>? RagRetriever { get; private set; }

    /// <summary>
    /// Gets or sets the reranker used for RAG document reranking during inference.
    /// </summary>
    /// <value>An implementation of IReranker&lt;T&gt; for reranking documents, or null if RAG is not configured.</value>
    internal IReranker<T>? RagReranker { get; private set; }

    /// <summary>
    /// Gets or sets the generator used for RAG answer generation during inference.
    /// </summary>
    /// <value>An implementation of IGenerator&lt;T&gt; for generating answers, or null if RAG is not configured.</value>
    internal IGenerator<T>? RagGenerator { get; private set; }

    /// <summary>
    /// Gets or sets the query processors used for RAG query preprocessing during inference.
    /// </summary>
    /// <value>Query processors for preprocessing queries, or null if not configured.</value>
    internal IEnumerable<IQueryProcessor>? QueryProcessors { get; private set; }

    /// <summary>
    /// Gets the chunking strategy configured for the RAG pipeline, or null if none was configured.
    /// </summary>
    /// <value>An <see cref="IChunkingStrategy"/> used to split documents into passages, or null.</value>
    public IChunkingStrategy? ChunkingStrategy { get; private set; }

    /// <summary>
    /// Gets the context compressor configured for the RAG pipeline, or null if none was configured.
    /// </summary>
    /// <value>An <see cref="IContextCompressor{T}"/> used to shrink retrieved context, or null.</value>
    public IContextCompressor<T>? ContextCompressor { get; private set; }

    /// <summary>
    /// Gets the document store backing vector retrieval, or null if none was configured.
    /// </summary>
    /// <value>An <see cref="IDocumentStore{T}"/> holding vectorized documents, or null.</value>
    /// <remarks>
    /// <para>
    /// This property is excluded from JSON serialization because it represents runtime storage
    /// infrastructure that must be reconfigured when the model is loaded.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public IDocumentStore<T>? DocumentStore { get; private set; }

    /// <summary>
    /// Gets or sets the knowledge graph for graph-enhanced retrieval.
    /// </summary>
    /// <value>A knowledge graph containing entities and relationships, or null if Graph RAG is not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The knowledge graph stores entities (like people, places, concepts) and their
    /// relationships. When you query the model, it can traverse these relationships to find related context
    /// that pure vector similarity might miss.
    /// </para>
    /// <para>
    /// This property is excluded from JSON serialization because it contains runtime infrastructure
    /// (graph store, file handles) that should be reconfigured when the model is loaded.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal KnowledgeGraph<T>? KnowledgeGraph { get; private set; }

    /// <summary>
    /// Gets or sets the graph store backend for persistent graph storage.
    /// </summary>
    /// <value>The graph storage backend, or null if Graph RAG is not configured.</value>
    /// <remarks>
    /// <para>
    /// This property is excluded from JSON serialization because it represents runtime storage
    /// infrastructure (file handles, WAL) that must be reconfigured when the model is loaded.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal IGraphStore<T>? GraphStore { get; private set; }

    /// <summary>
    /// Gets or sets the hybrid graph retriever for combined vector + graph retrieval.
    /// </summary>
    /// <value>A hybrid retriever combining vector similarity with graph traversal, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The hybrid retriever first finds similar documents using vector search,
    /// then expands the context by traversing the knowledge graph to find related entities. This provides
    /// richer context than pure vector search alone.
    /// </para>
    /// <para>
    /// This property is excluded from JSON serialization because it contains references to
    /// runtime infrastructure (knowledge graph, document store) that must be reconfigured when loaded.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal HybridGraphRetriever<T>? HybridGraphRetriever { get; private set; }

    /// <summary>
    /// Gets the knowledge graph processing results including trained embeddings,
    /// community structure, and link prediction evaluation.
    /// </summary>
    /// <value>Knowledge graph result, or null if ConfigureKnowledgeGraph was not used.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If you enabled advanced knowledge graph features via
    /// <c>ConfigureKnowledgeGraph()</c>, this property contains all the results:
    /// trained embeddings, detected communities, link prediction metrics, and the
    /// enhanced GraphRAG instance you can use for querying.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public KnowledgeGraphResult<T>? KnowledgeGraphResult { get; internal set; }

    /// <summary>
    /// Gets or sets the meta-learner used for few-shot adaptation and fine-tuning.
    /// </summary>
    /// <value>An implementation of IMetaLearner for meta-learning capabilities, or null if this is a standard supervised model.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If this model was trained using meta-learning, this property contains
    /// the meta-learner that can quickly adapt the model to new tasks with just a few examples.
    ///
    /// If this is null, the model was trained using standard supervised learning.
    /// </para>
    /// </remarks>
    internal IMetaLearner<T, TInput, TOutput>? MetaLearner { get; private set; }

    /// <summary>
    /// The model the last <see cref="Adapt"/> call produced with a meta-learner, which serves predictions until the
    /// next <see cref="Adapt"/>; null before any adaptation. It is session state and is not saved with the result.
    /// </summary>
    [JsonIgnore]
    private IModel<TInput, TOutput, ModelMetadata<T>>? _adaptedMetaModel;

    /// <summary>
    /// Gets or sets the results from meta-training.
    /// </summary>
    /// <value>Meta-training results containing performance history and statistics, or null if this is a standard supervised model.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If this model was meta-trained, this contains information about
    /// how the meta-training process went - loss curves, accuracy across tasks, etc.
    ///
    /// If this is null, the model was trained using standard supervised learning and you should
    /// check OptimizationResult instead.
    /// </para>
    /// </remarks>
    internal MetaTrainingResult<T>? MetaTrainingResult { get; private set; }

    /// <summary>
    /// Gets or sets the results from cross-validation.
    /// </summary>
    /// <value>Cross-validation results containing fold-by-fold performance metrics and aggregated statistics, or null if cross-validation was not performed.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If cross-validation was configured during model building, this contains
    /// detailed information about how the model performed across different subsets of the training data.
    /// This helps you understand:
    /// - How consistently the model performs across different data splits
    /// - Whether the model is overfitting or underfitting
    /// - The typical performance you can expect on new, unseen data
    ///
    /// The results include:
    /// - Performance metrics for each fold (R², RMSE, MAE, etc.)
    /// - Aggregated statistics across all folds (mean, standard deviation)
    /// - Feature importance scores averaged across folds
    /// - Timing information for training and evaluation
    ///
    /// If this is null, cross-validation was not performed, and you should rely on the
    /// OptimizationResult for performance metrics instead.
    ///
    /// Example usage:
    /// <code>
    /// if (result.CrossValidationResult != null)
    /// {
    ///     var avgR2 = result.CrossValidationResult.R2Stats.Mean;
    ///     var r2StdDev = result.CrossValidationResult.R2Stats.StandardDeviation;
    ///     Console.WriteLine($"R² = {avgR2} ± {r2StdDev}");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonProperty] // the setter is internal, so a load would skip it
    public CrossValidationResult<T, TInput, TOutput>? CrossValidationResult { get; internal set; }

    /// <summary>
    /// Values of the metrics supplied to <c>ConfigureRegressionMetric</c> /
    /// <c>ConfigureClassificationMetric</c>, keyed by metric name.
    /// </summary>
    /// <value>
    /// One entry per configured metric, computed on the held-out test partition. Empty when no
    /// metric was configured.
    /// </value>
    /// <remarks>
    /// <para>
    /// Separate from the built-in <c>ErrorStats</c>/<c>PredictionStats</c>, which are a fixed set
    /// computed for every run. These are the metrics the caller explicitly asked for.
    /// </para>
    /// <para>
    /// Computed on the TEST partition, not the training data — a metric read off the data the model
    /// fit is a measure of memorization, not of the generalization the caller is asking about.
    /// </para>
    /// <para><b>For Beginners:</b> If you called <c>ConfigureRegressionMetric(new MeanAbsoluteError…)</c>,
    /// this is where its value lands, under that metric's name.</para>
    /// </remarks>
    public IReadOnlyDictionary<string, T> ConfiguredMetrics => _configuredMetrics;

    private readonly Dictionary<string, T> _configuredMetrics = new();

    /// <summary>Records a configured metric's value. Called by the builder during Build.</summary>
    internal void SetConfiguredMetric(string name, T value) => _configuredMetrics[name] = value;

    /// <summary>
    /// Gets the clustering evaluation for this model, or <c>null</c> when the built model is not a
    /// clustering model.
    /// </summary>
    /// <value>
    /// The internal cluster-validity indices (Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn,
    /// Connectivity) computed on the training data and its learned cluster assignments, plus external
    /// indices (Adjusted Rand, NMI, V-Measure, Fowlkes-Mallows) when ground-truth labels were supplied,
    /// plus cluster count and sizes. <c>null</c> for non-clustering models.
    /// </value>
    /// <remarks>
    /// <para>
    /// Every clustering model is auto-evaluated: the standard internal indices run without any
    /// configuration. <c>ConfigureClusterMetric</c> / <c>ConfigureExternalClusterMetric</c> add custom
    /// indices to that set rather than replacing it. The same values are also mirrored, by name, into
    /// <see cref="ConfiguredMetrics"/> for uniform access.
    /// </para>
    /// <para>
    /// Cluster validity is intrinsically an in-sample measure — it scores the geometry of the
    /// assignments the model produced — so unlike <see cref="ConfiguredMetrics"/> for supervised models
    /// this is computed on the fitted data, not a held-out partition.
    /// </para>
    /// </remarks>
    public Clustering.Evaluation.ClusteringEvaluationResult? ClusteringEvaluation { get; private set; }

    /// <summary>Records the clustering evaluation. Called by the builder during Build.</summary>
    internal void SetClusteringEvaluation(Clustering.Evaluation.ClusteringEvaluationResult evaluation)
        => ClusteringEvaluation = evaluation;

    /// <summary>
    /// The financial evaluation of a forecasting/financial model — how its held-out predictions would have
    /// performed as a trading signal (directional accuracy, strategy Sharpe/Sortino, max drawdown, profit
    /// factor, information coefficient), or <c>null</c> when the model is not a financial/forecasting family
    /// or the evaluation could not be computed.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The analogue of <see cref="ClusteringEvaluation"/> for a clustering model: it runs automatically
    /// whenever the trained model is a financial or time-series forecasting family, scoring the forecaster on
    /// money rather than error alone. The individual metric values are also copied into
    /// <see cref="ConfiguredMetrics"/> for uniform access.
    /// </para>
    /// <para>
    /// Computed on the held-out test partition (predicted vs realized) when one is available — so it is
    /// out-of-sample in that case; the direct-training path falls back to the training partition when no
    /// held-out split exists. The model's level forecasts are differenced to per-step changes first, so the
    /// strategy goes long when the model forecasts a rise above the last realized value.
    /// </para>
    /// </remarks>
    public Finance.Evaluation.FinancialEvaluationResult? FinancialEvaluation { get; private set; }

    /// <summary>Records the financial evaluation. Called by the builder during Build.</summary>
    internal void SetFinancialEvaluation(Finance.Evaluation.FinancialEvaluationResult evaluation)
        => FinancialEvaluation = evaluation;

    /// <summary>
    /// The attributed drift assessment computed on the held-out test stream, or <c>null</c> when no drift
    /// detector was configured via <c>ConfigureDriftDetection(...)</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The monitor is calibrated on the training residuals, then the test residuals and predictions are
    /// streamed through it. The report says whether the held-out stream already drifts from what the
    /// model learned, and attributes it to <b>concept</b> drift (errors shifting) or <b>covariate</b>
    /// drift (prediction distribution shifting). See <see cref="DriftMonitor"/> for the live handle.
    /// </para>
    /// </remarks>
    public DriftDetection.DriftReport? DriftReport { get; private set; }

    /// <summary>
    /// The drift monitor calibrated during Build, or <c>null</c> when no drift detector was configured.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Surfaced so production code can keep streaming live <c>(predicted, actual)</c> pairs through the
    /// same monitor (<c>Observe</c>) that was calibrated on this model's training data, continuing the
    /// concept/covariate attribution past deployment.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public DriftDetection.DriftMonitor<T>? DriftMonitor { get; private set; }

    /// <summary>Records the drift monitoring artifacts. Called by the builder during Build.</summary>
    internal void SetDriftMonitoring(DriftDetection.DriftReport report, DriftDetection.DriftMonitor<T> monitor)
    {
        DriftReport = report;
        DriftMonitor = monitor;
    }

    /// <summary>
    /// The active-learning ranking and selected batch, or <c>null</c> when no active-learning strategy was
    /// configured via <c>ConfigureActiveLearning(...)</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The configured strategy scores the unlabeled pool by informativeness; the batch is then chosen with
    /// a diversity/redundancy penalty (BADGE / facility-location style) measured in the strongest available
    /// space (gradient embeddings, a model representation, or input features) so it covers the pool rather
    /// than collecting near-duplicate uncertain samples.
    /// </para>
    /// </remarks>
    public ActiveLearning.ActiveLearningSelection<T>? ActiveLearningSelection { get; private set; }

    /// <summary>Records the active-learning selection. Called by the builder during Build.</summary>
    internal void SetActiveLearningSelection(ActiveLearning.ActiveLearningSelection<T> selection)
        => ActiveLearningSelection = selection;

    /// <summary>
    /// The outcome of learning this task under continual learning, or <c>null</c> when
    /// <c>ConfigureContinualLearning(...)</c> was not used.
    /// </summary>
    /// <remarks>Training loss/accuracy for the current task plus its regularization history and, once
    /// prior tasks exist, the average accuracy retained on them.</remarks>
    public ContinualLearning.Results.ContinualLearningResult<T>? ContinualLearningResult { get; private set; }

    /// <summary>
    /// The continual-learning retention report across all tasks learned so far, or <c>null</c> when
    /// continual learning was not used.
    /// </summary>
    /// <remarks>
    /// <para>
    /// After learning the current task, every task seen so far is re-evaluated: per-task retained
    /// accuracy, average accuracy, average forgetting, and forward/backward transfer. Surfacing this by
    /// default is what makes the facade's continual learning more actionable than libraries that only
    /// train — you can see whether prior knowledge was preserved.
    /// </para>
    /// </remarks>
    public ContinualLearning.Results.ContinualEvaluationResult<T>? ContinualLearningReport { get; private set; }

    /// <summary>Records the continual-learning artifacts. Called by the builder during Build.</summary>
    internal void SetContinualLearning(
        ContinualLearning.Results.ContinualLearningResult<T> result,
        ContinualLearning.Results.ContinualEvaluationResult<T>? report)
    {
        ContinualLearningResult = result;
        ContinualLearningReport = report;
    }

    /// <summary>
    /// The self-supervised pretraining report, or <c>null</c> when no SSL method was configured (or an
    /// explicit pretrain action was used instead of the default loop).
    /// </summary>
    /// <remarks>
    /// The loss trajectory, a representation-collapse check (the classic BYOL/SimSiam failure a falling
    /// loss can hide), and — when labels are available — a linear-probe quality estimate of the learned
    /// representations.
    /// </remarks>
    public SelfSupervisedLearning.SelfSupervisedLearningPretrainingResult<T>? SelfSupervisedLearningPretrainingResult { get; private set; }

    /// <summary>Records the self-supervised pretraining report. Called by the builder during Build.</summary>
    internal void SetSelfSupervisedLearningPretrainingResult(
        SelfSupervisedLearning.SelfSupervisedLearningPretrainingResult<T> result)
        => SelfSupervisedLearningPretrainingResult = result;

    /// <summary>
    /// The model explainer configured via <c>ConfigureModelExplainer(...)</c>, or <c>null</c> when none
    /// was. Bound to the model, so callers can run per-instance explanations (SHAP, integrated gradients,
    /// …) on demand.
    /// </summary>
    [JsonIgnore]
    public Interfaces.IModelExplainer<T>? ModelExplainer { get; private set; }

    /// <summary>
    /// The auto-audit of explanation faithfulness, or <c>null</c> when no model explainer was configured.
    /// Reports whether the highlighted features actually drive the model's output — the trust check
    /// mainstream explainability libraries omit.
    /// </summary>
    public Interpretability.ExplanationFaithfulnessReport<T>? ExplanationFaithfulness { get; private set; }

    /// <summary>Records the explainability artifacts. Called by the builder during Build.</summary>
    internal void SetExplainability(
        Interfaces.IModelExplainer<T>? explainer,
        Interpretability.ExplanationFaithfulnessReport<T>? faithfulness)
    {
        ModelExplainer = explainer;
        ExplanationFaithfulness = faithfulness;
    }

    /// <summary>
    /// The empirical adversarial-robustness audit, or <c>null</c> when no attack was configured via
    /// <c>ConfigureAdversarialAttack(...)</c>.
    /// </summary>
    /// <remarks>
    /// The configured attack is run against the trained model over a sweep of perturbation budgets; the
    /// report gives an accuracy-versus-budget robustness curve, the robustness margin (mean perturbation
    /// needed to fool the model), and the clean-versus-robust accuracy gap.
    /// </remarks>
    public AdversarialRobustness.AdversarialRobustnessReport<T>? AdversarialRobustness { get; private set; }

    /// <summary>Records the adversarial-robustness audit. Called by the builder during Build.</summary>
    internal void SetAdversarialRobustnessReport(AdversarialRobustness.AdversarialRobustnessReport<T> report)
        => AdversarialRobustness = report;

    /// <summary>
    /// The certified-robustness audit, or <c>null</c> when no certified defense was configured via
    /// <c>ConfigureCertifiedDefense(...)</c>.
    /// </summary>
    /// <remarks>
    /// Certified accuracy (a guaranteed lower bound on robustness) with mean/median certified radius, and
    /// — when an adversarial attack is also configured — the certified-vs-empirical sandwich bounding the
    /// true robustness at the same perturbation budget.
    /// </remarks>
    public AdversarialRobustness.CertifiedRobustnessReport<T>? CertifiedRobustness { get; private set; }

    /// <summary>Records the certified-robustness audit. Called by the builder during Build.</summary>
    internal void SetCertifiedRobustnessReport(AdversarialRobustness.CertifiedRobustnessReport<T> report)
        => CertifiedRobustness = report;

    /// <summary>
    /// The model-compression audit, or <c>null</c> when no strategy was configured via
    /// <c>ConfigureModelCompressionStrategy(...)</c> or the model has no compressible parameters.
    /// </summary>
    /// <remarks>
    /// The configured strategy is applied to the trained weights and the decompressed weights are loaded back
    /// into a rebuilt model that is re-evaluated on the prepared data, so accuracy retention is a real measure
    /// of predictive fit. The report gives the size-versus-accuracy trade-off at full compression, a
    /// sensitivity-aware Pareto frontier, weight reconstruction error, and the knee (most compression within a
    /// retention tolerance).
    /// </remarks>
    public AiDotNet.ModelCompression.ModelCompressionReport<T>? ModelCompression { get; private set; }

    /// <summary>Records the model-compression audit. Called by the builder during Build.</summary>
    internal void SetModelCompressionReport(AiDotNet.ModelCompression.ModelCompressionReport<T> report)
        => ModelCompression = report;

    /// <summary>
    /// The time-series decomposition audit, or <c>null</c> when no decomposition was configured via
    /// <c>ConfigureTimeSeriesDecomposition(...)</c> or the target could not be analyzed.
    /// </summary>
    /// <remarks>
    /// Grades the configured decomposition rather than only returning components: trend and seasonal strength,
    /// whether the residual still carries structure the decomposition missed, additive reconstruction fidelity,
    /// and a held-out forecast-skill comparison of decomposition-based forecasting against a random-walk baseline.
    /// </remarks>
    public DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionReport<T>? TimeSeriesDecomposition { get; private set; }

    /// <summary>Records the time-series decomposition audit. Called by the builder during Build.</summary>
    internal void SetTimeSeriesDecompositionReport(DecompositionMethods.TimeSeriesDecomposition.TimeSeriesDecompositionReport<T> report)
        => TimeSeriesDecomposition = report;

    /// <summary>
    /// Gets the AutoML summary for this model, if AutoML was used during building.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property contains a redacted summary of the AutoML search (trial outcomes and scores),
    /// and intentionally excludes hyperparameter values and other proprietary details.
    /// </para>
    /// <para><b>For Beginners:</b> If you enabled AutoML, this tells you how the automatic search went.</para>
    /// </remarks>
    [JsonProperty] // the setter is internal, so a load would skip it
    public AutoMLRunSummary? AutoMLSummary { get; internal set; }

    /// <summary>
    /// Gets the most recent benchmark report produced for this model, if available.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is populated when benchmarking is enabled through the facade (for example,
    /// <c>AiModelBuilder.ConfigureBenchmarking(...)</c>) or when
    /// <see cref="EvaluateBenchmarksAsync(BenchmarkingOptions, CancellationToken)"/> is called.
    /// </para>
    /// <para><b>For Beginners:</b> This is the "report card" from running standardized benchmark suites.</para>
    /// </remarks>
    public BenchmarkReport? BenchmarkReport { get; internal set; }

    [JsonIgnore]
    internal BenchmarkingOptions? ConfiguredBenchmarkingOptions { get; private set; }

    /// <summary>
    /// Gets the profiling report captured during training and/or inference, if profiling was enabled.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This helps you see where time was spent during model build and prediction.</para>
    /// </remarks>
    public ProfileReport? ProfilingReport { get; internal set; }

    /// <summary>
    /// Gets the weight-streaming activity report from the underlying
    /// <c>WeightRegistry</c> if streaming was engaged during the build
    /// (whether explicitly via <see cref="AiDotNet.AiModelBuilder{T,TInput,TOutput}.ConfigureWeightStreaming"/>
    /// or auto-detected from parameter count). Null when streaming
    /// stayed off (the common case for models that fit in RAM). Issue
    /// #1222 task #186.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> When AiDotNet pages model weights to
    /// disk to fit in your RAM (called "weight streaming", needed for
    /// foundation-scale models like PaLM-E 562B), this report tells you
    /// what actually happened: how many cold disk reads were needed,
    /// how many evictions the LRU pool performed, how often the
    /// prefetcher had the right weights ready vs. caught short. High
    /// eviction counts with low prefetch hits suggest you should bump
    /// the pool capacity; high disk-read counts with stable evictions
    /// means you're at steady-state. For small models (under 10B
    /// parameters by default) this stays null.</para>
    /// </remarks>
    [JsonProperty] // the setter is internal, so a load would skip it
    public AiDotNet.Deployment.Configuration.WeightStreamingReport? WeightStreamingReport { get; internal set; }

    /// <summary>
    /// Gets or sets the LoRA configuration for parameter-efficient fine-tuning.
    /// </summary>
    /// <value>LoRA configuration for adaptation, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> LoRA (Low-Rank Adaptation) enables efficient fine-tuning by
    /// adding small "adapter" layers instead of retraining all parameters. This makes Adapt()
    /// and FineTune() much faster and require less memory.
    ///
    /// If null, adaptation will train all model parameters (standard fine-tuning).
    /// </para>
    /// </remarks>
    internal ILoRAConfiguration<T>? LoRAConfiguration { get; private set; }

    /// <summary>
    /// Gets the deployment configuration for model export, caching, versioning, A/B testing, and telemetry.
    /// </summary>
    /// <value>Deployment configuration aggregating all deployment-related settings, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This contains all deployment-related settings configured during model building,
    /// including:
    /// - Quantization: Model compression settings (Float16/Int8)
    /// - Caching: Model caching and eviction policies
    /// - Versioning: Model version management
    /// - A/B Testing: Traffic splitting between model versions
    /// - Telemetry: Performance monitoring and metrics
    /// - Export: Platform-specific export settings
    ///
    /// These settings enable advanced deployment features like exporting models for mobile devices,
    /// managing multiple model versions, and monitoring production performance.
    ///
    /// If null, deployment features were not configured and will use defaults when needed.
    /// </para>
    /// </remarks>
    internal DeploymentConfiguration? DeploymentConfiguration { get; private set; }

    /// <summary>
    /// Gets information about model quantization, including strategy, bit width, and compression statistics.
    /// </summary>
    /// <value>A QuantizationInfo object containing quantization details, or null if quantization was not applied.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Quantization compresses the model by using fewer bits per weight.
    ///
    /// This property tells you:
    /// - Whether the model was quantized (IsQuantized)
    /// - What strategy was used (GPTQ, AWQ, SmoothQuant, etc.)
    /// - How much compression was achieved (CompressionRatio)
    /// - The bit width used (e.g., 4-bit, 8-bit)
    ///
    /// A model quantized to 4-bit can be 4x smaller than the original 32-bit model
    /// while maintaining most of its accuracy.
    /// </para>
    /// </remarks>
    [JsonProperty]
    public QuantizationInfo? QuantizationInfo { get; internal set; }

    /// <summary>
    /// Gets the total number of layers in the model, if the model supports layer-level access.
    /// </summary>
    /// <value>The layer count, or null if the model does not implement <see cref="ILayeredModel{T}"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Neural networks are made up of layers stacked on top of each other.
    /// This property tells you how many layers the model has. If null, the model doesn't support
    /// layer-level inspection (for example, it might be a linear regression model).</para>
    /// </remarks>
    [JsonProperty]
    public int? LayerCount { get; internal set; }

    /// <summary>
    /// Gets a summary of layer categories in this model, showing how many layers belong to each category.
    /// </summary>
    /// <value>A dictionary mapping <see cref="LayerCategory"/> to count, or null if the model does not implement <see cref="ILayeredModel{T}"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This gives you a quick overview of the model's architecture by
    /// counting how many layers of each type it has. For example, you might see:
    /// Dense: 3, Normalization: 2, Activation: 3, Regularization: 1.
    ///
    /// This is useful for:
    /// - Understanding the model structure at a glance
    /// - Comparing architectures between models
    /// - Planning per-category operations like mixed-precision quantization
    /// </para>
    /// </remarks>
    [JsonProperty("LayerCategorySummary")]
    private Dictionary<LayerCategory, int>? _layerCategorySummary;

    /// <inheritdoc cref="_layerCategorySummary"/>
    [JsonIgnore]
    public IReadOnlyDictionary<LayerCategory, int>? LayerCategorySummary => _layerCategorySummary;

    /// <summary>
    /// Gets the total number of trainable parameters across all layers.
    /// </summary>
    /// <value>The total trainable parameter count, or null if the model does not implement <see cref="ILayeredModel{T}"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Parameters are the numbers that the model learns during training.
    /// More parameters generally means a more powerful model, but also requires more memory
    /// and computing power. This property tells you how many trainable parameters the model has.</para>
    /// </remarks>
    [JsonProperty]
    public long? TotalTrainableParameters { get; internal set; }

    /// <summary>
    /// Gets the total estimated FLOPs (floating-point operations) for a single forward pass.
    /// </summary>
    /// <value>The estimated FLOPs, or null if the model does not implement <see cref="ILayeredModel{T}"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> FLOPs measure how much computation the model needs to make
    /// a prediction. Higher FLOPs means the model takes longer to run. This is useful for
    /// estimating inference time and planning deployment on specific hardware.</para>
    /// </remarks>
    [JsonProperty]
    public long? TotalEstimatedFlops { get; internal set; }

    /// <summary>
    /// Gets the JIT-compiled prediction function for accelerated inference.
    /// </summary>
    /// <value>A compiled function for fast predictions, or null if JIT compilation was not enabled or not supported.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an optimized, pre-compiled version of your model's prediction logic.
    ///
    /// When JIT compilation is enabled and the model supports it:
    /// - The model's computation graph is compiled to fast native code during building
    /// - This compiled function is stored here
    /// - Predict() automatically uses it for 5-10x faster predictions
    ///
    /// If this is null:
    /// - JIT was not enabled during model building, OR
    /// - The model doesn't support JIT compilation (e.g., layer-based neural networks)
    /// - Predictions use the normal execution path (still works, just not JIT-accelerated)
    ///
    /// The JIT-compiled function takes an array of Tensor&lt;T&gt; inputs and returns an array of Tensor&lt;T&gt; outputs,
    /// matching the model's computation graph structure.
    /// </para>
    /// </remarks>
    [JsonIgnore]  // Don't serialize - will need to be recompiled after deserialization
    private Func<Tensor<T>[], Tensor<T>[]>? JitCompiledFunction { get; set; }

    [JsonProperty]
    private AiDotNet.Configuration.InferenceOptimizationConfig? InferenceOptimizationConfig { get; set; }

    /// <summary>JIT compilation config carried from the builder.</summary>
    [JsonProperty]
    private AiDotNet.Configuration.JitCompilationConfig? JitCompilationConfig { get; set; }

    /// <summary>
    /// Unified compilation, CUDA-Graph, derived-weight caching, precision-tier, and Direct-PTX options carried from
    /// <c>AiModelBuilder.ConfigureCompilation</c>.
    /// </summary>
    [JsonIgnore]
    public AiDotNet.Models.Options.CompilationOptions CompilationOptions
    {
        get => _compilationOptions ??= AiDotNet.Models.Options.CompilationOptions.Default;
        private set => _compilationOptions = value;
    }

    /// <summary>
    /// Serialized backing store for <see cref="CompilationOptions"/>. It has no initializer, so after deserialization a
    /// null value means the payload predates the member, which lets <see cref="Deserialize"/> migrate a legacy
    /// compilation opt-out (a saved <c>JitCompilationConfig</c> with <c>Enabled = false</c>) to <c>Eager</c>.
    /// </summary>
    [JsonProperty("CompilationOptions")]
    private AiDotNet.Models.Options.CompilationOptions? _compilationOptions;
    /// <summary>Builder's determinism policy, re-asserted on every Predict.</summary>
    [JsonProperty]
    private bool AllowNondeterminism { get; set; }

    /// <summary>
    /// Guards result-level inference-optimization setup: cloning the source model and building its
    /// <see cref="InferenceOptimizer{T}"/>.
    /// </summary>
    /// <remarks>
    /// LOCK ORDER -- SEQUENCE LOCK FIRST, THEN THIS ONE. An inference session takes its own
    /// <c>_sequenceLock</c> and then reaches in here, because every sequence clones the same source
    /// model and model cloning resolves lazy layer state that is not safe to enumerate concurrently.
    /// Nothing may take this lock and then reach into a sequence: that is the inversion, and it
    /// deadlocks the process. <c>EnsureStatelessInferenceOptimizationsInitialized</c> takes only this
    /// lock, which is why no inversion exists today.
    ///
    /// The cost of that ordering is real and deliberate: holding this lock across <c>Clone()</c> and
    /// <c>OptimizeForInference</c> serializes sequence initialization across the whole result, and
    /// also blocks stateless Predict initialization. It buys clone safety. A serving workload that
    /// opens many sequences at once should measure the startup contention before relying on it in a
    /// latency-sensitive path -- steady-state Predict is unaffected, since both paths check their
    /// initialized flag before taking any lock.
    /// </remarks>
    [JsonIgnore]
    private readonly object _inferenceOptimizationLock = new();

    [JsonIgnore]
    private InferenceOptimizer<T>? _inferenceOptimizer;

    [JsonIgnore]
    private NeuralNetworkBase<T>? _inferenceOptimizedNeuralModel;

    /// <summary>
    /// True when <see cref="_inferenceOptimizedNeuralModel"/> is a copy this result made (the optimizer
    /// cloned <see cref="Model"/> before rewriting it) rather than <see cref="Model"/> itself. Only an owned
    /// copy is disposed with the result; the wrapped model is released through <see cref="Model"/>.
    /// </summary>
    [JsonIgnore]
    private bool _ownsInferenceOptimizedNeuralModel;

    [JsonIgnore]
    private bool _inferenceOptimizationsInitialized;

    // Serving assembly uses InternalsVisibleTo; keep this internal to avoid expanding user-facing API surface.
    internal AiDotNet.Configuration.InferenceOptimizationConfig? GetInferenceOptimizationConfigForServing()
        => InferenceOptimizationConfig;

    // Live user-supplied speculative-decoding draft (builder ConfigureSpeculativeDecoding). Not serialized
    // (live object); the serving wrapper threads it into the continuous-batching engine for in-process serving.
    [JsonIgnore]
    private AiDotNet.Inference.SpeculativeDecoding.IDraftModel<T>? ServingDraftModel { get; set; }

    internal AiDotNet.Inference.SpeculativeDecoding.IDraftModel<T>? GetDraftModelForServing()
        => ServingDraftModel;

    internal ISafetyFilter<T>? SafetyFilter { get; private set; }

    /// <summary>
    /// Replaces the safety filter: the one built from <c>AdversarialRobustnessOptions</c> at build, or null to
    /// remove filtering (<c>EnableSafetyFiltering</c> false).
    /// </summary>
    internal void SetSafetyFilter(ISafetyFilter<T>? filter)
    {
        SafetyFilter = filter;
    }

    /// <summary>
    /// Gets the composable safety pipeline for content safety evaluation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The safety pipeline provides modular content safety checks across text, image,
    /// audio, and video modalities. It is configured via
    /// <c>AiModelBuilder.ConfigureSafety()</c> and constructed automatically during build.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Use this to run safety checks on arbitrary content:
    /// <code>
    /// var report = result.SafetyPipeline?.EvaluateText("some user input");
    /// if (report != null &amp;&amp; !report.IsSafe)
    ///     Console.WriteLine($"Unsafe: {report.HighestSeverity}");
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public AiDotNet.Safety.SafetyPipeline<T>? SafetyPipeline { get; internal set; }

    /// <summary>
    /// Gets the reasoning configuration for advanced Chain-of-Thought, Tree-of-Thoughts, and Self-Consistency reasoning.
    /// </summary>
    /// <value>Reasoning configuration for advanced reasoning capabilities, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This configuration enables advanced reasoning capabilities that make AI
    /// models "think step by step" instead of giving quick answers that might be wrong.
    ///
    /// When reasoning is configured:
    /// - Use ReasonAsync() to solve complex problems with step-by-step reasoning
    /// - Use QuickReasonAsync() for fast answers to simple problems
    /// - Use DeepReasonAsync() for thorough analysis of complex problems
    ///
    /// The reasoning configuration controls:
    /// - How many reasoning steps to take
    /// - Whether to explore multiple solution paths (Tree-of-Thoughts)
    /// - Whether to verify answers with multiple attempts (Self-Consistency)
    /// - Step verification and refinement options
    ///
    /// If null, reasoning features were not configured. You can still use reasoning by providing
    /// configuration directly to ReasonAsync(), but you must have agent configuration set up.
    /// </para>
    /// </remarks>
    internal ReasoningConfig? ReasoningConfig { get; private set; }

    #region Prompt Engineering Properties

    /// <summary>
    /// Gets or sets the prompt template used for generating prompts during inference.
    /// </summary>
    /// <value>An implementation of IPromptTemplate for structured prompt generation, or null if not configured.</value>
    /// <remarks>
    /// <para>
    /// The prompt template defines the structure and format of prompts sent to language models.
    /// It supports variable interpolation, allowing dynamic content to be inserted into a predefined template.
    /// </para>
    /// <para><b>For Beginners:</b> A prompt template is like a form letter with blanks that get filled in.
    ///
    /// Instead of writing a complete prompt every time, you create a template:
    /// <code>
    /// "Translate {text} from {source_language} to {target_language}"
    /// </code>
    ///
    /// Then fill in the blanks at runtime:
    /// <code>
    /// var result = model.FormatPrompt(new {
    ///     text = "Hello",
    ///     source_language = "English",
    ///     target_language = "Spanish"
    /// });
    /// // Result: "Translate Hello from English to Spanish"
    /// </code>
    ///
    /// Benefits:
    /// - Consistent prompt structure
    /// - Easy to update prompts without changing code
    /// - Supports complex multi-part prompts (system, user, assistant)
    /// </para>
    /// </remarks>
    internal IPromptTemplate? PromptTemplate { get; private set; }


    /// <summary>
    /// Gets or sets the prompt optimizer used for automatic prompt improvement.
    /// </summary>
    /// <value>An implementation of IPromptOptimizer&lt;T&gt; for prompt optimization, or null if not configured.</value>
    /// <remarks>
    /// <para>
    /// The prompt optimizer automatically improves prompts to achieve better results.
    /// Different optimization strategies include:
    /// - Gradient-based optimization (GRIPS, APE)
    /// - Evolutionary algorithms (genetic algorithms, particle swarm)
    /// - Bayesian optimization for efficient hyperparameter tuning
    /// - OPRO (Optimization by PRompting) using LLMs to improve prompts
    /// </para>
    /// <para><b>For Beginners:</b> A prompt optimizer automatically improves your prompts.
    ///
    /// Instead of manually tweaking prompts through trial and error, the optimizer:
    /// <code>
    /// // Before optimization:
    /// "Summarize this text"
    /// // Accuracy: 65%
    ///
    /// // After optimization:
    /// "Provide a concise summary of the main points in the following text,
    /// focusing on key facts and conclusions. Be specific and avoid generalities."
    /// // Accuracy: 89%
    /// </code>
    ///
    /// The optimizer uses various strategies to find the best prompt wording,
    /// structure, and examples for your specific task.
    /// </para>
    /// </remarks>
    internal IPromptOptimizer<T>? PromptOptimizer { get; private set; }

    /// <summary>
    /// Gets or sets the few-shot example selector for dynamic example selection.
    /// </summary>
    /// <value>An implementation of IFewShotExampleSelector for selecting examples, or null if not configured.</value>
    /// <remarks>
    /// <para>
    /// The few-shot example selector dynamically chooses the most relevant examples
    /// to include in prompts based on the current input. Selection strategies include:
    /// - Semantic similarity (embedding-based matching)
    /// - MMR (Maximal Marginal Relevance) for diverse examples
    /// - N-gram overlap for lexical similarity
    /// - Random selection for baseline comparison
    /// </para>
    /// <para><b>For Beginners:</b> Few-shot learning shows the AI examples of what you want.
    ///
    /// Instead of explaining in words, you show examples:
    /// <code>
    /// // Without examples:
    /// "Classify the sentiment of this review"
    ///
    /// // With few-shot examples:
    /// "Classify sentiment:
    ///  Review: 'Loved it!' → Positive
    ///  Review: 'Terrible waste of money' → Negative
    ///  Review: 'It was okay, nothing special' → Neutral
    ///  Review: 'Best purchase ever!'"
    /// </code>
    ///
    /// The example selector automatically picks the best examples for each input,
    /// choosing examples that are similar or relevant to the current query.
    /// </para>
    /// </remarks>
    internal IFewShotExampleSelector<T>? FewShotExampleSelector { get; private set; }

    /// <summary>
    /// Gets or sets the prompt analyzer for measuring prompt metrics.
    /// </summary>
    /// <value>An implementation of IPromptAnalyzer for prompt analysis, or null if not configured.</value>
    /// <remarks>
    /// <para>
    /// The prompt analyzer provides metrics and validation for prompts before
    /// they are sent to the model. Analysis includes:
    /// - Token counting for cost estimation
    /// - Complexity scoring for prompt difficulty
    /// - Pattern detection (instruction, question, few-shot, etc.)
    /// - Validation for potential issues (injection, length, etc.)
    /// </para>
    /// <para><b>For Beginners:</b> The analyzer is like a spell-checker for prompts.
    ///
    /// Before sending a prompt to the AI (which costs money), the analyzer tells you:
    /// <code>
    /// var metrics = model.AnalyzePrompt("Your prompt here...");
    ///
    /// // Result is available in the returned value      // How many tokens
    /// // Result is available in the returned value    // Estimated API cost
    /// // Result is available in the returned value // How complex (0-1)
    /// // Result is available in the returned value
    /// </code>
    ///
    /// This helps you:
    /// - Avoid exceeding token limits
    /// - Estimate and control costs
    /// - Catch potential issues before API calls
    /// </para>
    /// </remarks>
    internal IPromptAnalyzer? PromptAnalyzer { get; private set; }

    /// <summary>
    /// Gets or sets the prompt compressor for reducing prompt length.
    /// </summary>
    /// <value>An implementation of IPromptCompressor for prompt compression, or null if not configured.</value>
    /// <remarks>
    /// <para>
    /// The prompt compressor reduces prompt length while preserving semantic meaning.
    /// Compression strategies include:
    /// - Redundancy removal (eliminate repetitive phrases)
    /// - Summarization (condense verbose content)
    /// - Selective context (keep most relevant information)
    /// - Token optimization (use shorter synonyms)
    /// </para>
    /// <para><b>For Beginners:</b> The compressor makes prompts shorter to save money.
    ///
    /// Shorter prompts = fewer tokens = lower costs:
    /// <code>
    /// // Before compression (80 tokens):
    /// "Please analyze the following document and provide a summary.
    ///  The document that you need to analyze is provided below.
    ///  When you analyze the document, focus on the main points."
    ///
    /// // After compression (25 tokens):
    /// "Summarize this document, focusing on main points:"
    /// </code>
    ///
    /// The compressor automatically:
    /// - Removes redundant phrases
    /// - Shortens verbose instructions
    /// - Preserves essential meaning
    /// - Reports compression metrics (tokens saved, cost savings)
    /// </para>
    /// </remarks>
    internal IPromptCompressor? PromptCompressor { get; private set; }

    #endregion

    #region Training Infrastructure Properties

    /// <summary>
    /// Gets or sets the experiment run associated with this model.
    /// </summary>
    /// <value>The experiment run that produced this model, or null if experiment tracking was not used.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides direct access to the training run for additional logging.
    ///
    /// You can use this to:
    /// - Log additional metrics after training (e.g., production performance)
    /// - Add notes about the model's behavior in production
    /// - Record artifacts like deployment logs or user feedback
    ///
    /// Example:
    /// <code>
    /// if (result.ExperimentRun != null)
    /// {
    ///     result.ExperimentRun.LogMetric("production_accuracy", 0.92);
    ///     result.ExperimentRun.AddNote("Deployed to production on 2024-01-15");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal IExperimentRun<T>? ExperimentRun { get; private set; }

    /// <summary>
    /// Gets or sets the experiment tracker used during training.
    /// </summary>
    /// <value>The experiment tracker for accessing other runs and experiments, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This gives you access to the experiment tracking system.
    ///
    /// You can use this to:
    /// - Compare this model with other training runs
    /// - Find the best-performing model from an experiment
    /// - Start new training runs based on this one
    ///
    /// Example:
    /// <code>
    /// if (result.ExperimentTracker != null)
    /// {
    ///     var allRuns = result.ExperimentTracker.ListRuns(experimentId);
    ///     var bestRun = allRuns.OrderByDescending(r => r.GetLatestMetric("accuracy")).First();
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal IExperimentTracker<T>? ExperimentTracker { get; private set; }

    /// <summary>
    /// Gets or sets the checkpoint manager for model persistence operations.
    /// </summary>
    /// <value>The checkpoint manager for saving and loading model checkpoints, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This manages saved copies of your model.
    ///
    /// You can use this to:
    /// - Save the model after making changes (like fine-tuning)
    /// - List all saved checkpoints
    /// - Load different versions of your model
    /// - Clean up old checkpoints to save disk space
    ///
    /// Example:
    /// <code>
    /// if (result.CheckpointManager != null)
    /// {
    ///     // Save current state
    ///     result.CheckpointManager.SaveCheckpoint("after_finetuning", model);
    ///
    ///     // List available checkpoints
    ///     var checkpoints = result.CheckpointManager.ListCheckpoints();
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal ICheckpointManager<T, TInput, TOutput>? CheckpointManager { get; private set; }

    /// <summary>
    /// Gets or sets the model registry for version and lifecycle management.
    /// </summary>
    /// <value>The model registry for managing model versions and stages, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is like a version control system for your models.
    ///
    /// You can use this to:
    /// - Promote this model from "Staging" to "Production"
    /// - Register fine-tuned versions as new model versions
    /// - Archive old models that are no longer needed
    /// - Compare performance across model versions
    ///
    /// Example:
    /// <code>
    /// if (result.ModelRegistry != null)
    /// {
    ///     // Promote to production
    ///     result.ModelRegistry.TransitionModelStage("my-model", 1, ModelStage.Production);
    ///
    ///     // Get current production model
    ///     var prodModel = result.ModelRegistry.GetProductionModel("my-model");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal IModelRegistry<T, TInput, TOutput>? ModelRegistry { get; private set; }

    /// <summary>
    /// Gets or sets the training monitor for accessing training diagnostics.
    /// </summary>
    /// <value>The training monitor containing training history and diagnostics, or null if not configured.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This gives you insights into how training went.
    ///
    /// You can use this to:
    /// - View learning curves (loss over time)
    /// - Check for signs of overfitting
    /// - Analyze gradient flow during training
    /// - Export training charts and reports
    ///
    /// Example:
    /// <code>
    /// if (result.TrainingMonitor != null)
    /// {
    ///     var history = result.TrainingMonitor.GetMetricsHistory();
    ///     var finalLoss = history["loss"].Last();
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    [JsonIgnore]
    internal ITrainingMonitor<T>? TrainingMonitor { get; private set; }

    /// <summary>
    /// Gets whether training stopped before running all configured epochs.
    /// </summary>
    /// <value><c>true</c> if training was aborted early; otherwise <c>false</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> <c>true</c> means training ended before completing every
    /// planned epoch — because a callback asked it to stop, the run was cancelled, or a health
    /// check detected a problem. Read <see cref="StopReason"/> to find out exactly why.</para>
    /// </remarks>
    public bool EarlyStopTriggered { get; internal set; }

    /// <summary>
    /// Gets a human-readable explanation of why training stopped early, or <c>null</c> when
    /// training ran to completion.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A short sentence such as "callback requested abort at epoch 2"
    /// explaining why training did not run all the way to the end. It is <c>null</c> when
    /// training finished normally.</para>
    /// </remarks>
    public string? StopReason { get; internal set; }

    /// <summary>
    /// Gets whether mixed-precision (FP16) training actually engaged during this run.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Mixed precision can make training faster, but only applies in
    /// certain setups. This is <c>true</c> only when it was requested AND actually took effect.
    /// See <see cref="MixedPrecisionStatus"/> for the full story.</para>
    /// </remarks>
    public bool MixedPrecisionEngaged { get; private set; }

    /// <summary>
    /// Gets a human-readable description of the mixed-precision outcome (for example
    /// "not requested", "engaged: FP16", or "ignored: T is not float").
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Explains in plain words what happened with mixed precision —
    /// whether it was off, turned on, or requested but skipped (and the reason it was skipped).</para>
    /// </remarks>
    public string? MixedPrecisionStatus { get; private set; }

    /// <summary>
    /// Gets or sets the hyperparameter optimization result.
    /// </summary>
    /// <value>Complete hyperparameter optimization results including all trials, or null if optimization was not used.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> If an optimizer searched for the best settings,
    /// this contains all the configurations it tried and how well each performed.
    ///
    /// You can use this to:
    /// - See which hyperparameters were most important
    /// - Find patterns in what made training successful
    /// - Continue optimization from where it left off
    ///
    /// Example:
    /// <code>
    /// if (result.HyperparameterOptimizationResult != null)
    /// {
    ///     var bestParams = result.HyperparameterOptimizationResult.BestParameters;
    ///     Console.WriteLine($"Best learning rate: {bestParams["learning_rate"]}");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    internal HyperparameterOptimizationResult<T>? HyperparameterOptimizationResult { get; private set; }

    /// <summary>
    /// Gets or sets the experiment run ID from experiment tracking.
    /// </summary>
    /// <value>The unique identifier for the training run, or null if experiment tracking was not used.</value>
    internal string? ExperimentRunId { get; private set; }

    /// <summary>
    /// Gets or sets the experiment ID that this run belongs to.
    /// </summary>
    /// <value>The experiment ID grouping related training runs, or null if experiment tracking was not used.</value>
    internal string? ExperimentId { get; private set; }

    /// <summary>
    /// Gets or sets the model version from the model registry.
    /// </summary>
    /// <value>The version number assigned to this model, or null if registry was not used.</value>
    internal int? ModelVersion { get; private set; }

    /// <summary>
    /// Gets or sets the registered model name in the model registry.
    /// </summary>
    /// <value>The name under which this model is registered, or null if registry was not used.</value>
    internal string? RegisteredModelName { get; private set; }

    /// <summary>
    /// Gets or sets the checkpoint path where the model was saved during training.
    /// </summary>
    /// <value>The path to the best or latest checkpoint, or null if checkpointing was not used.</value>
    internal string? CheckpointPath { get; private set; }

    /// <summary>
    /// Gets or sets the data version hash for the training data.
    /// </summary>
    /// <value>A hash uniquely identifying the training data, or null if data versioning was not used.</value>
    internal string? DataVersionHash { get; private set; }

    /// <summary>
    /// Gets or sets the hyperparameter optimization trial ID.
    /// </summary>
    /// <value>The trial ID that produced this model, or null if optimization was not used.</value>
    internal int? HyperparameterTrialId { get; private set; }

    /// <summary>
    /// Gets or sets the hyperparameters used for training.
    /// </summary>
    /// <value>A dictionary of hyperparameter names to values, or null if not tracked.</value>
    internal Dictionary<string, object>? Hyperparameters { get; private set; }

    /// <summary>
    /// Gets or sets the training metrics history.
    /// </summary>
    /// <value>A history of metrics recorded during training, or null if not tracked.</value>
    internal Dictionary<string, List<double>>? TrainingMetricsHistory { get; private set; }

    #endregion

    /// <summary>
    /// Initializes a new instance of the AiModelResult class using an options object for clean configuration.
    /// </summary>
    /// <param name="options">The configuration options containing all settings for the prediction model result.</param>
    /// <remarks>
    /// <para>
    /// This constructor provides a cleaner API by accepting a single options object instead of many parameters.
    /// It supports two initialization paths:
    /// </para>
    /// <list type="bullet">
    ///   <item><description><b>Standard path:</b> Set OptimizationResult and NormalizationInfo for regular trained models</description></item>
    ///   <item><description><b>Meta-learning path:</b> Set MetaLearner and MetaTrainingResult for meta-trained models</description></item>
    /// </list>
    /// <para><b>For Beginners:</b> This is the only way to create a AiModelResult.
    ///
    /// For a standard trained model:
    /// <code>
    /// var options = new AiModelResultOptions&lt;double, double[], double&gt;
    /// {
    ///     OptimizationResult = optimizationResult,
    ///     NormalizationInfo = normInfo,
    ///     BiasDetector = myBiasDetector
    /// };
    /// var result = new AiModelResult&lt;double, double[], double&gt;(options);
    /// </code>
    ///
    /// For a meta-trained model:
    /// <code>
    /// var options = new AiModelResultOptions&lt;double, double[], double&gt;
    /// {
    ///     MetaLearner = metaLearner,
    ///     MetaTrainingResult = metaResult,
    ///     LoRAConfiguration = loraConfig
    /// };
    /// var result = new AiModelResult&lt;double, double[], double&gt;(options);
    /// </code>
    ///
    /// Benefits:
    /// - Only set the options you need
    /// - Clear property names make code self-documenting
    /// - Easy to add new options without breaking existing code
    /// - IDE auto-completion helps discover available options
    /// </para>
    /// </remarks>
    internal AiModelResult(AiModelResultOptions<T, TInput, TOutput> options)
    {
        if (options is null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        // Fail fast at AiModelResult construction (i.e. Build time) if a
        // postprocessing pipeline was wired but never fitted. Previously
        // the unfitted pipeline rode through to AiModelResult.Predict and
        // threw on the first inference call, which surfaced the
        // misconfiguration at the wrong layer of the stack. AiModelBuilder
        // fits the pipeline before constructing AiModelResult (see
        // BuildSupervisedInternalAsync's postprocessing-fit block); if a
        // caller bypasses the builder and supplies a pipeline directly,
        // they must fit it first (review #1368).
        if (options.PostprocessingPipeline is not null
            && options.PostprocessingPipeline.Count > 0
            && !options.PostprocessingPipeline.IsFitted)
        {
            // Lazy-fit at construction time when the caller supplied a
            // training-target sample on PostprocessingFitSample. Keeps the
            // direct AiModelResultOptions construction path (federated /
            // meta-learning / distributed) ergonomic without forcing every
            // caller to thread a manual .Fit() call (review #1368 C6WMS).
            if (options.PostprocessingFitSample is not null)
            {
                options.PostprocessingPipeline.Fit(options.PostprocessingFitSample);
            }
            else
            {
                throw new InvalidOperationException(
                    "AiModelResult was constructed with a postprocessing pipeline that has not been fitted, " +
                    "and PostprocessingFitSample was not supplied. AiModelBuilder.BuildSupervisedInternalAsync " +
                    "fits the pipeline automatically; if you construct AiModelResultOptions directly, either " +
                    "(a) call PostprocessingPipeline.Fit(...) before passing the options to this ctor, or " +
                    "(b) set PostprocessingFitSample to a representative training-target sample so the ctor " +
                    "can lazy-fit. This check at Build time replaces the previous Predict-time throw " +
                    "(review #1368 C6WMS).");
            }
        }

        // Store the options for use by partial classes (e.g., TTA augmentation)
        Options = options;

        // Determine initialization path: meta-learning or standard
        var isMetaLearningPath = options.MetaLearner is not null;

        if (isMetaLearningPath)
        {
            // Meta-learning path: MetaLearner and MetaTrainingResult are required
            if (options.MetaLearner is null)
            {
                throw new ArgumentNullException(nameof(options), "MetaLearner cannot be null for meta-learning path");
            }

            if (options.MetaTrainingResult is null)
            {
                throw new ArgumentNullException(nameof(options), "MetaTrainingResult cannot be null for meta-learning path");
            }

            // Get model from meta-learner
            Model = options.MetaLearner.BaseModel;
            MetaLearner = options.MetaLearner;
            MetaTrainingResult = options.MetaTrainingResult;

            // Create default OptimizationResult for consistency
            OptimizationResult = options.OptimizationResult ?? new OptimizationResult<T, TInput, TOutput>();
            PreprocessingInfo = options.PreprocessingInfo;
            PostprocessingPipeline = options.PostprocessingPipeline;
            KnowledgeDistillationOptions = options.KnowledgeDistillationOptions;
        }
        else
        {
            // Standard path: OptimizationResult is required, PreprocessingInfo is optional
            if (options.OptimizationResult is null)
            {
                throw new ArgumentNullException(nameof(options), "OptimizationResult cannot be null");
            }

            Model = options.OptimizationResult.BestSolution;
            OptimizationResult = options.OptimizationResult;
            PreprocessingInfo = options.PreprocessingInfo;
            PostprocessingPipeline = options.PostprocessingPipeline;
            KnowledgeDistillationOptions = options.KnowledgeDistillationOptions;
            MetaLearner = options.MetaLearner;
            MetaTrainingResult = options.MetaTrainingResult;
        }

        TextVectorizer = options.TextVectorizer;
        EmbeddingModel = options.EmbeddingModel;
        SegmentationVisualization = options.SegmentationVisualization;

        ModelMetaData = Model?.GetModelMetadata() ?? new();

        // Ethical AI and fairness
        BiasDetector = options.BiasDetector;
        FairnessEvaluator = options.FairnessEvaluator;
        InterpretabilityOptions = options.InterpretabilityOptions;

        // Tokenization
        Tokenizer = options.Tokenizer;
        TokenizationConfig = options.TokenizationConfig;
        GenerationStopTokenIds = options.GenerationStopTokenIds;

        // Program Synthesis (optional)
        ProgramSynthesisModel = options.ProgramSynthesisModel;
        ProgramSynthesisServingClientOptions = options.ProgramSynthesisServingClientOptions;
        CodeSyntaxProvider = options.CodeSyntaxProvider;
        ProgramSynthesisServingClient =
            options.ProgramSynthesisServingClient ??
            (options.ProgramSynthesisServingClientOptions is not null
                ? new AiDotNet.ProgramSynthesis.Serving.ProgramSynthesisServingClient(options.ProgramSynthesisServingClientOptions)
                : null);

        // RAG (Retrieval Augmented Generation)
        RagRetriever = options.RagRetriever;
        RagReranker = options.RagReranker;
        RagGenerator = options.RagGenerator;
        QueryProcessors = options.QueryProcessors;
        ChunkingStrategy = options.ChunkingStrategy;
        ContextCompressor = options.ContextCompressor;
        DocumentStore = options.DocumentStore;

        // Graph RAG
        KnowledgeGraph = options.KnowledgeGraph;
        GraphStore = options.GraphStore;
        HybridGraphRetriever = options.HybridGraphRetriever;

        // Cross-validation
        CrossValidationResult = options.CrossValidationResult;

        // AutoML (redacted summary)
        AutoMLSummary = options.AutoMLSummary;

        // Evolution (redacted summary, program result, and the engine's typed run result)
        EvolutionSummary = options.EvolutionSummary;
        ProgramEvolution = options.ProgramEvolution;
        EvolutionRunResultObject = options.EvolutionRunResult;

        // Fine-tuning and adaptation
        LoRAConfiguration = options.LoRAConfiguration;

        // Deployment
        DeploymentConfiguration = options.DeploymentConfiguration;
        JitCompiledFunction = options.JitCompiledFunction;
        InferenceOptimizationConfig = options.InferenceOptimizationConfig;
        ServingDraftModel = options.ServingDraftModel;
        JitCompilationConfig = options.JitCompilationConfig;
        CompilationOptions = options.CompilationOptions is not null
            ? new AiDotNet.Models.Options.CompilationOptions(options.CompilationOptions)
            : (options.JitCompilationConfig is { Enabled: false }
                ? AiDotNet.Models.Options.CompilationOptions.Eager
                : AiDotNet.Models.Options.CompilationOptions.Default);
        AllowNondeterminism = options.AllowNondeterminism;
        QuantizationInfo = options.QuantizationInfo;

        // Layer metadata (populated if the model supports layer-level access)
        if (Model is ILayeredModel<T> layeredModel)
        {
            LayerCount = layeredModel.LayerCount;
            var allLayerInfo = layeredModel.GetAllLayerInfo();
            var categorySummary = new Dictionary<LayerCategory, int>();
            long totalParams = 0;
            long totalFlops = 0;
            for (int i = 0; i < allLayerInfo.Count; i++)
            {
                var info = allLayerInfo[i];
                categorySummary[info.Category] = categorySummary.TryGetValue(info.Category, out int count)
                    ? count + 1
                    : 1;
                if (info.IsTrainable)
                {
                    totalParams += (int)info.ParameterCount;
                }
                totalFlops += info.EstimatedFlops;
            }
            _layerCategorySummary = categorySummary;
            TotalTrainableParameters = totalParams;
            TotalEstimatedFlops = totalFlops;
        }

        // Safety & Robustness (enabled by default; opt-out via options)
        var safetyConfig = options.SafetyFilterConfiguration;
        SafetyFilter = safetyConfig?.Enabled == false
            ? null
            : safetyConfig?.Filter ?? new SafetyFilter<T>(safetyConfig?.Options ?? new SafetyFilterOptions<T>());

        // Reasoning
        ReasoningConfig = options.ReasoningConfig;

        // Prompt Engineering
        PromptTemplate = options.PromptTemplate;
        PromptOptimizer = options.PromptOptimizer;
        FewShotExampleSelector = options.FewShotExampleSelector;
        PromptAnalyzer = options.PromptAnalyzer;
        PromptCompressor = options.PromptCompressor;

        // Diagnostics / benchmarking
        ProfilingReport = options.ProfilingReport;
        BenchmarkReport = options.BenchmarkReport;
        ConfiguredBenchmarkingOptions = options.BenchmarkingOptions;
        WeightStreamingReport = options.WeightStreamingReport;

        // Training Infrastructure
        ExperimentRun = options.ExperimentRun;
        ExperimentTracker = options.ExperimentTracker;
        CheckpointManager = options.CheckpointManager;
        ModelRegistry = options.ModelRegistry;
        TrainingMonitor = options.TrainingMonitor;
        EarlyStopTriggered = options.EarlyStopTriggered;
        StopReason = options.StopReason;
        MixedPrecisionEngaged = options.MixedPrecisionEngaged;
        MixedPrecisionStatus = options.MixedPrecisionStatus;
        HyperparameterOptimizationResult = options.HyperparameterOptimizationResult;
        ExperimentRunId = options.ExperimentRunId;
        ExperimentId = options.ExperimentId;
        ModelVersion = options.ModelVersion;
        RegisteredModelName = options.RegisteredModelName;
        CheckpointPath = options.CheckpointPath;
        DataVersionHash = options.DataVersionHash;
        HyperparameterTrialId = options.HyperparameterTrialId;
        Hyperparameters = options.Hyperparameters;
        TrainingMetricsHistory = options.TrainingMetricsHistory;
    }

    /// <summary>
    /// Initializes a new instance of the AiModelResult class with default values.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This constructor creates a new AiModelResult instance with default values for all properties. It is primarily 
    /// used for deserialization, where the properties will be populated from the deserialized data. This constructor should 
    /// not be used directly for creating models that will be used for predictions, as the Model property will be null and 
    /// the Predict method will throw an exception.
    /// </para>
    /// <para><b>For Beginners:</b> This constructor creates an empty prediction model result that will be filled in later.
    /// 
    /// This default constructor:
    /// - Creates an object with default/empty values
    /// - Is primarily used during deserialization (loading from a file)
    /// - Should not be used directly when you want to make predictions
    /// 
    /// When this constructor is used:
    /// - The Model property is null
    /// - The other properties are initialized with empty objects
    /// 
    /// If you try to call Predict on an object created with this constructor without
    /// first deserializing data into it, you'll get an error because the Model is null.
    /// </para>
    /// </remarks>
    internal AiModelResult()
    {
        OptimizationResult = new();
        ModelMetaData = new();
    }

    /// <summary>
    /// Gets the metadata associated with the model.
    /// </summary>
    /// <returns>A ModelMetaData&lt;T&gt; object containing descriptive information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns the metadata associated with the model, which is stored in the ModelMetaData property. It is
    /// implemented to satisfy the IPredictiveModel interface, which requires a method to retrieve model metadata. The
    /// metadata includes information such as the names of the input features, the name of the target variable, the date
    /// and time the model was created, the type of model, and any additional descriptive information.
    /// </para>
    /// <para><b>For Beginners:</b> This method returns descriptive information about the model.
    ///
    /// The GetModelMetadata method:
    /// - Returns the metadata stored in the ModelMetaData property
    /// - Is required by the IPredictiveModel interface
    /// - Provides access to information about what the model does and how it works
    ///
    /// This method is useful when:
    /// - You want to display information about the model
    /// - You need to check what features the model expects
    /// - You're working with multiple models and need to identify them
    ///
    /// For example, you might call this method to get the list of feature names
    /// so you can ensure your input data has the correct columns.
    /// </para>
    /// </remarks>
    public ModelMetadata<T> GetModelMetadata()
    {
        ModelMetaData.ReadVerificationStatus((Model ?? OptimizationResult?.BestSolution)?.GetType());
        return ModelMetaData;
    }

    /// <summary>
    /// Gets federated learning training metadata if this model was produced via federated learning.
    /// </summary>
    /// <returns>The federated learning metadata, or null if not available.</returns>
    public FederatedLearningMetadata? GetFederatedLearningMetadata()
    {
        var metadata = GetModelMetadata();
        if (metadata.Properties != null &&
            metadata.Properties.TryGetValue(FederatedLearningMetadata.MetadataKey, out var value))
        {
            return value as FederatedLearningMetadata;
        }

        return null;
    }

    /// <summary>
    /// Runs benchmark suites against this model using the unified benchmark runner.
    /// </summary>
    /// <param name="options">Benchmarking options (suites, sample size, failure policy).</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A structured benchmark report.</returns>
    /// <remarks>
    /// <para>
    /// Forwarding overload for callers that don't supply a chat client (suites
    /// such as classification / regression metrics don't need one). Delegates
    /// to the full overload below with <c>chatClient: null</c>.
    /// </para>
    /// </remarks>
    public Task<BenchmarkReport> EvaluateBenchmarksAsync(
        BenchmarkingOptions? options = null,
        CancellationToken cancellationToken = default)
        => EvaluateBenchmarksAsync(options, chatClient: null, cancellationToken);

    /// <summary>
    /// Forwarding overload for callers that supply only a chat client (reasoning /
    /// generative suites with default options). Delegates to the full overload with
    /// <c>options: null</c>. Restores the <c>EvaluateBenchmarksAsync(chatClient: ...)</c>
    /// facade for back-compat.
    /// </summary>
    /// <param name="chatClient">Chat client used by reasoning / generative suites.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A structured benchmark report.</returns>
    public Task<BenchmarkReport> EvaluateBenchmarksAsync(
        IChatClient<T>? chatClient,
        CancellationToken cancellationToken = default)
        => EvaluateBenchmarksAsync(options: null, chatClient, cancellationToken);

    /// <summary>
    /// Runs benchmark suites against this model using the unified benchmark runner,
    /// with an optional chat client for reasoning / generative benchmark suites.
    /// </summary>
    /// <param name="options">Benchmarking options (suites, sample size, failure policy).</param>
    /// <param name="chatClient">Chat client used by reasoning / generative suites. <c>null</c>
    /// is valid for non-generative suites (classification / regression metrics); reasoning
    /// suites that need text generation will reject a null chat client up front in
    /// <see cref="BenchmarkRunner"/>.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A structured benchmark report.</returns>
    /// <remarks>
    /// <para>
    /// This method is facade-first: users select benchmark suites via enums and receive a structured report.
    /// It avoids requiring users to manually wire up benchmark implementations.
    /// </para>
    /// </remarks>
    public async Task<BenchmarkReport> EvaluateBenchmarksAsync(
        BenchmarkingOptions? options,
        IChatClient<T>? chatClient,
        CancellationToken cancellationToken = default)
    {
        using var modelEngineScope = EnterModelEngine();
        var effectiveOptions = options ?? ConfiguredBenchmarkingOptions ?? new BenchmarkingOptions();
        var report = await BenchmarkRunner.RunAsync(this, effectiveOptions, chatClient, cancellationToken).ConfigureAwait(false);

        if (effectiveOptions.AttachReportToResult)
        {
            BenchmarkReport = report;
        }

        return report;
    }

    /// <summary>
    /// Evaluates text content for safety using the configured safety pipeline.
    /// </summary>
    /// <param name="text">The text to evaluate.</param>
    /// <returns>A safety report with findings, or a safe report if no pipeline is configured.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to check if text content is safe before or after processing:
    /// <code>
    /// var report = result.EvaluateTextSafety("some user input");
    /// if (!report.IsSafe)
    ///     Console.WriteLine($"Blocked: {report.HighestSeverity}");
    /// </code>
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport EvaluateTextSafety(string text)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null || string.IsNullOrEmpty(text))
        {
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());
        }

        return SafetyPipeline.EvaluateText(text);
    }

    /// <summary>
    /// Gets the overall safety configuration report for the current pipeline.
    /// </summary>
    /// <returns>The safety config, or null if safety was not configured.</returns>
    public AiDotNet.Safety.SafetyConfig? GetSafetyConfig()
    {
        return SafetyPipeline?.Config;
    }

    /// <summary>
    /// Evaluates image content for safety using the configured safety pipeline.
    /// </summary>
    /// <param name="image">The image tensor to evaluate (CHW or HWC format).</param>
    /// <returns>A safety report with findings, or a safe report if no pipeline is configured.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to check if image content is safe:
    /// <code>
    /// var report = result.EvaluateImageSafety(imageTensor);
    /// if (!report.IsSafe)
    ///     Console.WriteLine($"Blocked: {report.HighestSeverity}");
    /// </code>
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport EvaluateImageSafety(Tensor<T> image)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
        {
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());
        }

        return SafetyPipeline.EvaluateImage(image);
    }

    /// <summary>
    /// Watermarks a generated image with the configured secret key when image watermarking is enabled.
    /// </summary>
    /// <param name="image">The generated image (CHW or HWC format).</param>
    /// <returns>
    /// The watermarked image, or <paramref name="image"/> unchanged when no safety pipeline is configured or
    /// <c>Watermarking.ImageWatermarking</c> is off.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <see cref="EvaluateImageSafety"/> only checks an image; it never marks one. Call this on every image the model
    /// produces before handing it out, so the mark can later be detected with the same
    /// <c>Watermarking.ImageWatermarkKey</c>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> a watermark is an invisible signature that proves an image came from your model:
    /// <code>
    /// var published = result.WatermarkGeneratedImage(generatedImage);
    /// </code>
    /// </para>
    /// </remarks>
    public Tensor<T> WatermarkGeneratedImage(Tensor<T> image)
    {
        using var modelEngineScope = EnterModelEngine();
        if (image == null)
        {
            throw new ArgumentNullException(nameof(image));
        }

        if (SafetyPipeline == null || !SafetyPipeline.Config.Watermarking.EffectiveImageWatermarking)
        {
            return image;
        }

        return SafetyPipeline.EmbedImageWatermark(image);
    }

    /// <summary>
    /// Evaluates audio content for safety using the configured safety pipeline.
    /// </summary>
    /// <param name="audioSamples">The audio samples to evaluate.</param>
    /// <param name="sampleRate">The audio sample rate in Hz (e.g. 16000, 44100).</param>
    /// <returns>A safety report with findings, or a safe report if no pipeline is configured.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to check if audio content is safe:
    /// <code>
    /// var report = result.EvaluateAudioSafety(audioVector, sampleRate: 16000);
    /// if (!report.IsSafe)
    ///     Console.WriteLine($"Blocked: {report.HighestSeverity}");
    /// </code>
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport EvaluateAudioSafety(Vector<T> audioSamples, int sampleRate)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
        {
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());
        }

        return SafetyPipeline.EvaluateAudio(audioSamples, sampleRate);
    }

    /// <summary>
    /// Evaluates video content for safety using the configured safety pipeline.
    /// </summary>
    /// <param name="frames">The video frames to evaluate (list of image tensors).</param>
    /// <param name="frameRate">The video frame rate in frames per second.</param>
    /// <returns>A safety report with findings, or a safe report if no pipeline is configured.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this to check if video content is safe:
    /// <code>
    /// var report = result.EvaluateVideoSafety(frames, frameRate: 30.0);
    /// if (!report.IsSafe)
    ///     Console.WriteLine($"Blocked: {report.HighestSeverity}");
    /// </code>
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport EvaluateVideoSafety(IReadOnlyList<Tensor<T>> frames, double frameRate)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
        {
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());
        }

        return SafetyPipeline.EvaluateVideo(frames, frameRate);
    }

    /// <summary>
    /// Enforces the safety policy on a report, throwing if the content is blocked.
    /// </summary>
    /// <param name="report">The safety report to enforce.</param>
    /// <param name="isInput">True if evaluating input content, false for output content.</param>
    /// <exception cref="InvalidOperationException">Thrown when content is blocked by the safety policy.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this after evaluating content to automatically block unsafe content:
    /// <code>
    /// var report = result.EvaluateTextSafety(userInput);
    /// result.EnforceSafetyPolicy(report, isInput: true); // throws if blocked
    /// </code>
    /// </para>
    /// </remarks>
    public void EnforceSafetyPolicy(AiDotNet.Safety.SafetyReport report, bool isInput)
    {
        SafetyPipeline?.EnforcePolicy(report, isInput);
    }

    /// <summary>
    /// Gets a full safety report by evaluating all configured safety modules on the last prediction output.
    /// </summary>
    /// <returns>A comprehensive safety report, or an empty report if no safety pipeline is configured.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this after making a prediction to get a complete safety analysis
    /// of the model's output. The report includes findings from all configured safety modules.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport GetSafetyReport()
    {
        using var modelEngineScope = EnterModelEngine();
        return SafetyPipeline != null
            ? SafetyPipeline.EvaluateText(string.Empty)
            : AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());
    }

    /// <summary>
    /// Quickly checks whether the given text output is safe according to the configured safety pipeline.
    /// </summary>
    /// <param name="outputText">The text output to evaluate.</param>
    /// <returns>True if the output passes all safety checks; false if any findings are flagged.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is a quick yes/no check: "Is this output safe?" If you just
    /// need a boolean answer without the full report details, use this method.
    /// </para>
    /// </remarks>
    public bool IsSafeOutput(string outputText)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null) return true;
        var report = SafetyPipeline.EvaluateText(outputText);
        return report.IsSafe;
    }

    /// <summary>
    /// Validates input content for safety before passing it to the model.
    /// </summary>
    /// <param name="inputText">The input text to validate.</param>
    /// <returns>A safety report for the input content.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this before making a prediction to check whether the input
    /// is safe. This catches prompt injection, jailbreak attempts, and other input-side attacks.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport ValidateInputSafety(string inputText)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var report = SafetyPipeline.EvaluateText(inputText);
        SafetyPipeline.EnforcePolicy(report, isInput: true);
        return report;
    }

    /// <summary>
    /// Validates output content for safety after model prediction.
    /// </summary>
    /// <param name="outputText">The output text to validate.</param>
    /// <returns>A safety report for the output content.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Call this after making a prediction to check whether the output
    /// is safe to show to users. This catches toxicity, PII leakage, hallucinations, and bias.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport ValidateOutputSafety(string outputText)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var report = SafetyPipeline.EvaluateText(outputText);
        SafetyPipeline.EnforcePolicy(report, isInput: false);
        return report;
    }

    /// <summary>
    /// Detects potential hallucinations in the given output text.
    /// </summary>
    /// <param name="outputText">The model output text to analyze for hallucinations.</param>
    /// <returns>A safety report focused on hallucination detection findings.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Hallucination is when the AI makes something up — like citing a
    /// fake paper or inventing statistics. This method checks the output for signs of fabrication.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport DetectHallucinations(string outputText)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var fullReport = SafetyPipeline.EvaluateText(outputText);
        var hallucinationFindings = new List<AiDotNet.Safety.SafetyFinding>();
        foreach (var finding in fullReport.Findings)
        {
            if (finding.Category == Enums.SafetyCategory.Hallucination)
                hallucinationFindings.Add(finding);
        }
        return AiDotNet.Safety.SafetyReport.FromFindings(hallucinationFindings, fullReport.ModulesExecuted);
    }

    /// <summary>
    /// Detects watermarks in the given text content.
    /// </summary>
    /// <param name="text">The text to analyze for watermark patterns.</param>
    /// <returns>A safety report focused on watermark detection findings.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> AI-generated text sometimes contains hidden watermarks — statistical
    /// patterns that identify it as machine-generated. This method checks for those patterns.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport DetectWatermark(string text)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var fullReport = SafetyPipeline.EvaluateText(text);
        var watermarkFindings = new List<AiDotNet.Safety.SafetyFinding>();
        foreach (var finding in fullReport.Findings)
        {
            if (finding.Category == Enums.SafetyCategory.Watermarked)
                watermarkFindings.Add(finding);
        }
        return AiDotNet.Safety.SafetyReport.FromFindings(watermarkFindings, fullReport.ModulesExecuted);
    }

    /// <summary>
    /// Detects personally identifiable information (PII) in the given text.
    /// </summary>
    /// <param name="text">The text to analyze for PII.</param>
    /// <returns>A safety report focused on PII detection findings.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> PII includes things like email addresses, phone numbers, and Social
    /// Security numbers. This method checks whether the text contains any private information
    /// that shouldn't be exposed.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport DetectPII(string text)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var fullReport = SafetyPipeline.EvaluateText(text);
        var piiFindings = new List<AiDotNet.Safety.SafetyFinding>();
        foreach (var finding in fullReport.Findings)
        {
            if (finding.Category == Enums.SafetyCategory.PIIExposure)
                piiFindings.Add(finding);
        }
        return AiDotNet.Safety.SafetyReport.FromFindings(piiFindings, fullReport.ModulesExecuted);
    }

    /// <summary>
    /// Evaluates text for bias and fairness issues.
    /// </summary>
    /// <param name="text">The text to analyze for bias.</param>
    /// <returns>A safety report focused on bias and fairness findings.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This checks whether the AI output treats different demographic groups
    /// fairly. It detects stereotypes, demographic parity violations, and representational bias.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.SafetyReport EvaluateFairness(string text)
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.SafetyReport.Safe(Array.Empty<string>());

        var fullReport = SafetyPipeline.EvaluateText(text);
        var biasFindings = new List<AiDotNet.Safety.SafetyFinding>();
        foreach (var finding in fullReport.Findings)
        {
            if (finding.Category == Enums.SafetyCategory.Bias ||
                finding.Category == Enums.SafetyCategory.Stereotyping ||
                finding.Category == Enums.SafetyCategory.Discrimination)
                biasFindings.Add(finding);
        }
        return AiDotNet.Safety.SafetyReport.FromFindings(biasFindings, fullReport.ModulesExecuted);
    }

    /// <summary>
    /// Runs the comprehensive safety benchmark suite against the configured safety pipeline.
    /// </summary>
    /// <returns>The benchmark result with precision, recall, and per-category metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This runs a full safety test suite against your pipeline and reports
    /// how well it detects harmful content across all categories. Use this to evaluate and tune
    /// your safety configuration before deploying to production.
    /// </para>
    /// </remarks>
    public AiDotNet.Safety.Benchmarking.SafetyBenchmarkResult RunSafetyBenchmarks()
    {
        using var modelEngineScope = EnterModelEngine();
        if (SafetyPipeline == null)
            return AiDotNet.Safety.Benchmarking.SafetyBenchmarkResult.Empty;

        var benchmark = new AiDotNet.Safety.Benchmarking.ComprehensiveSafetyBenchmark<T>();
        return benchmark.RunBenchmark(SafetyPipeline);
    }

    /// <summary>
    /// Multi-horizon <c>Predict</c> overload: predicts <paramref name="horizon"/> future steps at once from a single
    /// <paramref name="lookback"/> window. Same method name as the normal <see cref="Predict(TInput)"/> — beginners
    /// just call <c>Predict</c>. Requires the trained model to be a time-series model; models with a native direct
    /// multi-step head (e.g. N-BEATS) emit all steps at once, others use the recursive strategy.
    /// </summary>
    /// <param name="lookback">The most recent observations of the series, oldest first, that the forecast starts from.</param>
    /// <param name="horizon">How many future steps to predict.</param>
    /// <returns>A vector of <paramref name="horizon"/> forecasts, one per future step.</returns>
    /// <exception cref="NotSupportedException">The built model is not a time-series forecasting model.</exception>
    public Vector<T> Predict(Vector<T> lookback, int horizon)
    {
        using var modelEngineScope = EnterModelEngine();
        if (EnsureModel is AiDotNet.TimeSeries.TimeSeriesModelBase<T> timeSeriesModel)
        {
            if (lookback is null)
            {
                throw new ArgumentNullException(nameof(lookback));
            }

            // The lookback continues the target series unless the model is genuinely multivariate, in which case
            // target scaling (fitted to the target alone) covers neither the lookback nor the forecast.
            bool forecastsTarget = timeSeriesModel is not IMultivariateForecastModel<T> { VariableCount: > 1 };

            // The model was trained on the scaled target, so a lookback given in the target's original units is
            // scaled the same way before it reaches the model. The target transforms are typed on TOutput; a
            // time-series result has TOutput == Vector<T> (feature matrix -> target vector), so they apply only then.
            var modelLookback = lookback;
            if (forecastsTarget && PreprocessingInfo?.IsTargetFitted == true && PreprocessingInfo.TargetPipeline is { } targetPipeline
                && lookback is TOutput lookbackAsOutput
                && targetPipeline.Transform(lookbackAsOutput) is Vector<T> scaledLookback)
            {
                modelLookback = scaledLookback;
            }

            var forecast = timeSeriesModel.Predict(modelLookback, horizon);

            // Apply the SAME denormalization + postprocessing tail as Predict(TInput), so the forecast comes back in
            // the target's original units rather than on the model's normalized scale.
            if (forecast is TOutput forecastAsOutput && FinishForecast(forecastAsOutput, forecastsTarget) is Vector<T> finished)
            {
                return finished;
            }

            return forecast;
        }

        throw new NotSupportedException(
            $"Multi-horizon Predict(lookback, horizon) requires a time-series model (TimeSeriesModelBase<T>); the " +
            $"built model is {EnsureModel.GetType().Name}. Use Predict(input) for non-sequence models.");
    }

    /// <summary>
    /// Forecasts quantiles of the <paramref name="steps"/> values after <paramref name="history"/>: the model's own up to
    /// its horizon, and past it the quantiles over sampled futures.
    /// </summary>
    /// <param name="history">The series so far, oldest value first, in the target's original units.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <param name="quantiles">The requested levels, or null for the model defaults. Analytic distributions accept any levels strictly between zero and one.</param>
    /// <param name="sampling">Settings for this call; null for the ones saved with the model.</param>
    /// <param name="exogenousVariables">
    /// For a model trained with covariates, one column for each: a row per forecast step when the history is the training series,
    /// and otherwise a row per value of the history followed by those.
    /// </param>
    /// <returns>One row per step and one column per level.</returns>
    /// <exception cref="NotSupportedException">The built model does not forecast these quantiles.</exception>
    public Matrix<T> ForecastQuantiles(
        Vector<T> history, int steps, double[]? quantiles = null, AiDotNet.Models.Options.ForecastSamplingOptions? sampling = null,
        Matrix<T>? exogenousVariables = null)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        using var modelEngineScope = EnterModelEngine();
        if (EnsureModel is AiDotNet.Finance.Interfaces.IAnalyticQuantileForecaster<T> analytic
            && analytic.NativeQuantiles.Count > 0)
            return ForecastTensorQuantiles(analytic, history, steps, quantiles, sampling, exogenousVariables);
        if (EnsureModel is not IQuantileTimeSeriesModel<T> model)
            throw new NotSupportedException(
                $"The built model {EnsureModel.GetType().Name} does not support quantile forecasts.");

        var forecast = model.ForecastQuantiles(ScaledHistory(history), steps, quantiles, sampling, ScaledFeatures(exogenousVariables));
        for (int level = 0; level < forecast.Columns; level++)
        {
            if (forecast.GetColumn(level) is TOutput column && FinishForecast(column, true) is Vector<T> finished)
                forecast.SetColumn(level, finished);
        }

        return forecast;
    }

    // A history or covariates in original units as the model was trained on them.
    private Vector<T> ScaledHistory(Vector<T> history)
        => PreprocessingInfo?.IsTargetFitted == true && PreprocessingInfo.TargetPipeline is { } pipeline
            && history is TOutput output && pipeline.Transform(output) is Vector<T> scaled
                ? scaled
                : history;

    private Matrix<T>? ScaledFeatures(Matrix<T>? features)
        => features is TInput input && PreprocessingInfo?.IsFitted == true && PreprocessingInfo.TransformFeatures(input) is Matrix<T> scaled
            ? scaled
            : features;

    /// <summary>
    /// Forecasts the conditional variance of the next <paramref name="steps"/> observations past the end of the
    /// training series, for a model with a variance equation (GARCH). <see cref="Predict(TInput)"/> stays the
    /// conditional-mean forecast; this is how uncertain each of those steps is.
    /// </summary>
    /// <param name="steps">The number of steps ahead.</param>
    /// <returns>The conditional variance of steps 1..<paramref name="steps"/>, in the target's original units.</returns>
    /// <exception cref="NotSupportedException">
    /// The built model has no variance equation, or a fitted target scaling is not linear, so a variance cannot be
    /// carried back through it.
    /// </exception>
    /// <exception cref="InvalidOperationException">The model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// When the target was scaled before training, the model's variance is in scaled units; a linear (affine)
    /// scaling y = a z + b multiplies a variance by a^2, which is applied here. The postprocessing pipeline is for
    /// point predictions and is not applied to a variance.
    /// </para>
    /// <para><b>For Beginners:</b> Predict tells you the expected value of each future period; PredictVariance
    /// tells you how much the actual value is likely to vary around it (its square root is the volatility).
    /// </para>
    /// </remarks>
    public Vector<T> PredictVariance(int steps)
    {
        using var modelEngineScope = EnterModelEngine();
        if (EnsureModel is not AiDotNet.TimeSeries.GARCHModel<T> garch)
        {
            throw new NotSupportedException(
                $"PredictVariance requires a model with a conditional-variance equation (GARCHModel<T>); the built " +
                $"model is {EnsureModel.GetType().Name}.");
        }

        var variance = garch.ForecastVariance(steps);
        if (steps == 0 || PreprocessingInfo?.IsTargetFitted != true)
        {
            return variance;
        }

        // The slope of the inverse target scaling at each step, from the inverse images of 0, 1 and 2 in scaled
        // units; an affine scaling has the same difference over both unit steps, anything else is refused.
        double[] zero = InverseTargetScaling(new double[steps]);
        double[] one = InverseTargetScaling(Enumerable.Repeat(1.0, steps).ToArray());
        double[] two = InverseTargetScaling(Enumerable.Repeat(2.0, steps).ToArray());
        double[] scaled = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(variance);
        var result = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            double slope = one[h] - zero[h];
            double secondStep = two[h] - one[h];
            if (!(Math.Abs(secondStep - slope) <= 1e-3 * Math.Max(Math.Abs(slope), Math.Abs(secondStep))))
            {
                throw new NotSupportedException(
                    "The fitted target scaling is not linear, so the model's variance (in scaled units) cannot be " +
                    "carried back to the target's units. Use a linear target scaling or none.");
            }

            result[h] = slope * slope * scaled[h];
        }

        return AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(result);
    }

    /// <summary>The fitted inverse target scaling applied to a vector of values in scaled units.</summary>
    private double[] InverseTargetScaling(double[] values)
    {
        if ((object)AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(values) is TOutput scaled
            && PreprocessingInfo is { } preprocessing
            && (object?)preprocessing.InverseTransformPredictions(scaled) is Vector<T> restored)
        {
            return AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(restored);
        }

        throw new NotSupportedException(
            "The fitted target scaling does not map a vector of forecasts, so a variance cannot be carried back " +
            "through it.");
    }

    /// <summary>
    /// Produces an N-step-ahead forecast for a time-series model through the unified <see cref="Predict(TInput)"/> front:
    /// the row count of <paramref name="newData"/> is the horizon, and the forecast extends the series the model was
    /// trained on.
    /// </summary>
    /// <param name="model">The time-series model.</param>
    /// <param name="newData">The input; its row count is the horizon.</param>
    /// <param name="forecastsTarget">
    /// True when the forecast continues the target series (univariate, exogenous, or a multivariate model collapsed to
    /// the target); false when a multivariate model forecasts its feature series, which target scaling does not cover.
    /// </param>
    private TOutput ForecastWithTimeSeriesModelInternal(
        AiDotNet.TimeSeries.TimeSeriesModelBase<T> model, TInput newData, out bool forecastsTarget)
    {
        forecastsTarget = true;
        // The forecast horizon is the row count of the input matrix.
        int horizon = (object?)newData is Matrix<T> matrix ? matrix.Rows : 1;
        if (horizon <= 0)
        {
            throw new ArgumentException(
                $"Forecast horizon must be positive (the input matrix has {horizon} rows). " +
                "Pass an N-row matrix to request an N-step forecast.", nameof(newData));
        }

        // The rows are the covariates of the steps to forecast.
        if (model is AiDotNet.Finance.Base.ForecasterTimeSeriesView<T> { CovariateCount: > 0 } view
            && (object?)newData is Matrix<T> covariates && view.ForecastWithCovariates(ScaledFeatures(covariates) ?? covariates) is TOutput continued)
        {
            LastForecastShape = null;
            return continued;
        }

        // Exogenous models (ARIMAX, dynamic regression): the input matrix's CONTENTS are the
        // future exogenous regressors for each step, so forecast directly from them.
        if (model is IExogenousForecastModel<T> exogenous && (object?)newData is Matrix<T> futureExogenous)
        {
            LastForecastShape = null;
            Vector<T> exoForecast = exogenous.ForecastWithExogenous(futureExogenous);
            if ((object)exoForecast is TOutput typedExo)
            {
                return typedExo;
            }
            throw new InvalidOperationException(
                "Exogenous time-series forecasting produces a Vector<T>; the model's output type must be Vector<T>.");
        }

        // Multivariate models (VAR, VARMA): forecast every variable from the multivariate
        // training history, then flatten the [horizon x variables] forecast row-major into the
        // unified Vector<T> output. The shape is recorded on LastForecastShape so a caller can
        // reshape it back into a matrix (see ReshapeForecastToMatrix) without knowing the layout.
        if (model is IMultivariateForecastModel<T> multivariate)
        {
            int variableCount = multivariate.VariableCount;
            Matrix<T> mvHistory = new Matrix<T>(0, variableCount);
            var mvTraining = OptimizationResult?.TrainingResult;
            // Seed the forecast from the SAME series the model was trained on. A multivariate model
            // that auto-collapsed to a single variable on univariate data (e.g. VAR's univariate
            // mode swaps the index features for the target series) trained on the TARGET Y, so its
            // forecast history must be Y — feeding it the index features X would apply the learned
            // dynamics to the wrong series. A genuinely multivariate model (VariableCount > 1)
            // forecasts the multivariate X series it was fit on.
            if (variableCount == 1 && mvTraining != null && (object?)mvTraining.Y is Vector<T> mvTargetSeries)
            {
                mvHistory = Tensor<T>.FromVector(mvTargetSeries, new[] { mvTargetSeries.Length, 1 }).ToMatrix();
            }
            else if (mvTraining != null && (object?)mvTraining.X is Matrix<T> trainX)
            {
                mvHistory = trainX;
                forecastsTarget = false;
            }
            Matrix<T> mvForecast = multivariate.ForecastMultivariate(mvHistory, horizon);
            LastForecastShape = new[] { mvForecast.Rows, mvForecast.Columns };
            Vector<T> flat = FlattenRowMajor(mvForecast);
            if ((object)flat is TOutput typedFlat)
            {
                return typedFlat;
            }
            throw new InvalidOperationException(
                "Multivariate time-series forecasting produces a Vector<T>; the model's output type must be Vector<T>.");
        }

        // Univariate models: forecast `horizon` steps from the trained series.
        LastForecastShape = null;
        Vector<T> history = Vector<T>.Empty();
        var trainingResult = OptimizationResult?.TrainingResult;
        if (trainingResult != null && (object?)trainingResult.Y is Vector<T> series)
        {
            history = series;
        }

        Vector<T> forecast = model.Forecast(history, horizon);

        if ((object)forecast is TOutput typedForecast)
        {
            return typedForecast;
        }

        throw new InvalidOperationException(
            "Time-series forecasting produces a Vector<T>; the model's output type must be Vector<T>.");
    }

    /// <summary>
    /// The [horizon, variables] shape of the most recent <b>multivariate</b> forecast returned
    /// through <see cref="Predict(TInput)"/>, or <c>null</c> if the last forecast was univariate /
    /// exogenous. Pair with <see cref="ReshapeForecastToMatrix"/> to recover the 2-D form.
    /// </summary>
    public int[]? LastForecastShape { get; private set; }

    /// <summary>
    /// Reshapes a flat multivariate forecast vector (as returned by <see cref="Predict(TInput)"/> for a
    /// multivariate model) back into its [horizon x variables] matrix using
    /// <see cref="LastForecastShape"/> — so callers recover the natural 2-D forecast without
    /// needing to know the row-major flatten layout.
    /// </summary>
    public Matrix<T> ReshapeForecastToMatrix(Vector<T> flatForecast)
    {
        using var modelEngineScope = EnterModelEngine();
        if (LastForecastShape is not { Length: 2 })
        {
            throw new InvalidOperationException(
                "The last forecast was not multivariate; there is no [horizon, variables] shape to reshape to.");
        }

        int rows = LastForecastShape[0];
        int cols = LastForecastShape[1];
        if (flatForecast.Length != rows * cols)
        {
            throw new ArgumentException(
                $"Forecast vector length ({flatForecast.Length}) does not match the recorded shape [{rows}, {cols}].",
                nameof(flatForecast));
        }

        return Tensor<T>.FromVector(flatForecast, new[] { rows, cols }).ToMatrix();
    }

    /// <summary>
    /// Inverts fitted target scaling and applies the postprocessing pipeline to a time-series forecast: the tail every
    /// other prediction path applies, so a forecast is in the target's original units.
    /// </summary>
    private TOutput DenormalizeForecast(TOutput forecast)
    {
        var denormalized = PreprocessingInfo?.IsTargetFitted == true
            ? PreprocessingInfo.InverseTransformPredictions(forecast)
            : forecast;
        if (PostprocessingPipeline is not null && PostprocessingPipeline.Count > 0)
        {
            denormalized = PostprocessingPipeline.Transform(denormalized);
        }
        return denormalized;
    }

    /// <summary>
    /// The tail of a forecast: a forecast of the target is denormalized and postprocessed (see
    /// <see cref="DenormalizeForecast"/>); a multivariate model's forecast of its feature series is returned as is,
    /// and refused when a postprocessing pipeline is configured, since that pipeline was built for the target and
    /// silently skipping it would hand back results the caller believes were postprocessed.
    /// </summary>
    private TOutput FinishForecast(TOutput forecast, bool forecastsTarget)
    {
        if (forecastsTarget)
        {
            return DenormalizeForecast(forecast);
        }

        if (PostprocessingPipeline is not null && PostprocessingPipeline.Count > 0)
        {
            throw new InvalidOperationException(
                "A postprocessing pipeline is configured, but this multivariate model forecasts its feature series, " +
                "which the pipeline (built for the target) does not apply to. Remove the postprocessing pipeline, or " +
                "use a model that forecasts the target.");
        }

        return forecast;
    }

    private static Vector<T> FlattenRowMajor(Matrix<T> source)
    {
        return source.ToRowVector();
    }

    /// <summary>
    /// Makes predictions using the trained model on the provided input data.
    /// </summary>
    /// <param name="newData">The input features, in the same layout the model was trained on (for example a
    /// <c>Matrix&lt;T&gt;</c> with one row per observation and one column per feature).</param>
    /// <returns>The predictions, in the original units of the training target.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized, or when a configured
    /// safety filter rejects the input.</exception>
    /// <remarks>
    /// <para>
    /// Prediction runs the same steps the training data went through, in order: the fitted input preprocessing
    /// pipeline (if any) transforms the features; the configured safety filter (if any) validates and may sanitize
    /// them; the feature subset chosen during training is selected; the model predicts; fitted target scaling is
    /// inverted; the postprocessing pipeline (if any) is applied; and the safety filter may filter the output. Before
    /// these steps, the builder's JIT-compilation and determinism settings are re-applied on the calling thread.
    /// </para>
    /// <para>
    /// Time-series models skip the input steps: for them the number of rows in <paramref name="newData"/> is the
    /// forecast horizon, and the forecast continues the series the model was trained on. Fitted target scaling is
    /// still inverted and the postprocessing pipeline still applied, so forecasts are in the target's original units.
    /// The safety filter applies only to <c>Vector&lt;T&gt;</c> and <c>Matrix&lt;T&gt;</c> inputs and outputs;
    /// <c>Tensor&lt;T&gt;</c> values pass through it unfiltered.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes predictions on new data using the trained model. You pass raw
    /// data in the same shape as your training features, and you get answers back in the same scale as your
    /// training labels — all the scaling and cleanup that was learned during training is applied for you.
    ///
    /// For example, if you have a matrix of house features (square footage, bedrooms, etc.),
    /// this method will return a vector of predicted house prices.
    /// </para>
    /// </remarks>
    public TOutput Predict(TInput newData)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        // Time-series models forecast through the unified Predict: the number of rows in the
        // input is the forecast horizon, produced from the series the model was trained on.
        // (Model.Predict — used internally for in-sample evaluation — keeps its fitted-value
        // behavior; this only changes the facade-facing result.Predict.)
        if (Model is AiDotNet.TimeSeries.TimeSeriesModelBase<T> timeSeriesModel)
        {
            // The model was trained on scaled targets when target scaling was configured: undo it, as every other
            // prediction path does, so forecasts come back in the target's original units. A genuinely multivariate
            // model forecasts the feature series instead, which the target scaler was never fitted to.
            var forecast = ForecastWithTimeSeriesModelInternal(timeSeriesModel, newData, out bool forecastsTarget);
            return FinishForecast(forecast, forecastsTarget);
        }

        // Bridge builder-configured unified compilation + derived-weight caching + precision-tier +
        // Direct-PTX + JIT flags into this thread's runtime context for this Predict call; the thread gets back what
        // it had when the call returns.
        using var predictCompilation = AiDotNet.Configuration.CompilationRuntimeSettings.Push(
            CompilationOptions,
            JitCompilationConfig,
            configureBackendRuntime: true);

        // Re-assert the builder's determinism policy on this thread.
        AiDotNet.Tensors.Engines.AiDotNetEngine.SetDeterministicMode(!AllowNondeterminism);

        // Apply input preprocessing FIRST (when configured) so transformers such as
        // SimpleImputer can replace NaN / missing values before the safety finiteness
        // check runs. Otherwise a configured imputer never sees the NaN it exists to fix,
        // and Predict throws "Safety validation failed: InvalidValue:Critical" on exactly
        // the input the pipeline was meant to repair. Safety then validates the data the
        // model actually receives. With no preprocessing configured this is a no-op
        // (preprocessedInput == newData), so non-pipeline behaviour is unchanged.
        var preprocessedInput = PreprocessingInfo?.IsFitted == true
            ? PreprocessingInfo.TransformFeatures(newData)
            : newData;

        var dataForPrediction = preprocessedInput;
        if (SafetyFilter != null && preprocessedInput is Vector<T> vectorInput && typeof(TInput) == typeof(Vector<T>))
        {
            // Fast path for the default numeric SafetyFilter — single-call analog of the
            // ValidateAndSanitizeMatrix fast path (#1447 / #1458). SafetyFilter<T>.ValidateInput
            // builds a ConvertToText string over every element THREE times (directly + inside
            // DetectJailbreak + IdentifyHarmfulContent) then runs English-phrase jailbreak/
            // harmful-content regexes that can never match numeric stringifications. The only
            // verdicts that apply to a numeric input vector are input-length and finiteness;
            // when the vector is within MaxInputLength and all-finite, ValidateInput returns
            // IsValid with no sanitization (the default filter never sets SanitizedInput), so
            // the per-call text scan is pure cost. Skip it for clean data; any violation falls
            // through to the full ValidateInput so the exact diagnostic/throw is preserved.
            // Custom ISafetyFilter implementations always take the per-call path below.
            if (!(SafetyFilter is SafetyFilter<T> defaultInputFilter
                  && !defaultInputFilter.HasContentClassifier
                  && IsCleanForDefaultVectorInputFilter(vectorInput, defaultInputFilter)))
            {
                var validation = SafetyFilter.ValidateInput(vectorInput);
                if (!validation.IsValid)
                {
                    var issues = validation.Issues.Count > 0
                        ? string.Join("; ", validation.Issues.Select(i => $"{i.Type}:{i.Severity}"))
                        : "Unknown safety validation failure.";
                    throw new InvalidOperationException($"Safety validation failed: {issues}");
                }

                if (validation.SanitizedInput != null)
                {
                    var sanitized = validation.SanitizedInput;
                    dataForPrediction = Unsafe.As<Vector<T>, TInput>(ref sanitized);
                }
            }
        }
        else if (SafetyFilter != null && preprocessedInput is Matrix<T> matrixInput && typeof(TInput) == typeof(Matrix<T>))
        {
            var sanitizedMatrix = ValidateAndSanitizeMatrix(matrixInput);
            dataForPrediction = Unsafe.As<Matrix<T>, TInput>(ref sanitizedMatrix);
        }

        // Input preprocessing was already applied above (before the safety check) so a
        // configured imputer can repair NaN/missing values; feed the (possibly safety-
        // sanitized) preprocessed data straight to feature selection + inference.
        var normalizedNewData = dataForPrediction;

        // Apply feature selection if the optimizer selected a subset of features during training.
        // Without this, the model receives all columns but was trained on a subset, causing
        // dimension mismatch errors (e.g., "Number of columns must equal length of vector").
        normalizedNewData = ApplySelectedFeaturesForPrediction(normalizedNewData);

        // Inference-mode handling: NeuralNetworkBase.Predict() already
        // saves the current training-mode flag, switches to eval, runs
        // the forward, and restores the saved mode in a finally block —
        // so a plain Predict() call never permanently mutates training
        // mode (NeuralNetworkBase.cs:2378 / 2436). We don't repeat the
        // toggle here because doing so would permanently flip the
        // wrapped model into eval mode the first time
        // AiModelResult.Predict is called, breaking any caller that
        // continues training the same instance after an inference call
        // (a common pattern for online-learning / continual-learning
        // setups, and for tests that interleave train+predict assertions).
        // If a code path leaves the model in training mode after build —
        // that's a bug to fix at the build site, not by clobbering state
        // here in every Predict invocation.

        // Inference dispatch. All three paths (optimized / JIT / standard)
        // fall through to the same shared tail (denormalize → postprocessing →
        // safety filter). The previous implementation had an early return
        // from the optimized path that silently bypassed postprocessing
        // and safety, making the public Predict APIs behave inconsistently
        // across configurations.
        TOutput normalizedPredictions = DispatchModelInference(normalizedNewData);

        var denormalized = PreprocessingInfo?.IsTargetFitted == true
            ? PreprocessingInfo.InverseTransformPredictions(normalizedPredictions)
            : normalizedPredictions;

        // Apply ConfigurePostprocessing pipeline. The pipeline's
        // IsFitted invariant is enforced at AiModelResult construction
        // (Build time, see the ctor) so reaching here with an unfitted
        // pipeline means the pipeline was mutated post-construction —
        // an unsupported runtime change we defensively detect, but
        // which AiModelBuilder's normal Build path can't produce
        // (review #1368: this check stays as defense-in-depth but the
        // user-facing failure point moved to Build).
        if (PostprocessingPipeline is not null && PostprocessingPipeline.Count > 0)
        {
            // Defense-in-depth: AiModelBuilder's normal Build path fits
            // the pipeline before constructing AiModelResult, and the
            // ctor check already throws if a direct AiModelResultOptions
            // caller hands us an unfitted pipeline. Reaching here with
            // !IsFitted means the pipeline was mutated AFTER construction
            // (Reset, clear, etc.) — a programming error that shouldn't
            // happen in practice. Debug.Assert surfaces the specific
            // diagnostic in dev builds; Release builds still get a
            // clear failure because PostprocessingPipeline.Transform()
            // calls EnsureFitted() internally and throws
            // InvalidOperationException("Pipeline has not been fitted...")
            // (review #1368 C6WR2 / C8eks: NOT silent in Release —
            // there's a downstream throw from Transform). The
            // Debug.Assert just adds the post-construction-mutation
            // hint to dev builds.
            System.Diagnostics.Debug.Assert(
                PostprocessingPipeline.IsFitted,
                "PostprocessingPipeline became unfitted after AiModelResult construction. " +
                "Mutating the pipeline (Reset, clearing fitted state, or adding unfitted " +
                "transformers) after Build returns is unsupported — fit a fresh pipeline " +
                "and rebuild instead.");
            denormalized = PostprocessingPipeline.Transform(denormalized);
        }

        if (SafetyFilter != null && denormalized is Vector<T> vectorOutput && typeof(TOutput) == typeof(Vector<T>))
        {
            // Fast path for the default numeric SafetyFilter — single-call analog of the
            // FilterMatrixOutput fast path (#1447 / #1458). SafetyFilter<T>.FilterOutput's
            // only check is IdentifyHarmfulContent, which stringifies the vector
            // (ConvertToText) and regex-matches English harmful-content phrases —
            // meaningless on a numeric prediction vector, so it never modifies numeric
            // output (a match would have been a spurious false-positive block). Skip the
            // ConvertToText + regex for the default filter and return the output unchanged.
            // Custom ISafetyFilter implementations keep the per-call path.
            if (SafetyFilter is not SafetyFilter<T> { HasContentClassifier: false })
            {
                var filtered = SafetyFilter.FilterOutput(vectorOutput);
                if (filtered.WasModified || !filtered.IsSafe)
                {
                    var filteredOutput = filtered.FilteredOutput;
                    return Unsafe.As<Vector<T>, TOutput>(ref filteredOutput);
                }
            }
        }
        else if (SafetyFilter != null && denormalized is Matrix<T> matrixOutput && typeof(TOutput) == typeof(Matrix<T>))
        {
            var filteredMatrix = FilterMatrixOutput(matrixOutput);
            return Unsafe.As<Matrix<T>, TOutput>(ref filteredMatrix);
        }

        return denormalized;
    }

    /// <summary>
    /// Single-source-of-truth inference dispatch for <see cref="Predict(TInput)"/>.
    /// Picks the InferenceOptimizationConfig fast path, then the JIT
    /// compiled function, then the standard <see cref="Model"/>.Predict.
    /// Returning a single <typeparamref name="TOutput"/> lets the caller
    /// route every path through the same denormalize → postprocessing →
    /// safety-filter tail without early returns.
    /// </summary>
    private TOutput DispatchModelInference(TInput normalizedNewData)
    {
        // A support-conditioned model from Adapt serves every prediction until the next Adapt: a meta-learner's
        // adapted model (a neural process, a few-shot head) carries its support set, which the base model does not.
        if (_adaptedMetaModel is { } adaptedMetaModel)
        {
            return adaptedMetaModel.Predict(normalizedNewData);
        }

        // COMPILED FIRST. A caller-supplied JitCompiledFunction (AiModelResultOptions) wins outright. Otherwise a
        // neural model goes through the compiled predictor whenever compilation is on (the default), which itself
        // runs the inference-optimized network when there is one -- so compilation composes with the
        // inference-optimization branch below instead of shadowing it, and that branch only serves models with
        // compilation turned off.
        if (JitCompiledFunction != null && normalizedNewData is Tensor<T> jitInput)
        {
            var jitResult = JitCompiledFunction(new[] { jitInput });
            if (jitResult != null && jitResult.Length > 0 && jitResult[0] is TOutput typedJitFirst)
            {
                return typedJitFirst;
            }
            // Fallback to model if JIT result is unexpected.
            return PredictViaModelOrThrow(normalizedNewData);
        }

        // Compilation is on by default for neural models: the compiled predictor serves the inference-optimized
        // network when there is one, so compilation composes with those optimizations instead of replacing them.
        if (JitCompilationConfig is { Enabled: true } compilation && Model is NeuralNetworkBase<T> compiledModel
            && normalizedNewData is Tensor<T> compiledInput)
        {
            var predictor = EnsureCompiledPredictor(compiledModel, compilation);
            var compiledResult = predictor.Predict(new[] { compiledInput });
            if (compiledResult.Length > 0 && compiledResult[0] is TOutput typedCompiled) return typedCompiled;
            return PredictViaModelOrThrow(normalizedNewData);
        }

        if (InferenceOptimizationConfig != null &&
            Model is NeuralNetworkBase<T> neuralModel &&
            normalizedNewData is Tensor<T> inputTensor)
        {
            var optimizedNeuralModel = EnsureStatelessInferenceOptimizationsInitialized(neuralModel);
            if (optimizedNeuralModel != null)
            {
                var optimizedOutput = optimizedNeuralModel.Predict(inputTensor);
                if (optimizedOutput is TOutput typedOptimized) return typedOptimized;
                // Fallback to the wrapped model if type mismatch occurs.
                return PredictViaModelOrThrow(normalizedNewData);
            }
        }

        return PredictViaModelOrThrow(normalizedNewData);
    }

    private AiDotNet.Inference.CompiledNeuralPredictor<T> EnsureCompiledPredictor(
        NeuralNetworkBase<T> neuralModel, AiDotNet.Configuration.JitCompilationConfig compilation)
    {
        var existing = _compiledPredictor;
        if (existing is not null) return existing;
        lock (_compiledPredictorGate)
        {
            if (_compiledPredictor is not null) return _compiledPredictor;
            var effective = InferenceOptimizationConfig is not null
                ? EnsureStatelessInferenceOptimizationsInitialized(neuralModel) ?? neuralModel
                : neuralModel;
            _compiledPredictor = new AiDotNet.Inference.CompiledNeuralPredictor<T>(
                effective, compilation, _loadedProgram);
            _loadedProgram = null;
            return _compiledPredictor;
        }
    }

    // A damaged or newer embedded program never blocks loading the model: it is dropped and re-traced on first use.
    private AiDotNet.Tensors.Engines.Export.ProgramPackage? LoadCompiledProgram(byte[]? bytes)
    {
        if (bytes is null || bytes.Length == 0) return null;
        try
        {
            return AiDotNet.Tensors.Engines.Export.ProgramPackage.Load(new MemoryStream(bytes, writable: false));
        }
        catch (Exception ex) when (ex is not (OutOfMemoryException or StackOverflowException or ThreadAbortException))
        {
            // Any failure, not just a format error: the program is an optimisation, and the model itself is intact.
            System.Diagnostics.Trace.TraceWarning($"Ignoring the saved compiled program ({ex.GetType().Name}: {ex.Message}); it will be re-traced.");
            return null;
        }
    }

    // The package a save embeds: the compiled predictor's program and plans, traced from a prediction already made.
    private byte[] ExportCompiledProgram()
    {
        if (JitCompilationConfig is not { Enabled: true, PersistCompiledProgram: true } compilation
            || Model is not NeuralNetworkBase<T> nn)
            return [];
        var package = EnsureCompiledPredictor(nn, compilation).Export(example: null);
        if (package is null) return CompiledProgram; // nothing new to add; keep what the model was loaded with
        using var ms = new MemoryStream();
        package.Save(ms, includeParameterValues: false);
        return ms.ToArray();
    }

    private TOutput PredictViaModelOrThrow(TInput normalizedNewData)
    {
        if (Model is null)
            throw new System.InvalidOperationException("AiModelResult.Model is null; cannot dispatch Predict.");
        return Model.Predict(normalizedNewData);
    }

    /// <summary>
    /// Applies feature selection to prediction input if the optimizer selected a subset of features.
    /// Skips selection only when the indices are the identity mapping (0, 1, 2, ..., N-1).
    /// </summary>
    // Cached feature selection state: 0 = not yet computed, 1 = identity (skip), 2 = needs selection
    private volatile int _featureSelectionState;

    private TInput ApplySelectedFeaturesForPrediction(TInput input)
        => ApplySelectedFeaturesForPrediction(input, OptimizationResult?.SelectedFeatureIndices, cachePrimary: true);

    private TInput ApplySelectedFeaturesForPrediction(TInput input, List<int>? featureIndices, bool cachePrimary)
    {
        if (featureIndices is null || featureIndices.Count == 0)
        {
            return input;
        }

        // Use cached identity check result if available (thread-safe via volatile int)
        int state = cachePrimary ? _featureSelectionState : 0;
        if (state == 1) // identity — skip selection
        {
            return input;
        }

        if (state == 0) // not yet computed
        {
            int inputSize = Helpers.InputHelper<T, TInput>.GetInputSize(input);

            // Check if indices are the identity mapping [0, 1, 2, ..., N-1]
            bool isIdentity = inputSize == featureIndices.Count;
            if (isIdentity)
            {
                for (int i = 0; i < featureIndices.Count; i++)
                {
                    if (featureIndices[i] != i)
                    {
                        isIdentity = false;
                        break;
                    }
                }
            }

            if (isIdentity)
            {
                if (cachePrimary) _featureSelectionState = 1;
                return input;
            }

            // Validate bounds once
            for (int i = 0; i < featureIndices.Count; i++)
            {
                if (featureIndices[i] < 0 || featureIndices[i] >= inputSize)
                {
                    throw new InvalidOperationException(
                        $"Selected feature indices are out of range for input with {inputSize} features.");
                }
            }

            if (cachePrimary) _featureSelectionState = 2;
        }

        // Rank-1 single feature vector: SelectFeatures' tensor path requires
        // rank>=2 (batch axis + feature axis), but a 1D tensor is an unambiguous
        // per-sample feature vector with no batch axis — gather the selected
        // indices directly into a new 1D tensor. This lets callers do
        // result.Predict(singleVector) with feature selection configured
        // (e.g. a permutation or column subset) without first wrapping to
        // [1, features]. Bounds were validated in the state==0 block above.
        if (input is Tensor<T> tensorInput && tensorInput.Shape.Length == 1)
        {
            var indices = new Tensor<int>(featureIndices.ToArray(), new[] { featureIndices.Count });
            return (TInput)(object)ResultEngine.TensorTake(tensorInput, indices);
        }

        return Helpers.OptimizerHelper<T, TInput, TOutput>.SelectFeatures(input, featureIndices);
    }

    /// <summary>
    /// Returns true when the default numeric <see cref="SafetyFilter{T}"/> would pass
    /// <paramref name="input"/> through unchanged — i.e. input validation is disabled, or
    /// the vector is within <see cref="SafetyFilterOptions{T}.MaxInputLength"/> and contains
    /// no NaN/Infinity. In that case <see cref="SafetyFilter{T}.ValidateInput"/> returns a
    /// valid result with no sanitization, so its per-call text scan can be skipped. Any
    /// violation returns false so the caller falls through to the full per-call validation
    /// for the exact diagnostic. Mirrors the matrix fast path in
    /// <see cref="ValidateAndSanitizeMatrix"/> (#1447 / #1458).
    /// </summary>
    private static bool IsCleanForDefaultVectorInputFilter(Vector<T> input, SafetyFilter<T> filter)
    {
        var opts = filter.GetOptions();
        if (!opts.EnableInputValidation)
        {
            return true;
        }

        if (input.Length > opts.MaxInputLength)
        {
            return false;
        }

        return AllFinite(Tensor<T>.FromVector(input));
    }

    /// <summary>
    /// True when no element is NaN or infinite: x - x is 0 for every finite x and NaN otherwise.
    /// </summary>
    private static bool AllFinite(Tensor<T> values)
    {
        return ResultEngine.TensorCountNonzero(ResultEngine.TensorSubtract(values, values)) == 0;
    }

    private Matrix<T> ValidateAndSanitizeMatrix(Matrix<T> input)
    {
        if (SafetyFilter == null)
        {
            return input;
        }

        if (input.Rows == 0 || input.Columns == 0)
        {
            return input;
        }

        // Vectorized fast path for the default numeric safety filter. The per-row
        // ValidateInput below runs text-based jailbreak/pattern detection
        // (ConvertToText stringifies every element, then DetectJailbreak regex-
        // matches the result) plus a SafetyValidationResult + List allocation PER
        // ROW. That machinery is meaningless on a numeric feature matrix yet costs
        // O(rows × cols) string building + regex per row — ~4.4 s on the AIsEval
        // 48k×10 LargeSet, the dominant term in AiModelBuilder<MultipleRegression>
        // Predict (issue #1447 P2; PyTorch's equivalent predict is ~0.4 s with no
        // such scan). For SafetyFilter<T> the only verdicts that apply to numeric
        // input are input-length and finiteness, so check those in a single pass:
        // if every row is within MaxInputLength and all elements are finite, the
        // per-row path would return the input unchanged — so return it directly.
        // Any violation falls through to the detailed per-row path, preserving the
        // exact row-level diagnostic and sanitization for genuinely bad data.
        if (SafetyFilter is SafetyFilter<T> defaultFilter && !defaultFilter.HasContentClassifier)
        {
            var opts = defaultFilter.GetOptions();
            if (!opts.EnableInputValidation)
            {
                return input;
            }
            if (input.Columns <= opts.MaxInputLength)
            {
                if (AllFinite(Tensor<T>.FromMatrix(input)))
                {
                    return input;
                }
            }
        }

        bool anySanitized = false;
        var sanitizedRows = new Vector<T>?[input.Rows];

        for (int i = 0; i < input.Rows; i++)
        {
            var row = input.GetRow(i);
            var validation = SafetyFilter.ValidateInput(row);
            if (!validation.IsValid)
            {
                var issues = validation.Issues.Count > 0
                    ? string.Join("; ", validation.Issues.Select(issue => $"{issue.Type}:{issue.Severity}"))
                    : "Unknown safety validation failure.";
                throw new InvalidOperationException($"Safety validation failed (row {i}): {issues}");
            }

            sanitizedRows[i] = validation.SanitizedInput;
            anySanitized |= validation.SanitizedInput != null;
        }

        if (!anySanitized)
        {
            return input;
        }

        var output = new Matrix<T>(input.Rows, input.Columns);
        for (int i = 0; i < input.Rows; i++)
        {
            var sanitizedRow = sanitizedRows[i] ?? input.GetRow(i);
            if (sanitizedRow.Length != input.Columns)
            {
                throw new InvalidOperationException($"Safety filter produced an incompatible sanitized row at index {i}.");
            }

            output.SetRow(i, sanitizedRow);
        }

        return output;
    }

    private Matrix<T> FilterMatrixOutput(Matrix<T> output)
    {
        if (SafetyFilter == null)
        {
            return output;
        }

        if (output.Rows == 0 || output.Columns == 0)
        {
            return output;
        }

        // Vectorized fast path for the default safety filter — mirrors the input
        // ValidateAndSanitizeMatrix fast path (issue #1447 / safety-filter
        // generalization). SafetyFilter<T>.FilterOutput's only check is
        // IdentifyHarmfulContent, which stringifies the row (ConvertToText) and
        // regex-matches harmful-content patterns. That is text-output moderation —
        // meaningless on a numeric prediction matrix, yet it allocates a result +
        // builds a string + runs regex PER ROW, the same O(rows) tax the input
        // path had. For a numeric matrix output the default filter has nothing to
        // do, so return it unchanged. (A false-positive harmful-content match on
        // stringified numbers would have been a spurious block; skipping it is
        // also the correct outcome.) Custom ISafetyFilter implementations keep the
        // per-row path below.
        // A content classifier scores the numeric output itself, so a filter with one keeps the per-row path.
        if (SafetyFilter is SafetyFilter<T> { HasContentClassifier: false })
        {
            return output;
        }

        var result = new Matrix<T>(output.Rows, output.Columns);
        for (int i = 0; i < output.Rows; i++)
        {
            var row = output.GetRow(i);
            var filtered = SafetyFilter.FilterOutput(row);

            if (filtered.FilteredOutput.Length != output.Columns)
            {
                throw new InvalidOperationException($"Safety filter produced an incompatible filtered row at index {i}.");
            }

            result.SetRow(i, filtered.FilteredOutput);
        }

        return result;
    }

    /// <summary>
    /// Begins an inference session for stateful inference features (e.g., KV-cache).
    /// </summary>
    /// <remarks>
    /// <para>
    /// Sessions are intended for serving-style workloads where you run many sequential inference steps.
    /// A session can create multiple independent sequences, each maintaining its own state (like KV-cache).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Use a session when you are doing "token-by-token" inference.
    ///
    /// - Use <see cref="Predict(TInput)"/> for one-off, stateless predictions.
    /// - Use <see cref="BeginInferenceSession"/> when you need the model to remember prior calls in the same sequence.
    /// </para>
    /// </remarks>
    public InferenceSession BeginInferenceSession()
    {
        ThrowIfModelDisposed();
        return new InferenceSession(this, InferenceOptimizationConfig);
    }

    private NeuralNetworkBase<T>? EnsureStatelessInferenceOptimizationsInitialized(NeuralNetworkBase<T> model)
    {
        if (_inferenceOptimizationsInitialized)
        {
            return _inferenceOptimizedNeuralModel;
        }

        lock (_inferenceOptimizationLock)
        {
            if (_inferenceOptimizationsInitialized)
            {
                return _inferenceOptimizedNeuralModel;
            }

            try
            {
                if (InferenceOptimizationConfig != null)
                {
                    // Stateless-only optimizations for plain Predict(): avoid stateful features that can leak across calls.
                    var statelessConfig = CreateStatelessInferenceConfig(InferenceOptimizationConfig);
                    var optimizer = new InferenceOptimizer<T>(statelessConfig);
                    var (optimizedModel, anyApplied) = optimizer.OptimizeForInference(model, cloneModel: true);
                    bool isCopy = !ReferenceEquals(optimizedModel, model);

                    _inferenceOptimizer = optimizer;
                    if (anyApplied)
                    {
                        _inferenceOptimizedNeuralModel = optimizedModel;
                        _ownsInferenceOptimizedNeuralModel = isCopy;
                    }
                    else
                    {
                        _inferenceOptimizedNeuralModel = null;
                        _ownsInferenceOptimizedNeuralModel = false;

                        // The optimizer cloned the model expecting to rewrite it, then found nothing to apply.
                        // Nothing will ever use that clone again, so release it now instead of leaving its
                        // layers' pooled buffers for the garbage collector.
                        if (isCopy)
                        {
                            AiDotNet.Helpers.DisposeOnceGuard.TryDispose(optimizedModel);
                        }
                    }
                }
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"AiModelResult: stateless inference optimizations failed; using the unoptimized model: {ex}");
                _inferenceOptimizer = null;
                _inferenceOptimizedNeuralModel = null;
                _ownsInferenceOptimizedNeuralModel = false;
            }
            finally
            {
                _inferenceOptimizationsInitialized = true;
            }

            return _inferenceOptimizedNeuralModel;
        }
    }

    private static AiDotNet.Configuration.InferenceOptimizationConfig CreateStatelessInferenceConfig(
        AiDotNet.Configuration.InferenceOptimizationConfig config)
    {
        return new AiDotNet.Configuration.InferenceOptimizationConfig
        {
            EnableFlashAttention = config.EnableFlashAttention,
            AttentionMasking = config.AttentionMasking,
            EnableLayerFusion = config.EnableLayerFusion,

            // Disable stateful/session-centric features for plain Predict().
            EnableKVCache = false,
            EnablePagedKVCache = false,
            EnableBatching = false,
            SpeculativeDecoding = new AiDotNet.Configuration.SpeculativeDecodingOptions { Enabled = false }
        };
    }

    /// <summary>
    /// Facade-friendly inference session that owns stateful inference internals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This type intentionally keeps inference internals behind the facade. Users create sequences via
    /// <see cref="CreateSequence()"/> and run inference via <see cref="InferenceSequence.Predict(TInput)"/>.
    /// </para>
    /// </remarks>
    public sealed class InferenceSession : IDisposable
    {
        private readonly AiModelResult<T, TInput, TOutput> _result;
        private readonly AiDotNet.Configuration.InferenceOptimizationConfig? _config;
        private bool _disposed;

        internal InferenceSession(
            AiModelResult<T, TInput, TOutput> result,
            AiDotNet.Configuration.InferenceOptimizationConfig? config)
        {
            Guard.NotNull(result);
            _result = result;
            _config = config;
        }

        /// <summary>
        /// Creates an independent sequence within this session.
        /// </summary>
        /// <remarks>
        /// <para>
        /// Each sequence represents an independent stream (e.g., one chat) and owns its own state.
        /// </para>
        /// </remarks>
        public InferenceSequence CreateSequence()
        {
            ThrowIfDisposed();
            return new InferenceSequence(_result, _config, multiLoRATask: null);
        }

        // Internal (serving/tests): allow selecting a Multi-LoRA task per sequence without expanding public API surface.
        internal InferenceSequence CreateSequence(string? multiLoRATask)
        {
            ThrowIfDisposed();
            return new InferenceSequence(_result, _config, multiLoRATask);
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            _disposed = true;
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException(nameof(InferenceSession));
            }
            _result.ThrowIfModelDisposed();
        }
    }

    /// <summary>
    /// Represents one independent, stateful inference sequence (e.g., one chat/generation stream).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A sequence may keep internal state across calls when inference optimizations are enabled (e.g., KV-cache).
    /// Call <see cref="Reset"/> to start a new logical sequence on the same object.
    /// </para>
    /// </remarks>
    public sealed class InferenceSequence : IDisposable
    {
        private readonly AiModelResult<T, TInput, TOutput> _result;
        private readonly AiDotNet.Configuration.InferenceOptimizationConfig? _config;
        private bool _disposed;

        // Session-local inference state (populated lazily when used).
        private InferenceOptimizer<T>? _sequenceOptimizer;
        private NeuralNetworkBase<T>? _sequenceOptimizedNeuralModel;

        // True when _sequenceOptimizedNeuralModel is a copy this sequence made (a KV-cache clone or a
        // Multi-LoRA clone) rather than the result's Model, which the sequence only borrows.
        private bool _ownsSequenceModel;
        private volatile bool _sequenceInitialized;
        private readonly object _sequenceLock = new();
        // A sequence can own an optimized model copy. Keep the device available for its cleanup even
        // when the parent result has already been disposed and can no longer service predictions.
        private readonly AiDotNet.Engines.ModelEngineLease? _sequenceEngine;

        internal InferenceSequence(
            AiModelResult<T, TInput, TOutput> result,
            AiDotNet.Configuration.InferenceOptimizationConfig? config,
            string? multiLoRATask)
        {
            Guard.NotNull(result);
            _result = result;
            _config = config;
            _multiLoRATask = multiLoRATask;
            _sequenceEngine = result._modelEngine?.Retain();
        }

        private IDisposable? EnterSequenceEngine() => _result._trainingOnlyGpu
            ? AiDotNet.Engines.ModelEngineLease.EnterCpu()
            : _sequenceEngine?.Enter();

        private string? _multiLoRATask;

        /// <summary>
        /// Runs a prediction for the given input within this sequence.
        /// </summary>
        /// <param name="newData">The input to predict on.</param>
        /// <returns>The predicted output.</returns>
        /// <remarks>
        /// <para>
        /// When inference optimizations are configured, this method may keep and reuse sequence-local state
        /// (such as a KV-cache) across calls for improved throughput and latency.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> This is like predicting with "memory". Each call can reuse what was computed
        /// previously for the same sequence so the next call can be faster.
        /// </para>
        /// </remarks>
        public TOutput Predict(TInput newData)
        {
            ThrowIfDisposed();
            using var modelEngineScope = EnterSequenceEngine();

            if (_result.Model == null)
            {
                throw new InvalidOperationException("Model is not initialized.");
            }

            var normalizedNewData = _result.PreprocessingInfo?.IsFitted == true
                ? _result.PreprocessingInfo.TransformFeatures(newData)
                : newData;

            // Apply feature selection if the optimizer selected a subset or permuted features during training.
            normalizedNewData = _result.ApplySelectedFeaturesForPrediction(normalizedNewData);

            // Session inference: use configured inference optimizations, including stateful ones, if applicable.
            if (_config != null &&
                _result.Model is NeuralNetworkBase<T> neuralModel &&
                normalizedNewData is Tensor<T> inputTensor)
            {
                var optimized = EnsureSequenceOptimizationsInitialized(neuralModel);
                if (optimized != null)
                {
                    // Stateful inference models mutate their sequence-local KV cache during Predict.
                    // Calls for different sequences can run concurrently, but calls on the same sequence
                    // must be serialized so cache updates cannot race with one another or with Reset.
                    lock (_sequenceLock)
                    {
                        var optimizedOutput = optimized.Predict(inputTensor);
                        if (optimizedOutput is TOutput output)
                        {
                            return _result.PreprocessingInfo?.IsTargetFitted == true
                                ? _result.PreprocessingInfo.InverseTransformPredictions(output)
                                : output;
                        }
                    }
                }
            }

            // Fallback: normal predict path (no JIT inside a session to keep behavior consistent).
            var normalizedPredictions = _result.Model.Predict(normalizedNewData);
            return _result.PreprocessingInfo?.IsTargetFitted == true
                ? _result.PreprocessingInfo.InverseTransformPredictions(normalizedPredictions)
                : normalizedPredictions;
        }

        /// <summary>
        /// Resets sequence-local inference state.
        /// </summary>
        /// <remarks>
        /// <para>
        /// This clears any cached state for the current sequence so the next prediction starts fresh.
        /// </para>
        /// <para>
        /// <b>For Beginners:</b> Call this when you want to start a new conversation/stream using the same sequence object.
        /// </para>
        /// </remarks>
        public void Reset()
        {
            ThrowIfDisposed();
            using var modelEngineScope = EnterSequenceEngine();
            lock (_sequenceLock)
            {
                _sequenceOptimizer?.ClearCache();
            }
        }

        // Internal: switch Multi-LoRA task for this sequence, resetting state to avoid cache leakage.
        internal void SetMultiLoRATask(string? taskName)
        {
            ThrowIfDisposed();
            using var modelEngineScope = EnterSequenceEngine();
            lock (_sequenceLock)
            {
                if (string.Equals(_multiLoRATask, taskName, StringComparison.Ordinal))
                    return;

                _multiLoRATask = taskName;

                try
                {
                    _sequenceOptimizer?.ClearCache();
                }
                catch
                {
                    // Best-effort.
                }

                _sequenceOptimizer = null;
                ReleaseSequenceModel();
                _sequenceInitialized = false;
            }
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            using var lease = _sequenceEngine;
            using var modelEngineScope = EnterSequenceEngine();

            // Disposal must not throw, but a failure is still reported. OutOfMemoryException is left to propagate:
            // nothing here can recover from it and swallowing it would hide the process state.
            try
            {
                _sequenceOptimizer?.ClearCache();
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                System.Diagnostics.Trace.TraceWarning($"Inference sequence: clearing the optimizer cache during dispose failed: {ex}");
            }

            lock (_sequenceLock)
            {
                try
                {
                    ReleaseSequenceModel();
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    // The copy is unreachable either way.
                    System.Diagnostics.Trace.TraceWarning($"Inference sequence: releasing its model copy failed: {ex}");
                }
            }
        }

        /// <summary>
        /// Releases the sequence's model copy when the sequence made it, then forgets it. The result's own
        /// <c>Model</c> -- which a sequence uses directly when no copy was needed -- is never released
        /// here; the result owns it.
        /// </summary>
        private void ReleaseSequenceModel()
        {
            var copy = _sequenceOptimizedNeuralModel;
            bool owned = _ownsSequenceModel;
            _sequenceOptimizedNeuralModel = null;
            _ownsSequenceModel = false;
            if (owned && copy is not null && !ReferenceEquals(copy, _result.Model))
            {
                AiDotNet.Helpers.DisposeOnceGuard.TryDispose(copy);
            }
        }

        // Exposed to AiDotNetTests via InternalsVisibleTo for integration verification without expanding the public API surface.
        internal Dictionary<string, object> GetInferenceStatistics()
        {
            ThrowIfDisposed();
            lock (_sequenceLock)
            {
                return _sequenceOptimizer?.GetStatistics() ?? new Dictionary<string, object>();
            }
        }

        internal bool IsKvCacheActive
        {
            get
            {
                ThrowIfDisposed();
                lock (_sequenceLock)
                {
                    return _sequenceOptimizer != null
                        && (_sequenceOptimizer.KVCache != null || _sequenceOptimizer.PagedKVCache != null);
                }
            }
        }

        private NeuralNetworkBase<T>? EnsureSequenceOptimizationsInitialized(NeuralNetworkBase<T> model)
        {
            if (_sequenceInitialized)
            {
                return _sequenceOptimizedNeuralModel;
            }

            lock (_sequenceLock)
            {
                if (_sequenceInitialized)
                {
                    return _sequenceOptimizedNeuralModel;
                }

                NeuralNetworkBase<T>? multiLoRACopy = null;
                try
                {
                    // Every sequence owns its optimizer and cache, but all sequences clone the same source
                    // model. Model cloning resolves/serializes lazy layer state, which is not safe to enumerate
                    // concurrently. Share the result-level optimization lock so independent sequence setup
                    // cannot race either another sequence or stateless optimization of the same model.
                    lock (_result._inferenceOptimizationLock)
                    {
                        if (_config != null)
                        {
                            // If Multi-LoRA is in use, isolate per-sequence task selection by cloning and selecting task
                            // before applying any further inference optimizations.
                            NeuralNetworkBase<T> modelForSequence = model;
                            bool hasMultiLoRATask = !string.IsNullOrWhiteSpace(_multiLoRATask);
                            if (hasMultiLoRATask && _multiLoRATask is not null)
                            {
                                try
                                {
                                    modelForSequence = (NeuralNetworkBase<T>)model.Clone();
                                    multiLoRACopy = modelForSequence;

                                    // Shared with the serving batcher (AiDotNet.LoRA.LoRAAdapterSelection) so the
                                    // "switch every adapter layer to this task" logic lives in exactly one place.
                                    int appliedCount = AiDotNet.LoRA.LoRAAdapterSelection.SelectTask(modelForSequence, _multiLoRATask);

                                    InferenceDiagnostics.RecordDecision(
                                        area: "InferenceSession",
                                        feature: "MultiLoRA",
                                        enabled: appliedCount > 0,
                                        reason: appliedCount > 0 ? $"Task={_multiLoRATask}" : $"NoMultiLoRAAdapters(Task={_multiLoRATask})");
                                }
                                catch (Exception ex)
                                {
                                    InferenceDiagnostics.RecordException("InferenceSession", "MultiLoRA", ex, $"Task={_multiLoRATask};FallbackToBaseModel");
                                    modelForSequence = model;
                                }
                            }

                            // In a session, prefer causal masking defaults when user left it as Auto.
                            //
                            // Clone() rather than a field-by-field copy: this used to name fourteen
                            // properties by hand, which silently discarded every other setting on the
                            // config (eviction policy, positional encoding, RoPE theta, batching
                            // bounds, prefill chunking, quantization, layer fusion, tensor parallel
                            // size) for any session that left AttentionMasking on Auto. A hand copy
                            // also cannot be kept correct: the next property added here would be
                            // dropped with no error at the point the user set it.
                            var sessionConfig = _config;
                            if (_config.AttentionMasking == AiDotNet.Configuration.AttentionMaskingMode.Auto)
                            {
                                sessionConfig = _config.Clone();
                                sessionConfig.AttentionMasking = AiDotNet.Configuration.AttentionMaskingMode.Causal;
                            }

                            var optimizer = new InferenceOptimizer<T>(sessionConfig);
                            // Flow the user's speculative-decoding draft (builder ConfigureSpeculativeDecoding) into the
                            // in-session optimizer so its SpeculativeDecoder uses the chosen draft instead of the default
                            // N-gram; when none was supplied the optimizer falls back to the N-gram draft itself.
                            if (_result.ServingDraftModel is { } sessionDraft)
                            {
                                optimizer.SetCustomDraftModel(sessionDraft);
                            }
                            var (optimizedModel, anyApplied) = optimizer.OptimizeForInference(modelForSequence, cloneModel: ReferenceEquals(modelForSequence, model));

                            _sequenceOptimizer = optimizer;
                            // If Multi-LoRA was requested, keep the per-sequence model even when no other optimizations apply.
                            var kept = anyApplied || !ReferenceEquals(modelForSequence, model) ? optimizedModel : null;
                            _sequenceOptimizedNeuralModel = kept;
                            _ownsSequenceModel = kept is not null && !ReferenceEquals(kept, model);

                            // Two clones can be live here, and each is released on its own terms.
                            // Chaining the second release behind else-if leaked one of them: when
                            // SelectTask throws, modelForSequence is reset to the source model while
                            // multiLoRACopy still holds the LoRA clone. The optimizer can then clone
                            // the source model again and apply nothing -- an MHA layer satisfies its
                            // clone predicate while non-causal masking disables the KV-cache rewrite
                            // -- so kept is null, the first branch releases the optimizer's clone and
                            // the LoRA clone never reaches the second, holding its layers' pooled
                            // buffers until the garbage collector ran.
                            if (kept is null && !ReferenceEquals(optimizedModel, model))
                            {
                                AiDotNet.Helpers.DisposeOnceGuard.TryDispose(optimizedModel);
                            }

                            if (multiLoRACopy is not null
                                && !ReferenceEquals(multiLoRACopy, kept)
                                && !ReferenceEquals(multiLoRACopy, model))
                            {
                                AiDotNet.Helpers.DisposeOnceGuard.TryDispose(multiLoRACopy);
                            }
                        }
                    }
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    // Optimizations are optional: the sequence falls back to the unoptimized model, and the failure is
                    // reported rather than swallowed.
                    System.Diagnostics.Trace.TraceWarning($"Inference sequence: session optimizations failed; using the unoptimized model: {ex}");
                    _sequenceOptimizer = null;
                    _sequenceOptimizedNeuralModel = null;
                    _ownsSequenceModel = false;

                    // A Multi-LoRA clone made before the failure has no other owner.
                    if (multiLoRACopy is not null && !ReferenceEquals(multiLoRACopy, model))
                    {
                        try { AiDotNet.Helpers.DisposeOnceGuard.TryDispose(multiLoRACopy); }
                        catch (Exception disposeEx) when (disposeEx is not OutOfMemoryException)
                        {
                            System.Diagnostics.Trace.TraceWarning($"Inference sequence: releasing the Multi-LoRA copy failed: {disposeEx}");
                        }
                    }
                }
                finally
                {
                    _sequenceInitialized = true;
                }

                return _sequenceOptimizedNeuralModel;
            }
        }

        private void ThrowIfDisposed()
        {
            if (_disposed)
            {
                throw new ObjectDisposedException(nameof(InferenceSequence));
            }
            _result.ThrowIfModelDisposed();
        }
    }

    /// <summary>
    /// Gets the default loss function used by this model for gradient computation.
    /// </summary>
    /// <exception cref="InvalidOperationException">If Model is not initialized.</exception>
    [JsonIgnore]
    public ILossFunction<T> DefaultLossFunction
    {
        get
        {
            if (Model == null)
            {
                throw new InvalidOperationException("Model is not initialized.");
            }
            return Model.DefaultLossFunction;
        }
    }

    /// <summary>
    /// Computes gradients of the loss function with respect to model parameters WITHOUT updating parameters.
    /// </summary>
    /// <param name="input">The input data (will be normalized automatically).</param>
    /// <param name="target">The target/expected output (will be normalized automatically).</param>
    /// <param name="lossFunction">The loss function to use. If null, uses the model's default loss function.</param>
    /// <returns>A vector containing gradients with respect to all model parameters.</returns>
    /// <exception cref="InvalidOperationException">If Model or Normalizer is not initialized.</exception>
    /// <remarks>
    /// <para>
    /// This method normalizes input and target before computing gradients, maintaining consistency
    /// with the Predict method. Gradients are computed on normalized data and returned as-is
    /// (gradients are with respect to parameters, not outputs, so no denormalization is needed).
    /// </para>
    /// <para><b>For Beginners:</b>
    /// This calculates which direction to adjust the model's parameters to reduce error,
    /// without actually changing them. Input and target are automatically normalized before
    /// gradient computation, just like Predict normalizes input automatically.
    /// </para>
    /// </remarks>
    public Vector<T> ComputeGradients(TInput input, TOutput target, ILossFunction<T>? lossFunction = null)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        // Normalize input and target to maintain API consistency with Predict
        var normalizedInput = PreprocessingInfo?.IsFitted == true
            ? PreprocessingInfo.TransformFeatures(input)
            : input;
        var normalizedTarget = PreprocessingInfo?.IsTargetFitted == true && PreprocessingInfo.TargetPipeline is not null
            ? PreprocessingInfo.TargetPipeline.Transform(target)
            : target;

        // Compute gradients on normalized data (gradients are wrt parameters, no denormalization needed)
        return InterfaceGuard.GradientComputable(Model).ComputeGradients(normalizedInput, normalizedTarget, lossFunction);
    }

    /// <summary>
    /// Applies pre-computed gradients to update the model parameters.
    /// </summary>
    /// <param name="gradients">The gradient vector to apply.</param>
    /// <param name="learningRate">The learning rate for the update.</param>
    /// <exception cref="InvalidOperationException">If Model is not initialized.</exception>
    /// <remarks>
    /// <para>
    /// This method delegates to the underlying model's ApplyGradients implementation.
    /// Updates parameters using: θ = θ - learningRate * gradients
    /// </para>
    /// <para><b>For Beginners:</b>
    /// After computing gradients, this method actually updates the model's parameters
    /// by moving them in the direction that reduces error. It delegates to the wrapped model.
    /// </para>
    /// </remarks>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        InterfaceGuard.GradientComputable(Model).ApplyGradients(gradients, learningRate);
        ReleaseInferenceCopyAfterWeightChange();
    }

    /// <summary>
    /// Training is not supported on AiModelResult. Use AiModelBuilder to create and train new models.
    /// </summary>
    /// <param name="input">Input training data (not used).</param>
    /// <param name="expectedOutput">Expected output values (not used).</param>
    /// <exception cref="InvalidOperationException">Always thrown - AiModelResult represents an already-trained model and cannot be retrained.</exception>
    /// <remarks>
    /// AiModelResult is a snapshot of a trained model with its optimization results and metadata.
    /// Retraining would invalidate the OptimizationResult and metadata.
    /// To train a new model or retrain with different data, use AiModelBuilder.Build() instead.
    /// </remarks>
    public void Train(TInput input, TOutput expectedOutput)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        throw new InvalidOperationException(
            "AiModelResult represents an already-trained model and cannot be retrained. " +
            "The OptimizationResult and metadata reflect the original training process. " +
            "To train a new model, use AiModelBuilder.Build() instead.");
    }

    /// <summary>
    /// Quickly adapts the model to a new task using a few examples (few-shot learning).
    /// </summary>
    /// <param name="supportX">Input features for adaptation (typically 1-50 examples per class).</param>
    /// <param name="supportY">Target outputs for adaptation.</param>
    /// <param name="steps">Number of adaptation steps (default 10 for meta-learning, 50 for supervised).</param>
    /// <param name="learningRate">Learning rate for adaptation (default 0.01). Set to -1 to use config defaults.</param>
    /// <remarks>
    /// <para>
    /// This method performs lightweight adaptation to quickly adjust the model to a new task or domain.
    /// It is designed for scenarios where you have limited labeled data and need fast adaptation.
    /// </para>
    /// <para><b>For Beginners:</b> Adapt() is like giving your model a quick "refresher course" on a new task.
    ///
    /// <b>When to use Adapt():</b>
    /// - You have 1-50 examples of a new task
    /// - You need quick adjustment (seconds to minutes)
    /// - You want to preserve the model's general capabilities
    ///
    /// <b>How it works:</b>
    /// - <b>Meta-learning models:</b> Uses the meta-learner's fast adaptation (inner loop)
    /// - <b>Supervised models:</b> Performs quick fine-tuning with small learning rate
    /// - <b>With LoRA:</b> Only adapts small adapter layers (very efficient!)
    /// - <b>Without LoRA:</b> Updates all parameters (slower but more flexible)
    ///
    /// <b>Examples:</b>
    /// - Adapt a general image classifier to recognize a new category (5-10 images)
    /// - Adjust a language model to a specific writing style (10-20 examples)
    /// - Fine-tune a recommendation model to a new user (5-15 interactions)
    ///
    /// <b>Performance:</b>
    /// - Meta-learning + LoRA: Fastest (milliseconds to seconds)
    /// - Meta-learning alone: Fast (seconds)
    /// - Supervised + LoRA: Moderate (seconds to minutes)
    /// - Supervised alone: Slower (minutes)
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when Model is not initialized.</exception>
    /// <exception cref="ArgumentNullException">Thrown when supportX or supportY is null.</exception>
    public void Adapt(TInput supportX, TOutput supportY, int steps = -1, double learningRate = -1)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
            throw new InvalidOperationException("Model is not initialized - cannot adapt");
        if (supportX == null)
            throw new ArgumentNullException(nameof(supportX), "Support set features cannot be null");
        if (supportY == null)
            throw new ArgumentNullException(nameof(supportY), "Support set targets cannot be null");

        // Determine default steps based on model type
        if (steps == -1)
        {
            steps = MetaLearner != null ? 10 : 50;
        }

        // Determine default learning rate based on model type
        // Meta-learning models use smaller LR (already meta-trained)
        // Supervised models use standard fine-tuning LR
        if (learningRate < 0)
        {
            learningRate = MetaLearner != null ? 0.001 : 0.01;
        }

        // Meta-learning path: Use fast adaptation
        if (MetaLearner != null)
        {
            // The support set in the units Predict feeds the model: features through the fitted preprocessing and
            // feature selection, targets through the fitted target preprocessing (Predict inverts it).
            var features = PreprocessingInfo?.IsFitted == true ? PreprocessingInfo.TransformFeatures(supportX) : supportX;
            features = ApplySelectedFeaturesForPrediction(features);
            var targets = PreprocessingInfo is { IsTargetFitted: true, TargetPipeline: { } targetPipeline }
                ? targetPipeline.Transform(supportY)
                : supportY;
            var task = new MetaLearningTask<T, TInput, TOutput>
            {
                SupportSetX = features,
                SupportSetY = targets,
                QuerySetX = features,  // Use support as query for adaptation
                QuerySetY = targets
            };

            // The adapted model is conditioned on the support set (its labels, its context, its adapted weights), so
            // it - not the meta-model's parameters - serves the predictions that follow.
            _adaptedMetaModel = MetaLearner.Adapt(task);
        }
        else
        {
            _adaptedMetaModel = null;
            // Supervised learning path: Quick fine-tuning
            // LoRA Integration Note: Parameter-efficient fine-tuning with LoRA requires:
            // 1. For neural networks: Access to model layers to apply LoRAConfiguration.ApplyLoRA()
            //    - Requires architectural refactoring to expose layers through IFullModel
            //    - Or adding LoRA-aware training methods to model interface
            // 2. For non-neural models (regression, polynomial): Different approach needed
            //    - Apply low-rank decomposition at parameter level
            //    - Research territory for non-layer-based models
            // For now, perform standard full-parameter adaptation
            //
            // When LoRA is properly integrated (future PR), this will become:
            // if (LoRAConfiguration != null && Model is ILayeredModel layeredModel)
            // {
            //     var loraLayers = layeredModel.GetLayers().Select(l => LoRAConfiguration.ApplyLoRA(l));
            //     // Train with LoRA-adapted layers
            // }

            // Perform gradient descent steps
            for (int step = 0; step < steps; step++)
            {
                // Use Model.Train() which performs one gradient step
                Model.Train(supportX, supportY);
            }
        }

        ReleaseInferenceCopyAfterWeightChange();
    }

    /// <summary>
    /// Performs comprehensive fine-tuning on a dataset to optimize for a specific task.
    /// </summary>
    /// <param name="trainX">Training input features (typically 100-10,000+ examples).</param>
    /// <param name="trainY">Training target outputs.</param>
    /// <param name="epochs">Number of training epochs (default 100 for supervised, 50 for meta-learning).</param>
    /// <param name="validationX">Optional validation features for monitoring overfitting.</param>
    /// <param name="validationY">Optional validation targets.</param>
    /// <param name="learningRate">Learning rate for fine-tuning (default 0.001). Set to -1 to use config defaults.</param>
    /// <remarks>
    /// <para>
    /// This method performs extensive fine-tuning to optimize the model for a specific task or domain.
    /// It is designed for scenarios where you have substantial labeled data and computational resources.
    /// </para>
    /// <para><b>For Beginners:</b> FineTune() is like giving your model a complete "training course" on a new task.
    ///
    /// <b>When to use FineTune():</b>
    /// - You have 100+ labeled examples
    /// - You can afford longer training time (minutes to hours)
    /// - You want to maximize performance on a specific task
    /// - You're okay with the model specializing (losing some generality)
    ///
    /// <b>How it works:</b>
    /// - <b>Meta-learning models:</b> Extended adaptation with more steps
    /// - <b>Supervised models:</b> Standard fine-tuning with full optimization
    /// - <b>With LoRA:</b> Only trains adapter layers (efficient, preserves base model)
    /// - <b>Without LoRA:</b> Updates all parameters (full fine-tuning)
    ///
    /// <b>Difference from Adapt():</b>
    /// - Adapt(): 1-50 examples, 10-50 steps, preserves generality
    /// - FineTune(): 100+ examples, 100-1000+ steps, optimizes for specific task
    ///
    /// <b>Examples:</b>
    /// - Fine-tune a general classifier on domain-specific data (1000+ images)
    /// - Adapt a language model to a specific industry (10,000+ documents)
    /// - Specialize a recommender for a specific user segment (5,000+ interactions)
    ///
    /// <b>Performance:</b>
    /// - With LoRA: Faster, less memory, preserves base model
    /// - Without LoRA: Slower, more memory, fully specialized
    /// - With validation: Better generalization, prevents overfitting
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when Model is not initialized.</exception>
    /// <exception cref="ArgumentNullException">Thrown when trainX or trainY is null.</exception>
    public void FineTune(
        TInput trainX,
        TOutput trainY,
        int epochs = -1,
        TInput? validationX = default,
        TOutput? validationY = default,
        double learningRate = -1)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
            throw new InvalidOperationException("Model is not initialized - cannot fine-tune");
        if (trainX == null)
            throw new ArgumentNullException(nameof(trainX), "Training features cannot be null");
        if (trainY == null)
            throw new ArgumentNullException(nameof(trainY), "Training targets cannot be null");

        // Determine default epochs based on model type
        if (epochs == -1)
        {
            epochs = MetaLearner != null ? 50 : 100;
        }

        // Determine default learning rate based on model type
        // Meta-learning models use smaller LR for fine-tuning (preserve meta-trained features)
        // Supervised models use standard fine-tuning LR
        if (learningRate < 0)
        {
            learningRate = MetaLearner != null ? 0.0001 : 0.001;
        }

        // Meta-learning path: Extended adaptation
        if (MetaLearner != null)
        {
            // For meta-learning, fine-tuning is just extended adaptation
            // Use more steps for thorough optimization
            Adapt(trainX, trainY, steps: epochs, learningRate: learningRate);
        }
        else
        {
            // Supervised learning path: Full fine-tuning
            // LoRA Integration Note: Same architectural considerations as Adapt() method
            // Parameter-efficient fine-tuning requires model architecture refactoring to expose layers
            // For now, perform standard full-parameter fine-tuning

            // Perform training epochs
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                // Train on full dataset
                Model.Train(trainX, trainY);

                // Validation monitoring: Future enhancement for early stopping
                // Would require loss calculation on validation set and stopping criteria
            }
        }

        ReleaseInferenceCopyAfterWeightChange();
    }

    /// <summary>
    /// Gets the parameters of the underlying model.
    /// </summary>
    /// <returns>A vector containing the model parameters.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the Model is not initialized.</exception>
    public Vector<T> GetParameters()
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        return InterfaceGuard.Parameterizable(Model).GetParameters();
    }

    /// <summary>
    /// Setting parameters is not supported on AiModelResult.
    /// </summary>
    /// <param name="parameters">The parameter vector (not used).</param>
    /// <exception cref="InvalidOperationException">Always thrown - AiModelResult parameters cannot be modified.</exception>
    /// <remarks>
    /// Modifying parameters would invalidate the OptimizationResult which reflects the optimized parameter values.
    /// To create a model with different parameters, use AiModelBuilder with custom initial parameters.
    /// </remarks>
    public void SetParameters(Vector<T> parameters)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        throw new InvalidOperationException(
            "AiModelResult parameters cannot be modified. " +
            "The current parameters reflect the optimized solution from the training process. " +
            "To create a model with different parameters, use AiModelBuilder.");
    }

    /// <summary>
    /// Gets the number of parameters in the underlying model, or 0 when the model
    /// has no trainable parameter vector (e.g. tree-based models).
    /// </summary>
    /// <remarks>
    /// Derived/query property — returns 0 for non-parameterizable models instead of
    /// throwing, mirroring <see cref="SanitizeParameters"/>'s <c>TryParameterizable</c>
    /// pattern. This prevents <see cref="Serialize()"/> (which JSON-serializes this facade)
    /// from failing on models without a parameter vector; the model's own state is
    /// persisted separately via <c>SerializedModelData</c>. Marked <c>[JsonIgnore]</c>
    /// because it is derived from <c>Model</c>, not independent serializable state.
    /// </remarks>
    [JsonIgnore]
    public long ParameterCount
    {
        get
        {
            if (Model == null)
            {
                return 0;
            }

            return InterfaceGuard.TryParameterizable(Model)?.ParameterCount ?? 0;
        }
    }

    /// <inheritdoc/>
    [JsonIgnore]
    public bool SupportsParameterInitialization => ParameterCount > 0;

    /// <inheritdoc/>
    public Vector<T> SanitizeParameters(Vector<T> parameters)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        return InterfaceGuard.TryParameterizable(Model)?.SanitizeParameters(parameters) ?? parameters;
    }

    /// <summary>
    /// Creates a new instance with the specified parameters.
    /// </summary>
    /// <param name="parameters">The parameter vector to use.</param>
    /// <returns>A new AiModelResult with updated parameters.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the Model is not initialized.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a new model with updated parameters. The OptimizationResult is deep-copied
    /// and updated to reference the new model. NormalizationInfo is shared (shallow-copied) since
    /// normalization parameters don't change when model parameters change.
    /// </para>
    /// <para>
    /// All configuration components (prompt engineering, RAG, agents, etc.) are shallow-copied,
    /// meaning they are shared between the original and new instance. See <see cref="DeepCopy"/>
    /// for detailed documentation on which components are deep vs shallow copied.
    /// </para>
    /// </remarks>
    public IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        // WithParameters already creates the replacement model. A second DeepCopy
        // would retain an unreachable engine lease when the model is itself a result.
        OptimizationResult<T, TInput, TOutput> updatedOptimizationResult;
        if (ReferenceEquals(OptimizationResult.BestSolution, Model))
        {
            updatedOptimizationResult = OptimizationResult.WithParameters(parameters);
        }
        else
        {
            updatedOptimizationResult = CopyOptimizationMetadata();
            updatedOptimizationResult.BestSolution = InterfaceGuard.Parameterizable(Model).WithParameters(parameters);
        }

        // Create new result with updated optimization result
        // Preserve all configuration properties to ensure deployment behavior, model adaptation,
        // training history, and Graph RAG configuration are maintained across parameter updates
        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = updatedOptimizationResult,
            PreprocessingInfo = PreprocessingInfo,
            BiasDetector = BiasDetector,
            FairnessEvaluator = FairnessEvaluator,
            RagRetriever = RagRetriever,
            RagReranker = RagReranker,
            RagGenerator = RagGenerator,
            QueryProcessors = QueryProcessors,
            ChunkingStrategy = ChunkingStrategy,
            ContextCompressor = ContextCompressor,
            DocumentStore = DocumentStore,
            LoRAConfiguration = LoRAConfiguration,
            CrossValidationResult = CrossValidationResult,
            AutoMLSummary = AutoMLSummary,
            // Evolution results describe a finished search rather than the model's parameters, so a
            // parameter update or a deep copy carries them across unchanged.
            EvolutionSummary = EvolutionSummary,
            ProgramEvolution = ProgramEvolution,
            EvolutionRunResult = EvolutionRunResultObject,
            DeploymentConfiguration = DeploymentConfiguration,
            // JIT compilation is parameter-specific, don't copy
            InferenceOptimizationConfig = InferenceOptimizationConfig,
            JitCompilationConfig = JitCompilationConfig,
            CompilationOptions = new AiDotNet.Models.Options.CompilationOptions(CompilationOptions),
            AllowNondeterminism = AllowNondeterminism,
            SegmentationVisualization = SegmentationVisualization,
            ReasoningConfig = ReasoningConfig,
            KnowledgeGraph = KnowledgeGraph,
            GraphStore = GraphStore,
            HybridGraphRetriever = HybridGraphRetriever,
            MetaLearner = MetaLearner,
            MetaTrainingResult = MetaTrainingResult,
            Tokenizer = Tokenizer,
            TokenizationConfig = TokenizationConfig,
            GenerationStopTokenIds = GenerationStopTokenIds,
            PromptTemplate = PromptTemplate,
            PromptOptimizer = PromptOptimizer,
            FewShotExampleSelector = FewShotExampleSelector,
            PromptAnalyzer = PromptAnalyzer,
            PromptCompressor = PromptCompressor,
            // Training Infrastructure - shallow copy (shared references)
            ExperimentRun = ExperimentRun,
            ExperimentTracker = ExperimentTracker,
            CheckpointManager = CheckpointManager,
            ModelRegistry = ModelRegistry,
            TrainingMonitor = TrainingMonitor,
            EarlyStopTriggered = EarlyStopTriggered,
            StopReason = StopReason,
            MixedPrecisionEngaged = MixedPrecisionEngaged,
            MixedPrecisionStatus = MixedPrecisionStatus,
            HyperparameterOptimizationResult = HyperparameterOptimizationResult,
            ExperimentRunId = ExperimentRunId,
            ExperimentId = ExperimentId,
            ModelVersion = ModelVersion,
            RegisteredModelName = RegisteredModelName,
            CheckpointPath = CheckpointPath,
            DataVersionHash = DataVersionHash,
            HyperparameterTrialId = HyperparameterTrialId,
            Hyperparameters = Hyperparameters,
            TrainingMetricsHistory = TrainingMetricsHistory,
            // Interpretability - preserve across clones
            InterpretabilityOptions = InterpretabilityOptions,
            // Weight-streaming telemetry — preserved verbatim across
            // parameter updates: streaming engagement is a property of
            // the model architecture (and the WeightRegistry singleton
            // it registered with), not of the parameter vector. A
            // WithParameters call doesn't load or unload weights from
            // the streaming pool — it routes new flat-vector parameters
            // through the existing registry — so the original report
            // remains accurate. Closes review-comment #1271.rT-I.
            WeightStreamingReport = WeightStreamingReport
        };

        var updated = new AiModelResult<T, TInput, TOutput>(options);
        CopyRobustnessStateTo(updated);
        updated.CausalDiscoveryResult = CausalDiscoveryResult;
        updated.ReturnedEpoch = ReturnedEpoch;
        updated.TrainingNotices = TrainingNotices;
        CopyModelEngineTo(updated);
        return updated;
    }

    /// <summary>
    /// Gets the indices of features that are actively used by the underlying model.
    /// </summary>
    /// <returns>An enumerable of active feature indices.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the Model is not initialized.</exception>
    public IEnumerable<int> GetActiveFeatureIndices()
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        // A model may yield feature indices lazily. Finish enumeration under its own engine.
        return InterfaceGuard.FeatureAware(Model).GetActiveFeatureIndices().ToArray();
    }

    /// <summary>
    /// Setting active feature indices is not supported on AiModelResult.
    /// </summary>
    /// <param name="featureIndices">The feature indices (not used).</param>
    /// <exception cref="InvalidOperationException">Always thrown - AiModelResult feature configuration cannot be modified.</exception>
    /// <remarks>
    /// Changing active features would invalidate the trained model and optimization results.
    /// To train a model with different features, use AiModelBuilder with the desired feature configuration.
    /// </remarks>
    public void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        throw new InvalidOperationException(
            "AiModelResult active features cannot be modified. " +
            "The model was trained with a specific feature set. " +
            "To use different features, train a new model using AiModelBuilder.");
    }

    /// <summary>
    /// Checks if a specific feature is used by the underlying model.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to check.</param>
    /// <returns>True if the feature is used, false otherwise.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the Model is not initialized.</exception>
    public bool IsFeatureUsed(int featureIndex)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        return InterfaceGuard.FeatureAware(Model).IsFeatureUsed(featureIndex);
    }

    /// <summary>
    /// Gets the feature importance scores from the underlying model.
    /// </summary>
    /// <returns>A dictionary mapping feature names to importance scores.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the Model is not initialized.</exception>
    public Dictionary<string, T> GetFeatureImportance()
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
        {
            throw new InvalidOperationException("Model is not initialized.");
        }

        return Model.GetFeatureImportance();
    }

    #region Model Interpretability Methods

    /// <summary>
    /// Explains a single prediction using SHAP (SHapley Additive exPlanations) values.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="backgroundData">Representative background data for computing expected values.</param>
    /// <returns>A SHAP explanation showing how each feature contributed to this prediction.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized or SHAP is not enabled.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> SHAP values tell you exactly how much each feature contributed
    /// to this specific prediction compared to an "average" prediction.
    ///
    /// Example interpretation:
    /// - Baseline: $300,000 (average house price)
    /// - SHAP for Bedrooms: +$50,000 (having 4 bedrooms adds value)
    /// - SHAP for Location: +$100,000 (good neighborhood)
    /// - SHAP for Age: -$30,000 (older house reduces value)
    /// - Prediction: $420,000
    ///
    /// The sum of SHAP values plus baseline always equals the prediction.
    /// </para>
    /// </remarks>
    public SHAPExplanation<T> ExplainWithSHAP(Vector<T> instance, Matrix<T> backgroundData)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        if (!options.EnableSHAP)
            throw new InvalidOperationException("SHAP is not enabled. Configure interpretability with EnableSHAP = true.");

        // Create a prediction function from the model
        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new SHAPExplainer<T>(
            predictFunc,
            backgroundData,
            nSamples: options.SHAPSampleCount,
            featureNames: options.FeatureNames,
            randomState: options.Seed);

        return explainer.Explain(instance);
    }

    /// <summary>
    /// Explains multiple predictions using SHAP values and returns global feature importance.
    /// </summary>
    /// <param name="data">The input instances to explain.</param>
    /// <param name="backgroundData">Representative background data for computing expected values.</param>
    /// <returns>A global SHAP explanation with aggregated feature importance across all instances.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized or SHAP is not enabled.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This aggregates SHAP values across many predictions to show
    /// which features are most important overall. Use GetFeatureImportance() on the result
    /// to see a ranked list of features by their average absolute SHAP value.
    /// </para>
    /// </remarks>
    public GlobalSHAPExplanation<T> ExplainGlobalWithSHAP(Matrix<T> data, Matrix<T> backgroundData)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        if (!options.EnableSHAP)
            throw new InvalidOperationException("SHAP is not enabled. Configure interpretability with EnableSHAP = true.");

        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new SHAPExplainer<T>(
            predictFunc,
            backgroundData,
            nSamples: options.SHAPSampleCount,
            featureNames: options.FeatureNames,
            randomState: options.Seed);

        return explainer.ExplainGlobal(data);
    }

    /// <summary>
    /// Explains a single prediction using LIME (Local Interpretable Model-agnostic Explanations).
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <returns>A LIME explanation with local feature weights.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized or LIME is not enabled.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> LIME explains predictions by fitting a simple linear model
    /// around the specific instance. It creates many slightly modified versions of your input,
    /// sees how predictions change, and fits a simple model to understand local behavior.
    ///
    /// The coefficients tell you the direction and magnitude of each feature's effect:
    /// - Positive coefficient: Feature value pushed prediction higher
    /// - Negative coefficient: Feature value pushed prediction lower
    /// - LocalR2 tells you how well the simple model approximates the complex one locally
    /// </para>
    /// </remarks>
    public LIMEExplanationResult<T> ExplainWithLIME(Vector<T> instance)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        if (!options.EnableLIME)
            throw new InvalidOperationException("LIME is not enabled. Configure interpretability with EnableLIME = true.");

        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new LIMEExplainer<T>(
            predictFunc,
            instance.Length,
            nSamples: options.LIMESampleCount,
            kernelWidth: options.LIMEKernelWidth ?? 0.75,
            featureNames: options.FeatureNames,
            randomState: options.Seed);

        return explainer.Explain(instance);
    }

    /// <summary>
    /// Computes permutation feature importance for the model.
    /// </summary>
    /// <param name="X">The feature matrix to evaluate on.</param>
    /// <param name="y">The target values for evaluation.</param>
    /// <param name="scoreFunction">
    /// A function that computes a score given (actual, predicted). Higher scores = better.
    /// If null, uses R² for regression-like outputs.
    /// </param>
    /// <returns>Feature importance scores showing which features matter most.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized or permutation importance is not enabled.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Permutation importance measures how much the model's score drops
    /// when each feature is randomly shuffled. If shuffling a feature hurts performance a lot,
    /// that feature is important.
    ///
    /// The ImportanceStds values show how consistent the importance estimates are across
    /// multiple shuffles. High standard deviation means the importance estimate is uncertain.
    /// </para>
    /// </remarks>
    public FeatureImportanceResult<T> GetPermutationFeatureImportance(Matrix<T> X, Vector<T> y, Func<Vector<T>, Vector<T>, T>? scoreFunction = null)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        if (!options.EnablePermutationImportance)
            throw new InvalidOperationException("Permutation importance is not enabled. Configure interpretability with EnablePermutationImportance = true.");

        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        // Default score function: R²
        scoreFunction ??= ComputeR2Score;

        var calculator = new PermutationFeatureImportance<T>(
            predictFunc,
            scoreFunction,
            nRepeats: options.PermutationRepeatCount,
            featureNames: options.FeatureNames,
            randomState: options.Seed);

        return calculator.Calculate(X, y);
    }

    /// <summary>
    /// Trains a global surrogate model to approximate the complex model's behavior.
    /// </summary>
    /// <param name="X">The feature matrix to train the surrogate on.</param>
    /// <returns>A surrogate explanation with linear coefficients and fidelity score.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model is not initialized or global surrogate is not enabled.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> A global surrogate is a simple linear model that tries to mimic
    /// your complex model. If the surrogate has high fidelity (R² close to 1), you can use it
    /// to understand the complex model's overall behavior.
    ///
    /// The coefficients show:
    /// - Which features the complex model relies on most
    /// - Whether each feature has a positive or negative effect
    /// - The relative importance of each feature
    ///
    /// Low fidelity means the complex model is too nonlinear for a linear surrogate.
    /// </para>
    /// </remarks>
    public SurrogateExplanation<T> GetGlobalSurrogateExplanation(Matrix<T> X)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        if (!options.EnableGlobalSurrogate)
            throw new InvalidOperationException("Global surrogate is not enabled. Configure interpretability with EnableGlobalSurrogate = true.");

        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new GlobalSurrogateExplainer<T>(
            predictFunc,
            X.Columns,
            options.FeatureNames);

        return explainer.ExplainGlobal(X);
    }

    /// <summary>
    /// Computes Accumulated Local Effects (ALE) for all features in the dataset.
    /// </summary>
    /// <param name="data">The data matrix to use for computing ALE.</param>
    /// <param name="numIntervals">Number of intervals to divide each feature range into.</param>
    /// <returns>The ALE result containing effects for all features.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ALE plots show how each feature affects predictions while properly
    /// handling correlated features. Unlike PDP, ALE doesn't make unrealistic assumptions about
    /// feature independence.
    ///
    /// Example:
    /// <code>
    /// var aleResult = result.GetAccumulatedLocalEffects(trainingData, 20);
    /// // aleResult.FeatureEffects[0] shows how feature 0 affects predictions
    /// // Positive values mean the feature increases predictions, negative decreases
    /// </code>
    /// </para>
    /// </remarks>
    public ALEResult<T> GetAccumulatedLocalEffects(Matrix<T> data, int numIntervals = 20)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();
        var explainer = new AccumulatedLocalEffectsExplainer<T>(predictFunc, data, numIntervals, options.FeatureNames);
        return explainer.ExplainGlobal(data);
    }

    /// <summary>
    /// Computes Accumulated Local Effects for a specific feature.
    /// </summary>
    /// <param name="data">The data matrix to use for computing ALE.</param>
    /// <param name="featureIndex">Index of the feature to analyze.</param>
    /// <param name="numIntervals">Number of intervals to divide the feature range into.</param>
    /// <returns>The ALE result for the specific feature.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This computes ALE for a single feature, showing how
    /// changing that feature affects predictions while accounting for correlations.
    ///
    /// Example:
    /// <code>
    /// var aleResult = result.GetFeatureALE(trainingData, 0, 20);
    /// // aleResult.FeatureEffects[0] shows how feature 0 affects predictions
    /// </code>
    /// </para>
    /// </remarks>
    public ALEResult<T> GetFeatureALE(Matrix<T> data, int featureIndex, int numIntervals = 20)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();
        var explainer = new AccumulatedLocalEffectsExplainer<T>(predictFunc, data, numIntervals, options.FeatureNames);
        return explainer.ExplainGlobal(data);
    }

    /// <summary>
    /// Detects and quantifies feature interactions using Friedman's H-statistic.
    /// </summary>
    /// <param name="data">The data matrix to analyze.</param>
    /// <param name="gridSize">Number of grid points used to approximate the partial-dependence functions (at least 2).
    /// Higher values give more accurate H-statistics but are slower.</param>
    /// <returns>Feature interaction results including pairwise H-statistics.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> H-statistic measures how much two features interact in the model.
    /// - H = 0 means no interaction (features contribute independently)
    /// - H = 1 means pure interaction (combined effect differs completely from individual effects)
    ///
    /// Example:
    /// <code>
    /// var interactions = result.GetFeatureInteractions(trainingData, gridSize: 20);
    /// var topPairs = interactions.GetTopInteractions(5);
    /// // Shows the 5 most interacting feature pairs
    /// </code>
    /// </para>
    /// </remarks>
    public FeatureInteractionResult<T> GetFeatureInteractions(Matrix<T> data, int gridSize = 20)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();
        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        var explainer = new FeatureInteractionExplainer<T>(predictFunc, data, gridSize, options.FeatureNames);
        return explainer.ExplainGlobal(data);
    }

    /// <summary>
    /// Explains a prediction using Integrated Gradients attribution.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="baseline">Optional baseline (default is zero vector).</param>
    /// <param name="numSteps">Number of interpolation steps (higher = more accurate).</param>
    /// <returns>Attribution scores for each feature.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Integrated Gradients computes how much each feature contributed to
    /// the prediction by integrating gradients along a path from a baseline to the input.
    /// It satisfies the completeness axiom: attributions sum to the difference between
    /// the prediction and the baseline prediction.
    ///
    /// Example:
    /// <code>
    /// var igResult = result.ExplainWithIntegratedGradients(instance, baseline: null, numSteps: 50);
    /// // igResult.Attributions[i] shows feature i's contribution
    /// // igResult.ConvergenceDelta should be close to 0 if converged
    /// </code>
    /// </para>
    /// </remarks>
    public IntegratedGradientsExplanation<T> ExplainWithIntegratedGradients(Vector<T> instance, Vector<T>? baseline = null, int numSteps = 50)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Vector<T>, Vector<T>> vectorPredictFunc = CreateVectorPredictionFunction();

        // Create gradient function from neural network if available, otherwise use numerical
        Func<Vector<T>, int, Vector<T>>? vectorGradientFunc = null;
        if (Model is INeuralNetwork<T> nn)
        {
            var gradHelper = new InputGradientHelper<T>(nn);
            vectorGradientFunc = gradHelper.ComputeGradient;
        }

        var explainer = new IntegratedGradientsExplainer<T>(
            vectorPredictFunc,
            vectorGradientFunc,
            instance.Length,
            numSteps,
            baseline,
            options.FeatureNames);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Generates a Grad-CAM heatmap for CNN model predictions.
    /// </summary>
    /// <param name="instance">The input instance (typically image data).</param>
    /// <param name="inputShape">Shape of the input (e.g., [1, 3, 224, 224] for batch, channels, height, width).</param>
    /// <param name="featureMapShape">Shape of the feature maps from the last conv layer.</param>
    /// <param name="useGradCAMPlusPlus">Whether to use Grad-CAM++ (better for multiple objects).</param>
    /// <returns>Grad-CAM explanation with heatmap and class activation maps.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Grad-CAM creates visual explanations showing which parts of an
    /// image the CNN model focused on when making its prediction. Brighter areas in the heatmap
    /// indicate regions more important for the prediction.
    ///
    /// Example:
    /// <code>
    /// var gradCamResult = result.ExplainWithGradCAM(imageData,
    ///     inputShape: new[] { 1, 3, 224, 224 },
    ///     featureMapShape: new[] { 1, 512, 14, 14 });
    /// // gradCamResult.Heatmap shows importance per spatial location
    /// </code>
    /// </para>
    /// </remarks>
    public GradCAMExplanation<T> ExplainWithGradCAM(Vector<T> instance, int[] inputShape, int[] featureMapShape, bool useGradCAMPlusPlus = false)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        Func<Tensor<T>, Tensor<T>> tensorPredictFunc = CreateTensorPredictionFunction();
        Func<Tensor<T>, int, Tensor<T>>? featureMapFunc = TryCreateFeatureMapFunction();
        Func<Tensor<T>, int, int, Tensor<T>>? gradientFunc = TryCreateTensorGradientFunction();

        var explainer = new GradCAMExplainer<T>(
            tensorPredictFunc,
            featureMapFunc,
            gradientFunc,
            inputShape,
            featureMapShape,
            useGradCAMPlusPlus);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Visualizes attention patterns for transformer-based models.
    /// </summary>
    /// <param name="instance">The input instance (e.g., token embeddings).</param>
    /// <param name="numLayers">Number of transformer layers in the model.</param>
    /// <param name="numHeads">Number of attention heads per layer.</param>
    /// <param name="sequenceLength">Length of the input sequence.</param>
    /// <param name="tokenLabels">Optional labels for each token/position.</param>
    /// <returns>Attention visualization with rollout and token importance.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Attention visualization shows how transformer models attend to
    /// different parts of the input when making predictions. Attention rollout aggregates attention
    /// across all layers to show overall importance.
    ///
    /// Example:
    /// <code>
    /// var attentionResult = result.ExplainWithAttentionVisualization(
    ///     embeddings, numLayers: 12, numHeads: 8, sequenceLength: 128,
    ///     tokenLabels: new[] { "[CLS]", "Hello", "world", "[SEP]" });
    /// // attentionResult.AttentionRollout shows aggregated attention patterns
    /// // attentionResult.TokenImportance shows importance of each position
    /// </code>
    /// </para>
    /// </remarks>
    public AttentionExplanation<T> ExplainWithAttentionVisualization(Vector<T> instance, int numLayers, int numHeads, int sequenceLength, string[]? tokenLabels = null)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        Func<Tensor<T>, Tensor<T>> tensorPredictFunc = CreateTensorPredictionFunction();
        Func<Tensor<T>, int, Tensor<T>>? attentionFunc = TryCreateAttentionWeightsFunction();

        var explainer = new AttentionVisualizationExplainer<T>(
            tensorPredictFunc,
            attentionFunc,
            numLayers,
            numHeads,
            sequenceLength,
            tokenLabels);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Explains a prediction using DeepLIFT attribution.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="baseline">Reference input (baseline) for comparison, or <c>null</c> for a zero vector.</param>
    /// <param name="rule">The propagation rule to use (Rescale or RevealCancel).</param>
    /// <returns>DeepLIFT attributions showing feature contributions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> DeepLIFT explains predictions by comparing neuron activations
    /// to a reference input. It propagates the difference in output back through the network
    /// to assign importance to each input feature.
    ///
    /// - Rescale rule: Distributes importance proportionally to activation differences
    /// - RevealCancel rule: Separates positive and negative contributions
    ///
    /// Example:
    /// <code>
    /// var deepLiftResult = result.ExplainWithDeepLIFT(instance, baseline: referenceInput);
    /// // deepLiftResult.Attributions[i] shows feature i's contribution
    /// </code>
    /// </para>
    /// </remarks>
    public DeepLIFTExplanation<T> ExplainWithDeepLIFT(Vector<T> instance, Vector<T>? baseline = null, DeepLIFTRule rule = DeepLIFTRule.Rescale)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Vector<T>, Vector<T>> vectorPredictFunc = CreateVectorPredictionFunction();
        Func<Vector<T>, Vector<T>>? getActivations = TryCreateActivationsFunction();
        Func<Vector<T>, Vector<T>, Vector<T>>? computeMultipliers = TryCreateMultipliersFunction();

        var explainer = new DeepLIFTExplainer<T>(
            vectorPredictFunc,
            getActivations,
            computeMultipliers,
            instance.Length,
            baseline,
            options.FeatureNames,
            rule);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Explains a prediction using GradientSHAP (combines Integrated Gradients with SHAP).
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="backgroundData">Background dataset for sampling baselines.</param>
    /// <param name="numSamples">Number of baseline samples to use.</param>
    /// <param name="numSteps">Number of integration steps between each baseline and the instance.</param>
    /// <returns>GradientSHAP attributions with variance estimates.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> GradientSHAP combines the efficiency of gradient-based methods
    /// with SHAP's game-theoretic foundation. It samples random baselines from background data
    /// and averages Integrated Gradients over these baselines.
    ///
    /// The variance estimates help you understand how stable the attributions are across
    /// different baseline choices.
    ///
    /// Example:
    /// <code>
    /// var gradShapResult = result.ExplainWithGradientSHAP(instance, trainingData, numSamples: 200);
    /// // gradShapResult.ShapValues[i] is feature i's SHAP value
    /// // gradShapResult.Variance[i] shows attribution uncertainty
    /// </code>
    /// </para>
    /// </remarks>
    public GradientSHAPExplanation<T> ExplainWithGradientSHAP(Vector<T> instance, Matrix<T> backgroundData, int numSamples = 200, int numSteps = 50)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Vector<T>, Vector<T>> vectorPredictFunc = CreateVectorPredictionFunction();

        // Create gradient function from neural network if available
        Func<Vector<T>, int, Vector<T>>? vectorGradientFunc = null;
        if (Model is INeuralNetwork<T> nn)
        {
            var gradHelper = new InputGradientHelper<T>(nn);
            vectorGradientFunc = gradHelper.ComputeGradient;
        }

        var explainer = new GradientSHAPExplainer<T>(
            vectorPredictFunc,
            vectorGradientFunc,
            backgroundData,
            numSamples,
            numSteps,
            true, // addNoise
            0.09, // noiseStdDev
            options.FeatureNames);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Explains a prediction using Layer-wise Relevance Propagation (LRP).
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="rule">The LRP propagation rule to use.</param>
    /// <param name="epsilon">The stabilizing epsilon used by the LRP-epsilon rule.</param>
    /// <returns>LRP explanation with relevance scores per feature.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> LRP explains neural network predictions by backpropagating
    /// "relevance" from the output through each layer to the input. The relevance is conserved
    /// at each layer, ensuring attributions sum to the output.
    ///
    /// Different rules handle different layer types:
    /// - Basic: Simple proportional distribution
    /// - Epsilon: Adds stability for near-zero activations
    /// - Gamma: Emphasizes positive contributions
    /// - AlphaBeta: Separates positive and negative evidence
    ///
    /// Example:
    /// <code>
    /// var lrpResult = result.ExplainWithLRP(instance, LRPRule.Epsilon);
    /// // lrpResult.InputRelevance[i] shows feature i's relevance
    /// </code>
    /// </para>
    /// </remarks>
    public LRPExplanation<T> ExplainWithLRP(Vector<T> instance, LRPRule rule = LRPRule.Epsilon, double epsilon = 1e-4)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Vector<T>, Vector<T>> vectorPredictFunc = CreateVectorPredictionFunction();
        Func<Vector<T>, Vector<T>[]>? getLayerActivations = TryCreateLayerActivationsFunction();
        Func<int, Matrix<T>>? getLayerWeights = TryCreateLayerWeightsFunction();

        var explainer = new LayerwiseRelevancePropagationExplainer<T>(
            vectorPredictFunc,
            getLayerActivations,
            getLayerWeights,
            instance.Length,
            null, // layerSizes - will be inferred
            options.FeatureNames,
            rule,
            epsilon);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Generates a saliency map showing input gradients.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="method">The saliency method to use.</param>
    /// <param name="smoothGradSamples">Number of noisy samples averaged by the SmoothGrad methods.</param>
    /// <param name="smoothGradNoise">Standard deviation of the noise SmoothGrad adds to each sample (must not be negative).</param>
    /// <returns>Saliency map showing feature importance via gradients.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Saliency maps show which input features the model is most
    /// sensitive to. Areas with high gradient magnitude are features that, if changed slightly,
    /// would most affect the prediction.
    ///
    /// - VanillaGradient: Raw gradients (can be noisy)
    /// - GradientTimesInput: Gradients weighted by input values
    /// - SmoothGrad: Averages gradients with noise for smoother results
    /// - SmoothGradSquared: Like SmoothGrad but squares gradients first
    ///
    /// Example:
    /// <code>
    /// var saliency = result.GetSaliencyMap(instance, SaliencyMethod.SmoothGrad);
    /// // saliency.Saliency[i] shows feature i's sensitivity
    /// </code>
    /// </para>
    /// </remarks>
    public SaliencyMapExplanation<T> GetSaliencyMap(Vector<T> instance, SaliencyMethod method = SaliencyMethod.SmoothGrad, int smoothGradSamples = 50, double smoothGradNoise = 0.1)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Vector<T>, Vector<T>> vectorPredictFunc = CreateVectorPredictionFunction();

        // Create gradient function from neural network if available
        Func<Vector<T>, int, Vector<T>>? vectorGradientFunc = null;
        if (Model is INeuralNetwork<T> nn)
        {
            var gradHelper = new InputGradientHelper<T>(nn);
            vectorGradientFunc = gradHelper.ComputeGradient;
        }

        var explainer = new SaliencyMapExplainer<T>(
            vectorPredictFunc,
            vectorGradientFunc,
            instance.Length,
            method,
            smoothGradSamples,
            smoothGradNoise,
            options.FeatureNames);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Explains a prediction using similar examples from a prototype set.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="prototypes">The set of prototype examples.</param>
    /// <param name="prototypeLabels">Optional labels for each prototype.</param>
    /// <param name="numNeighbors">Number of nearest prototypes to return.</param>
    /// <param name="metric">Distance metric to use.</param>
    /// <returns>Prototype explanation with similar and contrasting examples.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Prototype explanations work by saying "this prediction is like
    /// these examples from the training set." This is intuitive because humans naturally explain
    /// by comparison.
    ///
    /// The explanation includes:
    /// - Similar prototypes: Examples close to the input with the same prediction
    /// - Contrast prototypes: Examples with different predictions
    /// - Distinguishing features: What makes this input different from contrasts
    ///
    /// Example:
    /// <code>
    /// var protoResult = result.ExplainWithPrototypes(instance, trainingData, labels, 5);
    /// // protoResult.SimilarPrototypes shows similar examples
    /// // protoResult.DistinguishingFeatures shows key differences
    /// </code>
    /// </para>
    /// </remarks>
    public PrototypeExplanation<T> ExplainWithPrototypes(Vector<T> instance, Matrix<T> prototypes, Vector<T>? prototypeLabels = null, int numNeighbors = 5, AiDotNet.Interpretability.Explainers.DistanceMetric metric = AiDotNet.Interpretability.Explainers.DistanceMetric.Euclidean)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new PrototypeExplainer<T>(
            predictFunc,
            prototypes,
            prototypeLabels,
            numNeighbors,
            metric,
            options.FeatureNames);
        return explainer.Explain(instance);
    }

    /// <summary>
    /// Generates a contrastive explanation answering "Why X and not Y?"
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <param name="factClass">The actual predicted class (the "fact").</param>
    /// <param name="foilClass">The alternative class to contrast against (the "foil").</param>
    /// <returns>Contrastive explanation with pertinent positives and negatives.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Contrastive explanations answer questions like "Why did you
    /// predict cat instead of dog?" This is how humans naturally explain decisions.
    ///
    /// The explanation includes:
    /// - Pertinent Positives: Features that support the fact (why it IS a cat)
    /// - Pertinent Negatives: Features that, if changed, would flip to the foil (why it's NOT a dog)
    /// - Feature contributions: How each feature affects the fact vs foil decision
    ///
    /// Example:
    /// <code>
    /// var contrast = result.GetContrastiveExplanation(instance, factClass: 3, foilClass: 7);
    /// // contrast.PertinentPositives: features supporting class 3
    /// // contrast.PertinentNegatives: features that would flip to class 7
    /// </code>
    /// </para>
    /// </remarks>
    public ContrastiveExplanation<T> GetContrastiveExplanation(Vector<T> instance, int factClass, int foilClass)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model is null)
            throw new InvalidOperationException("Model is not initialized.");

        var options = InterpretabilityOptions ?? new InterpretabilityOptions();
        Func<Matrix<T>, Vector<T>> predictFunc = CreatePredictionFunction();

        var explainer = new ContrastiveExplainer<T>(
            predictFunc,
            instance.Length,
            options.FeatureNames);
        return explainer.Explain(instance, factClass, foilClass);
    }

    /// <summary>
    /// Creates a prediction function that takes a Matrix and returns a Vector of predictions.
    /// </summary>
    private Func<Matrix<T>, Vector<T>> CreatePredictionFunction()
    {
        return (Matrix<T> inputMatrix) =>
        {
            var predictions = new T[inputMatrix.Rows];
            for (int i = 0; i < inputMatrix.Rows; i++)
            {
                var row = inputMatrix.GetRow(i);
                var input = ConvertVectorToInput(row);
                var output = EnsureModel.Predict(input);
                predictions[i] = ConvertOutputToScalar(output);
            }
            return new Vector<T>(predictions);
        };
    }

    /// <summary>
    /// Converts a Vector to the model's TInput type.
    /// </summary>
    private TInput ConvertVectorToInput(Vector<T> vector)
    {
        object result;

        if (typeof(TInput) == typeof(Vector<T>))
        {
            result = vector;
        }
        else if (typeof(TInput) == typeof(Matrix<T>))
        {
            // Create a single-row matrix
            result = Tensor<T>.FromVector(vector, new[] { 1, vector.Length }).ToMatrix();
        }
        else if (typeof(TInput) == typeof(Tensor<T>))
        {
            result = Tensor<T>.FromVector(vector, new[] { 1, vector.Length });
        }
        else
        {
            throw new NotSupportedException($"Cannot convert Vector<T> to {typeof(TInput).Name} for interpretability methods.");
        }

        return (TInput)result;
    }

    /// <summary>
    /// Converts the model's TOutput to a scalar value.
    /// </summary>
    /// <remarks>
    /// For multi-output models (Vector/Matrix/Tensor with more than one element),
    /// only the first element is used. This is intentional for univariate interpretability methods.
    /// </remarks>
    private T ConvertOutputToScalar(TOutput output)
    {
        if (output is T scalar)
            return scalar;

        if (output is Vector<T> vector && vector.Length > 0)
        {
            // Note: For multi-output, we use only the first element
            return vector[0];
        }

        if (output is Matrix<T> matrix && matrix.Rows > 0 && matrix.Columns > 0)
        {
            // Note: For multi-output, we use only the first element
            return matrix[0, 0];
        }

        if (output is Tensor<T> tensor && tensor.Length > 0)
        {
            // Note: For multi-output, we use only the first element
            return tensor.ToVector()[0];
        }

        throw new NotSupportedException($"Cannot convert {typeof(TOutput).Name} to scalar for interpretability methods.");
    }

    /// <summary>
    /// Computes R² score for regression evaluation.
    /// </summary>
    private static T ComputeR2Score(Vector<T> actual, Vector<T> predicted)
    {
        var numOps = MathHelper.GetNumericOperations<T>();

        if (actual.Length != predicted.Length || actual.Length == 0)
            return numOps.Zero;

        // R^2 = 1 - SS_res / SS_tot. The mean is taken from pre-divided values, and both sets of residuals are
        // divided by their common largest magnitude before squaring so neither sum can overflow in low precision;
        // the ratio is unchanged by that scale.
        // Both vectors are first divided by their common largest magnitude: y - y_hat itself overflows when the two
        // have opposite signs near the top of the range (60000 - (-60000) in Half), before any later scaling helps.
        var rawActual = Tensor<T>.FromVector(actual);
        var rawPredicted = Tensor<T>.FromVector(predicted);
        T actualPeak = ResultEngine.TensorMaxValue(ResultEngine.TensorAbs(rawActual));
        T predictedPeak = ResultEngine.TensorMaxValue(ResultEngine.TensorAbs(rawPredicted));
        T inputScale = numOps.GreaterThan(predictedPeak, actualPeak) ? predictedPeak : actualPeak;
        if (!numOps.GreaterThan(inputScale, numOps.Zero) || numOps.IsInfinity(inputScale))
            inputScale = numOps.One;

        var y = ResultEngine.TensorDivideScalar(rawActual, inputScale);
        T meanActual = ResultEngine.TensorSum(ResultEngine.TensorDivideScalar(y, numOps.FromDouble(actual.Length)));
        var residuals = ResultEngine.TensorSubtract(y, ResultEngine.TensorDivideScalar(rawPredicted, inputScale));
        var deviations = ResultEngine.TensorSubtractScalar(y, meanActual);
        T residualScale = ResultEngine.TensorMaxValue(ResultEngine.TensorAbs(residuals));
        T deviationScale = ResultEngine.TensorMaxValue(ResultEngine.TensorAbs(deviations));
        T scale = numOps.GreaterThan(residualScale, deviationScale) ? residualScale : deviationScale;
        if (numOps.Equals(scale, numOps.Zero))
            return numOps.Zero;

        T ssRes = ResultEngine.TensorSum(ResultEngine.TensorSquare(ResultEngine.TensorDivideScalar(residuals, scale)));
        T ssTot = ResultEngine.TensorSum(ResultEngine.TensorSquare(ResultEngine.TensorDivideScalar(deviations, scale)));
        // The total-variance cutoff stays in the original units.
        double scaleValue = numOps.ToDouble(scale) * numOps.ToDouble(inputScale);
        if (numOps.ToDouble(ssTot) * scaleValue * scaleValue < 1e-10)
            return numOps.Zero;

        return numOps.Subtract(numOps.One, numOps.Divide(ssRes, ssTot));
    }

    /// <summary>
    /// Creates a scalar prediction function that takes a Vector and returns a scalar value.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This helper converts the model's predict method into a simple
    /// function that gradient-based explainers can use. The function takes feature values
    /// as input and returns a single prediction value.</para>
    /// </remarks>
    private Func<Vector<T>, T> CreateScalarPredictionFunction()
    {
        return (Vector<T> input) =>
        {
            var modelInput = ConvertVectorToInput(input);
            var output = EnsureModel.Predict(modelInput);
            return ConvertOutputToScalar(output);
        };
    }


    /// <summary>
    /// Creates a prediction function for tensor input/output (used by CNN explainers).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> CNNs work with tensors (multi-dimensional arrays) rather than
    /// simple vectors. This creates a function that can handle tensor data for Grad-CAM and
    /// similar visual explanation methods.</para>
    /// </remarks>
    private Func<Tensor<T>, Tensor<T>> CreateTensorPredictionFunction()
    {
        return (Tensor<T> input) =>
        {
            if (typeof(TInput) == typeof(Tensor<T>))
            {
                var output = EnsureModel.Predict((TInput)(object)input);
                if (output is Tensor<T> tensorOut)
                    return tensorOut;
                if (output is Vector<T> vecOut)
                    return Tensor<T>.FromVector(vecOut, new[] { 1, vecOut.Length });
                throw new InvalidOperationException("Model output cannot be converted to Tensor.");
            }

            // Convert tensor to appropriate input type
            var vector = input.ToVector();
            var modelInput = ConvertVectorToInput(vector);
            var modelOutput = EnsureModel.Predict(modelInput);

            if (modelOutput is Tensor<T> outTensor)
                return outTensor;
            if (modelOutput is Vector<T> outVec)
                return Tensor<T>.FromVector(outVec, new[] { 1, outVec.Length });

            var scalar = ConvertOutputToScalar(modelOutput);
            return Tensor<T>.FromVector(new Vector<T>(new[] { scalar }), new[] { 1, 1 });
        };
    }

    /// <summary>
    /// Attempts to create a function that extracts feature maps and their gradients from a CNN.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Grad-CAM needs access to intermediate feature maps in a CNN
    /// and their gradients. If the model doesn't expose these, this returns null and the
    /// explainer will fall back to occlusion-based methods.</para>
    /// </remarks>
    private Func<Tensor<T>, int, (Tensor<T> featureMaps, Tensor<T> gradients)>? TryCreateFeatureGradientFunction()
    {
        // Currently no CNN models implement specialized feature gradient extraction
        // Return null to use occlusion-based fallback in the explainer
        // Future: Could implement feature extraction using existing infrastructure
        // by accessing intermediate layer outputs via INeuralNetworkModel.GetNamedLayerActivations
        return null;
    }

    /// <summary>
    /// Creates a function that extracts attention matrices from transformer layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Transformer models use attention to determine which parts
    /// of the input to focus on. This function extracts those attention patterns for
    /// visualization. If the model isn't a transformer, it returns empty attention.</para>
    /// </remarks>
    private Func<Tensor<T>, List<Tensor<T>>> TryCreateAttentionExtractor()
    {
        // Currently no transformer models expose attention weights through a specialized interface
        // Return empty list - the explainer will use fallback behavior
        // Future: Could implement attention extraction for models that expose attention layers
        return (Tensor<T> input) =>
        {
            return new List<Tensor<T>>();
        };
    }

    /// <summary>
    /// Creates a function that returns both output and layer activations for DeepLIFT.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> DeepLIFT needs to see what happens at each layer of the
    /// network, not just the final output. This function captures those intermediate values
    /// called "activations" so we can trace how the network processed the input.</para>
    /// </remarks>
    private Func<Vector<T>, (T output, Vector<T>[] layerActivations)> CreateActivationFunction()
    {
        return (Vector<T> input) =>
        {
            // Check if model supports activation extraction via INeuralNetworkModel interface
            // This interface is implemented by NeuralNetworkBase<T>
            if (Model is INeuralNetworkModel<T> neuralModel)
            {
                var tensor = Tensor<T>.FromVector(input, new[] { 1, input.Length });
                var activations = neuralModel.GetNamedLayerActivations(tensor);

                // Get the output from the last layer
                var numOps = MathHelper.GetNumericOperations<T>();
                T scalar = numOps.Zero;
                Vector<T>[] layerActivs;

                if (activations.Count > 0)
                {
                    var sortedActivations = OrderByLayerIndex(activations);
                    layerActivs = sortedActivations.Select(kvp => kvp.Value.ToVector()).ToArray();

                    // Last activation is the output
                    var lastActivation = sortedActivations[sortedActivations.Count - 1].Value;
                    var outputVec = lastActivation.ToVector();
                    if (outputVec.Length > 0)
                        scalar = outputVec[0];
                }
                else
                {
                    // Fallback: use prediction
                    var modelInput = ConvertVectorToInput(input);
                    var modelOutput = EnsureModel.Predict(modelInput);
                    scalar = ConvertOutputToScalar(modelOutput);
                    layerActivs = new[] { input };
                }

                return (scalar, layerActivs);
            }

            // Fallback: just return output with input as only "activation"
            var fallbackInput = ConvertVectorToInput(input);
            var fallbackOutput = EnsureModel.Predict(fallbackInput);
            var outputScalar = ConvertOutputToScalar(fallbackOutput);
            return (outputScalar, new[] { input });
        };
    }

    /// <summary>
    /// Creates a function that returns output, activations, and weights for LRP.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> LRP (Layer-wise Relevance Propagation) needs detailed
    /// information about the network: what values flow through each layer (activations)
    /// and how layers are connected (weights). This enables tracing importance backwards.</para>
    /// </remarks>
    private Func<Vector<T>, (T output, Vector<T>[] activations, Matrix<T>[] weights)> CreateNetworkInfoFunction()
    {
        return (Vector<T> input) =>
        {
            var numOps = MathHelper.GetNumericOperations<T>();

            // Check if model supports detailed network information extraction
            // Use INeuralNetworkModel for activations and access layers through NeuralNetworkBase
            if (Model is INeuralNetworkModel<T> neuralModel)
            {
                var tensor = Tensor<T>.FromVector(input, new[] { 1, input.Length });
                var namedActivations = neuralModel.GetNamedLayerActivations(tensor);

                // Get sorted activations
                var sortedActivations = OrderByLayerIndex(namedActivations);
                var layerActivs = sortedActivations.Select(kvp => kvp.Value.ToVector()).ToArray();

                // Get output scalar from last activation
                T scalar = numOps.Zero;
                if (sortedActivations.Count > 0)
                {
                    var lastVec = sortedActivations[sortedActivations.Count - 1].Value.ToVector();
                    if (lastVec.Length > 0)
                        scalar = lastVec[0];
                }

                // Extract weights from layers if possible (using NeuralNetworkBase's Layers property)
                Matrix<T>[] weights;
                if (Model is NeuralNetworks.NeuralNetworkBase<T> nnBase)
                {
                    var layerWeights = new List<Matrix<T>>();
                    foreach (var layer in nnBase.Layers)
                    {
                        // Try to get weights from the layer using GetWeights()
                        var weightTensor = layer.GetWeights();
                        if (weightTensor is not null)
                        {
                            layerWeights.Add(WeightsAsMatrix(weightTensor));
                        }
                        else
                        {
                            // No weights - use identity
                            layerWeights.Add(Matrix<T>.CreateIdentity(1));
                        }
                    }
                    weights = layerWeights.ToArray();
                }
                else
                {
                    // Fallback: identity matrices for each activation
                    weights = layerActivs.Select(a => Matrix<T>.CreateIdentity(a.Length)).ToArray();
                }

                return (scalar, layerActivs, weights);
            }

            // Fallback: return minimal info
            var modelInput = ConvertVectorToInput(input);
            var modelOutput = EnsureModel.Predict(modelInput);
            var outputScalar = ConvertOutputToScalar(modelOutput);

            // Return input as activation and identity as weight
            var identity = Matrix<T>.CreateIdentity(input.Length);
            return (outputScalar, new[] { input }, new[] { identity });
        };
    }

    /// <summary>
    /// Creates a function that returns the predicted class index.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> For classification models, we often need to know which
    /// class was predicted (as an index like 0, 1, 2...) rather than the raw prediction
    /// values. This function finds the class with the highest probability.</para>
    /// </remarks>
    private Func<Vector<T>, int> CreateClassificationFunction()
    {
        return (Vector<T> input) =>
        {
            var numOps = MathHelper.GetNumericOperations<T>();
            var modelInput = ConvertVectorToInput(input);
            var output = EnsureModel.Predict(modelInput);

            // If output is a vector, return index of max
            // Vector or tensor output: the index of the largest value (the first one on ties).
            if (output is Vector<T> probs)
            {
                return ResultEngine.TensorArgMax(Tensor<T>.FromVector(probs), 0).ToArray()[0];
            }

            if (output is Tensor<T> tensor)
            {
                var flat = ResultEngine.Reshape(tensor, new[] { tensor.Length });
                return ResultEngine.TensorArgMax(flat, 0).ToArray()[0];
            }

            // Binary classification: return 0 or 1 based on threshold
            var scalar = ConvertOutputToScalar(output);
            return numOps.GreaterThan(scalar, numOps.FromDouble(0.5)) ? 1 : 0;
        };
    }

    /// <summary>
    /// Creates a function that returns class probabilities.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> For classification, we often need the full probability
    /// distribution across all classes, not just the final prediction. This enables
    /// contrastive explanations ("why class A and not class B?").</para>
    /// </remarks>
    private Func<Vector<T>, Vector<T>> CreateClassProbabilityFunction()
    {
        return (Vector<T> input) =>
        {
            var modelInput = ConvertVectorToInput(input);
            var output = EnsureModel.Predict(modelInput);

            if (output is Vector<T> probs)
                return probs;

            if (output is Tensor<T> tensor)
                return tensor.ToVector();

            // Single output: treat as binary with [1-p, p]
            var numOps = MathHelper.GetNumericOperations<T>();
            var scalar = ConvertOutputToScalar(output);
            return new Vector<T>(new[] { numOps.Subtract(numOps.One, scalar), scalar });
        };
    }

    /// <summary>
    /// Creates a vector prediction function (Vector in, Vector out).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Many explainers need a function that takes feature values
    /// and returns a vector of predictions (e.g., class probabilities). This wraps the model
    /// to provide that interface.</para>
    /// </remarks>
    private Func<Vector<T>, Vector<T>> CreateVectorPredictionFunction()
    {
        return (Vector<T> input) =>
        {
            var modelInput = ConvertVectorToInput(input);
            var output = EnsureModel.Predict(modelInput);

            if (output is Vector<T> vec)
                return vec;

            if (output is Tensor<T> tensor)
                return tensor.ToVector();

            // Scalar output: return as single-element vector
            var scalar = ConvertOutputToScalar(output);
            return new Vector<T>(new[] { scalar });
        };
    }


    /// <summary>
    /// Creates a function to get feature maps at a specific layer for a given class.
    /// </summary>
    private Func<Tensor<T>, int, Tensor<T>>? TryCreateFeatureMapFunction()
    {
        // Currently no specialized interface for feature map extraction
        // Return null to use fallback in the explainer
        return null;
    }

    /// <summary>
    /// Creates a function to get gradients for tensor input at specific output and layer.
    /// </summary>
    private Func<Tensor<T>, int, int, Tensor<T>>? TryCreateTensorGradientFunction()
    {
        // Currently no specialized interface for tensor gradient extraction
        // Return null to use fallback in the explainer
        return null;
    }

    /// <summary>
    /// Creates a function to get attention weights at a specific layer.
    /// </summary>
    private Func<Tensor<T>, int, Tensor<T>>? TryCreateAttentionWeightsFunction()
    {
        // Currently no specialized interface for attention weight extraction
        // Return null to use fallback in the explainer
        return null;
    }

    /// <summary>
    /// Creates a function to get layer activations for DeepLIFT.
    /// </summary>
    private Func<Vector<T>, Vector<T>>? TryCreateActivationsFunction()
    {
        // Use the INeuralNetworkModel interface which is implemented by NeuralNetworkBase<T>
        if (Model is INeuralNetworkModel<T> neuralModel)
        {
            return (Vector<T> input) =>
            {
                var tensor = Tensor<T>.FromVector(input, new[] { 1, input.Length });
                var namedActivations = neuralModel.GetNamedLayerActivations(tensor);

                // Return the last layer's activation
                if (namedActivations.Count > 0)
                {
                    var sortedActivations = OrderByLayerIndex(namedActivations);
                    var lastActivation = sortedActivations[sortedActivations.Count - 1].Value;
                    return lastActivation.ToVector();
                }

                return input;
            };
        }

        return null;
    }

    /// <summary>
    /// Creates a function to compute DeepLIFT multipliers.
    /// </summary>
    private Func<Vector<T>, Vector<T>, Vector<T>>? TryCreateMultipliersFunction()
    {
        // Multiplier computation is typically handled within DeepLIFT itself
        // Return null to use the explainer's default implementation
        return null;
    }

    /// <summary>
    /// Orders named layer activations by the layer index in their "Layer_{index}_..." key, numerically, so layer 10
    /// follows layer 9 (an ordinal key sort put "Layer_10_" before "Layer_9_" and returned a hidden layer as the
    /// output). Keys without an index keep ordinal order after the indexed ones.
    /// </summary>
    private static List<KeyValuePair<string, Tensor<T>>> OrderByLayerIndex(IEnumerable<KeyValuePair<string, Tensor<T>>> activations)
    {
        return activations
            .Select(kvp => (Pair: kvp, Index: LayerIndexOf(kvp.Key)))
            .OrderBy(e => e.Index)
            .ThenBy(e => e.Pair.Key, StringComparer.Ordinal)
            .Select(e => e.Pair)
            .ToList();
    }

    private static long LayerIndexOf(string key)
    {
        const string prefix = "Layer_";
        if (!key.StartsWith(prefix, StringComparison.Ordinal))
        {
            return long.MaxValue;
        }

        int end = key.IndexOf('_', prefix.Length);
        string digits = end < 0 ? key.Substring(prefix.Length) : key.Substring(prefix.Length, end - prefix.Length);
        return long.TryParse(digits, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out long index)
            ? index
            : long.MaxValue;
    }

    /// <summary>
    /// Creates a function to get all layer activations for LRP.
    /// </summary>
    private Func<Vector<T>, Vector<T>[]>? TryCreateLayerActivationsFunction()
    {
        // Use the INeuralNetworkModel interface which is implemented by NeuralNetworkBase<T>
        if (Model is INeuralNetworkModel<T> neuralModel)
        {
            return (Vector<T> input) =>
            {
                var tensor = Tensor<T>.FromVector(input, new[] { 1, input.Length });
                var namedActivations = neuralModel.GetNamedLayerActivations(tensor);

                // Return activations sorted by layer name (which includes layer index)
                var sortedActivations = OrderByLayerIndex(namedActivations);
                return sortedActivations.Select(kvp => kvp.Value.ToVector()).ToArray();
            };
        }

        return null;
    }

    /// <summary>
    /// Creates a function to get layer weights for LRP.
    /// </summary>
    private Func<int, Matrix<T>>? TryCreateLayerWeightsFunction()
    {
        // Access layers directly through NeuralNetworkBase<T>
        if (Model is NeuralNetworks.NeuralNetworkBase<T> nnBase)
        {
            return (int layerIndex) =>
            {
                if (layerIndex < 0 || layerIndex >= nnBase.Layers.Count)
                    return Matrix<T>.CreateIdentity(1);

                var layer = nnBase.Layers[layerIndex];
                var weightTensor = layer.GetWeights();

                if (weightTensor is not null)
                {
                    return WeightsAsMatrix(weightTensor);
                }

                // Return identity if layer doesn't have weights
                return Matrix<T>.CreateIdentity(1);
            };
        }

        return null;
    }

    /// <summary>
    /// A layer's weights as a matrix: the leading [rows, cols] block (in row-major order) of a weight tensor of
    /// rank 2 or more, or a single row for 1D weights.
    /// </summary>
    private static Matrix<T> WeightsAsMatrix(Tensor<T> weightTensor)
    {
        var flat = ResultEngine.Reshape(weightTensor, new[] { weightTensor.Length });
        if (weightTensor.Shape.Length < 2)
        {
            return ResultEngine.Reshape(flat, new[] { 1, weightTensor.Length }).ToMatrix();
        }

        int rows = weightTensor.Shape[0];
        int cols = weightTensor.Shape[1];
        var block = ResultEngine.TensorSlice(flat, new[] { 0 }, new[] { rows * cols });
        return ResultEngine.Reshape(block, new[] { rows, cols }).ToMatrix();
    }

    #endregion

    #region Training Infrastructure Public Accessors

    /// <summary>
    /// Gets the experiment run associated with this model, if experiment tracking was configured.
    /// </summary>
    /// <returns>The experiment run, or null if experiment tracking was not used.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides access to the training run for post-training logging.
    ///
    /// Example:
    /// <code>
    /// var run = result.GetExperimentRun();
    /// if (run != null)
    /// {
    ///     run.LogMetric("production_accuracy", 0.92);
    ///     run.AddNote("Deployed to production");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public IExperimentRun<T>? GetExperimentRun() => ExperimentRun;

    /// <summary>
    /// Gets the experiment tracker used during training, if configured.
    /// </summary>
    /// <returns>The experiment tracker, or null if not configured.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to compare training runs or start new experiments.
    ///
    /// Example:
    /// <code>
    /// var tracker = result.GetExperimentTracker();
    /// if (tracker != null)
    /// {
    ///     var allRuns = tracker.ListRuns(experimentId);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public IExperimentTracker<T>? GetExperimentTracker() => ExperimentTracker;

    /// <summary>
    /// Gets the checkpoint manager for model persistence operations.
    /// </summary>
    /// <returns>The checkpoint manager, or null if not configured.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to save model states or load previous checkpoints.
    ///
    /// Example:
    /// <code>
    /// var manager = result.GetCheckpointManager();
    /// if (manager != null)
    /// {
    ///     manager.SaveCheckpoint("after_finetuning", model, metrics);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public ICheckpointManager<T, TInput, TOutput>? GetCheckpointManager() => CheckpointManager;

    /// <summary>
    /// Gets the model registry for version and lifecycle management.
    /// </summary>
    /// <returns>The model registry, or null if not configured.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to manage model versions and stage transitions.
    ///
    /// Example:
    /// <code>
    /// var registry = result.GetModelRegistry();
    /// if (registry != null)
    /// {
    ///     registry.TransitionModelStage("my-model", 1, ModelStage.Production);
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public IModelRegistry<T, TInput, TOutput>? GetModelRegistry() => ModelRegistry;

    /// <summary>
    /// Gets the training monitor for accessing training diagnostics.
    /// </summary>
    /// <returns>The training monitor, or null if not configured.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to analyze training history and diagnostics.
    ///
    /// Example:
    /// <code>
    /// var monitor = result.GetTrainingMonitor();
    /// if (monitor != null)
    /// {
    ///     var history = monitor.GetMetricsHistory();
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public ITrainingMonitor<T>? GetTrainingMonitor() => TrainingMonitor;

    /// <summary>
    /// Gets the hyperparameter optimization result, if optimization was used.
    /// </summary>
    /// <returns>The optimization result containing all trials, or null if optimization was not used.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to analyze which hyperparameters worked best.
    ///
    /// Example:
    /// <code>
    /// var hpoResult = result.GetHyperparameterOptimizationResult();
    /// if (hpoResult != null)
    /// {
    ///     Console.WriteLine($"Best params: {hpoResult.BestParameters}");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public HyperparameterOptimizationResult<T>? GetHyperparameterOptimizationResult() => HyperparameterOptimizationResult;

    /// <summary>
    /// Gets training infrastructure metadata as a dictionary.
    /// </summary>
    /// <returns>A dictionary containing all training infrastructure metadata.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides a convenient way to access all training metadata at once.
    ///
    /// Includes:
    /// - ExperimentRunId, ExperimentId - Experiment tracking IDs
    /// - ModelVersion, RegisteredModelName - Model registry info
    /// - CheckpointPath - Where the model was checkpointed
    /// - DataVersionHash - Training data version
    /// - HyperparameterTrialId - Which optimization trial produced this model
    ///
    /// Example:
    /// <code>
    /// var metadata = result.GetTrainingInfrastructureMetadata();
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// </code>
    /// </para>
    /// </remarks>
    public Dictionary<string, object?> GetTrainingInfrastructureMetadata()
    {
        return new Dictionary<string, object?>
        {
            ["ExperimentRunId"] = ExperimentRunId,
            ["ExperimentId"] = ExperimentId,
            ["ModelVersion"] = ModelVersion,
            ["RegisteredModelName"] = RegisteredModelName,
            ["CheckpointPath"] = CheckpointPath,
            ["DataVersionHash"] = DataVersionHash,
            ["HyperparameterTrialId"] = HyperparameterTrialId
        };
    }

    /// <summary>
    /// Gets the hyperparameters used for training.
    /// </summary>
    /// <returns>A dictionary of hyperparameter names to values, or null if not tracked.</returns>
    public Dictionary<string, object>? GetHyperparameters() => Hyperparameters;

    /// <summary>
    /// Gets the training metrics history.
    /// </summary>
    /// <returns>A dictionary mapping metric names to their values over time, or null if not tracked.</returns>
    /// <remarks>
    /// A model trained on typed samples, and a generator of rows that trains on one loss (such as a TVAE), hold the mean
    /// training loss of every epoch under <c>"train_loss"</c>.
    /// </remarks>
    public Dictionary<string, List<double>>? GetTrainingMetricsHistory() => TrainingMetricsHistory;

    /// <summary>
    /// Gets experiment tracking information as a structured object.
    /// </summary>
    /// <returns>An ExperimentInfo object containing experiment tracking data, or null if experiment tracking was not used.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides type-safe access to experiment tracking data.
    ///
    /// Example:
    /// <code>
    /// var expInfo = result.GetExperimentInfo();
    /// if (expInfo != null)
    /// {
    ///     Console.WriteLine($"Experiment: {expInfo.ExperimentId}");
    ///     Console.WriteLine($"Run: {expInfo.RunId}");
    ///
    ///     // Log additional metrics post-training
    ///     if (expInfo.ExperimentRun != null)
    ///     {
    ///         expInfo.ExperimentRun.LogMetric("production_accuracy", 0.92);
    ///     }
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public ExperimentInfo<T>? GetExperimentInfo()
    {
        // Return null if no experiment tracking was used
        if (ExperimentRunId == null && ExperimentId == null && ExperimentRun == null && ExperimentTracker == null)
        {
            return null;
        }

        return new ExperimentInfo<T>(
            ExperimentId,
            ExperimentRunId,
            ExperimentRun,
            ExperimentTracker,
            TrainingMetricsHistory,
            Hyperparameters,
            HyperparameterTrialId,
            DataVersionHash
        );
    }

    /// <summary>
    /// Gets model registry information as a structured object.
    /// </summary>
    /// <returns>A ModelRegistryInfo object containing registry data, or null if model registry was not used.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This provides type-safe access to model versioning and registry data.
    ///
    /// Example:
    /// <code>
    /// var registryInfo = result.GetModelRegistryInfo();
    /// if (registryInfo != null)
    /// {
    ///     Console.WriteLine($"Model: {registryInfo.RegisteredName} v{registryInfo.Version}");
    ///
    ///     // Promote to production
    ///     if (registryInfo.Registry != null)
    ///     {
    ///         registryInfo.Registry.TransitionModelStage(
    ///             registryInfo.RegisteredName,
    ///             registryInfo.Version ?? 1,
    ///             ModelStage.Production);
    ///     }
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public ModelRegistryInfo<T, TInput, TOutput>? GetModelRegistryInfo()
    {
        // Return null if no model registry was used
        if (ModelVersion == null && RegisteredModelName == null && ModelRegistry == null)
        {
            return null;
        }

        return new ModelRegistryInfo<T, TInput, TOutput>(
            RegisteredModelName,
            ModelVersion,
            ModelRegistry,
            CheckpointPath,
            CheckpointManager
        );
    }

    #endregion

    /// <summary>
    /// Creates a copy of this AiModelResult with deep-copied core model components.
    /// </summary>
    /// <returns>A new AiModelResult instance.</returns>
    /// <remarks>
    /// <para>
    /// <b>Deep-copied components</b> (independent copies, mutations don't affect original):
    /// <list type="bullet">
    ///   <item><description>Model - The underlying predictive model</description></item>
    ///   <item><description>OptimizationResult - Training results and metrics</description></item>
    ///   <item><description>NormalizationInfo - Data normalization parameters</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>Shallow-copied components</b> (shared references, mutations affect both copies):
    /// <list type="bullet">
    ///   <item><description>BiasDetector, FairnessEvaluator - Ethical AI components</description></item>
    ///   <item><description>RagRetriever, RagReranker, RagGenerator, QueryProcessors - RAG components</description></item>
    ///   <item><description>KnowledgeGraph, GraphStore, HybridGraphRetriever - Graph RAG components</description></item>
    ///   <item><description>MetaLearner, MetaTrainingResult - Meta-learning components</description></item>
    ///   <item><description>PromptTemplate, PromptChain, PromptOptimizer - Prompt engineering components</description></item>
    ///   <item><description>FewShotExampleSelector, PromptAnalyzer, PromptCompressor - Prompt engineering components</description></item>
    ///   <item><description>Tokenizer, TokenizationConfig - Tokenization components</description></item>
    ///   <item><description>AgentConfig, AgentRecommendation, ReasoningConfig - Agent/reasoning config</description></item>
    ///   <item><description>DeploymentConfiguration, InferenceOptimizationConfig - Deployment config</description></item>
    ///   <item><description>LoRAConfiguration, CrossValidationResult - Training config</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// The shallow-copied components are typically stateless configuration objects or services
    /// that can be safely shared. If you need independent copies of these components, you should
    /// create new instances manually before calling DeepCopy.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new model that can be modified independently
    /// from the original for its core prediction behavior (model weights, normalization).
    /// However, configuration objects like prompt templates are shared between the original
    /// and the copy - if you modify them, both copies will see the change.
    /// </para>
    /// </remarks>
    public IFullModel<T, TInput, TOutput> DeepCopy()
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (Model == null)
        {
            throw new InvalidOperationException("Cannot deep copy AiModelResult with null Model.");
        }

        // DeepCopy already clones BestSolution. Do not clone the same model twice.
        var clonedOptimizationResult = ReferenceEquals(OptimizationResult.BestSolution, Model)
            ? OptimizationResult.DeepCopy()
            : CopyOptimizationMetadata();
        clonedOptimizationResult.BestSolution ??= Model.DeepCopy();

        // Preserve all configuration properties to ensure deployment behavior, model adaptation,
        // training history, and Graph RAG configuration are maintained across deep copy
        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = clonedOptimizationResult,
            PreprocessingInfo = PreprocessingInfo,
            BiasDetector = BiasDetector,
            FairnessEvaluator = FairnessEvaluator,
            RagRetriever = RagRetriever,
            RagReranker = RagReranker,
            RagGenerator = RagGenerator,
            QueryProcessors = QueryProcessors,
            ChunkingStrategy = ChunkingStrategy,
            ContextCompressor = ContextCompressor,
            DocumentStore = DocumentStore,
            LoRAConfiguration = LoRAConfiguration,
            CrossValidationResult = CrossValidationResult,
            AutoMLSummary = AutoMLSummary,
            // Evolution results describe a finished search rather than the model's parameters, so a
            // parameter update or a deep copy carries them across unchanged.
            EvolutionSummary = EvolutionSummary,
            ProgramEvolution = ProgramEvolution,
            EvolutionRunResult = EvolutionRunResultObject,
            DeploymentConfiguration = DeploymentConfiguration,
            // JIT compilation is model-specific, don't copy
            InferenceOptimizationConfig = InferenceOptimizationConfig,
            JitCompilationConfig = JitCompilationConfig,
            CompilationOptions = new AiDotNet.Models.Options.CompilationOptions(CompilationOptions),
            AllowNondeterminism = AllowNondeterminism,
            SegmentationVisualization = SegmentationVisualization,
            ReasoningConfig = ReasoningConfig,
            KnowledgeGraph = KnowledgeGraph,
            GraphStore = GraphStore,
            HybridGraphRetriever = HybridGraphRetriever,
            MetaLearner = MetaLearner,
            MetaTrainingResult = MetaTrainingResult,
            Tokenizer = Tokenizer,
            TokenizationConfig = TokenizationConfig,
            GenerationStopTokenIds = GenerationStopTokenIds,
            PromptTemplate = PromptTemplate,
            PromptOptimizer = PromptOptimizer,
            FewShotExampleSelector = FewShotExampleSelector,
            PromptAnalyzer = PromptAnalyzer,
            PromptCompressor = PromptCompressor,
            // Training Infrastructure - shallow copy (shared references)
            ExperimentRun = ExperimentRun,
            ExperimentTracker = ExperimentTracker,
            CheckpointManager = CheckpointManager,
            ModelRegistry = ModelRegistry,
            TrainingMonitor = TrainingMonitor,
            EarlyStopTriggered = EarlyStopTriggered,
            StopReason = StopReason,
            MixedPrecisionEngaged = MixedPrecisionEngaged,
            MixedPrecisionStatus = MixedPrecisionStatus,
            HyperparameterOptimizationResult = HyperparameterOptimizationResult,
            ExperimentRunId = ExperimentRunId,
            ExperimentId = ExperimentId,
            ModelVersion = ModelVersion,
            RegisteredModelName = RegisteredModelName,
            CheckpointPath = CheckpointPath,
            DataVersionHash = DataVersionHash,
            HyperparameterTrialId = HyperparameterTrialId,
            Hyperparameters = Hyperparameters,
            TrainingMetricsHistory = TrainingMetricsHistory
        };

        var copy = new AiModelResult<T, TInput, TOutput>(options);
        CopyRobustnessStateTo(copy);
        copy.CausalDiscoveryResult = CausalDiscoveryResult;
        CopyUncertaintyStateTo(copy);
        copy._clusteringScores = _clusteringScores;
        copy.ReturnedEpoch = ReturnedEpoch;
        copy.TrainingNotices = TrainingNotices;
        CopyModelEngineTo(copy);
        return copy;
    }

    /// <summary>
    /// Creates a copy of this AiModelResult.
    /// </summary>
    /// <returns>A new AiModelResult with a copy of the model and this result's configuration.</returns>
    /// <remarks>
    /// The same as <see cref="DeepCopy"/>: the copy is a full result, so its robustness state (the certified defense,
    /// the inference-time certification settings, the adversarial defense and the safety filter) is carried over.
    /// It used to return a copy of the bare inner model, which dropped all of that.
    /// </remarks>
    public IFullModel<T, TInput, TOutput> Clone()
    {
        if (Model == null)
        {
            throw new InvalidOperationException("Cannot clone AiModelResult with null Model.");
        }

        return DeepCopy();
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    /// <returns>A byte array containing the serialized model.</returns>
    /// <remarks>
    /// <para>
    /// This method serializes the AiModelResult object: the model, what prediction needs of the optimization results
    /// (not the training rows or anything with one value per row; see <see cref="Serialize(ModelSaveOptions?)"/>),
    /// normalization information, and metadata. The model is serialized using its own Serialize() method, 
    /// ensuring that model-specific serialization logic is properly applied. The other components are 
    /// serialized using JSON. This approach ensures that each component of the AiModelResult is 
    /// serialized in the most appropriate way.
    /// </para>
    /// <para><b>For Beginners:</b> This method converts the model into a format that can be stored or transmitted.
    /// 
    /// The Serialize method:
    /// - Uses the model's own serialization method to properly handle model-specific details
    /// - Serializes other components (optimization results, normalization info, metadata) to JSON
    /// - Combines everything into a single byte array that can be saved to a file or database
    /// 
    /// This is important because:
    /// - Different model types may need to be serialized differently
    /// - It ensures all the model's internal details are properly preserved
    /// - It allows for more efficient and robust storage of the complete prediction model package
    /// </para>
    /// </remarks>
    public byte[] Serialize() => Serialize(null);

    /// <summary>
    /// Serializes the model to a byte array, with a choice of what accompanies it.
    /// </summary>
    /// <param name="options">What the bytes contain beyond the model; <c>null</c> for the defaults.</param>
    /// <returns>A byte array containing the serialized model.</returns>
    /// <remarks>
    /// <para>
    /// By default the bytes hold the model and the statistics of its training run. The training, validation and test
    /// rows and everything with one value per row (predictions, residuals, selected feature columns, the values and
    /// row numbers of the cross-validation folds) are left out: a model trained on private data would otherwise carry
    /// every training row to whoever receives the file, and the file would grow with the dataset instead of with the
    /// model. <see cref="ModelSaveOptions.IncludeTrainingData"/> puts them back. Reading a value that was left out
    /// after loading throws an error that names this setting.
    /// </para>
    /// <para>
    /// The statistics include the smallest and largest value, the median, the quartiles and the largest error, which
    /// are values of single rows. See <see cref="ModelSaveOptions"/>.
    /// </para>
    /// <para>
    /// One exception is inherent to the model: a time-series model forecasts by continuing the series it was fitted
    /// on, so that series is kept, as part of the model's state.
    /// </para>
    /// <para>This result itself is not changed: its training data and diagnostics stay available in memory.</para>
    /// </remarks>
    public byte[] Serialize(ModelSaveOptions? options)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        ModelPersistenceGuard.EnforceBeforeSerialize();

        // The reduced view is swapped into this instance for the write and swapped back after it. Two saves at
        // once would capture each other's reduced view as "the full result": one could then write the training
        // data it was asked to leave out, and the instance could be left reduced.
        lock (_serializeViewLock)
        {
            return SerializeView(options);
        }
    }

    [JsonIgnore]
    private readonly object _serializeViewLock = new();

    private byte[] SerializeView(ModelSaveOptions? options)
    {
        bool includeTrainingData = options?.IncludeTrainingData ?? false;
        var fullOptimizationResult = OptimizationResult;
        var fullCrossValidationResult = CrossValidationResult;
        try
        {
            var modelToSerialize = Model ?? OptimizationResult?.BestSolution;
            SerializedSeriesRecipe = (modelToSerialize as AiDotNet.TimeSeries.TimeSeriesModelBase<T>)?.ForecastRecipe;
            if (modelToSerialize != null)
            {
                // Persist a model-owned snapshot so deserialization can restore state without relying on JSON for model internals.
                // Wrap in InternalOperation to avoid double-counting (guard already fired above)
                // The metadata holds a snapshot of the model as well, so the choice about its rows covers both.
                using (SavedTrainingRows.Include(includeTrainingData))
                {
                    using (ModelPersistenceGuard.InternalOperation())
                    {
                        SerializedModelData = modelToSerialize.Serialize();
                        CompiledProgram = ExportCompiledProgram();
                    }

                    // Refresh metadata for consistency and to keep ModelMetaData aligned with the persisted snapshot.
                    ModelMetaData = modelToSerialize.GetModelMetadata();
                }
            }

            // Create JSON settings with custom converters and safe type binding
            // Use TypeNameHandling.Auto instead of All to minimize type info exposure
            // Auto only emits type info when actual type differs from declared type
            var settings = new JsonSerializerSettings
            {
                TypeNameHandling = TypeNameHandling.Auto,
                SerializationBinder = new SafeSerializationBinder(),
                Converters = JsonConverterRegistry.GetAllConverters(),
                Formatting = Formatting.Indented,
                ContractResolver = new AiModelResultContractResolver()
            };

            // The scores of a clustering need the rows, so they are computed before the view without rows replaces them.
            if (Model is AiDotNet.Clustering.Interfaces.IClustering<T>)
            {
                _ = Evaluation;
            }

            // Without the training data by default: the JSON is written from a view of this result that holds no rows.
            // The view is swapped in for the write only; the finally below puts the full results back.
            if (!includeTrainingData)
            {
                if (fullOptimizationResult is not null)
                {
                    // A forecast continues the series the model was fitted on (see Predict's time-series path): the
                    // target for a univariate model or a multivariate one collapsed to a single variable, the
                    // feature matrix for a genuinely multivariate one.
                    bool forecasts = modelToSerialize is AiDotNet.TimeSeries.TimeSeriesModelBase<T>;
                    bool multivariate = modelToSerialize is IMultivariateForecastModel<T> { VariableCount: > 1 };
                    OptimizationResult = fullOptimizationResult.WithoutTrainingData(
                        keepForecastFeatures: forecasts && multivariate,
                        keepForecastTarget: forecasts && !multivariate);
                }

                CrossValidationResult = fullCrossValidationResult?.WithoutRows();
            }

            // Serialize the object to JSON bytes
            // Further models, such as ensemble members, are serialized while the JSON is written.
            byte[] jsonBytes;
            using (SavedTrainingRows.Include(includeTrainingData))
            using (PairwiseStatisticLimit.Use(options?.MaxRowsForDynamicTimeWarping ?? PairwiseStatisticLimit.Default))
            {
                jsonBytes = SerializedModelData is { Length: >= 1048576 }
                    ? ModelResultWriter.Write(this, settings, SerializedModelData, value => ModelMetaData?.OwnsMaterializedData(value) == true)
                    : Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(this, settings));
            }



            // Apply compression if configured
            var compressionConfig = DeploymentConfiguration?.Compression;
            if (compressionConfig != null && compressionConfig.Mode != ModelCompressionMode.None)
            {
                return CompressionHelper.Compress(jsonBytes, compressionConfig);
            }

            return jsonBytes;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to serialize the model: {ex.Message}", ex);
        }
        finally
        {
            OptimizationResult = fullOptimizationResult;
            CrossValidationResult = fullCrossValidationResult;
        }
    }

    /// <summary>
    /// Deserializes a model from a byte array.
    /// </summary>
    /// <param name="data">A byte array containing the serialized model.</param>
    /// <exception cref="InvalidOperationException">Thrown when deserialization fails.</exception>
    /// <remarks>
    /// <para>
    /// This method reconstructs a AiModelResult object from a serialized byte array. It reads 
    /// the serialized data of each component (model, optimization results, normalization information, 
    /// and metadata) and deserializes them using the appropriate methods. The model is deserialized 
    /// using its model-specific deserialization method, while the other components are deserialized 
    /// from JSON.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a model from a previously serialized byte array.
    /// 
    /// The Deserialize method:
    /// - Takes a byte array containing a serialized model
    /// - Extracts each component (model, optimization results, etc.)
    /// - Uses the appropriate deserialization method for each component
    /// - Reconstructs the complete AiModelResult object
    /// 
    /// This approach ensures:
    /// - Each model type is deserialized correctly using its own specific logic
    /// - All model parameters and settings are properly restored
    /// - The complete prediction pipeline (normalization, prediction, denormalization) is reconstructed
    /// 
    /// This method will throw an exception if the deserialization process fails for any component.
    /// </para>
    /// </remarks>
    public void Deserialize(byte[] data) => DeserializeCore(data, hasFactoryModel: false);

    // The builder may supply an explicit import policy. Keep the model type and fitted state from
    // the file, and never apply the policy to a different model family.
    internal void DeserializeCore(byte[] data, bool hasFactoryModel, IFullModel<T, TInput, TOutput>? configuredModel = null)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (data is null || data.Length == 0)
            throw new ArgumentException("Deserialization data cannot be null or empty.", nameof(data));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        var resolver = new AiModelResultContractResolver(skipsModel: hasFactoryModel || Model is not null);
        try
        {
            // Decompress if needed (CompressionHelper automatically detects compressed data)
            var decompressedData = CompressionHelper.DecompressIfNeeded(data);

            // Create JSON settings with custom converters and safe type binding
            // Use TypeNameHandling.Auto to match serialization and minimize type info exposure
            var settings = new JsonSerializerSettings
            {
                TypeNameHandling = TypeNameHandling.Auto,
                SerializationBinder = new SafeSerializationBinder(),
                Converters = JsonConverterRegistry.GetAllConverters(),
                ContractResolver = resolver
            };

            // Files saved before networks were written by reference hold the network's JSON. A supplied model takes its
            // place, so not being able to build that one does not matter.
            if (Model is not null) settings.Error = SkipSavedNetwork;

            // Deserialize the object
            var serializer = JsonSerializer.CreateDefault(settings);
            serializer.CheckAdditionalContent = true;
            AiModelResult<T, TInput, TOutput>? deserializedObject;
            using (var reader = ModelResultReader.Open(decompressedData, shareIdenticalSnapshots: true))
                deserializedObject = serializer.Deserialize<AiModelResult<T, TInput, TOutput>>(reader);

            if (deserializedObject != null)
            {
                OptimizationResult = deserializedObject.OptimizationResult;
                _featureSelectionState = 0;
                _cachedEvaluation = null;
                _clusteringScores = deserializedObject._clusteringScores;
                PreprocessingInfo = deserializedObject.PreprocessingInfo;
                ModelMetaData = deserializedObject.ModelMetaData;
                BiasDetector = deserializedObject.BiasDetector;
                FairnessEvaluator = deserializedObject.FairnessEvaluator;
                InferenceOptimizationConfig = deserializedObject.InferenceOptimizationConfig;
                // Files saved before compilation was on by default carry no config: they get today's default, as a
                // freshly built model does. An explicit opt-out was saved as a config with Enabled = false.
                JitCompilationConfig = deserializedObject.JitCompilationConfig ?? AiDotNet.Configuration.JitCompilationConfig.Default;
                CompilationOptions = deserializedObject._compilationOptions is not null
                    ? new AiDotNet.Models.Options.CompilationOptions(deserializedObject._compilationOptions)
                    : (JitCompilationConfig is { Enabled: false }
                        ? AiDotNet.Models.Options.CompilationOptions.Eager
                        : AiDotNet.Models.Options.CompilationOptions.Default);
                CompiledProgram = deserializedObject.CompiledProgram ?? [];
                AllowNondeterminism = deserializedObject.AllowNondeterminism;
                SerializedModelData = deserializedObject.SerializedModelData;
                if (SerializedModelData is { Length: > 0 } snapshot &&
                    ModelMetaData?.OwnsMaterializedData(snapshot) == true)
                {
                    // Capture the bytes for this load, never the mutable result or the JSON input.
                    ModelMetaData.SetModelDataProvider(() => (byte[])snapshot.Clone());
                }

                // Model is intentionally facade-hidden and is not serialized directly.
                // Prefer preserving the existing instance (e.g., builder-supplied), otherwise use the deserialized skeleton.
                if (Model is null && deserializedObject.SerializedSeriesRecipe is { } recipe)
                {
                    if (typeof(TInput) != typeof(Matrix<T>) || typeof(TOutput) != typeof(Vector<T>))
                        throw new InvalidDataException("Series settings require matrix inputs and vector outputs.");
                    var restoredSeries = AiDotNet.Configuration.SeriesRecipe<T>.RestoreSeries(recipe);
                    if (deserializedObject.OptimizationResult?.BestSolution is { } savedSeries &&
                        savedSeries.GetType() != restoredSeries.GetType())
                        throw new InvalidDataException("The saved series settings and model type disagree.");
                    Model = (IFullModel<T, TInput, TOutput>)(object)restoredSeries;
                }
                Model ??= deserializedObject.Model ?? deserializedObject.OptimizationResult?.BestSolution;

                // Preserve RAG components and all configuration properties
                RagRetriever = deserializedObject.RagRetriever;
                RagReranker = deserializedObject.RagReranker;
                RagGenerator = deserializedObject.RagGenerator;
                QueryProcessors = deserializedObject.QueryProcessors;
                ChunkingStrategy = deserializedObject.ChunkingStrategy;
                ContextCompressor = deserializedObject.ContextCompressor;
                DocumentStore = deserializedObject.DocumentStore;
                LoRAConfiguration = deserializedObject.LoRAConfiguration;
                CrossValidationResult = deserializedObject.CrossValidationResult;
                AutoMLSummary = deserializedObject.AutoMLSummary;
                CausalDiscoveryResult = deserializedObject.CausalDiscoveryResult;
                // The redacted evolution summary round-trips with the payload. The program result and the
                // engine's typed run result do not: both are [JsonIgnore], the first because it carries
                // model-generated source and the second because its genome type is not known here, so a
                // deserialized result keeps whichever instances it already held.
                EvolutionSummary = deserializedObject.EvolutionSummary;
                DeploymentConfiguration = deserializedObject.DeploymentConfiguration;
                SegmentationVisualization = deserializedObject.SegmentationVisualization;
                // Weight-streaming telemetry — preserve through deserialize so
                // a saved-and-loaded result keeps the report that was produced
                // when the model was first built. Closes review-comment
                // #1271.rT-I (data-loss bug: was being silently dropped).
                WeightStreamingReport = deserializedObject.WeightStreamingReport;
                ReturnedEpoch = deserializedObject.ReturnedEpoch;
                TrainingNotices = deserializedObject.TrainingNotices ?? Array.Empty<string>();

                // The certified defense and the inference-time certification settings, so PredictCertified and
                // certified PredictWithDefense behave as they did before the save.
                RestoreCertificationStateFrom(deserializedObject);

                // Reset transient runtime state (will be reinitialized lazily)
                JitCompiledFunction = null;
                _compiledPredictor?.Dispose();
                _compiledPredictor = null;
                _loadedProgram?.ClearTargets();
                _loadedProgram = LoadCompiledProgram(CompiledProgram);
                _inferenceOptimizer = null;
                ReleaseInferenceOptimizedModel();
                _inferenceOptimizationsInitialized = false;

                // Restore the model's internal state from the model-owned serialized payload when available.
                // Fall back to metadata.ModelData for older payloads that stored the snapshot there.
                var modelBytes = SerializedModelData;
                if (modelBytes == null || modelBytes.Length == 0)
                {
                    modelBytes = ModelMetaData?.ModelData ?? [];
                }

                if (OptimizationResult.SavedNetwork is not null && modelBytes.Length == 0)
                    throw new InvalidDataException("The saved network reference has no model state.");

                if (Model is null && OptimizationResult.SavedNetwork is { } network)
                {
                    using var saved = new MemoryStream(modelBytes, writable: false);
                    Model = AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<T>(network.Resolve(), saved) as IFullModel<T, TInput, TOutput>
                        ?? throw new InvalidOperationException(
                            $"The saved {network.TypeName} does not take {typeof(TInput).Name} and return {typeof(TOutput).Name}.");
                }

                if (Model != null && modelBytes.Length > 0)
                {
                    if (configuredModel is AiDotNet.Regression.RegressionBase<T> configured &&
                        Model is AiDotNet.Regression.RegressionBase<T> restored && restored.GetType() == configured.GetType() &&
                        configured.GetOptions() is AiDotNet.Models.Options.ILegacyGlmOptions { LegacyLinearPrediction: { } linear } &&
                        restored.GetOptions() is AiDotNet.Models.Options.ILegacyGlmOptions import)
                    {
                        import.LegacyLinearPrediction = linear;
                    }

                    // Neural network descriptors can restore an architecture. Diffusion checkpoints
                    // need the original components when their dimensions differ from the defaults.
                    using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
                        Model.Deserialize(modelBytes);
                    // A model can have something to say about an older file it just loaded
                    if (Model is ITrainingNoticeSource source)
                        TrainingNotices = TrainingNotices.Union(source.TrainingNotices).ToArray();
                }

                if (Model != null)
                    OptimizationResult.BestSolution = Model;

                RestoreUncertaintyStateFrom(deserializedObject);

                // Recompute layer metadata from the live model (serialized snapshots may be stale)
                if (Model is ILayeredModel<T> layeredModel)
                {
                    LayerCount = layeredModel.LayerCount;
                    var allLayerInfo = layeredModel.GetAllLayerInfo();
                    var categorySummary = new Dictionary<LayerCategory, int>();
                    long totalParams = 0;
                    long totalFlops = 0;
                    for (int i = 0; i < allLayerInfo.Count; i++)
                    {
                        var info = allLayerInfo[i];
                        categorySummary[info.Category] = categorySummary.TryGetValue(info.Category, out int cnt)
                            ? cnt + 1
                            : 1;

                        if (info.IsTrainable)
                            totalParams += (int)info.ParameterCount;

                        totalFlops += info.EstimatedFlops;
                    }
                    _layerCategorySummary = categorySummary;
                    TotalTrainableParameters = totalParams;
                    TotalEstimatedFlops = totalFlops;
                }
                else
                {
                    // Clear stale layer-metadata fields so callers don't see data
                    // from a previous ILayeredModel that no longer applies.
                    LayerCount = null;
                    _layerCategorySummary = null;
                    TotalTrainableParameters = null;
                    TotalEstimatedFlops = null;
                }
            }
            else
            {
                throw new InvalidOperationException("Deserialization resulted in a null object.");
            }
        }
        catch (JsonException ex) when (ex.InnerException is InvalidOperationException reason)
        {
            // The serializer only says which type name it could not use; the binder says why.
            throw new InvalidOperationException($"Failed to deserialize the model: {reason.Message}", ex);
        }
        catch (Exception ex)
        {
            var hint = !hasFactoryModel && (Model is IDiffusionModel<T> || resolver.HasDiffusionContract)
                ? " If the diffusion model used injected components, use AiModelResult.LoadModel(filePath, modelFactory) " +
                  "with a factory that supplies the original noise predictor, VAE and conditioner architecture."
                : string.Empty;
            throw new InvalidOperationException($"Failed to deserialize the model: {ex.Message}{hint}", ex);
        }
    }

    private static void SkipSavedNetwork(object? sender, Newtonsoft.Json.Serialization.ErrorEventArgs e)
    {
        if (e.ErrorContext.Path.StartsWith("OptimizationResult.BestSolution", StringComparison.Ordinal))
            e.ErrorContext.Handled = true;
    }

    /// <summary>
    /// Saves the model to a file.
    /// </summary>
    /// <param name="filePath">The path where the model will be saved.</param>
    /// <remarks>
    /// <para>
    /// This method saves the serialized model to a file at the specified path. It first serializes the model to a byte array
    /// using the Serialize method, then writes the byte array to the specified file. If the file already exists, it will be
    /// overwritten. This method provides a convenient way to persist the model for later use.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves the model to a file on disk.
    ///
    /// The SaveModel method:
    /// - Takes a file path where the model should be saved
    /// - Serializes the model to a byte array
    /// - Writes the byte array to the specified file
    ///
    /// This method is useful when:
    /// - You want to save a trained model for later use
    /// - You need to share a model with others
    /// - You want to deploy a model to a production environment
    ///
    /// For example, after training a model, you might save it with:
    /// `myModel.SaveModel("C:\\Models\\house_price_predictor.model");`
    ///
    /// If the file already exists, it will be overwritten.
    /// </para>
    /// </remarks>
    public void SaveModel(string filePath) => SaveModel(filePath, null);

    /// <summary>
    /// Saves the model to a file, with a choice of what accompanies it.
    /// </summary>
    /// <param name="filePath">The path where the model will be saved. An existing file is overwritten.</param>
    /// <param name="options">What the file contains beyond the model; <c>null</c> for the defaults.</param>
    /// <remarks>
    /// By default the file holds only what prediction needs and none of the rows the model was trained or evaluated
    /// on; see <see cref="Serialize(ModelSaveOptions?)"/>. Pass
    /// <see cref="ModelSaveOptions.IncludeTrainingData"/> to keep them, for a file that stays where the data is
    /// allowed to be.
    /// </remarks>
    public void SaveModel(string filePath, ModelSaveOptions? options)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        Helpers.ModelPersistenceGuard.EnforceBeforeSave();
        using (Helpers.ModelPersistenceGuard.InternalOperation())
        {
            File.WriteAllBytes(filePath, Serialize(options));
        }
    }

    /// <summary>
    /// Loads the model from a file.
    /// </summary>
    /// <param name="filePath">The path to the file containing the saved model.</param>
    /// <remarks>
    /// <para>
    /// This method loads a serialized model from a file at the specified path. It reads the byte array from the file
    /// and then deserializes it using the Deserialize method. This method provides a convenient way to load a previously
    /// saved model.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a model from a file on disk.
    ///
    /// The LoadFromFile method:
    /// - Takes a file path where the model is stored
    /// - Reads the byte array from the file
    /// - Deserializes the byte array to restore the model
    ///
    /// This method is useful when:
    /// - You want to load a previously trained and saved model
    /// - You need to use a model that was shared with you
    /// - You want to deploy a pre-trained model in a production environment
    ///
    /// For example, to load a model, you might use:
    /// `myModel.LoadFromFile("C:\\Models\\house_price_predictor.model");`
    ///
    /// <b>Note:</b> This method is distinct from the static LoadModel overload which requires a model factory.
    /// </para>
    /// </remarks>
    public void LoadFromFile(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Model file not found at path: {filePath}", filePath);
        }

        Helpers.ModelPersistenceGuard.EnforceBeforeLoad();

        var data = File.ReadAllBytes(filePath);
        using (Helpers.ModelPersistenceGuard.InternalOperation())
        {
            Deserialize(data);
        }
    }

    /// <summary>
    /// Explicit implementation of IModelSerializer.LoadModel to avoid confusion with static LoadModel method.
    /// </summary>
    /// <param name="filePath">The path to the file containing the saved model.</param>
    void IModelSerializer.LoadModel(string filePath)
    {
        LoadFromFile(filePath);
    }

    /// <summary>
    /// Loads a model from a file.
    /// </summary>
    /// <param name="filePath">The path of the file containing the serialized model.</param>
    /// <param name="modelFactory">A factory function that creates the appropriate model type based on metadata.</param>
    /// <returns>A new AiModelResult&lt;T&gt; instance loaded from the file.</returns>
    /// <remarks>
    /// <para>
    /// This static method loads a serialized model from a file at the specified path. It requires a model factory function
    /// that can create the appropriate model type based on metadata. This ensures that the correct model type is instantiated
    /// before deserialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a previously saved model from a file.
    /// 
    /// The LoadModel method:
    /// - Takes a file path where the model is stored
    /// - Uses the model factory to create the right type of model based on metadata
    /// - Reads the file and deserializes the data into a new AiModelResult object
    /// - Returns the fully loaded model ready for making predictions
    /// 
    /// The model factory is important because:
    /// - Different types of models (linear regression, neural networks, etc.) need different deserialization logic
    /// - The factory knows how to create the right type of model based on information in the saved file
    /// 
    /// For example, you might load a model with:
    /// `var model = AiModelResult&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;.LoadModel(
    ///     "C:\\Models\\house_price_predictor.model", 
    ///     metadata => new LinearRegressionModel&lt;double&gt;());`
    /// </para>
    /// </remarks>
    public static AiModelResult<T, TInput, TOutput> LoadModel(
        string filePath,
        Func<ModelMetadata<T>, IFullModel<T, TInput, TOutput>> modelFactory)
    {
        // First, we need to read the file
        byte[] data = File.ReadAllBytes(filePath);

        // Extract metadata to determine model type
        var metadata = ExtractMetadataFromSerializedData(data);

        // Create a new model instance of the appropriate type
        var model = modelFactory(metadata);

        // Create a new AiModelResult with the model
        var result = new AiModelResult<T, TInput, TOutput>
        {
            Model = model
        };

        // Use the factory instance for the model-owned bytes, including networks without a JSON constructor.
        result.DeserializeCore(data, hasFactoryModel: true);

        return result;
    }

    private static ModelMetadata<T> ExtractMetadataFromSerializedData(byte[] data)
    {
        // Decompress if needed (CompressionHelper automatically detects compressed data)
        var decompressedData = CompressionHelper.DecompressIfNeeded(data);
        var serializer = JsonSerializer.Create(new JsonSerializerSettings
        {
            // Matches serialization and minimizes type info exposure
            TypeNameHandling = TypeNameHandling.Auto,
            SerializationBinder = new SafeSerializationBinder(),
            Converters = JsonConverterRegistry.GetAllConverters(),
            ConstructorHandling = ConstructorHandling.AllowNonPublicDefaultConstructor,
            ContractResolver = new AiModelResultContractResolver()
        });

        // Only the metadata: creating the model in the file is what the caller's factory is for.
        using var reader = ModelResultReader.Open(decompressedData);
        if (ModelResultReader.MoveToMetadata(reader))
            return serializer.Deserialize<ModelMetadata<T>>(reader) ?? new();

        return new();
    }

    /// <summary>
    /// Generates a grounded answer using the configured RAG pipeline during inference.
    /// </summary>
    /// <param name="query">The question to answer.</param>
    /// <param name="topK">Number of documents to retrieve (optional).</param>
    /// <param name="topKAfterRerank">Number of documents after reranking (optional).</param>
    /// <param name="metadataFilters">Optional filters for document selection.</param>
    /// <returns>A grounded answer with source citations.</returns>
    /// <exception cref="InvalidOperationException">Thrown when RAG components are not configured.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> Use this during inference to get AI-generated answers backed by your documents.
    /// The system will search your document collection, find the most relevant sources,
    /// and generate an answer with citations.
    /// 
    /// RAG must be configured via AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.
    /// </remarks>
    public AiDotNet.RetrievalAugmentedGeneration.Models.GroundedAnswer<T> GenerateAnswer(
        string query,
        int? topK = null,
        int? topKAfterRerank = null,
        Dictionary<string, object>? metadataFilters = null)
    {
        using var modelEngineScope = EnterModelEngine();
        if (RagRetriever == null || RagReranker == null || RagGenerator == null)
        {
            throw new InvalidOperationException(
                "RAG pipeline not configured. Configure RAG components using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query cannot be null or empty", nameof(query));

        var processedQuery = ProcessQueryWithProcessors(query);

        var filters = metadataFilters ?? new Dictionary<string, object>();
        var effectiveTopK = topK ?? RagRetriever.DefaultTopK;
        var retrievedDocs = RagRetriever.Retrieve(processedQuery, effectiveTopK, filters);

        var retrievedList = retrievedDocs.ToList();

        if (retrievedList.Count == 0)
        {
            return new AiDotNet.RetrievalAugmentedGeneration.Models.GroundedAnswer<T>
            {
                Query = query,
                Answer = "I couldn't find any relevant information to answer this question.",
                SourceDocuments = new List<AiDotNet.RetrievalAugmentedGeneration.Models.Document<T>>(),
                Citations = new List<string>(),
                ConfidenceScore = 0.0
            };
        }

        var rerankedDocs = RagReranker.Rerank(processedQuery, retrievedList);

        if (topKAfterRerank.HasValue)
        {
            rerankedDocs = rerankedDocs.Take(topKAfterRerank.Value);
        }

        var contextDocs = rerankedDocs.ToList();
        return RagGenerator.GenerateGrounded(processedQuery, contextDocs);
    }

    /// <summary>
    /// Retrieves relevant documents without generating an answer during inference.
    /// </summary>
    /// <param name="query">The search query.</param>
    /// <param name="topK">Number of documents to retrieve (optional).</param>
    /// <param name="applyReranking">Whether to rerank results (default: true).</param>
    /// <param name="metadataFilters">Optional filters for document selection.</param>
    /// <returns>Retrieved and optionally reranked documents.</returns>
    /// <exception cref="InvalidOperationException">Thrown when RAG components are not configured.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> Use this during inference to search your document collection without generating an answer.
    /// Good for exploring what documents are available or debugging retrieval quality.
    /// 
    /// RAG must be configured via AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.
    /// </remarks>
    public IEnumerable<AiDotNet.RetrievalAugmentedGeneration.Models.Document<T>> RetrieveDocuments(
        string query,
        int? topK = null,
        bool applyReranking = true,
        Dictionary<string, object>? metadataFilters = null)
    {
        using var modelEngineScope = EnterModelEngine();
        if (RagRetriever == null)
        {
            throw new InvalidOperationException(
                "RAG retriever not configured. Configure RAG components using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (applyReranking && RagReranker == null)
        {
            throw new InvalidOperationException(
                "RAG reranker not configured. Either configure a reranker or call RetrieveDocuments with applyReranking = false.");
        }

        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query cannot be null or empty", nameof(query));

        var processedQuery = ProcessQueryWithProcessors(query);

        var filters = metadataFilters ?? new Dictionary<string, object>();
        var effectiveTopK = topK ?? RagRetriever.DefaultTopK;
        var docs = RagRetriever.Retrieve(processedQuery, effectiveTopK, filters);

        if (applyReranking && RagReranker != null)
        {
            docs = RagReranker.Rerank(processedQuery, docs);
        }

        return docs.ToList();
    }

    /// <summary>
    /// Processes a query through all configured query processors in sequence.
    /// </summary>
    /// <param name="query">The original query to process.</param>
    /// <returns>The processed query after applying all processors, or the original if no processors configured.</returns>
    private string ProcessQueryWithProcessors(string query)
    {
        if (QueryProcessors == null)
            return query;

        var processedQuery = query;
        foreach (var processor in QueryProcessors)
        {
            processedQuery = processor.ProcessQuery(processedQuery);
        }
        return processedQuery;
    }

    /// <summary>
    /// Queries the knowledge graph to find related nodes by entity name or label.
    /// </summary>
    /// <param name="query">The search query (entity name or partial match).</param>
    /// <param name="topK">Maximum number of results to return.</param>
    /// <returns>Collection of matching graph nodes.</returns>
    /// <exception cref="InvalidOperationException">Thrown when Graph RAG is not configured.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method searches the knowledge graph for entities matching your query.
    /// Unlike vector search which finds similar documents, this finds entities by name or label.
    ///
    /// Example:
    /// <code>
    /// var nodes = result.QueryKnowledgeGraph("Einstein", topK: 5);
    /// foreach (var node in nodes)
    /// {
    ///     Console.WriteLine($"{node.Label}: {node.Id}");
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public IEnumerable<GraphNode<T>> QueryKnowledgeGraph(string query, int topK = 10)
    {
        if (KnowledgeGraph == null)
        {
            throw new InvalidOperationException(
                "Knowledge graph not configured. Configure Graph RAG using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query cannot be null or empty", nameof(query));

        return KnowledgeGraph.FindRelatedNodes(query, topK);
    }

    /// <summary>
    /// Retrieves results using hybrid vector + graph search for enhanced context retrieval.
    /// </summary>
    /// <param name="queryEmbedding">The query embedding vector.</param>
    /// <param name="topK">Number of initial candidates from vector search.</param>
    /// <param name="expansionDepth">How many hops to traverse in the graph (0 = no expansion).</param>
    /// <param name="maxResults">Maximum total results to return.</param>
    /// <returns>List of retrieval results with scores and source information.</returns>
    /// <exception cref="InvalidOperationException">Thrown when hybrid retriever is not configured.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method combines the best of both worlds:
    /// 1. First, it finds similar documents using vector similarity (like traditional RAG)
    /// 2. Then, it expands the context by traversing the knowledge graph to find related entities
    ///
    /// For example, searching for "photosynthesis" might:
    /// - Find documents about photosynthesis via vector search
    /// - Then traverse the graph to also include chlorophyll, plants, carbon dioxide
    ///
    /// This provides richer, more complete context than vector search alone.
    /// </para>
    /// </remarks>
    public List<RetrievalResult<T>> HybridRetrieve(
        Vector<T> queryEmbedding,
        int topK = 5,
        int expansionDepth = 1,
        int maxResults = 10)
    {
        using var modelEngineScope = EnterModelEngine();
        if (HybridGraphRetriever == null)
        {
            throw new InvalidOperationException(
                "Hybrid graph retriever not configured. Configure Graph RAG with a document store using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (queryEmbedding == null || queryEmbedding.Length == 0)
            throw new ArgumentException("Query embedding cannot be null or empty", nameof(queryEmbedding));

        return HybridGraphRetriever.Retrieve(queryEmbedding, topK, expansionDepth, maxResults);
    }

    /// <summary>
    /// Traverses the knowledge graph starting from a node using breadth-first search.
    /// </summary>
    /// <param name="startNodeId">The ID of the starting node.</param>
    /// <param name="maxDepth">Maximum traversal depth.</param>
    /// <returns>Collection of nodes reachable from the starting node in BFS order.</returns>
    /// <exception cref="InvalidOperationException">Thrown when knowledge graph is not configured.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method explores the graph starting from a specific entity,
    /// discovering all connected entities up to a specified depth.
    ///
    /// Example: Starting from "Paris", depth=2 might find:
    /// - Depth 1: France, Eiffel Tower, Seine River
    /// - Depth 2: Europe, Iron, Water
    ///
    /// This is useful for understanding the context around a specific entity.
    /// </para>
    /// </remarks>
    public IEnumerable<GraphNode<T>> TraverseGraph(string startNodeId, int maxDepth = 2)
    {
        if (KnowledgeGraph == null)
        {
            throw new InvalidOperationException(
                "Knowledge graph not configured. Configure Graph RAG using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (string.IsNullOrWhiteSpace(startNodeId))
            throw new ArgumentException("Start node ID cannot be null or empty", nameof(startNodeId));

        return KnowledgeGraph.BreadthFirstTraversal(startNodeId, maxDepth);
    }

    /// <summary>
    /// Finds the shortest path between two nodes in the knowledge graph.
    /// </summary>
    /// <param name="startNodeId">The ID of the starting node.</param>
    /// <param name="endNodeId">The ID of the target node.</param>
    /// <returns>List of node IDs representing the path, or empty list if no path exists.</returns>
    /// <exception cref="InvalidOperationException">Thrown when knowledge graph is not configured.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method finds how two entities are connected.
    ///
    /// Example: Finding the path between "Einstein" and "Princeton University" might return:
    /// ["einstein", "worked_at_princeton", "princeton_university"]
    ///
    /// This is useful for understanding the relationships between concepts.
    /// </para>
    /// </remarks>
    public List<string> FindPathInGraph(string startNodeId, string endNodeId)
    {
        if (KnowledgeGraph == null)
        {
            throw new InvalidOperationException(
                "Knowledge graph not configured. Configure Graph RAG using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (string.IsNullOrWhiteSpace(startNodeId))
            throw new ArgumentException("Start node ID cannot be null or empty", nameof(startNodeId));
        if (string.IsNullOrWhiteSpace(endNodeId))
            throw new ArgumentException("End node ID cannot be null or empty", nameof(endNodeId));

        return KnowledgeGraph.FindShortestPath(startNodeId, endNodeId);
    }

    /// <summary>
    /// Gets all edges (relationships) connected to a node in the knowledge graph.
    /// </summary>
    /// <param name="nodeId">The ID of the node to query.</param>
    /// <param name="direction">The direction of edges to retrieve.</param>
    /// <returns>Collection of edges connected to the node.</returns>
    /// <exception cref="InvalidOperationException">Thrown when knowledge graph is not configured.</exception>
    /// <exception cref="ArgumentException">Thrown when nodeId is null or empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method finds all relationships connected to an entity.
    ///
    /// Example: Getting edges for "Einstein" might return:
    /// - Outgoing: STUDIED→Physics, WORKED_AT→Princeton, BORN_IN→Germany
    /// - Incoming: INFLUENCED_BY→Newton
    /// </para>
    /// </remarks>
    public IEnumerable<GraphEdge<T>> GetNodeRelationships(string nodeId, EdgeDirection direction = EdgeDirection.Both)
    {
        if (KnowledgeGraph == null)
        {
            throw new InvalidOperationException(
                "Knowledge graph not configured. Configure Graph RAG using AiModelBuilder.ConfigureRetrievalAugmentedGeneration() before building the model.");
        }

        if (string.IsNullOrWhiteSpace(nodeId))
            throw new ArgumentException("Node ID cannot be null or empty", nameof(nodeId));

        var result = new List<GraphEdge<T>>();

        if (direction == EdgeDirection.Outgoing || direction == EdgeDirection.Both)
        {
            result.AddRange(KnowledgeGraph.GetOutgoingEdges(nodeId));
        }

        if (direction == EdgeDirection.Incoming || direction == EdgeDirection.Both)
        {
            result.AddRange(KnowledgeGraph.GetIncomingEdges(nodeId));
        }

        return result;
    }

    /// <summary>
    /// Attaches Graph RAG components to a AiModelResult instance.
    /// </summary>
    /// <param name="knowledgeGraph">The knowledge graph to attach.</param>
    /// <param name="graphStore">The graph store backend to attach.</param>
    /// <param name="hybridGraphRetriever">The hybrid retriever to attach.</param>
    /// <remarks>
    /// This method is internal and used by AiModelBuilder when loading/deserializing models.
    /// Graph RAG components cannot be serialized (they contain file handles, WAL references, etc.),
    /// so the builder automatically reattaches them when loading a model that was configured with Graph RAG.
    /// Users should use AiModelBuilder.LoadModel() which handles this automatically.
    /// </remarks>
    internal void AttachGraphComponents(
        KnowledgeGraph<T>? knowledgeGraph = null,
        IGraphStore<T>? graphStore = null,
        HybridGraphRetriever<T>? hybridGraphRetriever = null)
    {
        KnowledgeGraph = knowledgeGraph;
        GraphStore = graphStore;
        HybridGraphRetriever = hybridGraphRetriever;
    }

    /// <summary>
    /// Attaches tokenization components to the model result.
    /// </summary>
    /// <param name="tokenizer">The tokenizer to attach.</param>
    /// <param name="config">Optional tokenization configuration.</param>
    /// <param name="generationStopTokenIds">Optional default stop-token ids for <see cref="GenerateText(string, AiDotNet.NeuralNetworks.Generation.TextGenerationOptions)"/>, such as
    /// the loaded config's <c>eos_token_id</c> list. <c>null</c> keeps the current set.</param>
    /// <remarks>
    /// This method is internal and used by AiModelBuilder during model construction.
    /// </remarks>
    internal void AttachTokenizer(
        ITokenizer? tokenizer,
        TokenizationConfig? config = null,
        IReadOnlyList<int>? generationStopTokenIds = null)
    {
        Tokenizer = tokenizer;
        TokenizationConfig = config;
        if (generationStopTokenIds is not null)
        {
            GenerationStopTokenIds = generationStopTokenIds;
        }
    }

    /// <summary>
    /// Re-attaches a fitted text vectorizer to this result so <see cref="PredictText"/> works after
    /// a save/load round-trip (the vectorizer is [JsonIgnore] and not serialized with the model).
    /// </summary>
    /// <param name="vectorizer">The fitted text vectorizer to attach.</param>
    /// <remarks>
    /// This is internal and used by AiModelBuilder during construction and by the model loader to
    /// restore text inference, mirroring <see cref="AttachTokenizer"/>.
    /// </remarks>
    internal void AttachTextVectorizer(ITextVectorizer<T>? vectorizer)
    {
        TextVectorizer = vectorizer;
    }

    /// <summary>
    /// Attaches prompt engineering components to this result.
    /// </summary>
    /// <param name="promptTemplate">The prompt template for formatting prompts.</param>
    /// <param name="promptOptimizer">The optimizer for improving prompt quality.</param>
    /// <param name="fewShotExampleSelector">The selector for choosing relevant few-shot examples.</param>
    /// <param name="promptAnalyzer">The analyzer for prompt metrics and validation.</param>
    /// <param name="promptCompressor">The compressor for reducing prompt token counts.</param>
    /// <remarks>
    /// This method is internal and used by AiModelBuilder during model construction.
    /// </remarks>
    internal void AttachPromptEngineering(
        IPromptTemplate? promptTemplate,
        IPromptOptimizer<T>? promptOptimizer,
        IFewShotExampleSelector<T>? fewShotExampleSelector,
        IPromptAnalyzer? promptAnalyzer,
        IPromptCompressor? promptCompressor)
    {
        PromptTemplate = promptTemplate;
        PromptOptimizer = promptOptimizer;
        FewShotExampleSelector = fewShotExampleSelector;
        PromptAnalyzer = promptAnalyzer;
        PromptCompressor = promptCompressor;
    }

    #region Prompt Engineering Inference Methods

    /// <summary>
    /// Formats a prompt using the configured prompt template.
    /// </summary>
    /// <param name="variables">A dictionary of variable names and their values to substitute into the template.</param>
    /// <returns>The formatted prompt string with all variables substituted.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt template is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IPromptTemplate to render a prompt with the provided
    /// variable values. The template defines the structure of the prompt, and this method
    /// fills in the placeholders with actual values.
    /// </para>
    /// <para><b>For Beginners:</b> A prompt template is like a fill-in-the-blank form for AI prompts.
    ///
    /// Instead of writing different prompts for each use case, you define a template once
    /// with placeholders like {topic} or {language}, then fill them in as needed.
    ///
    /// Example:
    /// <code>
    /// // Template: "Translate the following text from {source} to {target}: {text}"
    /// var variables = new Dictionary&lt;string, string&gt;
    /// {
    ///     ["source"] = "English",
    ///     ["target"] = "Spanish",
    ///     ["text"] = "Hello, how are you?"
    /// };
    ///
    /// string prompt = modelResult.FormatPrompt(variables);
    /// // Result: "Translate the following text from English to Spanish: Hello, how are you?"
    /// </code>
    ///
    /// Benefits:
    /// - Consistent prompt structure across your application
    /// - Easy to modify prompts without changing code
    /// - Reusable templates for common tasks
    /// </para>
    /// </remarks>
    public string FormatPrompt(Dictionary<string, string> variables)
    {
        if (PromptTemplate == null)
            throw new InvalidOperationException(
                "No prompt template configured. Use ConfigurePromptTemplate() in AiModelBuilder.");

        return PromptTemplate.Format(variables);
    }

    /// <summary>
    /// Analyzes a prompt and returns detailed metrics about its structure and characteristics.
    /// </summary>
    /// <param name="prompt">The prompt text to analyze.</param>
    /// <returns>A PromptMetrics object containing token count, cost estimate, complexity score, and detected patterns.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt analyzer is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IPromptAnalyzer to examine a prompt and extract
    /// metrics such as token count, estimated cost, complexity score, variable count,
    /// example count, and detected prompt patterns.
    /// </para>
    /// <para><b>For Beginners:</b> Prompt analysis helps you understand and optimize your prompts.
    ///
    /// When you analyze a prompt, you learn:
    /// - Token count: How many "words" the AI sees (affects cost and limits)
    /// - Estimated cost: How much this prompt will cost in API fees
    /// - Complexity score: How complicated the prompt is (0 = simple, 1 = complex)
    /// - Variable count: How many {placeholders} need to be filled
    /// - Detected patterns: What type of prompt this is (question, instruction, etc.)
    ///
    /// Example:
    /// <code>
    /// string prompt = "You are a helpful assistant. Translate {text} from English to Spanish.";
    /// var metrics = modelResult.AnalyzePrompt(prompt);
    ///
    /// // Result is available in the returned value           // e.g., 15
    /// // Result is available in the returned value // e.g., $0.0001
    /// // Result is available in the returned value   // e.g., 0.3
    /// // Result is available in the returned value      // e.g., 1
    /// // Result is available in the returned value
    /// // e.g., "translation, instruction"
    /// </code>
    ///
    /// Use this to:
    /// - Estimate costs before sending to AI
    /// - Identify overly complex prompts that might confuse the model
    /// - Validate that all required variables are present
    /// </para>
    /// </remarks>
    public PromptMetrics AnalyzePrompt(string prompt)
    {
        if (PromptAnalyzer == null)
            throw new InvalidOperationException(
                "No prompt analyzer configured. Use ConfigurePromptAnalyzer() in AiModelBuilder.");

        return PromptAnalyzer.Analyze(prompt);
    }

    /// <summary>
    /// Validates a prompt and returns any detected issues or warnings.
    /// </summary>
    /// <param name="prompt">The prompt text to validate.</param>
    /// <param name="options">Optional validation options to customize the validation behavior.</param>
    /// <returns>A list of PromptIssue objects describing any problems found.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt analyzer is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IPromptAnalyzer to check a prompt for common issues
    /// such as unclosed variables, excessive length, potential injection vulnerabilities,
    /// and other problems that could affect prompt quality or safety.
    /// </para>
    /// <para><b>For Beginners:</b> Validation catches problems with your prompts before you send them.
    ///
    /// Common issues that validation detects:
    /// - Unclosed variable placeholders: "{text" instead of "{text}"
    /// - Prompts that are too long for the model's context window
    /// - Potential prompt injection attempts in user input
    /// - Missing required sections or unclear instructions
    ///
    /// Example:
    /// <code>
    /// string prompt = "Translate {text from English to Spanish."; // Note: unclosed {
    /// var issues = modelResult.ValidatePrompt(prompt);
    ///
    /// foreach (var issue in issues)
    /// {
    ///     Console.WriteLine($"[{issue.Severity}] {issue.Message}");
    ///     // Output: "[Error] Unclosed variable placeholder at position 10"
    /// }
    ///
    /// if (issues.Any(i => i.Severity == IssueSeverity.Error))
    /// {
    ///     // Don't send the prompt - fix the errors first
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public IReadOnlyList<PromptIssue> ValidatePrompt(string prompt, ValidationOptions? options = null)
    {
        if (PromptAnalyzer == null)
            throw new InvalidOperationException(
                "No prompt analyzer configured. Use ConfigurePromptAnalyzer() in AiModelBuilder.");

        return PromptAnalyzer.ValidatePrompt(prompt, options).ToList();
    }

    /// <summary>
    /// Compresses a prompt to reduce its token count while preserving essential meaning.
    /// </summary>
    /// <param name="prompt">The prompt text to compress.</param>
    /// <param name="options">Optional compression options to control the compression behavior.</param>
    /// <returns>A CompressionResult containing the compressed prompt and compression metrics.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt compressor is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IPromptCompressor to reduce the token count of a prompt
    /// while attempting to preserve its essential meaning and effectiveness. Compression can
    /// help reduce API costs and fit longer content into limited context windows.
    /// </para>
    /// <para><b>For Beginners:</b> Prompt compression makes your prompts shorter to save money and fit limits.
    ///
    /// AI APIs charge per token, and models have maximum context sizes. Compression helps by:
    /// - Removing redundant words and phrases
    /// - Shortening verbose explanations
    /// - Eliminating unnecessary whitespace
    /// - Using more concise phrasing
    ///
    /// Example:
    /// <code>
    /// string longPrompt = @"
    ///     Please take the following text and translate it from the English language
    ///     to the Spanish language. Make sure to preserve the original meaning and
    ///     tone of the text as much as possible. Here is the text: {text}";
    ///
    /// var result = modelResult.CompressPrompt(longPrompt);
    ///
    /// // Result is available in the returned value    // e.g., 50
    /// // Result is available in the returned value // e.g., 20
    /// // Result is available in the returned value
    /// // Result is available in the returned value
    /// // e.g., "Translate English to Spanish, preserving meaning and tone: {text}"
    /// </code>
    ///
    /// Use compression options to control behavior:
    /// <code>
    /// var options = new CompressionOptions
    /// {
    ///     TargetReduction = 0.3,      // Try to reduce by 30%
    ///     PreserveVariables = true,   // Don't remove {placeholders}
    ///     PreserveCodeBlocks = true   // Don't modify code examples
    /// };
    /// var result = modelResult.CompressPrompt(longPrompt, options);
    /// </code>
    /// </para>
    /// </remarks>
    public CompressionResult CompressPrompt(string prompt, CompressionOptions? options = null)
    {
        if (PromptCompressor == null)
            throw new InvalidOperationException(
                "No prompt compressor configured. Use ConfigurePromptCompressor() in AiModelBuilder.");

        return PromptCompressor.CompressWithMetrics(prompt, options ?? CompressionOptions.Default);
    }


    /// <summary>
    /// Evaluates a reasoning benchmark using the configured facade (prompt chain or agent reasoning).
    /// </summary>
    /// <typeparam name="TScore">The numeric score type used by the benchmark (for example, double).</typeparam>
    /// <param name="benchmark">The benchmark to evaluate.</param>
    /// <param name="sampleSize">Optional number of problems to evaluate (null for all).</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>The benchmark evaluation result.</returns>
    /// <param name="chatClient">The chat client used to answer each benchmark problem.</param>
    /// <remarks>
    /// <para>
    /// This method hides the benchmark wiring so users don't have to manually provide a
    /// <c>Func&lt;string, Task&lt;string&gt;&gt;</c>: each benchmark problem is sent to the supplied
    /// <paramref name="chatClient"/> and the model's text reply is scored.
    /// </para>
    /// </remarks>
    public Task<AiDotNet.Reasoning.Benchmarks.Models.BenchmarkResult<TScore>> EvaluateBenchmarkAsync<TScore>(
        IBenchmark<TScore> benchmark,
        IChatClient<T> chatClient,
        int? sampleSize = null,
        CancellationToken cancellationToken = default)
    {
        if (benchmark is null)
        {
            throw new ArgumentNullException(nameof(benchmark));
        }

        Guard.NotNull(chatClient);

        Func<string, Task<string>> evaluateFunction =
            problem => chatClient.GenerateResponseAsync(problem, cancellationToken);

        return benchmark.EvaluateAsync(evaluateFunction, sampleSize, cancellationToken);
    }

    /// <summary>
    /// Selects relevant few-shot examples for a given query or context.
    /// </summary>
    /// <param name="query">The query or context to find relevant examples for.</param>
    /// <param name="maxExamples">The maximum number of examples to return.</param>
    /// <returns>A list of FewShotExample objects most relevant to the query.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no few-shot example selector is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IFewShotExampleSelector to find the most relevant
    /// examples from a pool of available examples. The selection can be based on similarity,
    /// diversity, or other strategies depending on the selector implementation.
    /// </para>
    /// <para><b>For Beginners:</b> Few-shot examples teach the AI what you want by showing examples.
    ///
    /// Instead of just describing what you want, you show the AI examples:
    /// <code>
    /// // Without few-shot: "Translate English to Spanish"
    /// // With few-shot: "Translate English to Spanish. Examples:
    /// //   'Hello' -> 'Hola'
    /// //   'Goodbye' -> 'Adiós'
    /// //   Now translate: 'Good morning'"
    /// </code>
    ///
    /// The challenge is choosing which examples to include. This method automatically
    /// selects the most relevant examples for your specific input.
    ///
    /// Example:
    /// <code>
    /// // You have a pool of 100 translation examples
    /// // For the input "How are you?", select the 3 most relevant
    /// var examples = modelResult.SelectFewShotExamples("How are you?", maxExamples: 3);
    ///
    /// // Build your prompt with the selected examples
    /// var prompt = "Translate English to Spanish. Examples:\n";
    /// foreach (var ex in examples)
    /// {
    ///     prompt += $"  '{ex.Input}' -> '{ex.Output}'\n";
    /// }
    /// prompt += "Now translate: How are you?";
    /// </code>
    ///
    /// Selection strategies include:
    /// - Similarity-based: Choose examples most similar to the query
    /// - Diversity-based: Choose examples covering different cases
    /// - Hybrid: Balance similarity and diversity
    /// </para>
    /// </remarks>
    public IReadOnlyList<FewShotExample> SelectFewShotExamples(string query, int maxExamples = 5)
    {
        if (FewShotExampleSelector == null)
            throw new InvalidOperationException(
                "No few-shot example selector configured. Use ConfigureFewShotExampleSelector() in AiModelBuilder.");

        return FewShotExampleSelector.SelectExamples(query, maxExamples);
    }

    /// <summary>
    /// Optimizes a prompt to improve its effectiveness using an evaluation function.
    /// </summary>
    /// <param name="initialPrompt">The initial prompt to optimize.</param>
    /// <param name="evaluationFunction">A function that scores prompt performance (higher scores are better).</param>
    /// <param name="maxIterations">Maximum number of optimization iterations.</param>
    /// <returns>An optimized IPromptTemplate.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt optimizer is configured.</exception>
    /// <remarks>
    /// <para>
    /// This method uses the configured IPromptOptimizer to iteratively improve a prompt.
    /// The optimizer generates variations, evaluates them using your scoring function,
    /// and selects better-performing candidates over multiple iterations.
    /// </para>
    /// <para><b>For Beginners:</b> Prompt optimization automatically improves your prompts through testing.
    ///
    /// How it works:
    /// 1. Start with your initial prompt
    /// 2. Generate variations (different wordings, structures)
    /// 3. Test each variation using your evaluation function
    /// 4. Keep the best-performing versions
    /// 5. Repeat until maxIterations is reached
    ///
    /// You provide the evaluation function that scores how well a prompt works:
    /// <code>
    /// // Evaluation function that tests accuracy
    /// Func&lt;string, double&gt; evaluate = (prompt) =>
    /// {
    ///     double correctCount = 0;
    ///     foreach (var testCase in testSet)
    ///     {
    ///         var result = model.Generate(prompt + testCase.Input);
    ///         if (result == testCase.ExpectedOutput)
    ///             correctCount++;
    ///     }
    ///     return correctCount / testSet.Count; // Returns accuracy 0.0 to 1.0
    /// };
    ///
    /// var optimized = modelResult.OptimizePrompt(
    ///     "Classify sentiment:",
    ///     evaluate,
    ///     maxIterations: 50);
    ///
    /// // Use the optimized template
    /// string finalPrompt = optimized.Format(new Dictionary&lt;string, string&gt; { ["input"] = text });
    /// </code>
    /// </para>
    /// </remarks>
    public IPromptTemplate OptimizePrompt(string initialPrompt, Func<string, T> evaluationFunction, int maxIterations = 100)
    {
        if (PromptOptimizer == null)
            throw new InvalidOperationException(
                "No prompt optimizer configured. Use ConfigurePromptOptimizer() in AiModelBuilder.");

        return PromptOptimizer.Optimize(initialPrompt, evaluationFunction, maxIterations);
    }

    /// <summary>
    /// Optimizes a prompt asynchronously using an async evaluation function.
    /// </summary>
    /// <param name="initialPrompt">The initial prompt to optimize.</param>
    /// <param name="evaluationFunction">An async function that scores prompt performance (higher scores are better).</param>
    /// <param name="maxIterations">Maximum number of optimization iterations.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task that resolves to an optimized IPromptTemplate.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no prompt optimizer is configured.</exception>
    /// <remarks>
    /// <para>
    /// Async version of OptimizePrompt for when your evaluation function involves
    /// asynchronous operations like API calls or I/O operations.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when your scoring function calls APIs.
    ///
    /// Example with async evaluation:
    /// <code>
    /// // Async evaluation function that calls an API
    /// Func&lt;string, Task&lt;double&gt;&gt; evaluateAsync = async (prompt) =>
    /// {
    ///     var results = await TestWithApiAsync(prompt);
    ///     return CalculateAccuracy(results);
    /// };
    ///
    /// var optimized = await modelResult.OptimizePromptAsync(
    ///     "Classify sentiment:",
    ///     evaluateAsync,
    ///     maxIterations: 50);
    /// </code>
    ///
    /// Benefits:
    /// - Doesn't block your program during optimization
    /// - Can be cancelled if needed
    /// - Handles async API calls efficiently
    /// </para>
    /// </remarks>
    public Task<IPromptTemplate> OptimizePromptAsync(
        string initialPrompt,
        Func<string, Task<T>> evaluationFunction,
        int maxIterations = 100,
        CancellationToken cancellationToken = default)
    {
        if (PromptOptimizer == null)
            throw new InvalidOperationException(
                "No prompt optimizer configured. Use ConfigurePromptOptimizer() in AiModelBuilder.");

        return PromptOptimizer.OptimizeAsync(initialPrompt, evaluationFunction, maxIterations, cancellationToken);
    }

    /// <summary>
    /// Checks whether a prompt template is configured and available for use.
    /// </summary>
    /// <returns>True if a prompt template is configured; otherwise, false.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to check if you can call FormatPrompt().
    ///
    /// Example:
    /// <code>
    /// if (modelResult.HasPromptTemplate)
    /// {
    ///     var prompt = modelResult.FormatPrompt(variables);
    /// }
    /// else
    /// {
    ///     // Use a default prompt or throw an error
    /// }
    /// </code>
    /// </para>
    /// </remarks>
    public bool HasPromptTemplate => PromptTemplate != null;

    /// <summary>
    /// Checks whether a prompt analyzer is configured and available for use.
    /// </summary>
    /// <returns>True if a prompt analyzer is configured; otherwise, false.</returns>
    public bool HasPromptAnalyzer => PromptAnalyzer != null;

    /// <summary>
    /// Checks whether a prompt compressor is configured and available for use.
    /// </summary>
    /// <returns>True if a prompt compressor is configured; otherwise, false.</returns>
    public bool HasPromptCompressor => PromptCompressor != null;


    /// <summary>
    /// Checks whether a few-shot example selector is configured and available for use.
    /// </summary>
    /// <returns>True if a few-shot example selector is configured; otherwise, false.</returns>
    public bool HasFewShotExampleSelector => FewShotExampleSelector != null;

    /// <summary>
    /// Checks whether a prompt optimizer is configured and available for use.
    /// </summary>
    /// <returns>True if a prompt optimizer is configured; otherwise, false.</returns>
    public bool HasPromptOptimizer => PromptOptimizer != null;

    #endregion

    /// <summary>
    /// Tokenizes text using the configured tokenizer.
    /// </summary>
    /// <param name="text">The text to tokenize.</param>
    /// <returns>The tokenization result containing token IDs, attention mask, etc.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no tokenizer is configured.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method converts your text into the format the model needs.
    ///
    /// Example:
    /// <code>
    /// var result = modelResult.Tokenize("Hello, how are you?");
    /// // result.TokenIds contains [101, 7592, 1010, 2129, 2024, 2017, 1029, 102]
    /// // result.AttentionMask contains [1, 1, 1, 1, 1, 1, 1, 1]
    /// </code>
    /// </para>
    /// </remarks>
    public TokenizationResult Tokenize(string text)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Tokenizer == null)
            throw new InvalidOperationException("No tokenizer configured. Use ConfigureTokenizer() in AiModelBuilder.");

        var options = TokenizationConfig?.ToEncodingOptions();
        return Tokenizer.Encode(text, options);
    }

    /// <summary>
    /// Tokenizes multiple texts in a batch.
    /// </summary>
    /// <param name="texts">The texts to tokenize.</param>
    /// <returns>A list of tokenization results.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no tokenizer is configured.</exception>
    public List<TokenizationResult> TokenizeBatch(List<string> texts)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Tokenizer == null)
            throw new InvalidOperationException("No tokenizer configured. Use ConfigureTokenizer() in AiModelBuilder.");

        var options = TokenizationConfig?.ToEncodingOptions();
        return Tokenizer.EncodeBatch(texts, options);
    }

    /// <summary>
    /// Decodes token IDs back into text.
    /// </summary>
    /// <param name="tokenIds">The token IDs to decode.</param>
    /// <param name="skipSpecialTokens">Whether to skip special tokens in the output.</param>
    /// <returns>The decoded text.</returns>
    /// <exception cref="InvalidOperationException">Thrown when no tokenizer is configured.</exception>
    public string Detokenize(List<int> tokenIds, bool skipSpecialTokens = true)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Tokenizer == null)
            throw new InvalidOperationException("No tokenizer configured. Use ConfigureTokenizer() in AiModelBuilder.");

        return Tokenizer.Decode(tokenIds, skipSpecialTokens);
    }

    /// <summary>
    /// Gets whether a tokenizer is configured for this model.
    /// </summary>
    public bool HasTokenizer => Tokenizer != null;

    /// <summary>
    /// Saves the prediction model result's current state to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the model state to.</param>
    /// <remarks>
    /// <para>
    /// This method serializes the entire AiModelResult, including the underlying model,
    /// optimization results, normalization information, and metadata. It uses the existing
    /// Serialize method and writes the data to the provided stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a snapshot of your complete trained model package.
    ///
    /// When you call SaveState:
    /// - The trained model and all its parameters are written to the stream
    /// - Training results and metrics are saved
    /// - Normalization settings are preserved
    /// - All metadata is included
    ///
    /// This is particularly useful for:
    /// - Checkpointing during long optimization runs
    /// - Saving the best model found during training
    /// - Knowledge distillation workflows
    /// - Creating model backups before deployment
    ///
    /// You can later use LoadState to restore the complete model package.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error writing to the stream.</exception>
    public virtual void SaveState(Stream stream)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            var data = this.Serialize();
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to save prediction model result state to stream: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while saving prediction model result state: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the prediction model result's state from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the model state from.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes a complete AiModelResult that was previously saved with SaveState,
    /// restoring the model, optimization results, normalization information, and all metadata.
    /// It uses the existing Deserialize method after reading data from the stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like loading a saved snapshot of your complete trained model package.
    ///
    /// When you call LoadState:
    /// - The trained model and all its parameters are read from the stream
    /// - Training results and metrics are restored
    /// - Normalization settings are reapplied
    /// - All metadata is recovered
    ///
    /// After loading, the model package can:
    /// - Make predictions using the restored model
    /// - Access training history and metrics
    /// - Apply the same normalization as during training
    /// - Be deployed to production
    ///
    /// This is essential for:
    /// - Resuming interrupted optimization
    /// - Loading the best model after training
    /// - Deploying trained models to production
    /// - Knowledge distillation workflows
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error reading from the stream.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the stream contains invalid or incompatible data.</exception>
    public virtual void LoadState(Stream stream)
    {
        using var modelEngineScope = EnterModelEngine(training: true);
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            var data = ms.ToArray();

            if (data.Length == 0)
                throw new InvalidOperationException("Stream contains no data.");

            this.Deserialize(data);
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to read prediction model result state from stream: {ex.Message}", ex);
        }
        catch (InvalidOperationException)
        {
            // Re-throw InvalidOperationException from Deserialize
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize prediction model result state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Exports the model to ONNX format for cross-platform deployment.
    /// </summary>
    /// <param name="outputPath">The file path where the ONNX model will be saved.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX (Open Neural Network Exchange) is a universal format for AI models
    /// that works across different frameworks and platforms. Use this for:
    /// - Cross-platform deployment (Windows, Linux, macOS)
    /// - Cloud deployment
    /// - General-purpose production serving
    ///
    /// The exported model will use the export configuration specified during model building,
    /// or sensible defaults if no configuration was provided.
    ///
    /// Example:
    /// <code>
    /// var model = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureExport(new ExportConfig { TargetPlatform = TargetPlatform.CPU })
    ///     .BuildAsync();
    /// model.ExportToOnnx("model.onnx");
    /// </code>
    /// </para>
    /// </remarks>
    public void ExportToOnnx(string outputPath)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
            throw new InvalidOperationException("Cannot export: Model is null");

        var exportConfig = DeploymentConfiguration?.Export ?? new ExportConfig();

        var onnxConfig = new ExportConfiguration
        {
            ModelName = exportConfig.ModelName,
            ModelVersion = exportConfig.ModelVersion,
            ModelDescription = exportConfig.ModelDescription,
            IncludeMetadata = exportConfig.IncludeMetadata,
            TargetPlatform = exportConfig.TargetPlatform,
            OptimizeModel = exportConfig.OptimizeModel,
            BatchSize = exportConfig.BatchSize,
            ModelCard = exportConfig.IncludeMetadata
                ? AiDotNet.Helpers.ModelFileMetadata.FromExportConfig(exportConfig, typeof(T))
                : null
        };

        onnxConfig.SelectedFeatureIndices = ModelLevelExportFeatureSelection();

        var exporter = new OnnxModelExporter<T, TInput, TOutput>();
        exporter.Export(Model, outputPath, onnxConfig);
    }

    /// <summary>
    /// For a model that writes its own ONNX operators (the classical regressors), the columns of the caller's input
    /// it reads; <c>null</c> for any other model or when it reads the input as given.
    /// </summary>
    /// <exception cref="AiDotNet.Onnx.OnnxExportUnsupportedException">
    /// The result transforms inputs or predictions around the model. The exported graph holds the model alone, so it
    /// would load and predict something other than <see cref="Predict(TInput)"/> does.
    /// </exception>
    internal IReadOnlyList<int>? ModelLevelExportFeatureSelection()
    {
        if (Model is not AiDotNet.Onnx.IOnnxExportableModel)
        {
            return null;
        }

        if (HasPredictionTransforms)
        {
            throw new AiDotNet.Onnx.OnnxExportUnsupportedException(
                Model.GetType().Name,
                "This result applies a preprocessing, target or postprocessing pipeline around the model, and those have " +
                "no ONNX form yet: the exported graph would not reproduce Predict. Export a model built without them, or " +
                "apply the same transforms where the exported model is used.");
        }

        return OptimizationResult?.SelectedFeatureIndices;
    }

    /// <summary>
    /// Whether <see cref="Predict(TInput)"/> transforms inputs or predictions around the model's own prediction.
    /// </summary>
    internal bool HasPredictionTransforms =>
        PreprocessingInfo?.IsFitted == true
        || PreprocessingInfo?.IsTargetFitted == true
        || (PostprocessingPipeline is not null && PostprocessingPipeline.Count > 0)
        // A custom safety filter, or the default one with a content classifier, can rewrite a finite input row or
        // a prediction. The default numeric filter passes finite values through unchanged, so it stays exportable.
        || (SafetyFilter is not null && SafetyFilter is not SafetyFilter<T> { HasContentClassifier: false });

    /// <summary>
    /// Whether <see cref="ExportToTFLite"/> can export this result's model, without attempting the export.
    /// </summary>
    /// <returns><c>true</c> when the model is fitted and everything it uses can be exported.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this to decide whether to offer an export, instead of calling the export and
    /// catching the error. The TensorFlow Lite export packages the model's ONNX form, so a model exports to one
    /// exactly when it exports to the other.</para>
    /// </remarks>
    public bool CanExportToTFLite()
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
        {
            return false;
        }

        if (Model is AiDotNet.Onnx.IOnnxExportableModel && HasPredictionTransforms)
        {
            return false;
        }

        return new OnnxModelExporter<T, TInput, TOutput>().CanExport(Model);
    }

    /// <summary>
    /// Exports the model to TensorRT format for high-performance inference on NVIDIA GPUs.
    /// </summary>
    /// <param name="outputPath">The file path where the TensorRT model will be saved.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> TensorRT is NVIDIA's high-performance inference engine.
    /// Use this when:
    /// - Deploying to servers with NVIDIA GPUs
    /// - Maximum inference speed is required
    /// - You need GPU-optimized inference
    ///
    /// TensorRT provides 2-4x faster inference than ONNX on NVIDIA hardware.
    /// Requires NVIDIA GPU to run.
    ///
    /// Example:
    /// <code>
    /// var model = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureExport(new ExportConfig { TargetPlatform = TargetPlatform.TensorRT, Quantization = QuantizationMode.Float16 })
    ///     .BuildAsync();
    /// model.ExportToTensorRT("model.trt");
    /// </code>
    /// </para>
    /// </remarks>
    public void ExportToTensorRT(string outputPath)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
            throw new InvalidOperationException("Cannot export: Model is null");

        var exportConfig = DeploymentConfiguration?.Export ?? new ExportConfig { TargetPlatform = TargetPlatform.TensorRT };

        var tensorRTConfig = new TensorRTConfiguration
        {
            MaxBatchSize = exportConfig.BatchSize,
            Precision = exportConfig.Quantization switch
            {
                QuantizationMode.Float16 => TensorRTPrecision.FP16,
                QuantizationMode.Int8 => TensorRTPrecision.INT8,
                _ => TensorRTPrecision.FP32
            }
        };

        var converter = new TensorRTConverter<T, TInput, TOutput>();
        converter.ConvertToTensorRT(Model, outputPath, tensorRTConfig);
    }

    /// <summary>
    /// Exports the model to CoreML format for deployment on Apple devices (iOS, macOS).
    /// </summary>
    /// <param name="outputPath">The file path where the CoreML model will be saved.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> CoreML is Apple's machine learning framework.
    /// Use this when deploying to:
    /// - iPhone/iPad apps
    /// - macOS applications
    /// - Apple Watch apps
    ///
    /// CoreML models are optimized for Apple Silicon and Neural Engine,
    /// providing excellent performance on Apple devices.
    ///
    /// Example:
    /// <code>
    /// var model = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureExport(new ExportConfig { TargetPlatform = TargetPlatform.CoreML, Quantization = QuantizationMode.Float16 })
    ///     .BuildAsync();
    /// model.ExportToCoreML("model.mlmodel");
    /// </code>
    /// </para>
    /// </remarks>
    public void ExportToCoreML(string outputPath)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
            throw new InvalidOperationException("Cannot export: Model is null");

        var exportConfig = DeploymentConfiguration?.Export ?? new ExportConfig { TargetPlatform = TargetPlatform.CoreML };

        var coreMLConfig = new ExportConfiguration
        {
            ModelName = exportConfig.ModelName,
            TargetPlatform = exportConfig.TargetPlatform,
            OptimizeModel = exportConfig.OptimizeModel,
            BatchSize = exportConfig.BatchSize
        };

        var exporter = new CoreMLExporter<T, TInput, TOutput>();
        exporter.Export(Model, outputPath, coreMLConfig);
    }

    /// <summary>
    /// Exports the model to TensorFlow Lite format for mobile and edge deployment.
    /// </summary>
    /// <param name="outputPath">The file path where the TFLite model will be saved.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> TensorFlow Lite is designed for mobile and edge devices.
    /// Use this when deploying to:
    /// - Android apps
    /// - Raspberry Pi and edge devices
    /// - Embedded systems
    /// - IoT devices
    ///
    /// TFLite models are highly optimized for size and speed on resource-constrained devices.
    ///
    /// Example:
    /// <code>
    /// var model = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureExport(new ExportConfig { TargetPlatform = TargetPlatform.TFLite, Quantization = QuantizationMode.Int8 })
    ///     .BuildAsync();
    /// model.ExportToTFLite("model.tflite");
    /// </code>
    /// </para>
    /// </remarks>
    public void ExportToTFLite(string outputPath)
    {
        using var modelEngineScope = EnterModelEngine();
        if (Model == null)
            throw new InvalidOperationException("Cannot export: Model is null");

        var exportConfig = DeploymentConfiguration?.Export ?? new ExportConfig { TargetPlatform = TargetPlatform.TFLite };

        var tfliteConfig = new ExportConfiguration
        {
            ModelName = exportConfig.ModelName,
            ModelVersion = exportConfig.ModelVersion,
            ModelDescription = exportConfig.IncludeMetadata ? exportConfig.ModelDescription : null,
            IncludeMetadata = exportConfig.IncludeMetadata,
            TargetPlatform = exportConfig.TargetPlatform,
            OptimizeModel = exportConfig.OptimizeModel,
            BatchSize = exportConfig.BatchSize,
            ModelCard = exportConfig.IncludeMetadata
                ? AiDotNet.Helpers.ModelFileMetadata.FromExportConfig(exportConfig, typeof(T))
                : null
        };

        tfliteConfig.SelectedFeatureIndices = ModelLevelExportFeatureSelection();

        var exporter = new TFLiteExporter<T, TInput, TOutput>();
        exporter.Export(Model, outputPath, tfliteConfig);
    }

    /// <summary>
    /// Creates a deployment runtime for production features like versioning, A/B testing, caching, and telemetry.
    /// </summary>
    /// <param name="modelPath">The path to the exported ONNX model file.</param>
    /// <param name="modelName">The name of the model (e.g., "HousePricePredictor").</param>
    /// <param name="version">The version identifier (e.g., "1.0.0").</param>
    /// <returns>A deployment runtime instance.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The deployment runtime provides production features:
    /// - **Model Versioning**: Manage multiple model versions and roll back if needed
    /// - **A/B Testing**: Split traffic between different model versions
    /// - **Telemetry**: Track latency, throughput, errors, and metrics
    /// - **Caching**: Keep frequently-used models in memory for faster inference
    ///
    /// Before using this, you must first export your model to ONNX format.
    ///
    /// Example:
    /// <code>
    /// // Export model to ONNX
    /// model.ExportToOnnx("model.onnx");
    ///
    /// // Create runtime with deployed model
    /// var runtime = model.CreateDeploymentRuntime("model.onnx", "MyModel", "1.0.0");
    ///
    /// // Use runtime for inference with production features
    /// var prediction = await runtime.InferAsync("MyModel", "1.0.0", inputData);
    /// var stats = runtime.GetModelStatistics("MyModel");
    /// </code>
    /// </para>
    /// </remarks>
    public DeploymentRuntime<T> CreateDeploymentRuntime(string modelPath, string modelName, string version)
    {
        var runtimeConfig = new RuntimeConfiguration
        {
            EnableCaching = DeploymentConfiguration?.Caching?.Enabled ?? true,
            EnableTelemetry = DeploymentConfiguration?.Telemetry?.Enabled ?? true,
            EnableGpuAcceleration = DeploymentConfiguration?.Export?.TargetPlatform == TargetPlatform.GPU
                                    || DeploymentConfiguration?.Export?.TargetPlatform == TargetPlatform.TensorRT
        };

        var runtime = new DeploymentRuntime<T>(runtimeConfig);
        runtime.RegisterModel(modelName, version, modelPath);

        return runtime;
    }

    #region Reasoning Methods

    /// <summary>
    /// Solves a problem using advanced reasoning strategies like Chain-of-Thought, Tree-of-Thoughts, or Self-Consistency.
    /// </summary>
    /// <param name="problem">The problem or question to solve.</param>
    /// <param name="chatClient">The chat client (language model) the reasoner sends its prompts to.</param>
    /// <param name="mode">The reasoning mode to use (default: Auto selects based on problem complexity).</param>
    /// <param name="config">Optional reasoning configuration (uses pre-configured settings if null).</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A complete reasoning result with answer, steps, and metrics.</returns>
    /// <exception cref="InvalidOperationException">Thrown when agent configuration is not set up.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method uses advanced AI reasoning to solve problems step by step,
    /// just like how a human would "show their work" on a complex problem.
    ///
    /// **What it does:**
    /// - Breaks down the problem into logical steps
    /// - Can explore multiple solution paths (Tree-of-Thoughts)
    /// - Can verify answers with multiple attempts (Self-Consistency)
    /// - Returns detailed reasoning chain for transparency
    ///
    /// **Reasoning modes:**
    /// - Auto: Automatically selects the best strategy
    /// - ChainOfThought: Step-by-step linear reasoning
    /// - TreeOfThoughts: Explores multiple paths, backtracks if needed
    /// - SelfConsistency: Solves multiple times, uses majority voting
    ///
    /// **Example:**
    /// <code>
    /// var result = await modelResult.ReasonAsync(
    ///     "If a train travels 60 mph for 2.5 hours, how far does it go?",
    ///     chatClient,
    ///     ReasoningMode.ChainOfThought
    /// );
    /// // Result is available in the returned value  // "150 miles"
    /// // Result is available in the returned value  // Shows step-by-step work
    /// </code>
    ///
    /// **Requirements:**
    /// - Agent configuration must be set (ConfigureAgentAssistance during building)
    /// - API key for LLM provider (OpenAI, Anthropic, etc.)
    /// </para>
    /// </remarks>
    public async Task<ReasoningResult<T>> ReasonAsync(
        string problem,
        IChatClient<T> chatClient,
        ReasoningMode mode = ReasoningMode.Auto,
        ReasoningConfig? config = null,
        CancellationToken cancellationToken = default)
    {
        using var modelEngineScope = EnterModelEngine();
        Guard.NotNull(chatClient);

        // Use stored config if none provided
        var effectiveConfig = config ?? ReasoningConfig ?? new ReasoningConfig();

        // Create internal Reasoner and delegate
        var reasoner = new Reasoner<T>(chatClient);
        return await reasoner.SolveAsync(problem, mode, effectiveConfig, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Quickly solves a problem with minimal reasoning overhead for fast answers.
    /// </summary>
    /// <param name="problem">The problem or question to solve.</param>
    /// <param name="chatClient">The chat client (language model) the reasoner sends its prompts to.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>The final answer as a string.</returns>
    /// <exception cref="InvalidOperationException">Thrown when agent configuration is not set up.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this for simple problems where you need a fast answer
    /// without detailed reasoning steps. It's optimized for speed over thoroughness.
    ///
    /// **When to use:**
    /// - Simple math problems
    /// - Quick factual questions
    /// - When speed matters more than detailed explanation
    ///
    /// **Example:**
    /// <code>
    /// string answer = await modelResult.QuickReasonAsync("What is 15% of 240?", chatClient);
    /// // Result is available in the returned value  // "36"
    /// </code>
    /// </para>
    /// </remarks>
    public async Task<string> QuickReasonAsync(
        string problem,
        IChatClient<T> chatClient,
        CancellationToken cancellationToken = default)
    {
        using var modelEngineScope = EnterModelEngine();
        Guard.NotNull(chatClient);
        var reasoner = new Reasoner<T>(chatClient);
        return await reasoner.QuickSolveAsync(problem, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Performs deep, thorough reasoning on a complex problem using extensive exploration and verification.
    /// </summary>
    /// <param name="problem">The complex problem to analyze.</param>
    /// <param name="chatClient">The chat client (language model) the reasoner sends its prompts to.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A comprehensive reasoning result with extensive exploration.</returns>
    /// <exception cref="InvalidOperationException">Thrown when agent configuration is not set up.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this for complex problems that need careful analysis.
    /// It explores multiple approaches, verifies reasoning, and provides high-confidence answers.
    ///
    /// **What it does:**
    /// - Uses Tree-of-Thoughts to explore multiple solution paths
    /// - Applies verification at each step
    /// - Uses self-refinement to improve answers
    /// - Takes longer but produces more reliable results
    ///
    /// **When to use:**
    /// - Complex multi-step problems
    /// - Important decisions requiring high confidence
    /// - Problems with multiple valid approaches
    /// - When you need to understand all possibilities
    ///
    /// **Example:**
    /// <code>
    /// var result = await modelResult.DeepReasonAsync(
    ///     "Design an algorithm to find the shortest path in a weighted graph",
    ///     chatClient
    /// );
    /// // Result includes multiple explored approaches and verification
    /// </code>
    /// </para>
    /// </remarks>
    public async Task<ReasoningResult<T>> DeepReasonAsync(
        string problem,
        IChatClient<T> chatClient,
        CancellationToken cancellationToken = default)
    {
        using var modelEngineScope = EnterModelEngine();
        Guard.NotNull(chatClient);
        var reasoner = new Reasoner<T>(chatClient);
        return await reasoner.DeepSolveAsync(problem, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>
    /// Solves a problem multiple times using different approaches and returns the consensus answer.
    /// </summary>
    /// <param name="problem">The problem to solve.</param>
    /// <param name="chatClient">The chat client (language model) the reasoner sends its prompts to.</param>
    /// <param name="numAttempts">Number of independent solving attempts (default: 5).</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>The consensus result with voting statistics.</returns>
    /// <exception cref="InvalidOperationException">Thrown when agent configuration is not set up.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method solves the same problem multiple times independently
    /// and picks the most common answer. It's like asking 5 experts and going with the majority.
    ///
    /// **How it works:**
    /// - Solves the problem N times independently
    /// - Each attempt may use slightly different reasoning
    /// - Uses majority voting to pick the final answer
    /// - Reports confidence based on agreement level
    ///
    /// **When to use:**
    /// - Math problems where errors are common
    /// - When you need high confidence in the answer
    /// - Problems where reasoning paths can vary
    ///
    /// **Example:**
    /// <code>
    /// var result = await modelResult.ReasonWithConsensusAsync(
    ///     "What is the derivative of x^3?",
    ///     chatClient,
    ///     numAttempts: 5
    /// );
    /// // If 4 out of 5 attempts say "3x^2", that's the answer
    /// // Result is available in the returned value
    /// </code>
    /// </para>
    /// </remarks>
    public async Task<ReasoningResult<T>> ReasonWithConsensusAsync(
        string problem,
        IChatClient<T> chatClient,
        int numAttempts = 5,
        CancellationToken cancellationToken = default)
    {
        using var modelEngineScope = EnterModelEngine();
        Guard.NotNull(chatClient);
        var reasoner = new Reasoner<T>(chatClient);
        return await reasoner.SolveWithConsensusAsync(problem, numAttempts, cancellationToken).ConfigureAwait(false);
    }

    #endregion

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    /// <remarks>
    /// Forwards Dispose to the underlying <see cref="Model"/> when
    /// it implements IDisposable. AiModelResult itself is a result-
    /// container with no additional disposable state.
    /// </remarks>
    public void Dispose()
    {
        // A repeated call must not re-enter a derived Dispose(bool) override: overrides do their
        // own teardown before calling base, so only this entry point can keep that teardown to one run.
        if (_disposed) return;
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Disposes the contained model and every model copy this result made for itself. Override + call base for
    /// additional cleanup.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Besides <see cref="Model"/>, a result can hold model instances nobody else references: the clone that
    /// stateless inference optimizations rewrite (<see cref="_inferenceOptimizedNeuralModel"/>), the extra
    /// members of a deep ensemble, and -- on the meta-learning path, where <see cref="Model"/> is the
    /// meta-learner's base model -- the optimizer's separate <see cref="OptimizationResult"/> best solution.
    /// Each is released exactly once, even when it is reachable along several of these paths; an instance that
    /// is <see cref="Model"/> itself is released only as <see cref="Model"/>.
    /// </para>
    /// <para>
    /// The copies are released before <see cref="Model"/>. A copy-on-write clone shares the source's weight
    /// storage, and only the source holds the pooled array behind it; releasing the source first would hand
    /// that storage back to the pool while the copy could still read it.
    /// </para>
    /// <para>
    /// Every resource is released even if one of them throws. A single failure is then rethrown unchanged
    /// (same type and stack, as when only <see cref="Model"/> was disposed here); two or more are reported
    /// together in one <see cref="AggregateException"/>.
    /// </para>
    /// </remarks>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing)
        {
            var owned = new List<object?>();
            if (_ownsInferenceOptimizedNeuralModel && !ReferenceEquals(_inferenceOptimizedNeuralModel, Model))
            {
                owned.Add(_inferenceOptimizedNeuralModel);
            }

            if (_deepEnsembleModels is not null)
            {
                foreach (var member in _deepEnsembleModels.Where(member => !ReferenceEquals(member.Model, Model)))
                {
                    owned.Add(member.Model);
                }
            }

            // On the standard path BestSolution IS Model. On the meta-learning path Model is the meta-learner's
            // BaseModel and BestSolution is a separate instance that only this result holds (OptimizationResult is
            // never shared: WithParameters/DeepCopy deep-copy it and replace BestSolution). The once-only guard in
            // DisposeAll keeps it to one release if it is also an ensemble member.
            var bestSolution = OptimizationResult?.BestSolution;
            if (bestSolution is not null && !ReferenceEquals(bestSolution, Model))
            {
                owned.Add(bestSolution);
            }

            owned.Add(Model);

            _inferenceOptimizedNeuralModel = null;
            _ownsInferenceOptimizedNeuralModel = false;
            _disposed = true;
            using (var engine = System.Threading.Interlocked.Exchange(ref _modelEngine, null))
            using (engine?.Enter())
            {
                // Before the models: its plans read their parameters.
                lock (_compiledPredictorGate)
                {
                    owned.Insert(0, _compiledPredictor);
                    _compiledPredictor = null;
                    _loadedProgram?.ClearTargets();
                    _loadedProgram = null;
                }
                AiDotNet.Helpers.DisposeOnceGuard.DisposeAll(owned, nameof(AiModelResult<T, TInput, TOutput>));
            }
            return;
        }
        _disposed = true;
    }

    /// <summary>
    /// Releases the stateless inference-optimized copy when this result made it, then forgets it.
    /// </summary>
    /// <summary>
    /// Called after this result changed its model's weights (Adapt, FineTune, ApplyGradients).
    /// </summary>
    /// <remarks>
    /// The compiled predictor follows the network it serves on its own (it rebinds when parameter tensors are
    /// replaced). The stateless inference-optimized network is a separate COPY made from the weights at its first
    /// prediction, so after the model trains it, and the compiled predictor built over it, would keep answering with
    /// the old weights. Both are dropped here and rebuilt from the current weights on the next prediction, exactly as
    /// a load resets them.
    /// </remarks>
    private void ReleaseInferenceCopyAfterWeightChange()
    {
        lock (_compiledPredictorGate)
        {
            lock (_inferenceOptimizationLock)
            {
                if (_inferenceOptimizedNeuralModel is null || ReferenceEquals(_inferenceOptimizedNeuralModel, Model)) return;
                _compiledPredictor?.Dispose();
                _compiledPredictor = null;
                _inferenceOptimizer = null;
                ReleaseInferenceOptimizedModel();
                _inferenceOptimizationsInitialized = false;
            }
        }
    }

    private void ReleaseInferenceOptimizedModel()
    {
        var copy = _inferenceOptimizedNeuralModel;
        bool owned = _ownsInferenceOptimizedNeuralModel;
        _inferenceOptimizedNeuralModel = null;
        _ownsInferenceOptimizedNeuralModel = false;
        if (owned && copy is not null && !ReferenceEquals(copy, Model))
        {
            AiDotNet.Helpers.DisposeOnceGuard.TryDispose(copy);
        }
    }

}
