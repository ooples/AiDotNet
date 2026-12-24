using AiDotNet.Data.Loaders;
using AiDotNet.Augmentation;
using AiDotNet.AutoML.NAS;
using AiDotNet.RetrievalAugmentedGeneration.Graph.Communities;
using AiDotNet.RetrievalAugmentedGeneration.Graph.Embeddings;
using AiDotNet.AutoML.Policies;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Postprocessing;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Configuration;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;
namespace AiDotNet;

/// <summary>
/// Configuration (Configure* fluent methods) partial of <see cref="AiModelBuilder{T, TInput, TOutput}"/>. Split out of the
/// 9.5k-LoC main file (audit-2026-05 finding #12) for reviewability; no behaviour change.
/// </summary>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Configures a preprocessing pipeline using a builder action.
    /// </summary>
    /// <param name="pipelineBuilder">An action that configures the preprocessing pipeline.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// The new preprocessing pipeline replaces the legacy normalizer system with a more flexible,
    /// composable approach supporting scalers, encoders, imputers, and feature generators.
    /// </para>
    /// <para><b>For Beginners:</b> This lets you chain multiple preprocessing steps together:
    /// <code>
    /// builder.ConfigurePreprocessing(pipeline => pipeline
    ///     .Add(new SimpleImputer&lt;double&gt;(ImputationStrategy.Mean))
    ///     .Add(new StandardScaler&lt;double&gt;())
    ///     .Add(new PolynomialFeatures&lt;double&gt;(degree: 2)));
    /// </code>
    /// The pipeline will apply these transformations in order during training,
    /// and remember them for predictions on new data.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(
        Action<PreprocessingPipeline<T, TInput, TInput>>? pipelineBuilder = null)
    {
        _dataPipeline.ConfigurePreprocessing(pipelineBuilder);
        _preprocessingPipeline = _dataPipeline.PreprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures a single preprocessing transformer.
    /// </summary>
    /// <param name="transformer">The transformer to use for preprocessing.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// Use this overload when you only need a single transformer. For multiple transformers,
    /// use the overload that takes an Action to build a pipeline.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simple way to add just one preprocessing step:
    /// <code>
    /// builder.ConfigurePreprocessing(new StandardScaler&lt;double&gt;());
    /// </code>
    /// If you need multiple steps, use the pipeline builder overload instead.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(
        IDataTransformer<T, TInput, TInput>? transformer = null)
    {
        _dataPipeline.ConfigurePreprocessing(transformer);
        _preprocessingPipeline = _dataPipeline.PreprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures a pre-built preprocessing pipeline.
    /// </summary>
    /// <param name="pipeline">The preprocessing pipeline to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// Use this overload when you have a pre-configured pipeline that you want to reuse
    /// across multiple model builders.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when you've already created a pipeline elsewhere:
    /// <code>
    /// var myPipeline = new PreprocessingPipeline&lt;double, Matrix&lt;double&gt;, Matrix&lt;double&gt;&gt;()
    ///     .Add(new StandardScaler&lt;double&gt;());
    ///
    /// builder.ConfigurePreprocessing(myPipeline);
    /// </code>
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(
        PreprocessingPipeline<T, TInput, TInput>? pipeline = null)
    {
        _dataPipeline.ConfigurePreprocessing(pipeline);
        _preprocessingPipeline = _dataPipeline.PreprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures the output postprocessing pipeline for the model using a fluent builder.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The postprocessing pipeline transforms model outputs into the desired format.
    /// This includes operations like applying softmax, decoding labels, filtering results,
    /// and formatting outputs for specific use cases.
    /// </para>
    /// <para><b>For Beginners:</b> This lets you chain multiple postprocessing steps together:
    /// <code>
    /// builder.ConfigurePostprocessing(pipeline => pipeline
    ///     .Add(new SoftmaxTransformer&lt;double&gt;())
    ///     .Add(new LabelDecoder&lt;double&gt;(labels)));
    /// </code>
    /// The pipeline will apply these transformations in order to model outputs,
    /// and can reverse them if needed.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(
        Action<PostprocessingPipeline<T, TOutput, TOutput>>? pipelineBuilder = null)
    {
        _dataPipeline.ConfigurePostprocessing(pipelineBuilder);
        _postprocessingPipeline = _dataPipeline.PostprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures the output postprocessing using a single transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this overload when you only need a single postprocessing transformer.
    /// For multiple transformers, use the overload that takes an Action to build a pipeline.
    /// </para>
    /// <para><b>For Beginners:</b> This is a simple way to add just one postprocessing step:
    /// <code>
    /// builder.ConfigurePostprocessing(new SoftmaxTransformer&lt;double&gt;());
    /// </code>
    /// If you need multiple steps, use the pipeline builder overload instead.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(
        IDataTransformer<T, TOutput, TOutput>? transformer = null)
    {
        _dataPipeline.ConfigurePostprocessing(transformer);
        _postprocessingPipeline = _dataPipeline.PostprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures the output postprocessing using an existing pipeline.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this overload when you have a pre-configured PostprocessingPipeline instance.
    /// If null is passed, an empty postprocessing pipeline will be created.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when you've already created a pipeline elsewhere:
    /// <code>
    /// var myPipeline = new PostprocessingPipeline&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .Add(new SoftmaxTransformer&lt;double&gt;());
    ///
    /// builder.ConfigurePostprocessing(myPipeline);
    /// </code>
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(
        PostprocessingPipeline<T, TOutput, TOutput>? pipeline = null)
    {
        _dataPipeline.ConfigurePostprocessing(pipeline);
        _postprocessingPipeline = _dataPipeline.PostprocessingPipeline;
        return this;
    }

    /// <summary>
    /// Configures an explicit <see cref="ITokenizer"/> and optional <see cref="TokenizationConfig"/>
    /// for text tokenization, detokenization, causal text generation, and language-model benchmarks.
    /// </summary>
    /// <param name="tokenizer">The tokenizer instance to attach to the built model result.</param>
    /// <param name="config">Optional encoding configuration.</param>
    /// <returns>This builder instance for method chaining.</returns>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer(
        ITokenizer tokenizer,
        TokenizationConfig? config = null)
    {
        Guard.NotNull(tokenizer);
        _tokenizer = tokenizer;
        _tokenizationConfig = config;
        return this;
    }

    /// <summary>
    /// Configures tokenization options and optionally loads a pretrained Hugging Face or local tokenizer
    /// via <see cref="TokenizationConfig.PretrainedModelOrPath"/>.
    /// </summary>
    /// <param name="config">Tokenization configuration; when null, industry-standard defaults are used.</param>
    /// <returns>This builder instance for method chaining.</returns>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer(
        TokenizationConfig? config)
    {
        _tokenizationConfig = config ?? new TokenizationConfig();
        if (!string.IsNullOrWhiteSpace(_tokenizationConfig.PretrainedModelOrPath))
        {
            string locator = _tokenizationConfig.PretrainedModelOrPath!;
            _tokenizer = File.Exists(locator)
                ? HuggingFaceTokenizerLoader.LoadFromTokenizerJson(locator)
                : AutoTokenizer.FromPretrained(locator, _tokenizationConfig.CacheDirectory);
        }

        return this;
    }

    /// <summary>
    /// Configures tokenization with industry-standard default options.
    /// </summary>
    /// <returns>This builder instance for method chaining.</returns>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer()
        => ConfigureTokenizer((TokenizationConfig?)null);

    /// <summary>
    /// Caps the number of training rows that the post-train pipeline-fit
    /// step feeds into <c>bestSolution.Predict(...)</c>. Default (when not
    /// called) is no cap — the full <c>XTrain</c> tensor goes through one
    /// extra forward pass solely to materialise predictions for the
    /// pipeline's <c>Fit</c>. For users with large training sets and
    /// postprocessing transformers that stabilise on a subsample
    /// (StandardScaler, MinMaxScaler, label encoders), capping here cuts
    /// the doubled Build-time inference cost (review #1368 C7HAu).
    /// </summary>
    /// <param name="maxRows">Maximum number of leading training rows to
    /// feed into Predict for fit. Pass a non-positive value to clear the
    /// cap (revert to full-set fit).</param>
    // NOTE: deliberately not named `ConfigurePostprocessingFitMaxRows` —
    // the YAML source-generator scans `Configure*` methods and would
    // misrender a primitive `int?` parameter as a POCO YAML section. This
    // is an opt-in perf knob, not a configuration surface that belongs in
    // a YAML model recipe.
    public AiModelBuilder<T, TInput, TOutput> SetPostprocessingFitMaxRows(int? maxRows)
    {
        _dataPipeline.SetPostprocessingFitMaxRows(maxRows);
        _postprocessingFitMaxRows = _dataPipeline.PostprocessingFitMaxRows;
        return this;
    }

    /// <summary>
    /// Configures regularization to prevent overfitting in the model.
    /// </summary>
    /// <param name="regularization">The regularization strategy to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Regularization helps prevent your model from "memorizing" the training data
    /// instead of learning general patterns. It's like teaching a student to understand the concepts
    /// rather than just memorizing answers to specific questions. This helps the model perform better
    /// on new, unseen data.
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureRegularization(IRegularization<T, TInput, TOutput> regularization)
    {
        _trainingCore.ConfigureRegularization(regularization);
        _regularization = _trainingCore.Regularization;
        return this;
    }

    /// <summary>
    /// Configures how to measure the model's performance.
    /// </summary>
    /// <param name="calculator">The fitness calculation strategy to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This determines how we score how well our model is doing.
    /// Different problems might need different scoring methods. For example, when predicting house prices,
    /// we might care about the average error in dollars, but when predicting if an email is spam,
    /// we might care more about the percentage of emails correctly classified.
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureFitnessCalculator(IFitnessCalculator<T, TInput, TOutput> calculator)
    {
        _trainingCore.ConfigureFitnessCalculator(calculator);
        return this;
    }

    /// <summary>
    /// Configures how to detect if the model is overfitting or underfitting.
    /// </summary>
    /// <param name="detector">The fit detection strategy to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This helps detect if your model is learning too much from the training data
    /// (overfitting) or not learning enough (underfitting). It's like having a teacher who can tell
    /// if a student is just memorizing answers or not studying enough.
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureFitDetector(IFitDetector<T, TInput, TOutput> detector)
    {
        _trainingCore.ConfigureFitDetector(detector);
        return this;
    }

    /// <summary>
    /// Configures the core algorithm to use for predictions.
    /// </summary>
    /// <param name="model">The prediction algorithm to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This is the main "brain" of your AI model - the algorithm that will
    /// learn patterns from your data and make predictions. Different algorithms work better for
    /// different types of problems, so you can choose the one that fits your needs.
    /// <para>Supplying an instance replaces any model factory. If a constructor saves the current
    /// engine, use <c>ConfigureModelFactory(() =&gt; new MyModel())</c> so the constructor runs
    /// on the device selected for the build. An existing instance keeps its original references.</para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureModel(IFullModel<T, TInput, TOutput> model)
    {
        _trainingCore.ConfigureModel(model);
        _model = _trainingCore.Model;
        _modelFactory = null;
        // A hand-supplied model has no config; stop ids from an earlier ConfigureModel(PretrainedSource) don't apply.
        _generationStopTokenIds = Array.Empty<int>();
        return this;
    }

    private Func<IFullModel<T, TInput, TOutput>>? _modelFactory;

    internal void SetModelFactory(Func<IFullModel<T, TInput, TOutput>> factory)
    {
        _modelFactory = factory;
        _model = null;
        _generationStopTokenIds = Array.Empty<int>();
    }

    // Construct only after entering the engine scope. A reusable builder must not hold the
    // generated model after its result takes ownership of the engine, or after a failed build.
    private FactoryModelScope? CreateFactoryModel() =>
        _modelFactory is { } factory ? new FactoryModelScope(this, factory() ??
            throw new InvalidOperationException("ConfigureModelFactory returned null. Return a new model for each build.")) : null;

    private sealed class FactoryModelScope : IDisposable
    {
        private readonly AiModelBuilder<T, TInput, TOutput> _builder;
        private readonly IFullModel<T, TInput, TOutput> _model;
        private bool _transferred;

        internal FactoryModelScope(AiModelBuilder<T, TInput, TOutput> builder, IFullModel<T, TInput, TOutput> model)
        {
            _builder = builder;
            _model = model;
            _builder._model = model;
        }

        internal void TransferToResult() => _transferred = true;

        public void Dispose()
        {
            _builder._model = null;
            _builder._memorySettingsBeforeBuilder = null;
            if (!_transferred) Helpers.DisposeOnceGuard.TryDispose(_model);
        }
    }

    /// <summary>
    /// Configures TARGET (label) scaling for regression: the targets are scaled (default: z-score via
    /// <see cref="AiDotNet.Preprocessing.TargetStandardScaler{T,TOutput}"/>) before training — fit on the
    /// TRAINING split only — and <c>Predict</c> automatically inverse-transforms model outputs back to the
    /// ORIGINAL target units. Pass a custom pipeline to control the transformation.
    /// </summary>
    /// <param name="pipeline">The target transformation pipeline, or <c>null</c> (the default) for a pipeline
    /// containing a single <see cref="AiDotNet.Preprocessing.TargetStandardScaler{T,TOutput}"/>.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> If your target is, say, a price in the hundreds while your features are
    /// scaled to ~1, gradient training struggles. This scales the target down for training and scales
    /// predictions back up for you — no manual inverse-transform needed. Regression only: never scale
    /// class labels.
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureTargetScaling(
        AiDotNet.Preprocessing.PreprocessingPipeline<T, TOutput, TOutput>? pipeline = null)
    {
        if (pipeline is null)
        {
            pipeline = new AiDotNet.Preprocessing.PreprocessingPipeline<T, TOutput, TOutput>();
            pipeline.Add(new AiDotNet.Preprocessing.TargetStandardScaler<T, TOutput>());
        }

        _targetPipeline = pipeline;
        return this;
    }

    /// <summary>
    /// Configures the optimization algorithm to find the best model parameters.
    /// </summary>
    /// <param name="optimizationAlgorithm">The optimization algorithm to use.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The optimizer helps find the best settings for your model.
    /// It's like having someone adjust the knobs on a radio to get the clearest signal.
    /// The optimizer tries different settings and keeps the ones that work best.
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureOptimizer(IOptimizer<T, TInput, TOutput> optimizationAlgorithm)
    {
        _trainingCore.ConfigureOptimizer(optimizationAlgorithm);
        _optimizer = _trainingCore.Optimizer;
        return this;
    }

    /// <inheritdoc />
    public IAiModelBuilder<T, TInput, TOutput> ConfigureCreditRule(ICreditRule<T>? rule)
    {
        _creditRule = rule;
        return this;
    }

    /// <inheritdoc />
    public IAiModelBuilder<T, TInput, TOutput> ConfigureLicenseKey(AiDotNetLicenseKey licenseKey)
    {
        (_licensing ?? throw new InvalidOperationException("_licensing is null where it is required.")).ConfigureLicenseKey(licenseKey);
        _licenseKey = _licensing.LicenseKey;
        _licenseValidator = _licensing.Validator;
        return this;
    }

    /// <summary>
    /// Enables federated learning training using the provided options.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the single entry point for all federated learning configurations.
    /// Set <see cref="FederatedLearningOptions.Mode"/> to choose horizontal (default) or vertical FL.
    /// All v2 subsystems (PSI, MPC, TEE, ZK verification, graph FL, unlearning, fairness, advanced
    /// compression, drift detection) are configured via properties on the options object.</para>
    ///
    /// <para>Optional injectable interface parameters allow advanced users to provide custom
    /// implementations that override the defaults derived from options.</para>
    /// </remarks>
    /// <param name="options">Federated learning configuration options (horizontal or vertical mode, privacy, compression, etc.).</param>
    /// <param name="aggregationStrategy">Optional aggregation strategy override (null uses defaults based on options).</param>
    /// <param name="clientSelectionStrategy">Optional client selection strategy override (null uses defaults based on options).</param>
    /// <param name="serverOptimizer">Optional server-side optimizer override (null uses defaults based on options).</param>
    /// <param name="heterogeneityCorrection">Optional heterogeneity correction strategy override.</param>
    /// <param name="homomorphicEncryptionProvider">Optional homomorphic encryption provider for encrypted aggregation.</param>
    /// <param name="privateSetIntersection">Optional custom PSI protocol for entity alignment in vertical FL or graph FL.</param>
    /// <param name="secureComputationProtocol">Optional custom MPC protocol for secure gradient operations.</param>
    /// <param name="teeProvider">Optional custom TEE provider for hardware-backed secure aggregation.</param>
    /// <param name="zkProofSystem">Optional custom zero-knowledge proof system for verifiable FL.</param>
    /// <param name="federatedUnlearner">Optional custom unlearning implementation for GDPR compliance.</param>
    /// <param name="driftDetector">Optional custom drift detector for concept drift adaptation.</param>
    /// <param name="contributionEvaluator">Optional custom contribution evaluator for client value assessment.</param>
    /// <param name="fairnessConstraint">Optional custom fairness constraint for equitable model performance.</param>
    /// <returns>This builder instance for method chaining.</returns>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureFederatedLearning(
        FederatedLearningOptions options,
        IAggregationStrategy<IFullModel<T, TInput, TOutput>>? aggregationStrategy = null,
        IClientSelectionStrategy? clientSelectionStrategy = null,
        IFederatedServerOptimizer<T>? serverOptimizer = null,
        IFederatedHeterogeneityCorrection<T>? heterogeneityCorrection = null,
        IHomomorphicEncryptionProvider<T>? homomorphicEncryptionProvider = null,
        FederatedLearning.PSI.IPrivateSetIntersection? privateSetIntersection = null,
        FederatedLearning.MPC.ISecureComputationProtocol<T>? secureComputationProtocol = null,
        FederatedLearning.TEE.ITeeProvider<T>? teeProvider = null,
        FederatedLearning.Verification.IZkProofSystem? zkProofSystem = null,
        FederatedLearning.Unlearning.IFederatedUnlearner<T>? federatedUnlearner = null,
        FederatedLearning.DriftDetection.IFederatedDriftDetector<T>? driftDetector = null,
        FederatedLearning.Fairness.IClientContributionEvaluator<T>? contributionEvaluator = null,
        FederatedLearning.Fairness.IFairnessConstraint<T>? fairnessConstraint = null)
    {
        Guard.NotNull(options);
        _federatedLearningOptions = options;
        _federatedAggregationStrategy = aggregationStrategy;
        _federatedClientSelectionStrategy = clientSelectionStrategy;
        _federatedServerOptimizer = serverOptimizer;
        _federatedHeterogeneityCorrection = heterogeneityCorrection;
        _federatedHomomorphicEncryptionProvider = homomorphicEncryptionProvider;
        _federatedPrivateSetIntersection = privateSetIntersection;
        _federatedSecureComputationProtocol = secureComputationProtocol;
        _federatedTeeProvider = teeProvider;
        _federatedZkProofSystem = zkProofSystem;
        _federatedUnlearner = federatedUnlearner;
        _federatedDriftDetector = driftDetector;
        _federatedContributionEvaluator = contributionEvaluator;
        _federatedFairnessConstraint = fairnessConstraint;
        return this;
    }

    /// <summary>
    /// Enables mixed-precision training with optional configuration.
    /// </summary>
    /// <param name="config">Mixed-precision configuration, used as given; when null, the safe default for the engine the build trains on (FP16 on a GPU, BF16 on the CPU).</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Mixed-precision training uses a combination of 16-bit (FP16) and 32-bit (FP32)
    /// floating-point numbers during training. This provides:
    ///
    /// Benefits:
    /// - **2-3x faster training** on modern GPUs with Tensor Cores (V100, A100, RTX 3000+)
    /// - **~50% memory reduction** allows training larger models or using bigger batches
    /// - **Maintained accuracy** through careful precision management and loss scaling
    ///
    /// <b>Requirements:</b>
    /// Mixed-precision training has specific technical requirements:
    ///
    /// 1. **Type Constraint: float only**
    ///    - Type parameter T must be float (FP32)
    ///    - Cannot use double, decimal, or integer types
    ///    - Reason: Mixed-precision converts between FP32 (float) and FP16 (Half) representations
    ///
    /// 2. **Gradient-Based Optimizers Only**
    ///    - Requires optimizers that compute gradients (SGD, Adam, RMSProp, etc.)
    ///    - Does NOT work with non-gradient methods (genetic algorithms, random search, Bayesian optimization)
    ///    - Reason: Core techniques require gradient computation:
    ///      * Loss scaling: Multiplies gradients to prevent underflow in FP16
    ///      * Master weights: FP32 copy for accurate incremental gradient updates
    ///      * Gradient accumulation: Accumulates tiny updates in FP32 precision
    ///
    /// 3. **Neural Networks (Recommended)**
    ///    - Best suited for neural networks with large parameter counts
    ///    - Can technically work with other gradient-based models, but benefits are minimal
    ///    - Reason: Neural networks benefit from:
    ///      * GPU Tensor Core acceleration for matrix operations (2-3x speedup)
    ///      * Massive parameter counts (millions/billions) where 50% memory reduction matters
    ///      * Robustness to small FP16 precision losses during training
    ///
    /// When to use:
    /// - ✅ Neural networks trained with gradient-based optimizers (SGD, Adam, etc.)
    /// - ✅ Large models (>100M parameters) on modern GPUs with Tensor Cores
    /// - ✅ Memory-constrained scenarios where you need bigger batch sizes
    /// - ❌ Non-gradient optimizers (evolutionary algorithms, random search)
    /// - ❌ CPU-only training for speed: the CPU multiplies BF16 operands with FP32 kernels, so it matches BF16 numerics without a speedup
    /// - ❌ Very small models (&lt;1M parameters) where memory isn't a concern
    /// - ❌ Non-float types (double, decimal, int)
    ///
    /// <b>Technical Details:</b>
    /// Mixed-precision maintains two copies of model parameters:
    /// - Working weights (FP16): Used for forward/backward passes to save memory and increase speed
    /// - Master weights (FP32): Used for optimizer updates to maintain precision over many iterations
    ///
    /// Loss scaling prevents gradient underflow by multiplying the loss by a large factor (e.g., 65536)
    /// before backpropagation, then dividing gradients by the same factor before applying updates.
    ///
    /// <b>Which products run in low precision:</b> as in PyTorch's <c>torch.autocast</c>, every matrix product
    /// (matmul, linear, convolution) rounds its operands to FP16 or BF16 and accumulates in FP32; bias adds,
    /// activations, normalizations, reductions, the loss and the optimizer stay FP32, and so do the master weights.
    /// On a GPU engine both FP16 and BF16 products are available. On the CPU engine the products multiply in BF16
    /// (the default of <c>torch.autocast(device_type="cpu")</c>); FP16 has no CPU product kernel, so an FP16
    /// configuration on the CPU rounds its working weights to FP16 for each step on the eager path instead.
    ///
    /// <b>Calling this without a configuration</b> picks the safe default for the engine the build trains on: FP16
    /// with dynamic loss scaling on a GPU, BF16 without loss scaling on the CPU. Passing a configuration uses it as
    /// given (for example <c>new MixedPrecisionConfig { PrecisionType = MixedPrecisionType.FP16 }</c> on the CPU).
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var network = new NeuralNetwork&lt;float&gt;(architecture);
    /// var optimizer = new AdamOptimizer&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(network);
    /// var features = Tensor&lt;float&gt;.CreateRandom(32, 8);
    /// var labels = Tensor&lt;float&gt;.CreateRandom(32, 4);
    ///
    /// // Enable with default settings (recommended)
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureMixedPrecision()  // Enable mixed-precision
    ///     .Build(features, labels);
    ///
    /// // Or a custom configuration, set on its own builder before its Build
    /// var conservativeBuilder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureMixedPrecision(AiDotNet.MixedPrecision.MixedPrecisionConfig.Conservative());
    /// </code>
    /// </example>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureMixedPrecision(MixedPrecisionConfig? config = null)
    {
        // Fail FAST at configure-time when T is not float. Mixed precision
        // is only meaningful for FP32 master + FP16/BF16 working weights,
        // and the EnableMixedPrecision path that BuildAsync invokes also
        // rejects non-float T. Validating here too means the misconfiguration
        // surfaces at the line the user typed, not at first Train() call —
        // and prevents the "configured but never consumed" footgun that
        // motivated this whole PR family (review #1362).
        if (typeof(T) != typeof(float))
        {
            throw new NotSupportedException(
                $"Mixed-precision training requires T = float; got T = {typeof(T).Name}. " +
                $"Use AiModelBuilder<float, ...> when calling ConfigureMixedPrecision.");
        }
        _mixedPrecisionConfig = config ?? new MixedPrecisionConfig();
        _mixedPrecisionConfigIsDefault = config is null;
        return this;
    }

    /// <summary>
    /// Configures advanced reasoning capabilities for the model using Chain-of-Thought, Tree-of-Thoughts, and Self-Consistency strategies.
    /// </summary>
    /// <param name="config">The reasoning configuration (optional, uses defaults if null).</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Reasoning capabilities make AI models "think step by step" instead of
    /// giving quick answers that might be wrong. Just like a student showing their work on a math test,
    /// reasoning strategies help the AI:
    /// - Break down complex problems into manageable steps
    /// - Explore multiple solution approaches
    /// - Verify and refine its answers
    /// - Provide transparent, explainable reasoning
    ///
    /// After building your model, use the reasoning methods on AiModelResult:
    /// - ReasonAsync(): Solve problems with configurable reasoning strategies
    /// - QuickReasonAsync(): Fast answers for simple problems
    /// - DeepReasonAsync(): Thorough analysis for complex problems
    ///
    /// Example:
    /// <code>
    /// // Configure reasoning during model building
    /// var agentConfig = new AgentConfiguration&lt;double&gt;
    /// {
    ///     ApiKey = "sk-...",
    ///     Provider = LLMProvider.OpenAI,
    ///     IsEnabled = true
    /// };
    ///
    /// var result = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureAgentAssistance(agentConfig)
    ///     .ConfigureReasoning()
    ///     .BuildAsync();
    ///
    /// // Use reasoning on the trained model
    /// var reasoningResult = await result.ReasonAsync(
    ///     "Explain why this prediction was made and what factors contributed most?",
    ///     ReasoningMode.ChainOfThought
    /// );
    /// // Result is available in the returned value
    /// </code>
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureReasoning(ReasoningConfig? config = null)
    {
        _reasoningConfig = config ?? new ReasoningConfig();
        return this;
    }

    /// <summary>
    /// Configures inference-time optimizations for faster predictions.
    /// </summary>
    /// <param name="config">Inference optimization configuration (optional, uses defaults if null).</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Inference optimization makes your model's predictions faster and more efficient.
    ///
    /// Key features enabled:
    /// - <b>KV Cache:</b> Speeds up transformer/attention models by 2-10x
    /// - <b>Batching:</b> Groups predictions for higher throughput
    /// - <b>Speculative Decoding:</b> Speeds up text generation by 1.5-3x
    ///
    /// Example:
    /// <code>
    /// var result = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureModel(myModel)
    ///     .ConfigureInferenceOptimizations()  // Uses sensible defaults
    ///     .BuildAsync();
    ///
    /// // Or with custom settings:
    /// var config = new InferenceOptimizationConfig
    /// {
    ///     EnableKVCache = true,
    ///     MaxBatchSize = 64,
    ///     SpeculativeDecoding = new SpeculativeDecodingOptions { Enabled = true }
    /// };
    ///
    /// var result2 = await builder
    ///     .ConfigureInferenceOptimizations(config)
    ///     .BuildAsync();
    /// </code>
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureInferenceOptimizations(AiDotNet.Configuration.InferenceOptimizationConfig? config = null)
    {
        _inferenceOptimizationConfig = config ?? AiDotNet.Configuration.InferenceOptimizationConfig.Default;
        return this;
    }

    /// <summary>
    /// Enables and configures speculative decoding using an explicit draft model. The serving engine verifies
    /// this draft's guessed tokens against the target model, accelerating generation beyond the built-in N-gram
    /// prompt-lookup draft — with no change to the output.
    /// </summary>
    /// <param name="draftModel">The "guesser" implementing <see cref="AiDotNet.Inference.SpeculativeDecoding.IDraftModel{T}"/>.
    /// Use the ready-made <see cref="AiDotNet.Inference.SpeculativeDecoding.NGramDraftModel{T}"/> (zero-cost, no model)
    /// or <see cref="AiDotNet.Inference.SpeculativeDecoding.NeuralDraftModel{T}"/> (wraps a smaller model's forward),
    /// or supply your own implementation for full control.</param>
    /// <param name="options">Optional tuning (speculation depth, policy, method, tree speculation). When omitted, the
    /// existing/default tuning is used. Calling this method turns speculative decoding on regardless.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para>
    /// The draft model is a live object, so it applies to in-process serving only (it is not serialized with the
    /// model artifact).
    /// </para>
    /// <para><b>For Beginners:</b> Speculative decoding uses a small, fast "guesser" to propose the next few
    /// tokens, which the big model checks all at once — often 1.5–3× faster with identical output. This overload
    /// lets you plug in your own guesser instead of the default word-pattern (N-gram) one. If you just want the
    /// speedup with no extra model, call the tuning-only overload — it uses the free N-gram guesser.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        AiDotNet.Inference.SpeculativeDecoding.IDraftModel<T> draftModel,
        AiDotNet.Configuration.SpeculativeDecodingOptions? options = null)
    {
        _servingDraftModel = draftModel ?? throw new ArgumentNullException(nameof(draftModel));
        ApplySpeculativeDecodingOptions(options);
        return this;
    }

    /// <summary>
    /// Enables and configures speculative decoding using one of <i>your own models</i> as the draft "guesser".
    /// This is a convenience over the <see cref="AiDotNet.Inference.SpeculativeDecoding.IDraftModel{T}"/> overload:
    /// the model you built or loaded (e.g. via <c>ConfigureModel</c> on a smaller/faster network, or an ONNX import)
    /// is wrapped as the draft. The serving engine verifies its guesses against the target model, so the output is
    /// unchanged.
    /// </summary>
    /// <param name="draftModel">A smaller/faster token-generation model whose <c>Predict</c> maps a
    /// <c>[1, sequenceLength]</c> token tensor to next-token logits (an
    /// <see cref="IFullModel{T, TInput, TOutput}"/> over <c>Tensor&lt;T&gt;</c> that also implements
    /// <see cref="Interfaces.IModelShape"/> so the vocabulary size can be read).</param>
    /// <param name="options">Optional tuning (speculation depth, policy, method, tree speculation). When omitted, the
    /// existing/default tuning is used. Calling this method turns speculative decoding on regardless.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para>
    /// The wrapped draft is a live object, so it applies to in-process serving only. For draft models that are not
    /// token→logits tensor models, wrap them yourself in a
    /// <see cref="AiDotNet.Inference.SpeculativeDecoding.NeuralDraftModel{T}"/> and use the
    /// <see cref="AiDotNet.Inference.SpeculativeDecoding.IDraftModel{T}"/> overload.
    /// </para>
    /// <para><b>For Beginners:</b> Because AiDotNet lets you train or load your own models, you can use a small,
    /// cheap model of your own as the "guesser" for a bigger one. Pass that smaller model here and it becomes the
    /// draft — the big model still checks every guess, so quality is identical, just faster.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        IFullModel<T, TInput, TOutput> draftModel,
        AiDotNet.Configuration.SpeculativeDecodingOptions? options = null)
    {
        if (draftModel is null)
        {
            throw new ArgumentNullException(nameof(draftModel));
        }
        _servingDraftModel = WrapModelAsDraftModel(draftModel, options);
        ApplySpeculativeDecodingOptions(options);
        return this;
    }

    /// <summary>
    /// Enables and tunes speculative decoding using the built-in, zero-cost N-gram / prompt-lookup draft (no extra
    /// model required). The serving engine verifies its guesses against the target model, so the output is identical
    /// — just faster for repetitive text.
    /// </summary>
    /// <param name="options">Tuning for speculation (depth, policy, method, tree speculation). Calling this method
    /// turns speculative decoding on.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the simplest way to get the speculative-decoding speedup: no second model,
    /// just the free word-pattern guesser. To use a smarter guesser instead, use one of the other
    /// <c>ConfigureSpeculativeDecoding</c> overloads that take a draft model.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        AiDotNet.Configuration.SpeculativeDecodingOptions options)
    {
        if (options is null)
        {
            throw new ArgumentNullException(nameof(options));
        }
        ApplySpeculativeDecodingOptions(options);
        return this;
    }

    /// <summary>
    /// Applies speculative-decoding tuning onto the builder's inference config and turns speculation on. Passing a
    /// non-null <paramref name="options"/> replaces the whole tuning block; a null keeps the existing tuning. The act
    /// of calling any <c>ConfigureSpeculativeDecoding</c> overload is treated as an explicit opt-in, so the enable
    /// flag is set here.
    /// </summary>
    private void ApplySpeculativeDecodingOptions(AiDotNet.Configuration.SpeculativeDecodingOptions? options)
    {
        _inferenceOptimizationConfig ??= AiDotNet.Configuration.InferenceOptimizationConfig.Default;
        if (options is not null)
        {
            _inferenceOptimizationConfig.SpeculativeDecoding = options;
        }
        else if (_inferenceOptimizationConfig.SpeculativeDecoding is null)
        {
            _inferenceOptimizationConfig.SpeculativeDecoding = new AiDotNet.Configuration.SpeculativeDecodingOptions();
        }
        _inferenceOptimizationConfig.SpeculativeDecoding.Enabled = true;
    }

    /// <summary>
    /// Bridges a token-generation model into an <see cref="AiDotNet.Inference.SpeculativeDecoding.IDraftModel{T}"/>
    /// by wrapping its <c>Predict</c> (token ids -&gt; next-token logits) in a
    /// <see cref="AiDotNet.Inference.SpeculativeDecoding.NeuralDraftModel{T}"/>. The model must be a
    /// <c>Tensor&lt;T&gt; -&gt; Tensor&lt;T&gt;</c> model that also implements <see cref="Interfaces.IModelShape"/>
    /// so the vocabulary size (the output's last dimension) is known.
    /// </summary>
    private AiDotNet.Inference.SpeculativeDecoding.IDraftModel<T> WrapModelAsDraftModel(
        IFullModel<T, TInput, TOutput> draftModel,
        AiDotNet.Configuration.SpeculativeDecodingOptions? options)
    {
        if (draftModel is not IFullModel<T, Tensor<T>, Tensor<T>> tensorDraft ||
            draftModel is not Interfaces.IModelShape shape)
        {
            throw new NotSupportedException(
                "ConfigureSpeculativeDecoding(IFullModel, ...) requires a token-generation model whose Predict maps a " +
                "[1, sequenceLength] token tensor to next-token logits (an IFullModel<T, Tensor<T>, Tensor<T>> that also " +
                "implements IModelShape). For other draft shapes, wrap your model in a NeuralDraftModel<T> and use the " +
                "ConfigureSpeculativeDecoding(IDraftModel<T>, ...) overload.");
        }

        int[] outputShape = shape.GetOutputShape();
        int vocabSize = outputShape is { Length: > 0 } ? outputShape[outputShape.Length - 1] : 0;
        if (vocabSize <= 0)
        {
            throw new NotSupportedException(
                "The draft model's output shape does not expose a vocabulary size (a positive last dimension). Wrap it in " +
                "a NeuralDraftModel<T> with an explicit vocabSize and use the ConfigureSpeculativeDecoding(IDraftModel<T>, ...) " +
                "overload instead.");
        }

        int maxDraftTokens = options is { SpeculationDepth: > 0 } ? options.SpeculationDepth : 5;
        var numOps = MathHelper.GetNumericOperations<T>();

        // token ids -> next-token logits, mirroring the exact tensor contract the serving engine feeds the target
        // model: pack tokens into a [1, sequenceLength] tensor, run Predict, and read the LAST position's logit row.
        Func<Vector<int>, Vector<T>> forward = tokenIds =>
        {
            var input = tokenIds.Transform(id => numOps.FromDouble(id)).AsTensor().Reshape(new[] { 1, tokenIds.Length });

            var output = tensorDraft.Predict(input);
            int rank = output.Shape.Length;
            int runtimeVocab = rank >= 1 ? output.Shape[rank - 1] : 0;
            int lastPos = rank > 2 ? output.Shape[rank - 2] - 1 : 0;

            // Row-major, batch 0: the last position's row starts at lastPos * runtimeVocab ([1, seq, vocab]) or 0 ([1, vocab]).
            var logits = new Vector<T>(vocabSize);
            int copy = Math.Min(vocabSize, runtimeVocab);
            int offset = rank > 2 ? lastPos * runtimeVocab : 0;
            var source = output.IsContiguous ? output.AsSpan() : output.ToVector().AsSpan();
            source.Slice(offset, copy).CopyTo(logits.AsWritableSpan());
            return logits;
        };

        return new AiDotNet.Inference.SpeculativeDecoding.NeuralDraftModel<T>(forward, vocabSize, maxDraftTokens);
    }

    /// <summary>
    /// Configures JIT (Just-In-Time) compilation, which is on by default (<see cref="AiDotNet.Configuration.JitCompilationConfig.Default"/>);
    /// pass <see cref="AiDotNet.Configuration.JitCompilationConfig.Disabled"/> to opt out. Applies to the built model's forward and
    /// backward passes.
    /// </summary>
    /// <param name="config">JIT compilation configuration. If <c>null</c>, uses
    /// <see cref="AiDotNet.Configuration.JitCompilationConfig.Default"/>.</param>
    /// <returns>This builder instance for fluent chaining.</returns>
    /// <remarks>
    /// <para>
    /// JIT compilation traces the model's computation graph on the first call at
    /// each input shape and replays the compiled plan on subsequent calls,
    /// eliminating virtual dispatch, per-op allocation, and bounds-checking
    /// overhead. Typical gains are 1.5-3x on CPU and up to 10x on GPU.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> think of this as turning your model from an
    /// interpreter into a compiled binary. The first prediction is a little
    /// slower (while the library studies your model). Every prediction after
    /// that is much faster. If anything goes wrong during compilation, the
    /// library silently falls back to the original execution path — so enabling
    /// this is safe.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureJitCompilation(
        AiDotNet.Configuration.JitCompilationConfig? config = null)
    {
        var explicitConfig = config ?? AiDotNet.Configuration.JitCompilationConfig.Default;
        explicitConfig.Validate();
        _explicitJitCompilationConfig = explicitConfig;
        RecomputeEffectiveCompilationSettings();
        return this;
    }

    /// <summary>
    /// Configures unified graph compilation, multi-bucket CUDA Graph replay, precision tiers, derived-weight caching,
    /// persistent autotuning, and self-contained Direct-PTX execution.
    /// </summary>
    /// <param name="options">Compilation options; <c>null</c> resets to <see cref="CompilationOptions.Default"/>.</param>
    /// <returns>The builder instance for method chaining.</returns>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureCompilation(
        CompilationOptions? options = null)
    {
        var resolved = options is not null ? new CompilationOptions(options) : CompilationOptions.Default;
        resolved.Validate();
        _requestedCompilationOptions = resolved;
        RecomputeEffectiveCompilationSettings();
        return this;
    }

    /// <summary>
    /// Re-derives the effective <see cref="CompilationOptions"/> and <see cref="AiDotNet.Configuration.JitCompilationConfig"/>
    /// from the two caller-supplied sources. Neither source is ever overwritten by the other, so the order of
    /// <c>ConfigureJitCompilation</c> / <c>ConfigureCompilation</c> calls cannot leave a stale opt-out behind: an
    /// explicitly disabled JIT configuration forces Eager only while it is the active JIT configuration, and an Eager
    /// compilation request disables the projected JIT view only while it is the active compilation request.
    /// </summary>
    private void RecomputeEffectiveCompilationSettings()
    {
        var effective = new CompilationOptions(_requestedCompilationOptions);
        if (_explicitJitCompilationConfig is { Enabled: false })
        {
            effective.Mode = Enums.ExecutionMode.Eager;
        }

        _compilationOptions = effective;
        _jitCompilationConfig = AiDotNet.Configuration.CompilationRuntimeSettings.ToJitCompilationConfig(
            effective,
            _explicitJitCompilationConfig);
    }

    private void ApplyCompilationSettings(bool setAsProcessDefault = true)
    {
        _requestedCompilationOptions.Validate();
        RecomputeEffectiveCompilationSettings();
        var jit = _explicitJitCompilationConfig is not null ? _jitCompilationConfig : null;
        AiDotNet.Configuration.CompilationRuntimeSettings.Apply(
            _compilationOptions,
            jit,
            setAsProcessDefault: setAsProcessDefault);
        // The model keeps this build's settings and runs its own predict and train calls under them on any thread,
        // so it does not depend on whatever a thread was last left with.
        if (_model is NeuralNetworks.NeuralNetworkBase<T> network)
        {
            network.UseOwnCompilationSettings(_compilationOptions, jit);
        }
    }

    /// <summary>
    /// Applies this build's compilation settings to the calling thread until the returned scope is disposed, which
    /// puts back what the thread had. Dispose it on the same thread, before any await.
    /// </summary>
    private AiDotNet.Configuration.CompilationRuntimeSettings.ThreadScope PushCompilationSettings()
    {
        var scope = AiDotNet.Configuration.CompilationRuntimeSettings.SaveThread();
        ApplyCompilationSettings(setAsProcessDefault: false);
        return scope;
    }

    /// <summary>
    /// A <see cref="PushCompilationSettings"/> scope that an async loop body can lift before it awaits
    /// (<see cref="Suspend"/>) and re-apply on the thread it resumes on (<see cref="Resume"/>); disposing it lifts it.
    /// </summary>
    private sealed class SuspendableCompilationScope : IDisposable
    {
        private readonly Func<AiDotNet.Configuration.CompilationRuntimeSettings.ThreadScope> _push;
        private AiDotNet.Configuration.CompilationRuntimeSettings.ThreadScope? _active;

        internal SuspendableCompilationScope(Func<AiDotNet.Configuration.CompilationRuntimeSettings.ThreadScope> push)
        {
            _push = push;
            _active = push();
        }

        internal void Suspend()
        {
            _active?.Dispose();
            _active = null;
        }

        internal void Resume()
        {
            _active ??= _push();
        }

        public void Dispose() => Suspend();
    }

    /// <summary>
    /// Captures a snapshot of the active acceleration environment (SIMD, GPU, native BLAS)
    /// at build time, logs it through <paramref name="logger"/> if supplied, and surfaces the
    /// structured snapshot on <c>PredictionModelResult.AccelerationSnapshot</c>.
    /// </summary>
    /// <param name="logger">
    /// Optional callback that receives the formatted report string. When null, the
    /// report is written to <see cref="Console.WriteLine(string)"/>.
    /// </param>
    /// <returns>This builder for fluent chaining.</returns>
    /// <remarks>
    /// <para>
    /// Useful for production observability — shows exactly which of AVX2/AVX-512/NEON,
    /// CUDA/OpenCL/HIP, CLBlast and oneDNN are active on the target host. Users can
    /// assert against the returned snapshot in CI (e.g., fail build if AVX-512 isn't
    /// detected on an Intel Xeon host).
    /// </para>
    /// <para>
    /// Wraps <c>AiDotNet.Tensors.Engines.PlatformDetector</c> and
    /// <c>AiDotNet.Tensors.Engines.NativeLibraryDetector</c>.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ReportAccelerationStatus(Action<string>? logger = null)
    {
        _reportAccelerationAtBuild = true;
        _accelerationLogger = logger;
        return this;
    }

    /// <summary>
    /// Enables disk-backed caching of compiled inference plans. Plans are saved after
    /// the first compilation and loaded transparently on subsequent process starts,
    /// skipping the trace+compile cost of cold start.
    /// </summary>
    /// <param name="directory">
    /// Filesystem directory where plan files are stored. Created if missing. Plans are
    /// keyed by (concrete model type, element type, structure version, input shape)
    /// so one directory can host plans for multiple models.
    /// </param>
    /// <returns>This builder for fluent chaining.</returns>
    /// <remarks>
    /// <para>
    /// PyTorch-parity equivalent: <c>torch.jit.save</c> + <c>torch.jit.load</c>.
    /// Plans are tied to the host's hardware fingerprint (via Tensors'
    /// <c>PlanCompatibilityInfo</c>); plans compiled on one host are rejected on
    /// incompatible hardware, triggering a fresh compile.
    /// </para>
    /// <para>
    /// Caching is opt-in — without this call, plans live only for the process
    /// lifetime via the in-memory <c>CompiledModelCache</c>.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigurePlanCaching(string directory)
    {
        if (string.IsNullOrWhiteSpace(directory))
            throw new ArgumentException("Plan cache directory must be a non-empty path.", nameof(directory));

        AiDotNet.NeuralNetworks.PlanCache.SetCurrent(new AiDotNet.NeuralNetworks.PlanCache(directory));
        return this;
    }

    /// <summary>
    /// Enables low-level per-tensor-op profiling via Tensors'
    /// <c>PerformanceProfiler.Instance</c>. After <c>BuildAsync()</c> returns, kernel
    /// timings are captured on <c>AiModelResult.TensorsOperationProfile</c>.
    /// Orthogonal to the higher-level <c>ConfigureProfiling</c> (AiDotNet workflow
    /// timings) — both can be enabled together to get a full picture.
    /// </summary>
    /// <returns>This builder for fluent chaining.</returns>
    /// <remarks>
    /// <para>
    /// The profiler wraps every engine op in a dispatchable scope — expect a small
    /// overhead (~1-3%) during the measured window. Disable in production latency-
    /// sensitive paths. PyTorch-parity equivalent: low-level
    /// <c>torch.profiler.profile</c> CUDA/CPU op breakdown.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> EnableTensorsOpProfiling()
    {
        _tensorsOpProfilingEnabled = true;
        AiDotNet.Tensors.Engines.Optimization.PerformanceProfiler.Instance.Enabled = true;
        return this;
    }

    /// <summary>
    /// Opts out of the builder's deterministic-by-default policy. Call this when
    /// you want the engine to pick the fastest available kernels even if they
    /// produce slightly different floating-point results across runs or hardware.
    /// </summary>
    /// <returns>This builder for fluent chaining.</returns>
    /// <remarks>
    /// <para>
    /// By default, <see cref="BuildAsync()"/> calls
    /// <c>AiDotNetEngine.SetDeterministicMode(true)</c> so every model built by
    /// this library produces bitwise-identical results across runs on the same
    /// hardware.
    /// </para>
    /// <para>
    /// <b>Do NOT call this in production serving</b> where reproducibility
    /// matters for debugging, regression tests, or regulatory compliance.
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> AllowNondeterminism()
    {
        _allowNondeterminism = true;
        return this;
    }

    // Uncertainty quantification configuration lives in AiModelBuilder.UncertaintyQuantification.cs to keep this file focused.

    /// <summary>
    /// Enables GPU acceleration for training and inference with optional configuration.
    /// </summary>
    /// <param name="config">GPU acceleration configuration (optional, uses defaults if null).</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> GPU acceleration makes your model train **10-100x faster** on large datasets
    /// by using your computer's graphics card (GPU) for parallel computation. This is one of the most
    /// impactful optimizations you can make!
    ///
    /// Benefits:
    /// - **10-100x faster training** for large neural networks and matrix operations
    /// - **Automatic optimization** - GPU is only used when beneficial
    /// - **Zero code changes** - works with existing models transparently
    /// - **Cross-platform** - supports NVIDIA (CUDA), AMD/Intel (OpenCL), and CPU fallback
    ///
    /// <b>Requirements:</b>
    ///
    /// 1. **GPU Support (Recommended but Optional)**
    ///    - Works best with NVIDIA GPUs (CUDA support)
    ///    - Also supports AMD/Intel GPUs via OpenCL
    ///    - Automatically falls back to CPU if GPU unavailable
    ///    - No GPU? No problem - just slower performance
    ///
    /// 2. **Works with All Models**
    ///    - Neural networks get the biggest speedup (10-100x)
    ///    - Other gradient-based models also benefit
    ///    - Automatically decides which operations benefit from GPU
    ///
    /// 3. **Type Compatibility**
    ///    - Recommended with T = float for best performance
    ///    - Supports other numeric types with some overhead
    ///
    /// When to use:
    /// - ✅ Training neural networks (massive speedup!)
    /// - ✅ Large datasets (>10,000 samples)
    /// - ✅ Matrix-heavy operations (linear regression, etc.)
    /// - ✅ When you have a GPU available
    /// - ⚠️ Small datasets (&lt;1,000 samples) - minimal benefit
    /// - ⚠️ Simple models with no matrix operations - no benefit
    ///
    /// <b>Performance Expectations:</b>
    ///
    /// Operation speedups (depends on GPU and data size):
    /// - Large matrix multiplication: **50-100x faster**
    /// - Neural network training: **10-50x faster**
    /// - Element-wise operations: **5-20x faster**
    /// - Small operations (&lt;100K elements): Similar or slower (transfer overhead)
    ///
    /// The system automatically uses CPU for small operations and GPU for large ones,
    /// so you get optimal performance without any manual tuning!
    ///
    /// <b>Memory Considerations:</b>
    /// - GPU has separate memory from CPU (typically 4-24GB)
    /// - Data is automatically transferred between CPU ↔ GPU as needed
    /// - Transfers are minimized by batching operations
    /// - If GPU runs out of memory, automatically falls back to CPU
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var network = new NeuralNetwork&lt;float&gt;(architecture);
    /// var optimizer = new AdamOptimizer&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(network);
    /// var features = Tensor&lt;float&gt;.CreateRandom(32, 8);
    /// var labels = Tensor&lt;float&gt;.CreateRandom(32, 4);
    ///
    /// // Enable with default settings (recommended for most cases)
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureGpuAcceleration()  // Enable GPU acceleration with sensible defaults
    ///     .Build(features, labels);
    ///
    /// // Each alternative goes on its own builder, configured before that builder's Build:
    /// // a custom configuration for high-end GPUs
    /// var aggressiveBuilder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureGpuAcceleration(new GpuAccelerationConfig
    ///     {
    ///         UsageLevel = GpuUsageLevel.Aggressive,
    ///         DeviceType = GpuDeviceType.CUDA
    ///     });
    ///
    /// // conservative settings for older/slower GPUs
    /// var conservativeBuilder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.Conservative });
    ///
    /// // CPU only (for debugging or deployment to CPU servers)
    /// var cpuBuilder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
    /// </code>
    /// </example>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureGpuAcceleration(GpuAccelerationConfig? config = null)
    {
        _gpuAccelerationConfig = config ?? new GpuAccelerationConfig();
        return this;
    }

    /// <summary>
    /// Configures the data loader for providing training data.
    /// </summary>
    /// <param name="dataLoader">The data loader that provides training data.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A data loader handles loading your data from various sources
    /// (files, databases, memory, URLs) and provides it in a format suitable for model training.
    ///
    /// You can use:
    /// - IInputOutputDataLoader for standard supervised learning (features + labels)
    /// - IGraphDataLoader for graph neural networks
    /// - IEpisodicDataLoader for meta-learning
    ///
    /// Example:
    /// <code>
    /// // Simple in-memory data
    /// var loader = DataLoaders.FromArrays(features, labels);
    ///
    /// // Or graph data
    /// var graphLoader = new CitationNetworkLoader("cora");
    ///
    /// var result = await builder
    ///     .ConfigureDataLoader(loader)
    ///     .ConfigureModel(model)
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(IDataLoader<T> dataLoader)
    {
        _dataPipeline.ConfigureDataLoader(dataLoader);
        _dataLoader = _dataPipeline.DataLoader;
        // Streaming training options belong to the streaming loader they came with.
        _streamingTrainingOptions = null;
        return this;
    }

    /// <inheritdoc />
    public IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(IStreamingDataLoader<T, TInput, TOutput> dataLoader,
        StreamingTrainingOptions<T, TInput, TOutput>? trainingOptions = null)
    {
        if (dataLoader is null) throw new ArgumentNullException(nameof(dataLoader));
        // Store a validated snapshot. Keeping the caller's instance would let a later change (for example Seed set
        // back to null while ResumeFromLatestCheckpoint stays on) reach the build without ever being validated.
        StreamingTrainingOptions<T, TInput, TOutput>? snapshot = null;
        if (trainingOptions is not null)
        {
            snapshot = new StreamingTrainingOptions<T, TInput, TOutput>(trainingOptions);
            snapshot.Validate();
        }
        ConfigureDataLoader((IDataLoader<T>)dataLoader);
        _streamingTrainingOptions = snapshot;
        return this;
    }

    /// <summary>
    /// Configures an image-shaped data loader for photometric radiance-field training (#1834).
    /// When paired with a model implementing <see cref="NeuralRadianceFields.Interfaces.IImageTrainable{T}"/>
    /// (NeRF, InstantNGP, GaussianSplatting), the facade drives training via each iteration's
    /// <c>TrainOnImageBatch</c> call instead of the standard supervised path.
    /// </summary>
    /// <param name="dataLoader">
    /// A loader emitting <see cref="NeuralRadianceFields.Data.ImageView{T}"/> +
    /// <see cref="NeuralRadianceFields.Data.PixelBatch{T}"/> pairs, e.g. from
    /// <see cref="NeuralRadianceFields.Data.ImageTrainingDataLoaders.FromViews{T}"/>.
    /// </param>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(
        IDataLoader<NeuralRadianceFields.Data.ImageView<T>, NeuralRadianceFields.Data.PixelBatch<T>> dataLoader)
    {
        if (dataLoader is null) throw new ArgumentNullException(nameof(dataLoader));
        _imageDataLoader = dataLoader;
        return this;
    }

    /// <summary>
    /// Configures data preparation operations that change row count (outlier removal, augmentation).
    /// </summary>
    /// <param name="pipelineBuilder">Action to configure the data preparation pipeline.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Data preparation handles operations that add or remove data points:
    /// - <b>Outlier removal:</b> Removes unusual data points that might confuse the model
    /// - <b>Data augmentation (SMOTE):</b> Creates synthetic samples to balance imbalanced classes
    /// </para>
    /// <para>
    /// These operations are only applied during training, not during prediction.
    /// </para>
    /// <para>
    /// <b>Example:</b>
    /// <code>
    /// builder.ConfigureDataPreparation(prep => prep
    ///     .Add(new OutlierRemovalOperation&lt;double&gt;(new IsolationForest&lt;double&gt;()))
    ///     .Add(new AugmentationOperation&lt;double&gt;(new SmoteAugmenter&lt;double&gt;())));
    /// </code>
    /// </para>
    /// </remarks>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureDataPreparation(
        Action<DataPreparationPipeline<T>> pipelineBuilder)
    {
        _dataPipeline.ConfigureDataPreparation(pipelineBuilder);
        _dataPreparationPipeline = _dataPipeline.DataPreparationPipeline;
        return this;
    }

    /// <summary>
    /// Builds a predictive model using data from ConfigureDataLoader() or meta-learning from ConfigureMetaLearning().
    /// </summary>
    /// <returns>A task that represents the asynchronous operation, containing the trained model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when neither ConfigureDataLoader() nor ConfigureMetaLearning() has been called.</exception>
    /// <remarks>
    /// <b>For Beginners:</b> Use this method when you've configured either:
    /// - A data loader (via ConfigureDataLoader) - the loader provides the training data
    /// - Meta-learning (via ConfigureMetaLearning) - trains your model to learn NEW tasks quickly
    ///
    /// **Data Loader Path**:
    /// - LoadAsync() is called on the data loader
    /// - Features and Labels are extracted from the loader
    /// - Training proceeds using the loaded data
    ///
    /// **Meta-Learning Path**:
    /// - Trains a model that can quickly adapt to new tasks
    /// - Uses episodic data from the meta-learner configuration
    ///
    /// Example with data loader:
    /// <code>
    /// var result = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureDataLoader(DataLoaders.FromArrays(features, labels))
    ///     .ConfigureModel(model)
    ///     .BuildAsync();
    /// </code>
    ///
    /// Example with meta-learning:
    /// <code>
    /// var result = await new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureMetaLearning(metaLearner)
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    public Task<AiModelResult<T, TInput, TOutput>> BuildAsync() => BuildAsync(CancellationToken.None);

    /// <summary>
    /// Builds the model against data supplied directly, instead of through <see cref="ConfigureDataLoader(IDataLoader{T})"/>.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="features"/> or <paramref name="labels"/> is <c>null</c>.</exception>
    /// <exception cref="InvalidOperationException">A data loader was already configured; supplying both is ambiguous.</exception>
    /// <remarks>
    /// <para>
    /// Equivalent to <c>ConfigureDataLoader(new InMemoryDataLoader&lt;T, TInput, TOutput&gt;(features, labels))</c>
    /// followed by <see cref="BuildAsync()"/>. It exists because handing the builder your data is the most common
    /// thing a caller wants to do, and routing it through a loader for the in-memory case is ceremony.
    /// </para>
    /// <para>
    /// Configuring a loader as well is rejected rather than silently preferring one, because which dataset trained
    /// the model is not something a caller should have to guess.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when your data is already in memory. Use
    /// <c>ConfigureDataLoader</c> instead when it comes from a file, a stream, or anywhere that needs batching.</para>
    /// </remarks>
    public Task<AiModelResult<T, TInput, TOutput>> BuildAsync(
        TInput features, TOutput labels, CancellationToken cancellationToken)
    {
        if (features is null) throw new ArgumentNullException(nameof(features));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        ThrowIfStreamingTrainingConfigured("BuildAsync(features, labels) with in-memory data");
        if (_dataLoader is not null)
        {
            throw new InvalidOperationException(
                "BuildAsync(features, labels) was called on a builder that already has a data loader configured. " +
                "Supply the data one way only: either ConfigureDataLoader(...) then BuildAsync(), or BuildAsync(features, labels).");
        }

        ConfigureDataLoader(new InMemoryDataLoader<T, TInput, TOutput>(features, labels));
        return BuildAsync(cancellationToken);
    }

    /// <summary>
    /// Builds the model against data supplied directly, blocking until the build completes.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <returns>The built result.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="features"/> or <paramref name="labels"/> is <c>null</c>.</exception>
    /// <exception cref="InvalidOperationException">A data loader was already configured.</exception>
    /// <remarks>
    /// <para>
    /// The synchronous counterpart of <see cref="BuildAsync(TInput, TOutput, CancellationToken)"/>, provided because
    /// the documented examples throughout this library show a synchronous terminal call and a caller in a console
    /// app, a test, or a LINQPad script has no reason to be forced into async.
    /// </para>
    /// <para>
    /// It blocks the calling thread. In a UI or classic ASP.NET context, where blocking on a task can deadlock,
    /// prefer <see cref="BuildAsync(TInput, TOutput, CancellationToken)"/>. <c>GetAwaiter().GetResult()</c> is used
    /// rather than <c>.Result</c> so a failure surfaces as the original exception rather than wrapped in an
    /// <see cref="AggregateException"/>.
    /// </para>
    /// <para><b>For Beginners:</b> This is the simplest way to build: hand it your inputs and targets and get a
    /// result back. If your application is already async, use <c>BuildAsync</c> instead.</para>
    /// </remarks>
    public AiModelResult<T, TInput, TOutput> Build(TInput features, TOutput labels) =>
        BuildAsync(features, labels, CancellationToken.None).GetAwaiter().GetResult();

    /// <summary>
    /// Pushes the configured gradient-checkpointing segment size onto the
    /// current model. Called from <c>BuildAsync</c> at the top of the build
    /// flow AND after any code path that reassigns <c>_model</c> (e.g., the
    /// AutoML path that selects the best candidate).
    /// </summary>
    // The model this builder last installed a memory configuration on, and that model's own settings from before.
    private (NeuralNetworks.NeuralNetworkBase<T> Model, NeuralNetworks.NeuralNetworkBase<T>.MemorySettingsSnapshot Settings)?
        _memorySettingsBeforeBuilder;

    internal void ApplyGradientCheckpointingFromMemoryConfig()
    {
        if (_model is not NeuralNetworks.NeuralNetworkBase<T> checkpointingTarget)
            return;

        if (_memoryConfig is null)
        {
            // The caller removed the memory configuration: put back what this model had before an earlier build
            // installed one. A model the builder never configured keeps its own settings.
            if (_memorySettingsBeforeBuilder is { } installed && ReferenceEquals(installed.Model, checkpointingTarget))
            {
                checkpointingTarget.RestoreMemorySettings(installed.Settings);
            }

            _memorySettingsBeforeBuilder = null;

            // No builder default: a model the builder leaves unconfigured keeps its automatic checkpointing, which decides
            // each training step from its estimated footprint (see NeuralNetworkBase.RefreshAutomaticGradientCheckpointing).
            // That keeps the uncheckpointed trajectory for a model that fits and never changes the segmentation of a
            // committed fused plan, where a fixed depth-based default did both.
            return;
        }

        // The configuration object stays the caller's, so it may have changed since ConfigureMemoryManagement validated
        // it: validate what this build applies, before anything is written to the model.
        _memoryConfig.Validate();

        if (_memorySettingsBeforeBuilder is not { } captured || !ReferenceEquals(captured.Model, checkpointingTarget))
        {
            _memorySettingsBeforeBuilder = (checkpointingTarget, checkpointingTarget.CaptureMemorySettings());
        }

        // Null keeps the model's size-capped default; only an explicit value overrides it.
        checkpointingTarget.RetainLastStepGradients = _memoryConfig.RetainLastStepGradients ?? true;
        checkpointingTarget.DropGpuActivationCacheEachStep = _memoryConfig.DropGpuActivationCacheEachStep;

        if (_memoryConfig.CheckpointingMode == AiDotNet.Training.Memory.GradientCheckpointingMode.Automatic)
        {
            // Automatic: the model checkpoints a step only when its training footprint would not fit.
            checkpointingTarget.UseAutomaticGradientCheckpointing();
        }
        else if (_memoryConfig.CheckpointingMode == AiDotNet.Training.Memory.GradientCheckpointingMode.Always)
        {
            if (_memoryConfig.CheckpointEveryNLayers > 0)
            {
                checkpointingTarget.SetGradientCheckpointingSegmentSize(
                    _memoryConfig.CheckpointEveryNLayers,
                    autoWhenZero: false);
            }
            else if (checkpointingTarget.Layers.Count > 0)
            {
                int effective = Math.Max(1, (int)Math.Sqrt(checkpointingTarget.Layers.Count));
                checkpointingTarget.SetGradientCheckpointingSegmentSize(effective, autoWhenZero: false);
            }
            else
            {
                checkpointingTarget.SetGradientCheckpointingSegmentSize(0, autoWhenZero: true);
            }
        }
        else
        {
            checkpointingTarget.SetGradientCheckpointingSegmentSize(0, autoWhenZero: false);
        }
    }


    /// <summary>
    /// Builds the configured model, observing a cancellation token. This is the overload every other
    /// <c>BuildAsync</c> overload delegates to.
    /// </summary>
    /// <param name="cancellationToken">A token that cancels the build. It is checked before any work starts. What it
    /// does after that depends on the training path: the supervised and streaming paths stop at the next epoch
    /// boundary and return the model trained so far (they do not throw), and data loading observes it. The
    /// self-supervised and image-only paths throw at the next epoch boundary, and the evolution path passes it to the
    /// evolution run. The reinforcement-learning and meta-learning paths, and the AutoML inner search, do not observe
    /// it once training has started.</param>
    /// <returns>A task whose result is the trained <see cref="AiModelResult{T, TInput, TOutput}"/>.</returns>
    /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> was cancelled before
    /// training started or during data loading; on the self-supervised and image-only paths, during training (thrown
    /// at the next epoch boundary); or while the evolution run observed it.</exception>
    /// <exception cref="InvalidOperationException">Thrown if no training path was configured, or the configured
    /// RAG components do not form a valid pipeline.</exception>
    /// <exception cref="NotSupportedException">Streaming training options were configured but the data loader is not
    /// an <c>IStreamingDataLoader</c>.</exception>
    /// <remarks>
    /// Before training, this applies the build-wide settings (gradient checkpointing, weight streaming, JIT
    /// compilation and the deterministic-by-default engine mode unless <see cref="AllowNondeterminism"/> was called),
    /// validates any configured RAG components, and then runs the training path that matches the configuration.
    /// See <see cref="BuildAsync()"/> for the available paths and examples.
    /// </remarks>
    public Task<AiModelResult<T, TInput, TOutput>> BuildAsync(CancellationToken cancellationToken)
    {
        // The build applies its compilation settings to the threads it runs on. The calling thread gets back what it
        // had once the build hands back its task (the part of the build that runs on it has finished by then), so a
        // later, unrelated model on this thread is not left with this build's settings. The built model keeps them.
        var callingThread = AiDotNet.Configuration.CompilationRuntimeSettings.SaveThread();
        try
        {
            return BuildReportingEagerStepsAsync(cancellationToken);
        }
        finally
        {
            callingThread.Dispose();
        }
    }

    // The built model could not repeat the loader's transform on new rows, so its predictions would be wrong.
    private void RefuseTransformedDataLoader()
    {
        if (_dataLoader is not Data.Loaders.TransformedDataLoader<T>) return;
        throw new NotSupportedException(
            "BuildAsync does not support a TransformedDataLoader, because the built model would not apply its transform to " +
            $"new rows. Pass the loader it wraps to {nameof(ConfigureDataLoader)} and configure the preparation with " +
            $"{nameof(ConfigurePreprocessing)}: that applies to the training rows and to every new row in Predict.");
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildReportingEagerStepsAsync(CancellationToken cancellationToken)
    {
        var eagerSteps = Training.EagerTrainingLog.Collect();
        var result = await BuildCoreAsync(cancellationToken).ConfigureAwait(false);
        if (eagerSteps.StepsOfTrainingWithoutGradient is > 0 and var steps)
        {
            // BuildCoreAsync already handed the model and its engine lease to this
            // result. On rejection the caller never receives it to release either.
            using var rejected = result;
            var modelName = (result.Model ?? _model) is { } model ? ModelName(model) : "The model";
            throw new InvalidOperationException(
                $"{modelName} was not trained: none of its weights got a gradient in {steps} training steps. Check " +
                "that the training rows have the shape the model expects, and that not all of its weights are frozen.");
        }

        result.EagerTrainingReason = eagerSteps.Reason;
        result.EagerTrainingStepCount = eagerSteps.StepCount;
        return result;
    }

    // No error: a caller may already transform new images.
    private void NoteTransformedImages(AiModelResult<T, TInput, TOutput> result)
    {
        if (_dataLoader is not Data.Vision.ImageClassificationDataset<T> { HasTransform: true }) return;
        const string notice = "The model was trained on images that the transform of the ImageClassificationDataset changed. " +
            "Predict does not apply it: give new images the same transform first.";
        result.GetModelMetadata().SetProperty("NewInputsNotice", notice);
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildCoreAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (_dataLoader is not IStreamingDataLoader<T, TInput, TOutput>)
            ThrowIfStreamingTrainingConfigured("BuildAsync without a streaming data loader");
        RefuseTransformedDataLoader();
        ResetTrainingReport();
        ResetPerBuildRobustnessState();

        // The scope flows through every build route and its workers. Only the result retains the engine on success.
        using var lease = ApplyGpuConfigurationCore();
        using var engineScope = lease.Enter();
        using var created = CreateFactoryModel();
        ThrowIfRowDataNeverReachesTraining();
        ReportAccelerationIfRequested();
        var result = await BuildOnSelectedEngineAsync(cancellationToken).ConfigureAwait(false);
        result.BindModelEngine(lease, _gpuAccelerationConfig?.EnableForInference ?? true);
        created?.TransferToResult();
        return result;
    }

    private async Task<AiModelResult<T, TInput, TOutput>> BuildOnSelectedEngineAsync(CancellationToken cancellationToken)
    {

        // Propagate the builder's license key to ModelPersistenceGuard so it can
        // validate during serialize/deserialize operations within BuildAsync.
        using var licenseScope = Helpers.ModelPersistenceGuard.SetActiveLicenseKey(_licenseKey);

        // Apply gradient checkpointing to the model BEFORE any training runs.
        // The helper reads _memoryConfig and writes O(sqrt(N)) segment size
        // into the NeuralNetworkBase's lazy checkpointing field. Re-applied
        // after any code path that reassigns _model (e.g., AutoML).
        ApplyGradientCheckpointingFromMemoryConfig();

        // Apply weight-streaming overrides BEFORE any forward pass so the
        // model's first Predict / Train sees the user's intent (force-on,
        // force-off, or default auto-detect). Idempotent: no-op when the
        // user didn't call ConfigureWeightStreaming, and the model's own
        // ctor-time auto-detect already ran.
        ApplyWeightStreamingConfig();

        // Apply unified compilation, CUDA-Graph, derived-weight caching, precision-tier,
        // and Direct-PTX settings before any training or inference runs.
        ApplyCompilationSettings(setAsProcessDefault: true);

        // Deterministic-by-default: force bitwise-reproducible kernels unless
        // the caller opted out via AllowNondeterminism().
        AiDotNet.Tensors.Engines.AiDotNetEngine.SetDeterministicMode(!_allowNondeterminism);

        // Validate RAG pipeline composition if any RAG components were configured
        bool hasAnyRAG = _ragRetriever != null || _ragReranker != null || _ragGenerator != null
            || _queryProcessors != null || _graphStore != null || _knowledgeGraph != null;
        if (hasAnyRAG)
        {
            var ragValidation = RetrievalAugmentedGeneration.Configuration.PipelineValidator.ValidateRAGConfiguration(
                hasRetriever: _ragRetriever != null,
                hasReranker: _ragReranker != null,
                hasGenerator: _ragGenerator != null,
                hasQueryProcessors: _queryProcessors != null,
                hasDocumentStore: _graphStore != null,
                hasKnowledgeGraph: _knowledgeGraph != null,
                hasGraphStore: _graphStore != null);

            if (!ragValidation.IsValid)
            {
                throw new InvalidOperationException(
                    "RAG pipeline configuration is invalid:\n" +
                    string.Join("\n", ragValidation.Errors));
            }
        }

        AiModelResult<T, TInput, TOutput> result;

        // SAMPLE-OBJECTIVE PATH - Build(samples) on a model its paper trains on typed samples
        // (ISampleObjectiveModel: TTS models on TtsTrainingSample, MusicGen on MusicGenTrainingSample).
        if (_sampleObjectiveBuild is not null)
        {
            result = await _sampleObjectiveBuild(cancellationToken).ConfigureAwait(false);
            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // RL TRAINING PATH - check if RL options are configured with an environment
        if (_rlOptions?.Environment is not null)
        {
            // Use episodes from options (default: 1000)
            int episodes = _rlOptions.Episodes;
            bool verbose = _rlOptions.LogFrequency > 0;
            result = await BuildRLInternalAsync(episodes, verbose).ConfigureAwait(false);
            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // SELF-SUPERVISED / GENERATIVE TRAINING PATH - the model owns its objective
        // (e.g. diffusion noise prediction), so the supervised optimizer path (which fits
        // Predict(X) ≈ Y) cannot train it. Route it to a per-sample epoch loop that calls
        // the model's own Train. Detected by capability (ISelfSupervisedModel), not by type.
        // One that takes its own steps on a batch trains from a streaming loader in the streaming path below.
        if (_model is Interfaces.ISelfSupervisedModel
            && !(_model is IOwnTrainingSetup<T> && _dataLoader is IStreamingDataLoader<T, TInput, TOutput>))
        {
            try
            {
                result = await BuildSelfSupervisedInternalAsync(cancellationToken).ConfigureAwait(false);
            }
            finally
            {
                ReleaseModelOptimizer();
            }
            NoteTransformedImages(result);

            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // DATA LOADER PATH - check if data loader is configured and provides input/output data
        if (_dataLoader is IInputOutputDataLoader<T, TInput, TOutput> inputOutputLoader)
        {
            result = await BuildOnAllProcessesAsync(async () =>
            {
                // Load data if not already loaded
                if (!_dataLoader.IsLoaded)
                {
                    await _dataLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                }

                cancellationToken.ThrowIfCancellationRequested();

                // Get features and labels from the typed loader
                var features = inputOutputLoader.Features;
                var labels = inputOutputLoader.Labels;

                // Delegate to the internal supervised training method
                try
                {
                    return await BuildSupervisedInternalAsync(features, labels, cancellationToken).ConfigureAwait(false);
                }
                finally
                {
                    ReleaseModelOptimizer();
                }
            }).ConfigureAwait(false);
            NoteTransformedImages(result);

            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // STREAMING DATA LOADER PATH - check if data loader is a streaming loader
        if (_dataLoader is IStreamingDataLoader<T, TInput, TOutput> streamingLoader)
        {
            result = await BuildOnAllProcessesAsync(async () =>
            {
                // Load/prepare the streaming loader if not already loaded
                if (!_dataLoader.IsLoaded)
                {
                    await _dataLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
                }

                cancellationToken.ThrowIfCancellationRequested();

                // True streaming training - train on batches without materializing all data
                try
                {
                    return await BuildStreamingSupervisedAsync(streamingLoader, cancellationToken).ConfigureAwait(false);
                }
                finally
                {
                    ReleaseModelOptimizer();
                }
            }, streaming: true).ConfigureAwait(false);

            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // META-LEARNING PATH - check if meta-learner is configured
        if (_metaLearner is not null)
        {
            result = BuildMetaLearningInternalAsync();
            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // EVOLUTION PATH - a typed-genome run captured by ConfigureEvolution<TGenome>, or a program-evolution run
        // from ConfigureProgramEvolution. Evolutionary search has no training dataset and produces no fitted model,
        // so it cannot go through any of the training paths above and must be recognised before the inference-only
        // branches below, which would otherwise claim a builder that also configured a code model. The result
        // carries the search on AiModelResult.EvolutionSummary / ProgramEvolution / GetEvolutionRunResult<TGenome>()
        // and reports IsGenomeOnlyResult, so Predict fails loudly instead of returning something meaningless.
        // Unlike the supervised AutoML path, which still passes CancellationToken.None to its inner search, this
        // branch propagates the caller's token all the way into proposal, refinement, and evaluation.
        if (_evolutionRunner is not null || _programEvolutionOptions is not null)
        {
            return await BuildEvolutionInternalAsync(cancellationToken).ConfigureAwait(false);
        }

        // PROGRAM SYNTHESIS INFERENCE PATH - allow inference-only builds when a code model is configured.
        // This supports code-task workflows that do not require a training dataset, while keeping other
        // training paths explicit via ConfigureDataLoader/ConfigureReinforcementLearning/ConfigureMetaLearning.
        if (_programSynthesisModel is not null && _model is not null)
        {
            return BuildProgramSynthesisInferenceOnlyResult();
        }

        // #1834 IMAGE-SPACE PATH — caller configured only an image loader
        // (IDataLoader<ImageView<T>, PixelBatch<T>>) + an IImageTrainable model. No
        // standard supervised X/y data exists; the image-space branch inside
        // BuildSupervisedInternalAsync drives training via TrainOnImageBatch per iteration.
        // Route through a minimal image-only builder so preprocessing / splitting can be
        // skipped cleanly (no synthetic-data hacks that would confuse downstream metrics).
        if (_imageDataLoader is not null && _model is NeuralRadianceFields.Interfaces.IImageTrainable<T>)
        {
            result = await BuildImageOnlyInternalAsync(cancellationToken).ConfigureAwait(false);
            await RunBenchmarksIfConfiguredAsync(result).ConfigureAwait(false);
            return result;
        }

        // No training path configured
        throw new InvalidOperationException(
            "BuildAsync() requires one of the following to be configured first:\n" +
            "- ConfigureReinforcementLearning() for RL training\n" +
            "- ConfigureDataLoader() for supervised learning (row-scalar OR image-space)\n" +
            "- ConfigureMetaLearning() for meta-learning\n" +
            "- ConfigureProgramEvolution() to evolve source code, with ConfigureChatClient() for the model that\n" +
            "  proposes edits (test cases or an evaluator script on the options say how a candidate is scored)\n" +
            "- ConfigureEvolution<TGenome>(task, variation, ...) to evolve a candidate type of your own\n" +
            "For supervised learning, configure a data loader via ConfigureDataLoader() and then call BuildAsync().");
    }

    private AiModelResult<T, TInput, TOutput> BuildProgramSynthesisInferenceOnlyResult()
    {
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.ProgramSynthesisInference);

        // Preprocessing requires fitted statistics - for inference-only builds, the pipeline must be pre-fitted
        if (_preprocessingPipeline is not null && !_preprocessingPipeline.IsFitted)
        {
            throw new InvalidOperationException(
                "Inference-only builds require a pre-fitted preprocessing pipeline. " +
                "Either fit the pipeline on training data first, preprocess data externally, or omit ConfigurePreprocessing().");
        }

        // Wire document transformers for inference-only builds
        ConfigureDocumentTransformers(_model);

        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = _model ?? throw new InvalidOperationException("Model has not been configured. Call ConfigureModel() before BuildForInference().")
        };

        // Inference-only path has no training data — pipeline must be
        // pre-fitted. The shared helper throws with a clear diagnostic if
        // postprocessing is configured but unfit (review #1368 C6WJG).
        FitPostprocessingIfNeeded(optimizationResult.BestSolution, default, nameof(BuildProgramSynthesisInferenceOnlyResult));

        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            PreprocessingInfo = _preprocessingPipeline is not null && _preprocessingPipeline.IsFitted
                ? new PreprocessingInfo<T, TInput, TOutput>(_preprocessingPipeline)
                : null,
            PostprocessingPipeline = _postprocessingPipeline,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            InferenceOptimizationConfig = _inferenceOptimizationConfig,
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            AugmentationConfig = _augmentationConfig,
            SegmentationVisualization = _segmentationVisualizationConfig,
            ReasoningConfig = _reasoningConfig,
            DeploymentConfiguration = deploymentConfig,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            PromptTemplate = null,
            PromptOptimizer = null,
            FewShotExampleSelector = null,
            PromptAnalyzer = null,
            PromptCompressor = null,
            MemoryConfig = _memoryConfig,
            // Mirror the supervised / AutoML / RL result builders: surface
            // the streaming report when the inference-only model is itself
            // a NeuralNetworkBase that auto-detected (or the caller forced)
            // streaming. Inference-only builds still benefit from streaming
            // for very large models served read-only, so the telemetry
            // shouldn't go missing on this path.
            WeightStreamingReport = BuildWeightStreamingReport(),
        };

        var programSynthesisResult = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(options));
        ProcessKnowledgeGraphOptions(programSynthesisResult);
        AttachSafetyPipeline(programSynthesisResult);
        AttachAdversarialRobustness(programSynthesisResult);
        return programSynthesisResult;
    }

    private void AttachSafetyPipeline(AiModelResult<T, TInput, TOutput> result)
    {
        // The content moderation group of ConfigureAdversarialRobustness fills the unset text settings.
        MergeContentModerationIntoSafetyConfig();
        if (_safetyPipelineConfig != null)
        {
            result.SafetyPipeline = AiDotNet.Safety.SafetyPipelineFactory<T>.Create(_safetyPipelineConfig);
        }
    }

    /// <summary>
    /// Threads any <see cref="_adversarialRobustnessConfiguration"/> set via
    /// <see cref="ConfigureAdversarialRobustness"/>, and any defense set via
    /// <see cref="ConfigureAdversarialDefense"/>, into the constructed
    /// <see cref="AiModelResult{T, TInput, TOutput}"/> so the runtime
    /// adversarial-robustness API (<c>PredictWithDefense</c>,
    /// <c>EvaluateRobustness</c>) actually picks up the user's settings.
    /// </summary>
    /// <remarks>
    /// Prior to this method the <see cref="ConfigureAdversarialRobustness"/>
    /// call only stored the configuration in
    /// <see cref="_adversarialRobustnessConfiguration"/>; the field was never
    /// read elsewhere, so the call had no observable effect (issue #1357 —
    /// "ConfigureAdversarialRobustness stores config, never consumes it").
    /// This method mirrors <see cref="AttachSafetyPipeline"/> and is invoked
    /// from every Build path so per-sample-train consumers also see the
    /// configuration on the returned result.
    /// </remarks>
    private void AttachAdversarialRobustness(AiModelResult<T, TInput, TOutput> result)
    {
        // An explicit ConfigureAdversarialRobustness(Enabled = false) is an opt-out of
        // adversarial robustness as a whole — including any standalone
        // ConfigureAdversarialDefense call. Attach nothing.
        if (_adversarialRobustnessConfiguration is not null && !_adversarialRobustnessConfiguration.Enabled)
        {
            return;
        }

        // A defense named via ConfigureAdversarialDefense is the more specific statement of
        // intent, so it wins over a configuration's CustomDefense. Prior to this read,
        // _configuredAdversarialDefense was written by ConfigureAdversarialDefense and read
        // nowhere in the repository: the method was a total no-op, as was the YAML
        // "AdversarialDefense" path that routes through it (YamlConfigApplier).
        var defense = _configuredAdversarialDefense ?? _adversarialRobustnessConfiguration?.CustomDefense;

        // Surface the underlying options so EvaluateRobustness / PredictWithDefense can read
        // them at inference time even when no custom defense was supplied. Only when a
        // configuration actually exists — a standalone defense needs no options object, and
        // synthesising one would misreport what the caller configured.
        if (_adversarialRobustnessConfiguration is not null)
        {
            result.SetAdversarialRobustnessOptions(_adversarialRobustnessConfiguration.Options);
        }

        // A defense whose defended model already replaced the result's model must not preprocess a second time in
        // PredictWithDefense. Without any defense, UseInputPreprocessing alone attaches the preprocessing defense.
        if (defense is null && !_adversarialDefenseAppliedToModel
            && _adversarialRobustnessConfiguration is { Options.UseInputPreprocessing: true } preprocessingOnly)
        {
            var preprocessingOptions = ToAdversarialDefenseOptions(preprocessingOnly.Options);
            preprocessingOptions.TrainingEpochs = 0;
            defense = new AiDotNet.AdversarialRobustness.Defenses.AdversarialTraining<T, TInput, TOutput>(preprocessingOptions);
        }

        if (defense is not null && !(_adversarialDefenseAppliedToModel && ReferenceEquals(defense, _adversarialRobustnessConfiguration?.CustomDefense)))
        {
            result.SetAdversarialDefense(defense);
        }

        AttachConfiguredRobustness(result);
    }

    private void ProcessKnowledgeGraphOptions(AiModelResult<T, TInput, TOutput> result)
    {
        if (_knowledgeGraphOptions == null)
            return;

        if (_knowledgeGraph == null)
        {
            throw new InvalidOperationException(
                "KnowledgeGraph options were configured via ConfigureKnowledgeGraph(), " +
                "but no KnowledgeGraph instance was provided. " +
                "Call ConfigureRetrievalAugmentedGeneration() to set up the KnowledgeGraph, then ConfigureKnowledgeGraph() to enable advanced features.");
        }

        var kgResult = new Models.Results.KnowledgeGraphResult<T>();

        // Run KG construction from text if configured
        if (_knowledgeGraphOptions.ConstructionTexts != null &&
            _knowledgeGraphOptions.ConstructionTexts.Count > 0)
        {
            var constructor = new AiDotNet.RetrievalAugmentedGeneration.Graph.Construction.KGConstructor<T>();
            foreach (var text in _knowledgeGraphOptions.ConstructionTexts)
            {
                if (!string.IsNullOrWhiteSpace(text))
                {
                    constructor.ConstructFromText(text, _knowledgeGraph, _knowledgeGraphOptions.ConstructionOptions);
                }
            }
        }

        var needsLinkPrediction = _knowledgeGraphOptions.GetEffectiveEnableLinkPrediction();
        var needsTraining = _knowledgeGraphOptions.GetEffectiveTrainEmbeddings();

        if (needsLinkPrediction && !needsTraining)
        {
            throw new InvalidOperationException(
                "EnableLinkPrediction requires TrainEmbeddings to be true. " +
                "Link prediction evaluation needs a trained embedding model.");
        }

        List<GraphEdge<T>>? testEdges = null;
        KnowledgeGraph<T> trainingGraph = _knowledgeGraph;

        // Split edges for evaluation when both link prediction and training are enabled.
        if (needsLinkPrediction && needsTraining)
        {
            var allEdges = _knowledgeGraph.GetAllEdges().ToList();
            var testFraction = _knowledgeGraphOptions.GetEffectiveLinkPredictionTestFraction();
            var maxTestEdges = _knowledgeGraphOptions.GetEffectiveLinkPredictionMaxTestEdges();
            int testSize = Math.Min((int)Math.Round(allEdges.Count * testFraction), maxTestEdges);

            // Ensure at least 5 edges remain for training after the split
            const int minTrainingEdges = 5;
            if (testSize > 0 && allEdges.Count - testSize >= minTrainingEdges)
            {
                // Shuffle edges for a random split using seed from embedding options if available
                var splitRng = _knowledgeGraphOptions.EmbeddingOptions?.Seed is int seed
                    ? RandomHelper.CreateSeededRandom(seed)
                    : RandomHelper.CreateSecureRandom();
                for (int i = allEdges.Count - 1; i > 0; i--)
                {
                    int j = splitRng.Next(i + 1);
                    (allEdges[i], allEdges[j]) = (allEdges[j], allEdges[i]);
                }

                testEdges = allEdges.GetRange(allEdges.Count - testSize, testSize);
                var trainEdges = allEdges.GetRange(0, allEdges.Count - testSize);

                // Build a training-only graph (same nodes, fewer edges)
                trainingGraph = new KnowledgeGraph<T>();
                foreach (var node in _knowledgeGraph.GetAllNodes())
                    trainingGraph.AddNode(node);
                foreach (var edge in trainEdges)
                    trainingGraph.AddEdge(edge);
            }
        }

        // Train embeddings if requested
        if (_knowledgeGraphOptions.GetEffectiveTrainEmbeddings())
        {
            var embedding = CreateEmbeddingModel(_knowledgeGraphOptions.GetEffectiveEmbeddingType());
            var trainingResult = embedding.Train(trainingGraph, _knowledgeGraphOptions.EmbeddingOptions);
            kgResult.EmbeddingTrainingResult = trainingResult;
            kgResult.TrainedEmbedding = embedding;
        }

        // Set up GraphRAG options with mode from KG options
        var ragOptions = _knowledgeGraphOptions.GraphRAGOptions ?? new GraphRAGOptions();
        if (_knowledgeGraphOptions.GraphRAGMode.HasValue)
        {
            ragOptions.Mode = _knowledgeGraphOptions.GraphRAGMode.Value;
        }

        // Create EnhancedGraphRAG (uses full graph for retrieval)
        var enhancedRAG = new EnhancedGraphRAG<T>(_knowledgeGraph, ragOptions);

        // Build community index for Global/Drift modes
        var effectiveMode = ragOptions.Mode ?? Enums.GraphRAGMode.Local;
        if (effectiveMode == Enums.GraphRAGMode.Global || effectiveMode == Enums.GraphRAGMode.Drift)
        {
            enhancedRAG.BuildCommunityIndex();
            kgResult.CommunityStructure = enhancedRAG.CommunityStructure;

            // Generate community summaries
            if (kgResult.CommunityStructure != null)
            {
                var summarizer = new CommunitySummarizer<T>();
                kgResult.CommunitySummaries = summarizer.Summarize(_knowledgeGraph, kgResult.CommunityStructure);
            }
        }

        kgResult.EnhancedGraphRAG = enhancedRAG;

        // Run link prediction evaluation on held-out test edges
        if (needsLinkPrediction && kgResult.TrainedEmbedding != null && testEdges != null && testEdges.Count > 0)
        {
            var predictor = new LinkPredictor<T>(kgResult.TrainedEmbedding);
            var testTriples = testEdges.Select(e => (e.SourceId, e.RelationType, e.TargetId));

            // Evaluate against the full graph (standard filtered setting)
            kgResult.LinkPredictionEvaluation = predictor.EvaluateModel(_knowledgeGraph, testTriples);
        }

        result.KnowledgeGraphResult = kgResult;
    }

    private static IKnowledgeGraphEmbedding<T> CreateEmbeddingModel(KGEmbeddingType embeddingType)
    {
        return embeddingType switch
        {
            KGEmbeddingType.TransE => new TransEEmbedding<T>(),
            KGEmbeddingType.RotatE => new RotatEEmbedding<T>(),
            KGEmbeddingType.ComplEx => new ComplExEmbedding<T>(),
            KGEmbeddingType.DistMult => new DistMultEmbedding<T>(),
            KGEmbeddingType.TemporalTransE => new TemporalTransEEmbedding<T>(),
            _ => throw new NotSupportedException(
                $"Unknown KGEmbeddingType '{embeddingType}'. " +
                $"Supported types: {string.Join(", ", Enum.GetNames(typeof(KGEmbeddingType)))}")
        };
    }

    private Task RunBenchmarksIfConfiguredAsync(AiModelResult<T, TInput, TOutput> result)
    {
        if (_benchmarkingOptions is null || _benchmarkingOptions.Suites is null || _benchmarkingOptions.Suites.Length == 0)
        {
            return Task.CompletedTask;
        }

        return result.EvaluateBenchmarksAsync(_benchmarkingOptions);
    }


    private AutoMLRunSummary CreateAutoMLRunSummary(DateTimeOffset startedUtc, DateTimeOffset endedUtc)
    {
        if (_autoMLModel is null)
        {
            throw new InvalidOperationException("AutoML summary requested but AutoML is not configured.");
        }

        MetricType metric = MetricType.Accuracy;
        bool maximize = true;

        if (_autoMLModel is AiDotNet.AutoML.AutoMLModelBase<T, TInput, TOutput> baseAutoML)
        {
            metric = baseAutoML.OptimizationMetric;
            maximize = baseAutoML.MaximizeOptimizationMetric;
        }
        else if (_autoMLOptions?.OptimizationMetricOverride is MetricType overrideMetric)
        {
            metric = overrideMetric;
            maximize = IsHigherBetter(metric);
        }

        var summary = new AutoMLRunSummary
        {
            SearchStrategy = _autoMLOptions?.SearchStrategy,
            TimeLimit = _autoMLModel.TimeLimit,
            TrialLimit = _autoMLModel.TrialLimit,
            OptimizationMetric = metric,
            MaximizeMetric = maximize,
            BestScore = _autoMLModel.BestScore,
            UsedEnsemble = _autoMLModel.BestModel is AiDotNet.AutoML.AutoMLEnsembleModel<T>,
            EnsembleSize = _autoMLModel.BestModel is AiDotNet.AutoML.AutoMLEnsembleModel<T> ensemble ? ensemble.Members.Count : null,
            SearchStartedUtc = startedUtc,
            SearchEndedUtc = endedUtc
        };

        foreach (var trial in _autoMLModel.GetTrialHistory())
        {
            summary.Trials.Add(new AutoMLTrialSummary
            {
                TrialId = trial.TrialId,
                Score = trial.Score,
                Duration = trial.Duration,
                CompletedUtc = trial.Timestamp,
                Success = trial.Success,
                ErrorMessage = trial.ErrorMessage
            });
        }

        return summary;
    }

    /// <summary>
    /// Internal method that performs meta-learning training.
    /// This contains all the core meta-learning logic.
    /// </summary>
    /// <returns>A task that represents the asynchronous operation, containing the trained meta-learner result.</returns>
    private AiModelResult<T, TInput, TOutput> BuildMetaLearningInternalAsync()
    {
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.MetaLearning);

        // META-LEARNING TRAINING PATH

        // Create profiler session if profiling is enabled
        var profilerSession = CreateProfilerSession();
        using var _ = profilerSession?.Scope("BuildMetaLearningInternalAsync");

        // Apply memory management configuration (gradient checkpointing, etc.)
        ApplyMemoryConfiguration();

        // Validate meta-learner is configured (should be checked by caller, but defensive)
        if (_metaLearner is null)
        {
            throw new InvalidOperationException(
                "BuildMetaLearningInternalAsync requires ConfigureMetaLearning() to be called first.");
        }

        // Perform meta-training using parameters from config (specified during meta-learner construction)
        var metaResult = _metaLearner.Train();

        // Meta-learning has no single training-X tensor (the meta-learner
        // trains over a distribution of tasks). The shared helper throws a
        // clear diagnostic when postprocessing is configured but unfit
        // here, redirecting the user to pre-fit (review #1368 C6WJG).
        FitPostprocessingIfNeeded(null, default, nameof(BuildMetaLearningInternalAsync));

        // Create deployment configuration from individual configs
        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        // Create AiModelResult with meta-learning options
        var metaOptions = new AiModelResultOptions<T, TInput, TOutput>
        {
            MetaLearner = _metaLearner,
            MetaTrainingResult = metaResult,
            PostprocessingPipeline = _postprocessingPipeline,
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            SegmentationVisualization = _segmentationVisualizationConfig,
            LoRAConfiguration = _loraConfiguration,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            DeploymentConfiguration = deploymentConfig,
            ReasoningConfig = _reasoningConfig,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            PromptTemplate = null,
            PromptOptimizer = null,
            FewShotExampleSelector = null,
            PromptAnalyzer = null,
            PromptCompressor = null,
            ProfilingReport = profilerSession?.GetReport(),
            WeightStreamingReport = BuildWeightStreamingReport(),
            MemoryConfig = _memoryConfig
        };

        var result = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(metaOptions));
        ProcessKnowledgeGraphOptions(result);
        AttachSafetyPipeline(result);
        AttachAdversarialRobustness(result);

        return result;
    }

    private (IRLAgent<T> Agent, AutoMLRunSummary Summary) SelectRLAgentWithAutoML(RLTrainingOptions<T> rlTrainingOptions)
    {
        if (_autoMLOptions is null || _autoMLOptions.TaskFamilyOverride != AutoMLTaskFamily.ReinforcementLearning)
        {
            throw new InvalidOperationException("RL AutoML was requested but AutoML options are not configured for reinforcement learning.");
        }

        if (rlTrainingOptions.Environment is null)
        {
            throw new ArgumentException("RL training options must include a valid Environment.", nameof(rlTrainingOptions));
        }

        if (typeof(TInput) != typeof(AiDotNet.Tensors.LinearAlgebra.Vector<T>) || typeof(TOutput) != typeof(AiDotNet.Tensors.LinearAlgebra.Vector<T>))
        {
            throw new InvalidOperationException(
                $"RL AutoML requires AiModelBuilder<T, Vector<T>, Vector<T>>. Received {typeof(TInput).Name}/{typeof(TOutput).Name}.");
        }

        if (_autoMLOptions.SearchStrategy != AutoMLSearchStrategy.RandomSearch)
        {
            throw new NotSupportedException(
                $"RL AutoML currently supports only '{AutoMLSearchStrategy.RandomSearch}'. Received '{_autoMLOptions.SearchStrategy}'.");
        }

        var (defaultTimeLimit, defaultTrialLimit) = AiDotNet.AutoML.AutoMLBudgetDefaults.Resolve(_autoMLOptions.Budget.Preset);
        var timeLimit = _autoMLOptions.Budget.TimeLimitOverride ?? defaultTimeLimit;
        var trialLimit = _autoMLOptions.Budget.TrialLimitOverride ?? defaultTrialLimit;

        var rlAutoOptions = _autoMLOptions.ReinforcementLearning ?? new RLAutoMLOptions<T>();
        var maxSteps = rlAutoOptions.MaxStepsPerEpisodeOverride ?? rlTrainingOptions.MaxStepsPerEpisode;

        if (rlTrainingOptions.Seed.HasValue)
        {
            rlTrainingOptions.Environment.Seed(rlTrainingOptions.Seed.Value);
        }

        var search = new AiDotNet.AutoML.RL.RandomSearchRLAutoML<T>(
            rlTrainingOptions.Environment,
            rlAutoOptions,
            timeLimit,
            trialLimit,
            maxSteps,
            rlTrainingOptions.Seed);

        return search.Search();
    }

#pragma warning disable CS1998
    // ── SELF-SUPERVISED / GENERATIVE TRAINING ────────────────────────────────
    // Trains a model that owns its objective (ISelfSupervisedModel, e.g. diffusion).
    // Runs epochs over the data calling model.Train(sample, sample) per sample — the model
    // turns each sample into its own learning signal (diffusion: add noise at a random
    // timestep, learn to predict it). Epochs come from the configured optimizer's
    // MaxIterations, else a sensible default.
    private async Task<AiModelResult<T, TInput, TOutput>> BuildSelfSupervisedInternalAsync(
        CancellationToken cancellationToken)
    {
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.SelfSupervised);

        var profilerSession = CreateProfilerSession();
        using var _ = profilerSession?.Scope("BuildSelfSupervisedInternalAsync");

        ApplyMemoryConfiguration();

        if (_model is not IFullModel<T, TInput, TOutput> model)
        {
            throw new InvalidOperationException(
                "Self-supervised training requires a model configured via ConfigureModel(...).");
        }
        if (!typeof(TOutput).IsAssignableFrom(typeof(TInput)))
        {
            throw new InvalidOperationException(
                $"Self-supervised training requires TInput to be assignable to TOutput (got {typeof(TInput).Name}/{typeof(TOutput).Name}); " +
                "the model derives its training target from the input sample.");
        }

        var samples = await GatherSelfSupervisedSamplesAsync(cancellationToken).ConfigureAwait(false);
        if (samples.Count == 0)
        {
            throw new InvalidOperationException(
                "Self-supervised training has no data. Provide samples via ConfigureDataLoader(...).");
        }

        var firstSample = samples.FirstOrDefault(sample => sample is not null);
        if (firstSample is null)
        {
            throw new InvalidOperationException(
                "Self-supervised training data contains only null samples.");
        }

        if (_preprocessingPipeline is not null)
        {
            if (!_preprocessingPipeline.IsFitted)
            {
                if (samples.Count > 1
                    && samples[0] is Tensor<T>
                    && samples.All(sample => sample is Tensor<T>)
                    && TryStackTensorBatch(samples.Cast<Tensor<T>>().ToArray(), out var batchedForFit)
                    && batchedForFit is TInput typedBatch)
                {
                    _preprocessingPipeline.Fit(typedBatch);
                }
                else
                {
                    _preprocessingPipeline.Fit(firstSample);
                }
            }

            for (int i = 0; i < samples.Count; i++)
            {
                if (samples[i] is null) continue;
                samples[i] = _preprocessingPipeline.Transform(samples[i]);
            }
        }

        var targets = new List<TOutput>(samples.Count);
        foreach (var sample in samples)
        {
            if (sample is null)
            {
                throw new InvalidOperationException(
                    "Self-supervised training data contains a null sample.");
            }

            targets.Add((TOutput)(object)sample);
        }

        if (_targetPipeline is not null)
        {
            if (!_targetPipeline.IsFitted)
            {
                if (targets.Count > 1
                    && targets[0] is Tensor<T>
                    && targets.All(target => target is Tensor<T>)
                    && TryStackTensorBatch(targets.Cast<Tensor<T>>().ToArray(), out var batchedTargets)
                    && batchedTargets is TOutput typedTargets)
                {
                    _targetPipeline.Fit(typedTargets);
                }
                else
                {
                    _targetPipeline.Fit(targets[0]);
                }
            }

            for (int i = 0; i < targets.Count; i++)
            {
                targets[i] = _targetPipeline.Transform(targets[i]);
            }
        }

        var preprocessingInfo = _preprocessingPipeline is not null || _targetPipeline is not null
            ? new PreprocessingInfo<T, TInput, TOutput>
            {
                Pipeline = _preprocessingPipeline,
                TargetPipeline = _targetPipeline,
            }
            : null;

        // Without a configured optimizer the epochs are those of the model's own, or of its paper.
        AdoptModelOptimizer();
        long? maxSteps = ApplyTrainingLength(_optimizer?.GetOptions(), samples.Count, lengthSetElsewhere: false);
        int epochs = _optimizer is not null
            ? Math.Max(1, _optimizer.GetOptions().MaxIterations)
            : 100;
        var ownSetup = model as IOwnTrainingSetup<T>;
        var run = ownSetup is null
            ? null
            : new DirectTrainingRun(this, model, ownSetup, _optimizer, evaluationData: null, epochBridge: null);
        var numOps = MathHelper.GetNumericOperations<T>();
        int trainedSamples = 0;

        var rng = _allowNondeterminism ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom() : AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        for (int epoch = 0; epoch < epochs && !(trainedSamples >= maxSteps); epoch++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            T lossSum = numOps.Zero;
            int epochStart = trainedSamples;
            foreach (int index in Enumerable.Range(0, samples.Count).OrderBy(_ => rng.Next()))
            {
                if (trainedSamples >= maxSteps) break;
                var sample = samples[index];
                if (sample is null) continue;
                // Self-supervised: the target is ignored — the model derives its own objective
                // from the input (e.g. diffusion adds noise and predicts it). Self-supervised
                // models use compatible input/output types, so the input-derived target doubles
                // as the expected-output argument.
                model.Train(sample, targets[index]);
                trainedSamples++;
                if (ownSetup is not null) lossSum = AddLossScalars(lossSum, ownSetup.GetLastLoss());
            }

            T meanLoss = numOps.Divide(lossSum, numOps.FromDouble(Math.Max(1, trainedSamples - epochStart)));
            if (run is not null && !run.EndEpoch(epoch, meanLoss, () => meanLoss)) break;
        }

        run?.Finish();

        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = model,
            Iterations = trainedSamples
        };

        QuantizationInfo? quantizationInfo = null;
        AiDotNet.Diagnostics.QuantizationRetentionReport? quantizationRetentionReport = null;
        if (_quantizer != null)
        {
            ValidateQuantizationConfiguration(optimizationResult.BestSolution, _quantizer);
            int calibrationSampleCount = _quantizer.Configuration.NumCalibrationSamples;
            var calibrationData = samples.Take(Math.Min(calibrationSampleCount, samples.Count));
            var (quantizedModel, quantizationInfoResult, retentionReportResult) = ApplyQuantizationIfConfigured(
                optimizationResult.BestSolution,
                _quantizer,
                calibrationData);

            if (quantizedModel != null && quantizationInfoResult != null)
            {
                optimizationResult.BestSolution = quantizedModel;
                quantizationInfo = quantizationInfoResult;
                quantizationRetentionReport = retentionReportResult;
            }
        }

        var postprocessingTrainingInput = samples[0];
        if (samples.Count > 1
            && samples[0] is Tensor<T>
            && samples.All(sample => sample is Tensor<T>)
            && TryStackTensorBatch(samples.Cast<Tensor<T>>().ToArray(), out var batchedPostprocessingInput)
            && batchedPostprocessingInput is TInput typedPostprocessingInput)
        {
            postprocessingTrainingInput = typedPostprocessingInput;
        }

        FitPostprocessingIfNeeded(
            optimizationResult.BestSolution,
            postprocessingTrainingInput,
            nameof(BuildSelfSupervisedInternalAsync));

        return CreateOwnObjectiveResult(
            optimizationResult,
            preprocessingInfo,
            quantizationInfo,
            profilerSession,
            quantizationRetentionReport: quantizationRetentionReport);
    }

    // The result for a model trained on its own objective (the self-supervised and sample-objective paths): the
    // trained model with the builder's deployment, inference and safety configuration attached, and no
    // supervised error statistics, because there is no target to compare a prediction with.
    private AiModelResult<T, TInput, TOutput> CreateOwnObjectiveResult(
        OptimizationResult<T, TInput, TOutput> optimizationResult,
        PreprocessingInfo<T, TInput, TOutput>? preprocessingInfo,
        QuantizationInfo? quantizationInfo,
        ProfilerSession? profilerSession,
        Dictionary<string, List<double>>? trainingMetricsHistory = null,
        bool earlyStopTriggered = false,
        string? stopReason = null,
        AiDotNet.Diagnostics.QuantizationRetentionReport? quantizationRetentionReport = null)
    {
        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        var options = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            TextVectorizer = _configuredTextVectorizer,
            EmbeddingModel = _configuredEmbeddingModel,
            PreprocessingInfo = preprocessingInfo,
            PostprocessingPipeline = _postprocessingPipeline,
            KnowledgeDistillationOptions = _knowledgeDistillationOptions,
            QuantizationInfo = quantizationInfo,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            LoRAConfiguration = _loraConfiguration,
            DeploymentConfiguration = deploymentConfig,
            InferenceOptimizationConfig = _inferenceOptimizationConfig,
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            AugmentationConfig = _augmentationConfig,
            SegmentationVisualization = _segmentationVisualizationConfig,
            ReasoningConfig = _reasoningConfig,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            PromptTemplate = null,
            PromptOptimizer = null,
            FewShotExampleSelector = null,
            PromptAnalyzer = null,
            PromptCompressor = null,
            ProfilingReport = profilerSession?.GetReport(),
            WeightStreamingReport = BuildWeightStreamingReport(),
            MemoryConfig = _memoryConfig,
            TrainingMetricsHistory = trainingMetricsHistory,
            EarlyStopTriggered = earlyStopTriggered,
            StopReason = stopReason
        };

        var result = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(options));
        result.QuantizationRetentionReport = quantizationRetentionReport;
        result.SetUncertaintyQuantificationOptions(_uncertaintyQuantificationOptions);
        ProcessKnowledgeGraphOptions(result);
        AttachSafetyPipeline(result);
        AttachAdversarialRobustness(result);

        return result;
    }

    // Materialize per-sample inputs from the configured data loader for self-supervised
    // training, splitting a batched tensor along its leading (batch) dimension.
    private async Task<List<TInput>> GatherSelfSupervisedSamplesAsync(CancellationToken cancellationToken)
    {
        var samples = new List<TInput>();
        if (_dataLoader is IInputOutputDataLoader<T, TInput, TOutput> loader)
        {
            if (!_dataLoader.IsLoaded)
            {
                await _dataLoader.LoadAsync(cancellationToken).ConfigureAwait(false);
            }
            SplitBatchedSamples(loader.Features, samples);
        }
        return samples;
    }

    // Split a batched TInput into per-sample TInputs: Tensor<T> [N, …] → N × [1, …];
    // otherwise treat the value as a single sample.
    private static void SplitBatchedSamples(TInput features, List<TInput> into)
    {
        if (features is Tensor<T> t && t.Shape.Length >= 2 && t.Shape[0] > 0)
        {
            int n = t.Shape[0];
            int stride = 1;
            for (int d = 1; d < t.Shape.Length; d++) stride *= t.Shape[d];
            var data = t.ToVector();
            var sampleShape = new int[t.Shape.Length];
            sampleShape[0] = 1;
            for (int d = 1; d < t.Shape.Length; d++) sampleShape[d] = t.Shape[d];
            for (int k = 0; k < n; k++)
            {
                var v = data.GetSubVector(k * stride, stride);
                if (new Tensor<T>(sampleShape, v) is TInput ti) into.Add(ti);
            }
        }
        else if (features is not null)
        {
            into.Add(features);
        }
    }

    /// <summary>
    /// Builds the reward shaper the RL options ask for: a state potential, or a one-output teacher's value used as the
    /// potential; null when neither is set.
    /// </summary>
    private static AiDotNet.ReinforcementLearning.RewardShaping.PotentialBasedRewardShaper<T>? CreateRewardShaper(
        RLTrainingOptions<T> options)
    {
        if (options.RewardShapingPotential is not null && options.RewardShapingTeacher is not null)
            throw new InvalidOperationException(
                "Set RLTrainingOptions.RewardShapingPotential or RewardShapingTeacher, not both.");
        IStatePotential<T>? potential = options.RewardShapingPotential
            ?? (options.RewardShapingTeacher is { } teacher
                ? new AiDotNet.ReinforcementLearning.RewardShaping.TeacherValuePotential<T>(teacher)
                : null);
        return potential is null
            ? null
            : new AiDotNet.ReinforcementLearning.RewardShaping.PotentialBasedRewardShaper<T>(potential, options.RewardShapingDiscount);
    }

    /// <summary>
    /// Internal method that performs reinforcement learning training.
    /// This contains all the core RL training logic.
    /// </summary>
    /// <param name="episodes">Number of episodes to train for.</param>
    /// <param name="verbose">Whether to print training progress.</param>
    /// <returns>A task that represents the asynchronous operation, containing the trained RL agent result.</returns>
    private async Task<AiModelResult<T, TInput, TOutput>> BuildRLInternalAsync(int episodes, bool verbose)
    {
        RejectBuildTimeAdversarialTraining(RobustnessBuildPath.ReinforcementLearning);

        // RL TRAINING PATH

        // Create profiler session if profiling is enabled
        var profilerSession = CreateProfilerSession();
        using var _ = profilerSession?.Scope("BuildRLInternalAsync");

        // Apply memory management configuration (gradient checkpointing, etc.)
        ApplyMemoryConfiguration();

        // Validate RL options are configured
        if (_rlOptions?.Environment is null)
        {
            throw new InvalidOperationException(
                "BuildRLInternalAsync requires ConfigureReinforcementLearning() with a valid Environment.");
        }

        AutoMLRunSummary? autoMLSummary = null;

        // AutoML can optionally select an RL agent when TaskFamilyOverride is set to ReinforcementLearning.
        if (_model is null)
        {
            if (_autoMLOptions?.TaskFamilyOverride == AutoMLTaskFamily.ReinforcementLearning)
            {
                var (selectedAgent, summary) = SelectRLAgentWithAutoML(_rlOptions);
                _model = (IFullModel<T, TInput, TOutput>)selectedAgent;
                autoMLSummary = summary;
                // RL AutoML reassigns _model to whichever agent was selected.
                // Re-apply weight-streaming config (mirrors the supervised
                // AutoML path above) so the user's per-instance threshold /
                // Enabled override flows to the actual training instance.
                // Closes review-comment #1271.s-NU.
                ApplyWeightStreamingConfig();
            }
            else
            {
                throw new InvalidOperationException("Model (RL agent) must be specified using ConfigureModel().");
            }
        }

        if (_model is not IRLAgent<T> rlAgent)
            throw new InvalidOperationException(
                "The configured model must implement IRLAgent<T> for RL training. " +
                "Use RL agent types like DQNAgent, PPOAgent, SACAgent, etc.");

        // Track training metrics
        var episodeRewards = new List<T>();
        var losses = new List<T>();
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        int totalStepsAcrossEpisodes = 0;

        var numOps = MathHelper.GetNumericOperations<T>();

        // Invoke OnTrainingStart callback
        _rlOptions.OnTrainingStart?.Invoke();

        if (verbose)
        {
            Console.WriteLine($"Starting RL training for {episodes} episodes...");
            Console.WriteLine($"Environment: {_rlOptions.Environment.GetType().Name}");
            Console.WriteLine($"Agent: {rlAgent.GetType().Name}");
            Console.WriteLine();
        }

        // Resolve the exploration-strategy override. RLTrainingOptions.ExplorationStrategy and the
        // fluent ConfigureExplorationStrategy() feed the same seam; options win when both are set.
        // When present it REPLACES the agent's built-in exploration: the agent produces a greedy
        // action and the strategy decides the exploratory action (mirrors each policy taking an
        // IExplorationStrategy<T> and calling GetExplorationAction on its greedy choice). When null,
        // the agent's own SelectAction(explore: true) exploration is used, so default behaviour is
        // unchanged. Applying it here — where the facade owns action selection — is the only place
        // the value can actually reach training, since IRLAgent<T> exposes no policy object to inject
        // into and each agent implements exploration internally.
        var explorationStrategy = _rlOptions.ExplorationStrategy ?? _configuredExplorationStrategy;
        Random? explorationRng = explorationStrategy is null
            ? null
            : (_rlOptions.Seed.HasValue ? AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(_rlOptions.Seed.Value) : AiDotNet.Tensors.Helpers.RandomHelper.CreateSecureRandom());

        // Curiosity: an intrinsic-reward module adds a novelty bonus to each step's reward (order-
        // independent with ConfigureReinforcementLearning via the configured-field fallback).
        var intrinsicRewardModule = _rlOptions.IntrinsicRewardModule ?? _configuredIntrinsicRewardModule;
        double intrinsicRewardWeight = _rlOptions.IntrinsicRewardModule is not null
            ? _rlOptions.IntrinsicRewardWeight
            : _configuredIntrinsicRewardWeight;
        T intrinsicRewardScale = numOps.FromDouble(intrinsicRewardWeight);

        // Potential-based reward shaping: the agent stores r + gamma * Phi(s') - Phi(s) (Phi = 0 at a terminal state).
        var rewardShaper = CreateRewardShaper(_rlOptions);
        T intrinsicRewardSum = numOps.Zero;
        long intrinsicRewardCount = 0;

        // Training loop
        for (int episode = 0; episode < episodes; episode++)
        {
            var state = _rlOptions.Environment.Reset();
            rlAgent.ResetEpisode();
            explorationStrategy?.Reset();
            intrinsicRewardModule?.Reset();

            T episodeReward = numOps.Zero;
            int steps = 0;
            bool done = false;

            // Episode loop
            while (!done && steps < _rlOptions.MaxStepsPerEpisode)
            {
                // Select action. When an exploration strategy is configured it overrides the agent's
                // internal exploration: take the greedy (exploit) action and let the strategy inject
                // exploration. Otherwise use the agent's own exploration path.
                Vector<T> action;
                if (explorationStrategy is not null)
                {
                    var greedyAction = rlAgent.SelectAction(state, explore: false);
                    action = explorationStrategy.GetExplorationAction(
                        state, greedyAction, greedyAction.Length, (explorationRng ?? throw new InvalidOperationException("explorationRng is null where it is required.")));
                }
                else
                {
                    action = rlAgent.SelectAction(state, explore: true);
                }

                // Take step in environment
                var (nextState, reward, isDone, info) = _rlOptions.Environment.Step(action);

                // Curiosity: add a novelty bonus for the state reached, then learn it so it fades.
                if (intrinsicRewardModule is not null)
                {
                    var intrinsic = intrinsicRewardModule.ComputeIntrinsicReward(nextState);
                    intrinsicRewardModule.Update(nextState);
                    reward = numOps.Add(reward, numOps.Multiply(intrinsicRewardScale, intrinsic));
                    intrinsicRewardSum = numOps.Add(intrinsicRewardSum, intrinsic);
                    intrinsicRewardCount++;
                }

                // Store experience
                // Termination vs truncation (Gymnasium): an environment time limit, or the MaxStepsPerEpisode cap
                // reached in a non-terminal state, truncates the episode, and the agent bootstraps V(nextState).
                bool truncated = AiDotNet.ReinforcementLearning.Environments.EnvironmentInfoKeys.IsTruncated(info)
                    || (!isDone && steps + 1 >= _rlOptions.MaxStepsPerEpisode);
                bool terminated = isDone && !truncated;
                // A truncated episode bootstraps V(s'), so only a terminated one drops Phi(s').
                var experienceReward = rewardShaper is null
                    ? reward
                    : rewardShaper.ShapeTransition(reward, state, nextState, terminated);
                rlAgent.StoreExperience(state, action, experienceReward, nextState, terminated, truncated);

                // Train agent
                var loss = rlAgent.Train();
                bool didTrain = numOps.ToDouble(loss) > 0;
                if (didTrain)
                {
                    losses.Add(loss);
                }

                // Advance the exploration schedule (e.g. epsilon/noise decay) once per environment step.
                explorationStrategy?.Update();

                // Update for next step
                state = nextState;
                episodeReward = numOps.Add(episodeReward, reward);
                steps++;
                totalStepsAcrossEpisodes++;
                done = isDone;

                // Invoke OnStepComplete callback
                if (_rlOptions.OnStepComplete is not null)
                {
                    var stepMetrics = new RLStepMetrics<T>
                    {
                        Episode = episode + 1,
                        Step = steps,
                        TotalSteps = totalStepsAcrossEpisodes,
                        Reward = reward,
                        Loss = didTrain ? loss : default,
                        DidTrain = didTrain
                    };
                    _rlOptions.OnStepComplete(stepMetrics);
                }
            }

            episodeRewards.Add(episodeReward);

            // Calculate metrics for this episode
            var recentRewards = episodeRewards.Skip(Math.Max(0, episodeRewards.Count - 100)).Take(100).ToList();
            var avgRewardRecent = recentRewards.Count > 0
                ? StatisticsHelper<T>.CalculateMean(recentRewards)
                : numOps.Zero;

            var recentLosses = losses.Skip(Math.Max(0, losses.Count - 100)).Take(100).ToList();
            var avgLoss = recentLosses.Count > 0
                ? StatisticsHelper<T>.CalculateMean(recentLosses)
                : numOps.Zero;

            // Print progress
            if (verbose && (episode + 1) % Math.Max(1, episodes / 10) == 0)
            {
                Console.WriteLine($"Episode {episode + 1}/{episodes} | " +
                                  $"Avg Reward (last 100): {numOps.ToDouble(avgRewardRecent):F2} | " +
                                  $"Avg Loss: {numOps.ToDouble(avgLoss):F6} | " +
                                  $"Steps: {steps}");
            }

            // Invoke OnEpisodeComplete callback
            if (_rlOptions.OnEpisodeComplete is not null)
            {
                var episodeMetrics = new RLEpisodeMetrics<T>
                {
                    Episode = episode + 1,
                    TotalReward = episodeReward,
                    Steps = steps,
                    AverageLoss = avgLoss,
                    TerminatedNaturally = done,
                    AverageRewardRecent = avgRewardRecent,
                    ElapsedTime = stopwatch.Elapsed
                };
                _rlOptions.OnEpisodeComplete(episodeMetrics);
            }
        }

        // Stop timing
        stopwatch.Stop();

        // Calculate final summary metrics
        var finalRecentRewards = episodeRewards.Skip(Math.Max(0, episodeRewards.Count - 100)).Take(100).ToList();
        var finalAvgReward = finalRecentRewards.Count > 0
            ? StatisticsHelper<T>.CalculateMean(finalRecentRewards)
            : numOps.Zero;

        var overallAvgReward = episodeRewards.Count > 0
            ? StatisticsHelper<T>.CalculateMean(episodeRewards)
            : numOps.Zero;

        // The highest episode reward. Seeding the running max with zero reported 0 when every episode
        // reward was negative.
        var bestReward = episodeRewards.Count > 0
            ? AiDotNetEngine.Current.TensorMaxValue(Vector<T>.FromArray(episodeRewards.ToArray()).AsTensor())
            : numOps.Zero;

        var overallAvgLoss = losses.Count > 0
            ? StatisticsHelper<T>.CalculateMean(losses)
            : numOps.Zero;

        if (verbose)
        {
            Console.WriteLine();
            Console.WriteLine("Training completed!");
            Console.WriteLine($"Final average reward (last 100 episodes): {numOps.ToDouble(finalAvgReward):F2}");
        }

        // Invoke OnTrainingComplete callback
        if (_rlOptions.OnTrainingComplete is not null)
        {
            var summary = new RLTrainingSummary<T>
            {
                TotalEpisodes = episodes,
                TotalSteps = totalStepsAcrossEpisodes,
                AverageReward = overallAvgReward,
                BestReward = bestReward,
                FinalAverageReward = finalAvgReward,
                AverageLoss = overallAvgLoss,
                TotalTime = stopwatch.Elapsed,
                EarlyStopTriggered = false
            };
            _rlOptions.OnTrainingComplete(summary);
        }

        // Create optimization result for RL training
        var optimizationResult = new OptimizationResult<T, TInput, TOutput>
        {
            BestSolution = _model
        };

        // RL doesn't use preprocessing like supervised learning - set to null
        PreprocessingInfo<T, TInput, TOutput>? preprocessingInfo = null;

        // Create deployment configuration from individual configs
        var deploymentConfig = DeploymentConfiguration.Create(
            _quantizer?.Configuration,
            _cacheConfig,
            _versioningConfig,
            _abTestingConfig,
            _telemetryConfig,
            _exportConfig,
            _gpuAccelerationConfig,
            _compressionConfig,
            _profilingConfig);

        // RL has no single training-X tensor (the agent trains by acting in
        // an environment, not against a static dataset). The shared helper
        // throws a clear diagnostic when postprocessing is configured but
        // unfit here, redirecting the user to pre-fit (review #1368 C6WJG).
        FitPostprocessingIfNeeded(optimizationResult.BestSolution, default, nameof(BuildRLInternalAsync));

        // Return standard AiModelResult
        // Note: This Build() overload doesn't perform JIT compilation (only the main Build() does),
        // so JitCompiledFunction is not set
        var rlOptions = new AiModelResultOptions<T, TInput, TOutput>
        {
            OptimizationResult = optimizationResult,
            PreprocessingInfo = preprocessingInfo,
            PostprocessingPipeline = _postprocessingPipeline,
            AutoMLSummary = autoMLSummary,
            BiasDetector = _biasDetector,
            FairnessEvaluator = _fairnessEvaluator,
            InterpretabilityOptions = _interpretabilityOptions,
            RagRetriever = _ragRetriever,
            RagReranker = _ragReranker,
            RagGenerator = _ragGenerator,
            QueryProcessors = _queryProcessors,
            LoRAConfiguration = _loraConfiguration,
            DeploymentConfiguration = deploymentConfig,
            InferenceOptimizationConfig = _inferenceOptimizationConfig,
            JitCompilationConfig = _jitCompilationConfig,
            CompilationOptions = new CompilationOptions(_compilationOptions),
            AllowNondeterminism = _allowNondeterminism,
            SegmentationVisualization = _segmentationVisualizationConfig,
            ReasoningConfig = _reasoningConfig,
            KnowledgeGraph = _knowledgeGraph,
            GraphStore = _graphStore,
            HybridGraphRetriever = _hybridGraphRetriever,
            Tokenizer = _tokenizer,
            GenerationStopTokenIds = _generationStopTokenIds,
            TokenizationConfig = _tokenizationConfig,
            ProgramSynthesisModel = _programSynthesisModel,
            ProgramSynthesisServingClient = _programSynthesisServingClient,
            ProgramSynthesisServingClientOptions = _programSynthesisServingClientOptions,
            CodeSyntaxProvider = _codeSyntaxProvider,
            PromptTemplate = null,
            PromptOptimizer = null,
            FewShotExampleSelector = null,
            PromptAnalyzer = null,
            PromptCompressor = null,
            ProfilingReport = profilerSession?.GetReport(),
            WeightStreamingReport = BuildWeightStreamingReport(),
            MemoryConfig = _memoryConfig
        };

        var result = AttachDiagnostics(new AiModelResult<T, TInput, TOutput>(rlOptions));
        ProcessKnowledgeGraphOptions(result);
        AttachSafetyPipeline(result);
        AttachAdversarialRobustness(result);

        // Surface the mean intrinsic (curiosity) reward, so a caller can see how much novelty drove
        // training and watch it fade across runs as the environment becomes familiar.
        if (intrinsicRewardCount > 0)
        {
            result.SetConfiguredMetric("MeanIntrinsicReward", numOps.Divide(intrinsicRewardSum, numOps.FromDouble(intrinsicRewardCount)));
        }

        return result;
    }
#pragma warning restore CS1998

    /// <summary>
    /// Uses a trained model to make predictions on new data.
    /// </summary>
    /// <param name="newData">The matrix of new input features to predict outcomes for.</param>
    /// <param name="modelResult">The trained predictive model to use for making predictions.</param>
    /// <returns>A vector containing the predicted output values for each row in the input matrix.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> After training your model with the Build method, you can use this method to get
    /// predictions for new data. For example, if you trained a model to predict house prices based on features
    /// like size and location, you can now give it details of houses currently for sale (without knowing their prices)
    /// and the model will predict what their prices should be.
    ///
    /// The input matrix should have the same number of columns (features) as the data you used to train the model.
    /// </remarks>
    public TOutput Predict(TInput newData, AiModelResult<T, TInput, TOutput> modelResult)
    {
        return modelResult.Predict(newData);
    }

    /// <summary>
    /// Saves a trained model to a file so it can be used later without retraining.
    /// </summary>
    /// <param name="modelResult">The trained predictive model to save.</param>
    /// <param name="filePath">The file path where the model should be saved.</param>
    /// <remarks>
    /// <b>For Beginners:</b> Training a model can take time, so once you have a good model,
    /// you'll want to save it. This method lets you store your trained model in a file on your computer.
    /// Later, you can load this saved model and use it to make predictions without having to train it again.
    /// 
    /// Think of it like saving a document in a word processor - you can close the program and come back later
    /// to continue where you left off.
    /// </remarks>
    public void SaveModel(AiModelResult<T, TInput, TOutput> modelResult, string filePath)
    {
        if (modelResult is null)
        {
            throw new ArgumentNullException(nameof(modelResult));
        }

        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        using var engineScope = modelResult.EnterModelEngine(training: true);
        if (modelResult.Model is not Interfaces.IModelSerializer serializer)
        {
            throw new InvalidOperationException(
                "The model does not implement IModelSerializer. " +
                "Cannot save as encrypted AIMF format.");
        }

        int[] inputShape = modelResult.Model is Interfaces.IModelShape shape
            ? shape.GetInputShape()
            : Array.Empty<int>();
        int[] outputShape = modelResult.Model is Interfaces.IModelShape outShape
            ? outShape.GetOutputShape()
            : Array.Empty<int>();

        // Resolve encryption key: license key > build key > trial key
        string? resolvedKey = LicenseKeyResolver.Resolve(_licenseKey);
        byte[]? decryptionToken = null;
        bool isTrialOperation = false;

        if (_licenseKey is not null && resolvedKey is null)
        {
            // A license key was configured but could not be resolved — fail closed
            throw new InvalidOperationException(
                "A license key was configured but could not be resolved. " +
                "Verify the license key is valid. Cannot save model without a resolved key.");
        }

        if (resolvedKey is not null)
        {
            // Licensed user — always validate through LicenseValidator
            // This ensures env/file keys are also validated, not just keys with a ServerUrl
            var effectiveLicenseKey = _licenseKey ?? new AiDotNetLicenseKey(resolvedKey);
            var validator = new LicenseValidator(effectiveLicenseKey);
            var validationResult = validator.Validate();

            if (IsLicensedPersistence(validationResult, resolvedKey, LicenseCapabilities.ModelSave))
            {
                decryptionToken = validationResult.DecryptionToken;
            }
            else
            {
                // Active, but the license does not grant saving: the trial allowance applies, exactly as in
                // ModelPersistenceGuard.
                isTrialOperation = true;
                resolvedKey = GenerateTrialEncryptionKey();
            }
        }
        else
        {
            // No license key — this is a trial save
            isTrialOperation = true;
            // Use a deterministic trial encryption key derived from the machine fingerprint.
            resolvedKey = GenerateTrialEncryptionKey();
        }

        // A spent trial must refuse BEFORE anything is written: the operation is only counted after a successful
        // save, so checking afterwards would leave the file on disk even though the call throws.
        if (isTrialOperation && new TrialStateManager().GetStatus().IsExpired)
        {
            new TrialStateManager().RecordOperationOrThrow();
        }

        using (ModelPersistenceGuard.InternalOperation())
        {
            ModelLoader.SaveEncryptedWithMetadata(serializer, filePath, resolvedKey, inputShape, outputShape,
                SerializationFormat.Binary, dynamicShapeInfo: null, decryptionToken,
                ModelFileMetadata.FromExportConfig(_exportConfig, typeof(T)));
        }

        // Record trial operation only after save succeeded
        if (isTrialOperation)
        {
            var trialManager = new TrialStateManager();
            trialManager.RecordOperationOrThrow();
        }
    }

    /// <summary>
    /// Applies the persistence licensing rule (<see cref="ModelPersistenceGuard.IsLicensedFor"/>) to a
    /// builder save or load: true when the license grants <paramref name="capability"/> (or, while the
    /// server is unreachable, a recent signed online-validation receipt for this key granted it); false when
    /// the license is Active but does not grant it, so the caller falls back to the trial allowance; and a
    /// <see cref="Exceptions.LicenseRequiredException"/> for every other outcome.
    /// </summary>
    private static bool IsLicensedPersistence(LicenseValidationResult validationResult, string licenseKey, string capability)
    {
        if (ModelPersistenceGuard.IsLicensedFor(validationResult, licenseKey, capability))
        {
            LicensingTelemetryCollector.Instance.RecordLicensedOperation("persistence");
            return true;
        }

        if (validationResult.Status == LicenseKeyStatus.Active)
        {
            return false;
        }

        throw new Exceptions.LicenseRequiredException(
            validationResult.Status switch
            {
                LicenseKeyStatus.Expired => Exceptions.TrialExpirationReason.LicenseExpired,
                LicenseKeyStatus.SeatLimitReached => Exceptions.TrialExpirationReason.SeatLimitReached,
                _ => Exceptions.TrialExpirationReason.LicenseInvalid
            });
    }

    /// <summary>
    /// Generates a deterministic encryption key for trial-mode saves.
    /// The key is derived from the machine fingerprint so that trial models
    /// can be loaded on the same machine during the trial period.
    /// </summary>
    private static string GenerateTrialEncryptionKey()
    {
        string machineId = MachineFingerprint.GetMachineId();
        byte[] keyMaterial = System.Text.Encoding.UTF8.GetBytes("AiDotNet.Trial.EncKey.v1:" + machineId);

        using var sha = System.Security.Cryptography.SHA256.Create();
        byte[] hash = sha.ComputeHash(keyMaterial);

        return Convert.ToBase64String(hash);
    }

    /// <summary>
    /// Loads a previously saved model from a file.
    /// </summary>
    /// <param name="filePath">The file path where the model was saved.</param>
    /// <returns>The loaded predictive model that can be used to make predictions.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> This method lets you load a model that you previously saved using the SaveModel method.
    /// Once loaded, you can immediately use the model to make predictions without having to train it again.
    ///
    /// <b>Design Note:</b> SaveModel requires the model to implement <c>IModelSerializer</c> for encrypted saves,
    /// while LoadModel auto-detects the model type from the AIMF header via <c>ModelTypeRegistry</c>.
    /// This asymmetry is intentional: the save path needs the serializer to produce bytes,
    /// while the load path uses the type name embedded in the header to reconstruct the model.
    /// </remarks>
    public AiModelResult<T, TInput, TOutput> LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Model file not found: {filePath}", filePath);
        }

        using var lease = AcquireInferenceEngine();
        using var engineScope = lease.Enter();
        var loaded = LoadOnSelectedEngine(filePath);
        loaded.BindModelEngine(lease);
        return loaded;
    }

    private AiModelResult<T, TInput, TOutput> LoadOnSelectedEngine(string filePath)
    {

        // Resolve encryption key and validate license/trial
        string? resolvedKey = LicenseKeyResolver.Resolve(_licenseKey);
        byte[]? decryptionToken = null;
        bool isTrialLoad = false;

        if (_licenseKey is not null && resolvedKey is null)
        {
            throw new InvalidOperationException(
                "A license key was configured but could not be resolved. " +
                "Verify the license key is valid.");
        }

        if (resolvedKey is not null)
        {
            // Licensed user — always validate through LicenseValidator
            // This ensures env/file keys are also validated, not just keys with a ServerUrl
            var effectiveLicenseKey = _licenseKey ?? new AiDotNetLicenseKey(resolvedKey);
            var validator = new LicenseValidator(effectiveLicenseKey);
            var validationResult = validator.Validate();

            // LicenseCapabilities.None, as ModelPersistenceGuard.EnforceBeforeLoad: any valid license may load.
            if (IsLicensedPersistence(validationResult, resolvedKey, LicenseCapabilities.None))
            {
                decryptionToken = validationResult.DecryptionToken;
            }
            else
            {
                // Unreachable for loads (no capability is required); kept so the rule stays symmetrical.
                isTrialLoad = true;
                resolvedKey = GenerateTrialEncryptionKey();
            }
        }
        else
        {
            // No license key — this is a trial load
            isTrialLoad = true;
            resolvedKey = GenerateTrialEncryptionKey();
        }

        // All models must be encrypted AIMF format
        if (!ModelFileHeader.HasHeader(filePath))
        {
            throw new InvalidOperationException(
                "This file is not in the encrypted AIMF format. " +
                "Only models saved with AiModelBuilder.SaveModel() can be loaded. " +
                "Re-save your model using AiModelBuilder.SaveModel() to convert it.");
        }

        byte[] data = File.ReadAllBytes(filePath);
        IModelSerializer model;
        using (ModelPersistenceGuard.InternalOperation())
        {
            try
            {
                model = ModelLoader.LoadFromBytes<T>(data, resolvedKey, decryptionToken);
            }
            catch (System.Security.Cryptography.CryptographicException) when (resolvedKey is not null)
            {
                // If decryption fails with the license key, try the trial key as fallback.
                // This handles the migration case where a user saved during trial and later upgraded.
                string trialKey = GenerateTrialEncryptionKey();
                if (trialKey != resolvedKey)
                {
                    model = ModelLoader.LoadFromBytes<T>(data, trialKey);
                }
                else
                {
                    throw;
                }
            }
        }

        if (model is Interfaces.IFullModel<T, TInput, TOutput> fullModel)
        {
            // Record trial operation only after successful load
            if (isTrialLoad)
            {
                var trialManager = new TrialStateManager();
                trialManager.RecordOperationOrThrow();
            }

            var result = new AiModelResult<T, TInput, TOutput>();
            result.Model = fullModel;
            // After the model is set: the loss-attribution report measures it.
            AttachDiagnostics(result, trained: false);

            // Reattach Graph RAG components if configured
            if (_knowledgeGraph != null || _graphStore != null || _hybridGraphRetriever != null)
            {
                result.AttachGraphComponents(_knowledgeGraph, _graphStore, _hybridGraphRetriever);
            }

            // Reattach tokenizer if configured
            if (_tokenizer != null)
            {
                result.AttachTokenizer(_tokenizer, _tokenizationConfig, _generationStopTokenIds);
            }

            return result;
        }

        // Fallback: serialize through the builder's format for non-IFullModel serializers.
        // Wrap in InternalOperation to avoid double-counting (LoadModel already enforced above)
        byte[] decryptedPayload;
        using (ModelPersistenceGuard.InternalOperation())
        {
            decryptedPayload = model.Serialize();
        }

        using (ModelPersistenceGuard.InternalOperation())
        {
            return DeserializeOnSelectedEngine(decryptedPayload);
        }
    }

    /// <summary>
    /// Validates the configured license key, reusing a cached validator to preserve
    /// in-memory state (e.g., offline grace period tracking).
    /// </summary>
    private LicenseValidationResult ValidateLicense()
    {
        if (_licenseKey is null)
        {
            throw new InvalidOperationException("No license key configured.");
        }

        _licenseValidator ??= new LicenseValidator(_licenseKey);
        return _licenseValidator.Validate();
    }
}

/// <summary>Configures model construction inside the device scope of a build.</summary>
public static class ModelFactoryBuilderExtensions
{
    /// <summary>Creates a new model on the selected engine each time the builder runs.</summary>
    /// <typeparam name="T">The numeric type used by the model.</typeparam>
    /// <typeparam name="TInput">The model's input type.</typeparam>
    /// <typeparam name="TOutput">The model's output type.</typeparam>
    /// <param name="builder">The builder that selects the engine.</param>
    /// <param name="factory">Constructs a fresh model and transfers ownership to the build.</param>
    /// <returns>The same builder for further configuration.</returns>
    /// <remarks>
    /// <para>Use this when a model or one of its layers keeps the engine it sees in its constructor.
    /// Construct those layers inside the factory too. Returning an existing instance cannot change
    /// the engine it captured. The last call to <c>ConfigureModel</c> or <c>ConfigureModelFactory</c> wins.</para>
    /// <para>The factory runs once inside the selected engine scope for <c>BuildForInference()</c>,
    /// loader-based builds, supervised builds and sample-objective training. The specialized
    /// clustering, survival and causal overloads require an existing instance via <c>ConfigureModel</c>.
    /// Each concurrent build needs its own builder. Dispose the result when finished with its model.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">The builder or factory is null.</exception>
    /// <exception cref="NotSupportedException">The builder does not support scoped model construction.</exception>
    public static IAiModelBuilder<T, TInput, TOutput> ConfigureModelFactory<T, TInput, TOutput>(
        this IAiModelBuilder<T, TInput, TOutput> builder, Func<IFullModel<T, TInput, TOutput>> factory)
    {
        if (builder is null) throw new ArgumentNullException(nameof(builder));
        if (factory is null) throw new ArgumentNullException(nameof(factory));
        if (builder is not AiModelBuilder<T, TInput, TOutput> facade)
            throw new NotSupportedException(
                $"{builder.GetType().Name} does not support ConfigureModelFactory. Use AiModelBuilder to construct a model inside the selected engine scope.");
        facade.SetModelFactory(factory);
        return builder;
    }
}
