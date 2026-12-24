using AiDotNet.Agentic.Tools;
using AiDotNet.Augmentation;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.NeuralRadianceFields.Data;
using AiDotNet.Configuration;
using AiDotNet.Deployment.Configuration;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Evolution;
using AiDotNet.LinearAlgebra;
using AiDotNet.MixedPrecision;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Postprocessing;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.ProgramSynthesis.Options;
using AiDotNet.ProgramSynthesis.Serving;
using AiDotNet.PromptEngineering.FewShot;
using AiDotNet.Reasoning.Models;
using AiDotNet.RetrievalAugmentedGeneration.Graph;
using AiDotNet.Tokenization.Configuration;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Interfaces;

/// <summary>
/// Defines a builder pattern interface for creating and configuring predictive models.
/// </summary>
/// <remarks>
/// This interface provides a fluent API for setting up all components of a machine learning model.
/// 
/// <b>For Beginners:</b> Think of this as a step-by-step recipe builder for creating AI models.
/// Just like building a custom sandwich where you choose the bread, fillings, and condiments,
/// this builder lets you choose different components for your AI model.
/// 
/// The builder pattern makes it easy to:
/// - Configure your model piece by piece
/// - Change only the parts you want while keeping default settings for the rest
/// - Create different variations of models without writing repetitive code
/// </remarks>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <typeparam name="TInput">The type of input data the model consumes, for example <c>Matrix&lt;T&gt;</c> or <c>Tensor&lt;T&gt;</c>.</typeparam>
/// <typeparam name="TOutput">The type of output the model produces, for example <c>Vector&lt;T&gt;</c> or <c>Tensor&lt;T&gt;</c>.</typeparam>
public interface IAiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Configures the data preprocessing pipeline for the model using a single transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Preprocessing transforms raw data into a format suitable for machine learning.
    /// This includes operations like scaling, encoding categorical variables, imputing
    /// missing values, and generating polynomial features.
    /// </para>
    /// <para><b>For Beginners:</b> Preprocessing is like preparing ingredients before cooking.
    /// It involves:
    /// - Scaling data to a standard range (StandardScaler, MinMaxScaler)
    /// - Encoding categories as numbers (OneHotEncoder, LabelEncoder)
    /// - Filling in missing values (SimpleImputer)
    /// - Creating new features (PolynomialFeatures)
    ///
    /// Example with a single scaler:
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigurePreprocessing(new StandardScaler&lt;double&gt;())
    ///     .ConfigureModel(new LassoRegression&lt;double&gt;())
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="transformer">The preprocessing transformer to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(IDataTransformer<T, TInput, TInput> transformer);

    /// <summary>
    /// Configures the data preprocessing pipeline for the model using a fluent builder.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This overload accepts a configuration action that allows you to build a preprocessing
    /// pipeline with multiple transformers in a fluent style.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when you need multiple preprocessing steps.
    ///
    /// Example with multiple steps:
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigurePreprocessing(pipeline => pipeline
    ///         .Add(new SimpleImputer&lt;double&gt;(strategy: ImputationStrategy.Mean))
    ///         .Add(new StandardScaler&lt;double&gt;())
    ///         .Add(new PolynomialFeatures&lt;double&gt;(degree: 2)))
    ///     .ConfigureModel(new LassoRegression&lt;double&gt;())
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="configure">An action that configures the preprocessing pipeline.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(
        Action<PreprocessingPipeline<T, TInput, TInput>> configure);

    /// <summary>
    /// Configures the output postprocessing pipeline for the model using a single transformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Postprocessing transforms model outputs into the desired format.
    /// This includes operations like softmax application, label decoding, output formatting,
    /// and converting tensor outputs to structured data.
    /// </para>
    /// <para><b>For Beginners:</b> Postprocessing is like formatting the final presentation of results.
    /// It involves:
    /// - Converting raw model outputs to probabilities (Softmax)
    /// - Decoding indices to human-readable labels (LabelDecoder)
    /// - Applying thresholds and confidence filtering
    /// - Formatting outputs for specific use cases
    ///
    /// Example with a single transformer:
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigurePreprocessing(new StandardScaler&lt;double&gt;())
    ///     .ConfigurePostprocessing(new SoftmaxTransformer&lt;double&gt;())
    ///     .ConfigureModel(new LogisticRegression&lt;double&gt;())
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="transformer">The postprocessing transformer to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(IDataTransformer<T, TOutput, TOutput> transformer);

    /// <summary>
    /// Configures TARGET (label) scaling for regression: targets are scaled before training (fit on the
    /// TRAINING split only; default z-score via <c>TargetStandardScaler</c>) and <c>Predict</c>
    /// automatically inverse-transforms outputs back to the ORIGINAL target units. Regression only —
    /// never scale class labels.
    /// </summary>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTargetScaling(
        AiDotNet.Preprocessing.PreprocessingPipeline<T, TOutput, TOutput>? pipeline = null);

    /// <summary>
    /// Configures the output postprocessing pipeline for the model using a fluent builder.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This overload accepts a configuration action that allows you to build a postprocessing
    /// pipeline with multiple transformers in a fluent style.
    /// </para>
    /// <para><b>For Beginners:</b> Use this when you need multiple postprocessing steps.
    ///
    /// Example with multiple steps:
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigurePreprocessing(new StandardScaler&lt;double&gt;())
    ///     .ConfigurePostprocessing(pipeline => pipeline
    ///         .Add(new SoftmaxTransformer&lt;double&gt;())
    ///         .Add(new LabelDecoder&lt;double&gt;(labels)))
    ///     .ConfigureModel(new LogisticRegression&lt;double&gt;())
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="configure">An action that configures the postprocessing pipeline.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(
        Action<PostprocessingPipeline<T, TOutput, TOutput>> configure);

    /// <summary>
    /// Configures the output postprocessing pipeline for the model using an existing pipeline.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Use this overload when you have a pre-configured PostprocessingPipeline instance.
    /// If null is passed, a default postprocessing pipeline will be created with
    /// industry-standard transformers for the model type.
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
    /// <param name="pipeline">The postprocessing pipeline to use, or null for industry defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePostprocessing(
        PostprocessingPipeline<T, TOutput, TOutput>? pipeline = null);

    /// <summary>
    /// Configures the regularization component for the model.
    /// </summary>
    /// <remarks>
    /// Regularization helps prevent overfitting by adding a penalty for complexity in the model.
    /// 
    /// <b>For Beginners:</b> Overfitting happens when a model learns the training data too well, including 
    /// all its noise and peculiarities, making it perform poorly on new data. Regularization is like 
    /// adding training wheels that prevent the model from becoming too complex. It's like telling the 
    /// model "keep it simple" so it learns general patterns rather than memorizing specific examples.
    /// </remarks>
    /// <param name="regularization">The regularization implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureRegularization(IRegularization<T, TInput, TOutput> regularization);

    /// <summary>
    /// Configures the fitness calculator component for the model.
    /// </summary>
    /// <remarks>
    /// A fitness calculator measures how well the model is performing during training.
    /// 
    /// <b>For Beginners:</b> The fitness calculator is like a scorekeeper that tells you how well your 
    /// model is doing. It compares the model's predictions to the actual correct answers and 
    /// calculates a score. This score helps determine if changes to the model are making it 
    /// better or worse.
    /// </remarks>
    /// <param name="calculator">The fitness calculator implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFitnessCalculator(IFitnessCalculator<T, TInput, TOutput> calculator);

    /// <summary>
    /// Configures the fit detector component for the model.
    /// </summary>
    /// <remarks>
    /// A fit detector determines whether the model is underfitting, well-fitted, or overfitting.
    /// 
    /// <b>For Beginners:</b> This component checks if your model is learning properly. It's like a 
    /// teacher who can tell if:
    /// - Your model is "underfitting" (too simple and missing important patterns)
    /// - Your model is "just right" (learning the important patterns without memorizing noise)
    /// - Your model is "overfitting" (memorizing the training data instead of learning general rules)
    /// 
    /// This helps you know when to stop training or when to adjust your model's complexity.
    /// </remarks>
    /// <param name="detector">The fit detector implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFitDetector(IFitDetector<T, TInput, TOutput> detector);

    /// <summary>
    /// Configures the prediction model algorithm to use.
    /// </summary>
    /// <remarks>
    /// This method lets you specify which machine learning algorithm will be used as the core of your predictive model.
    /// 
    /// <b>For Beginners:</b> This is where you choose the specific type of AI model for your prediction task.
    /// You can select from various algorithms depending on your needs:
    /// 
    /// - <b>Regression models</b> for predicting numeric values:
    ///   - Linear regression (for simple straight-line relationships)
    ///   - Polynomial regression (for curved relationships)
    ///   - Ridge or Lasso regression (to prevent overfitting)
    /// 
    /// - <b>Classification models</b> for categorizing data:
    ///   - Logistic regression (for yes/no predictions)
    ///   - Decision trees (for rule-based decisions)
    ///   - Support vector machines (for complex boundaries)
    /// 
    /// - <b>Neural networks</b> for complex pattern recognition:
    ///   - Simple neural networks (for moderate complexity)
    ///   - Deep learning models (for highly complex patterns)
    /// 
    /// - <b>Time series models</b> for sequential data:
    ///   - ARIMA (for forecasting trends)
    ///   - LSTM networks (for long-term patterns)
    /// 
    /// Different models excel at different types of problems, so choosing the right one
    /// depends on your specific data and prediction goals.
    /// </remarks>
    /// <param name="model">The prediction model implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModel(IFullModel<T, TInput, TOutput> model);

    /// <summary>
    /// Configures the model from a pretrained checkpoint (Hugging Face hub id or local safetensors
    /// directory), reconstructing the architecture and loading its weights automatically.
    /// </summary>
    /// <param name="source">The pretrained-source descriptor (see
    /// <see cref="AiDotNet.ModelLoading.Pretrained.PretrainedSource"/>), e.g.
    /// <c>PretrainedSource.HuggingFace("meta-llama/Llama-3.1-8B-Instruct")</c>.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Instead of building a model layer by layer or training from scratch, hand
    /// the builder a pretrained model's name and it downloads, reconstructs, and loads it for you — ready
    /// to serve, fine-tune, or export like any other configured model. The builder's input/output types
    /// must be <c>Tensor&lt;T&gt;</c> for decoder language models.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModel(AiDotNet.ModelLoading.Pretrained.PretrainedSource source);

    /// <summary>
    /// Configures the model from a pretrained checkpoint and places it on the given device — the common
    /// "load this model straight onto my GPU" case. Equivalent to
    /// <c>ConfigureModel(source)</c> followed by moving the model with
    /// <see cref="AiDotNet.NeuralNetworks.NeuralNetworkBase{T}.To(AiDotNet.Tensors.DeviceInfo)"/>.
    /// </summary>
    /// <param name="source">The pretrained-source descriptor.</param>
    /// <param name="device">The target device, e.g. <c>DeviceInfo.Cuda(0)</c> or <c>DeviceInfo.OpenCL()</c>.
    /// Type-safe (enum-based) — no device strings.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModel(
        AiDotNet.ModelLoading.Pretrained.PretrainedSource source, AiDotNet.Tensors.DeviceInfo device);

    /// <summary>
    /// Configures the optimization algorithm for the model.
    /// </summary>
    /// <remarks>
    /// An optimizer determines how the model's parameters are updated during training.
    /// 
    /// <b>For Beginners:</b> The optimizer is like the "learning strategy" for your model. It decides:
    /// - How quickly the model should learn (learning rate)
    /// - How to adjust the model's parameters to improve predictions
    /// - When to stop trying to improve further
    /// 
    /// Common optimizers include Gradient Descent, Adam, and L-BFGS, each with different 
    /// strengths and weaknesses.
    /// </remarks>
    /// <param name="optimizationAlgorithm">The optimization algorithm implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureOptimizer(IOptimizer<T, TInput, TOutput> optimizationAlgorithm);

    /// <summary>
    /// Selects the credit-assignment (learning) rule used during neural-network training. The default (not calling
    /// this, or passing null) is standard back-propagation. Built-in rules (Feedback Alignment, Direct Feedback
    /// Alignment, Sign-Symmetric, Kolen-Pollack, DRTP, ...) are classes whose options - including the RNG seed for
    /// their feedback matrices - are optional constructor arguments with published defaults; any custom
    /// <see cref="ICreditRule{T}"/> plugs in the same way.
    /// </summary>
    /// <param name="rule">The credit rule, or null for back-propagation.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCreditRule(ICreditRule<T>? rule);

    /// <summary>
    /// Configures a license key for encrypted model loading and saving with optional online validation.
    /// </summary>
    /// <remarks>
    /// <para>When a license key is configured, the builder can save models as encrypted AIMF files
    /// and load encrypted models that require a key to decrypt. If the license key has a
    /// <see cref="AiDotNetLicenseKey.ServerUrl"/>, the builder will validate the key with the
    /// server before loading encrypted models.</para>
    ///
    /// <para><b>For Beginners:</b> If you have a license key, set it here so you can work with
    /// encrypted (protected) model files. Without a license key, only unencrypted models can be loaded.</para>
    /// </remarks>
    /// <param name="licenseKey">The license key configuration object.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureLicenseKey(AiDotNetLicenseKey licenseKey);

    /// <summary>
    /// Enables federated learning training using the provided options.
    /// </summary>
    /// <remarks>
    /// <para>Federated learning is orchestrated internally by the builder to preserve the public facade API.
    /// Users typically only provide an options object; optional strategy injection is available for advanced scenarios.</para>
    ///
    /// <para>Supports both horizontal FL (clients share feature space, different samples) and vertical FL
    /// (clients share entity space, different features). Set <see cref="FederatedLearningOptions.Mode"/> to
    /// <see cref="FederatedLearningMode.Vertical"/> and configure
    /// <see cref="FederatedLearningOptions.VerticalLearning"/> for VFL.</para>
    ///
    /// <para>v2 subsystems (PSI, MPC, TEE, ZK verification, graph FL, unlearning, fairness, compression,
    /// drift detection) are configured via properties on <see cref="FederatedLearningOptions"/>.
    /// Injectable interfaces below allow custom implementations to override defaults.</para>
    /// </remarks>
    /// <param name="options">Federated learning configuration options (horizontal or vertical mode, privacy, compression, etc.).</param>
    /// <param name="aggregationStrategy">Optional aggregation strategy override (null uses defaults based on options).</param>
    /// <param name="clientSelectionStrategy">Optional client selection strategy override (null uses defaults based on options).</param>
    /// <param name="serverOptimizer">Optional server-side optimizer override (null uses defaults based on options).</param>
    /// <param name="heterogeneityCorrection">Optional heterogeneity correction strategy override (null uses defaults based on options).</param>
    /// <param name="homomorphicEncryptionProvider">Optional homomorphic encryption provider for encrypted aggregation (null uses plaintext aggregation).</param>
    /// <param name="privateSetIntersection">Optional custom PSI protocol for entity alignment in vertical FL or graph FL (null uses default based on options).</param>
    /// <param name="secureComputationProtocol">Optional custom MPC protocol for secure gradient operations (null uses default based on options).</param>
    /// <param name="teeProvider">Optional custom TEE provider for hardware-backed secure aggregation (null uses default based on options).</param>
    /// <param name="zkProofSystem">Optional custom zero-knowledge proof system for verifiable FL (null uses default based on options).</param>
    /// <param name="federatedUnlearner">Optional custom unlearning implementation for GDPR compliance (null uses default based on options).</param>
    /// <param name="driftDetector">Optional custom drift detector for concept drift adaptation (null uses default based on options).</param>
    /// <param name="contributionEvaluator">Optional custom contribution evaluator for client value assessment (null uses default based on options).</param>
    /// <param name="fairnessConstraint">Optional custom fairness constraint for equitable model performance (null uses default based on options).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFederatedLearning(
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
        FederatedLearning.Fairness.IFairnessConstraint<T>? fairnessConstraint = null);

    /// <summary>
    /// Configures the data preparation pipeline for row-changing operations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Data preparation handles operations that change the number of rows in your dataset,
    /// such as outlier removal (removes rows) or SMOTE augmentation (adds synthetic rows).
    /// These operations are applied during training only, not during prediction.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Data preparation is the first step before preprocessing. While
    /// preprocessing (scaling, encoding) keeps all your data rows, data preparation may
    /// add or remove rows:
    /// - <b>Outlier removal:</b> Removes unusual data points that could confuse the model
    /// - <b>SMOTE augmentation:</b> Creates synthetic samples to balance imbalanced classes
    /// </para>
    /// <para>
    /// Example usage:
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureDataPreparation(pipeline => pipeline
    ///         .RemoveOutliers(new IsolationForest&lt;double&gt;())
    ///         .AddAugmentation(new SmoteAugmenter&lt;double&gt;()))
    ///     .ConfigurePreprocessing(new StandardScaler&lt;double&gt;())
    ///     .ConfigureModel(new LogisticRegression&lt;double&gt;())
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="pipelineBuilder">An action that configures the data preparation pipeline.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataPreparation(
        Action<DataPreparationPipeline<T>> pipelineBuilder);

    /// <summary>
    /// Uses a trained model to make predictions on new data.
    /// </summary>
    /// <remarks>
    /// This method applies a previously trained model to new data to generate predictions.
    /// 
    /// <b>For Beginners:</b> Once your model is trained, you can use it to make predictions on new data 
    /// it hasn't seen before. For example, if you trained a model to predict house prices based on 
    /// features like size and location, you can now give it information about new houses and it will 
    /// estimate their prices.
    /// </remarks>
    /// <param name="newData">The new input data to make predictions for.</param>
    /// <param name="model">The trained model to use for making predictions.</param>
    /// <returns>A vector of predicted values.</returns>
    TOutput Predict(TInput newData, AiModelResult<T, TInput, TOutput> model);

    /// <summary>
    /// Saves a trained model to a file.
    /// </summary>
    /// <remarks>
    /// This method persists a model to disk so it can be reused later without retraining.
    /// 
    /// <b>For Beginners:</b> Training a model can take a lot of time and computing power. This method 
    /// lets you save your trained model to a file on your computer, so you can use it again later 
    /// without having to retrain it. It's like saving a document you've been working on.
    /// </remarks>
    /// <param name="model">The trained model to save.</param>
    /// <param name="filePath">The file path where the model should be saved.</param>
    void SaveModel(AiModelResult<T, TInput, TOutput> model, string filePath);

    /// <summary>
    /// Loads a previously saved model from a file.
    /// </summary>
    /// <remarks>
    /// This method retrieves a model that was previously saved to disk.
    /// 
    /// <b>For Beginners:</b> This method lets you load a previously saved model from a file. It's like 
    /// opening a document you worked on earlier. Once loaded, you can immediately use the model 
    /// to make predictions without having to train it again.
    /// </remarks>
    /// <param name="filePath">The file path where the model is stored.</param>
    /// <returns>The loaded predictive model.</returns>
    AiModelResult<T, TInput, TOutput> LoadModel(string filePath);

    /// <summary>
    /// Converts a trained model into a byte array for storage or transmission.
    /// </summary>
    /// <remarks>
    /// This method transforms a model into a compact binary format that can be stored in memory,
    /// databases, or transmitted over networks.
    /// 
    /// <b>For Beginners:</b> Serialization is like packing your model into a compact digital suitcase.
    /// Instead of saving to a file (like with SaveModel), this method converts your model into
    /// a series of bytes that can be:
    /// - Stored in a database
    /// - Sent over the internet
    /// - Kept in computer memory
    /// - Embedded in other applications
    /// 
    /// This is useful when you need to store models in places other than files or when you
    /// want to send models between different parts of your application.
    /// </remarks>
    /// <param name="model">The trained model to serialize.</param>
    /// <returns>A byte array containing the serialized model data.</returns>
    byte[] SerializeModel(AiModelResult<T, TInput, TOutput> model);

    /// <summary>
    /// Reconstructs a model from a previously serialized byte array.
    /// </summary>
    /// <remarks>
    /// This method converts a byte array back into a usable model object.
    /// 
    /// <b>For Beginners:</b> Deserialization is like unpacking your model from the digital suitcase
    /// created by SerializeModel. It takes the compact byte format and rebuilds your complete
    /// model so you can use it for making predictions again.
    /// 
    /// This is the counterpart to SerializeModel - first you serialize to create the byte array,
    /// then you deserialize to recreate the model when needed.
    /// 
    /// For example, if you stored your model in a database or received it over a network,
    /// you would use this method to convert it back into a working model.
    /// </remarks>
    /// <param name="modelData">The byte array containing the serialized model data.</param>
    /// <returns>The reconstructed predictive model.</returns>
    AiModelResult<T, TInput, TOutput> DeserializeModel(byte[] modelData);

    /// <summary>
    /// Configures the bias detector component for ethical AI evaluation.
    /// </summary>
    /// <remarks>
    /// A bias detector analyzes model predictions to identify potential bias across different
    /// demographic groups defined by sensitive features.
    ///
    /// <b>For Beginners:</b> Bias detection helps ensure your model treats different groups fairly.
    /// For example, if your model predicts loan approvals, bias detection checks whether it
    /// unfairly favors or discriminates against certain demographic groups (like age, gender, or race).
    /// This is crucial for ethical AI and regulatory compliance.
    /// </remarks>
    /// <param name="detector">The bias detector implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureBiasDetector(IBiasDetector<T> detector);

    /// <summary>
    /// Configures the fairness evaluator component for ethical AI evaluation.
    /// </summary>
    /// <remarks>
    /// A fairness evaluator computes multiple fairness metrics to assess how equitably
    /// a model performs across different demographic groups.
    ///
    /// <b>For Beginners:</b> Fairness evaluation goes beyond basic accuracy to measure whether
    /// your model is fair to all groups. It calculates metrics like demographic parity (do all
    /// groups get positive outcomes at similar rates?) and equal opportunity (do qualified individuals
    /// from all groups have equal chances?). This helps you build AI systems that are not only
    /// accurate but also ethical and compliant with regulations.
    /// </remarks>
    /// <param name="evaluator">The fairness evaluator implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFairnessEvaluator(IFairnessEvaluator<T> evaluator);

    /// <summary>
    /// Configures adversarial robustness and AI safety features for the model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This unified configuration provides comprehensive control over all aspects of adversarial robustness and AI safety:
    /// </para>
    /// <list type="bullet">
    /// <item><term>Safety Filtering</term><description>Input validation and output filtering for harmful content</description></item>
    /// <item><term>Adversarial Attacks</term><description>FGSM, PGD, CW, AutoAttack for robustness testing</description></item>
    /// <item><term>Adversarial Defenses</term><description>Adversarial training, input preprocessing, ensemble methods</description></item>
    /// <item><term>Certified Robustness</term><description>Randomized smoothing, IBP, CROWN for provable guarantees</description></item>
    /// <item><term>Content Moderation</term><description>Prompt injection detection, PII filtering for LLMs</description></item>
    /// <item><term>Red Teaming</term><description>Automated adversarial prompt generation for evaluation</description></item>
    /// </list>
    /// <para><b>For Beginners:</b> This is your one-stop configuration for making your model safe and robust.
    /// When called with no parameters (null), industry-standard defaults are applied automatically.</para>
    /// </remarks>
    /// <param name="configuration">The adversarial robustness configuration. When null, uses industry-standard defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAdversarialRobustness(
        AdversarialRobustnessConfiguration<T, TInput, TOutput>? configuration = null);

    /// <summary>
    /// Configures fine-tuning for the model using preference learning, RLHF, or other alignment methods.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This configuration enables post-training fine-tuning using various alignment techniques:
    /// </para>
    /// <list type="bullet">
    /// <item><term>Supervised Fine-Tuning (SFT)</term><description>Traditional fine-tuning on labeled examples</description></item>
    /// <item><term>Direct Preference Optimization (DPO)</term><description>Learn from human preferences without reward models</description></item>
    /// <item><term>Simple Preference Optimization (SimPO)</term><description>Reference-free, length-normalized preference learning</description></item>
    /// <item><term>Group Relative Policy Optimization (GRPO)</term><description>Memory-efficient RL without critic models</description></item>
    /// <item><term>Reinforcement Learning from Human Feedback (RLHF)</term><description>Classic PPO-based alignment</description></item>
    /// </list>
    /// <para><b>For Beginners:</b> Fine-tuning helps align your model with human preferences.
    /// When called with no parameters (null), industry-standard defaults are applied automatically.
    /// Training data should be set in the configuration's TrainingData property.</para>
    /// </remarks>
    /// <param name="configuration">The fine-tuning configuration including training data. When null, uses industry-standard defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFineTuning(
        FineTuningConfiguration<T, TInput, TOutput>? configuration = null);

    /// <summary>
    /// Configures LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning.
    /// </summary>
    /// <remarks>
    /// LoRA enables efficient fine-tuning of neural networks by learning low-rank decompositions
    /// of weight updates instead of modifying all weights directly. This dramatically reduces
    /// the number of trainable parameters while maintaining model performance.
    ///
    /// <b>For Beginners:</b> LoRA is a technique that lets you adapt large pre-trained models
    /// with 100x fewer parameters than traditional fine-tuning. Instead of updating all weights,
    /// LoRA adds small "correction layers" that learn what adjustments are needed.
    ///
    /// Think of it like:
    /// - The original model has the base knowledge (optionally frozen)
    /// - LoRA layers learn small corrections for your specific task
    /// - The final output combines both: original + correction
    ///
    /// This is especially useful when:
    /// - You want to fine-tune a large model with limited memory
    /// - You need to create multiple task-specific versions of the same model
    /// - You want to adapt pre-trained models without retraining everything
    ///
    /// The configuration determines which layers get LoRA adaptations, what rank to use,
    /// and whether to freeze the base layers during training.
    /// </remarks>
    /// <param name="loraConfiguration">The LoRA configuration implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureLoRA(ILoRAConfiguration<T> loraConfiguration);

    /// <summary>
    /// Configures a multi-stage training pipeline for advanced training workflows.
    /// </summary>
    /// <remarks>
    /// <para>
    /// ConfigureTrainingPipeline enables advanced multi-stage training workflows where each stage
    /// can have its own training method, optimizer, learning rate, and dataset. Stages execute
    /// sequentially, with each stage's output model becoming the next stage's input.
    /// </para>
    /// <para><b>For Beginners:</b> Think of this as a recipe with multiple cooking steps.
    /// Just like you might marinate, then sear, then bake - training can have multiple
    /// phases where each phase teaches the model something different.</para>
    /// </remarks>
    /// <param name="configuration">The training pipeline configuration defining the stages to execute.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTrainingPipeline(
        TrainingPipelineConfiguration<T, TInput, TOutput>? configuration = null);

    /// <summary>
    /// Configures uncertainty quantification (UQ) for inference-time uncertainty estimates.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Uncertainty quantification augments point predictions with uncertainty signals (for example: variance and predictive entropy).
    /// This can be used to detect low-confidence outputs and make safer decisions.
    /// </para>
    /// <para>
    /// Some uncertainty features optionally use a separate calibration dataset (held out from training) to compute
    /// calibration artifacts (for example: conformal thresholds or temperature scaling).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This enables a "confidence signal" alongside predictions. If you're not sure what to choose,
    /// call this method with no parameters to enable industry-standard defaults.
    /// </para>
    /// </remarks>
    /// <param name="options">Optional options; when null, defaults are used and UQ is enabled.</param>
    /// <param name="calibrationData">Optional calibration data for conformal/prediction calibration features.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureUncertaintyQuantification(
        UncertaintyQuantificationOptions? options = null,
        UncertaintyCalibrationData<TInput, TOutput>? calibrationData = null);

    /// <summary>
    /// Configures the retrieval-augmented generation (RAG) components for use during model inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// RAG enhances text generation by retrieving relevant documents from a knowledge base
    /// and using them as context for generating grounded, factual answers.
    /// </para>
    /// <para>
    /// <b>Graph RAG:</b> When graphStore or knowledgeGraph is provided, enables knowledge graph-based
    /// retrieval that finds related entities and their relationships, providing richer context than
    /// vector similarity alone. If documentStore is also provided, hybrid retrieval combines both
    /// vector search and graph traversal.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> RAG is like giving your AI access to a library before answering questions.
    /// Instead of relying only on what it learned during training, it can:
    /// <list type="number">
    /// <item><description>Search a document collection for relevant information</description></item>
    /// <item><description>Read the relevant documents</description></item>
    /// <item><description>Generate an answer based on those documents</description></item>
    /// <item><description>Cite its sources</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>Graph RAG Example:</b> If you ask about "Paris", Graph RAG can find not just documents
    /// mentioning Paris, but also related concepts like France, Eiffel Tower, and Seine River
    /// by traversing the knowledge graph.
    /// </para>
    /// <para>
    /// RAG operations (GenerateAnswer, RetrieveDocuments, GraphQuery, etc.) are performed during
    /// inference via AiModelResult, not during model building.
    /// </para>
    /// </remarks>
    /// <param name="retriever">Optional retriever for finding relevant documents. If not provided, standard RAG won't be available.</param>
    /// <param name="reranker">Optional reranker for improving document ranking quality. Default provided if retriever is set.</param>
    /// <param name="generator">Optional generator for producing grounded answers. Default provided if retriever is set.</param>
    /// <param name="queryProcessors">Optional query processors for improving search quality.</param>
    /// <param name="graphStore">Optional graph storage backend for Graph RAG (e.g., MemoryGraphStore, FileGraphStore).</param>
    /// <param name="knowledgeGraph">Optional pre-configured knowledge graph. If null but graphStore is provided, a new one is created.</param>
    /// <param name="documentStore">Optional document store. Folded into a hybrid retriever when a knowledge graph is
    /// also present; otherwise (with no explicit <paramref name="retriever"/>) a default dense vector retriever is built over it.</param>
    /// <param name="chunkingStrategy">Optional chunking strategy used to split source documents into passages before indexing/embedding.</param>
    /// <param name="contextCompressor">Optional context compressor used to shrink retrieved passages before they reach the generator.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureRetrievalAugmentedGeneration(
        IRetriever<T>? retriever = null,
        IReranker<T>? reranker = null,
        IGenerator<T>? generator = null,
        IEnumerable<IQueryProcessor>? queryProcessors = null,
        IGraphStore<T>? graphStore = null,
        KnowledgeGraph<T>? knowledgeGraph = null,
        IDocumentStore<T>? documentStore = null,
        IChunkingStrategy? chunkingStrategy = null,
        IContextCompressor<T>? contextCompressor = null);

    /// <summary>
    /// Configures advanced knowledge graph capabilities including embeddings, community detection,
    /// link prediction, temporal queries, and KG construction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is separate from <see cref="ConfigureRetrievalAugmentedGeneration"/>, which handles
    /// low-level plumbing (IGraphStore, KnowledgeGraph, HybridGraphRetriever). This method
    /// configures higher-level features built on top of the existing infrastructure.
    /// </para>
    /// <para><b>For Beginners:</b> After setting up your knowledge graph via <c>ConfigureRetrievalAugmentedGeneration()</c>,
    /// use this method to enable advanced features:
    ///
    /// <code>
    /// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureRetrievalAugmentedGeneration(graphStore: new MemoryGraphStore&lt;double&gt;())
    ///     .ConfigureKnowledgeGraph(options => {
    ///         options.TrainEmbeddings = true;
    ///         options.EmbeddingType = KGEmbeddingType.TransE;
    ///         options.GraphRAGMode = GraphRAGMode.Global;
    ///     })
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="configure">An action that configures the knowledge graph options.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureKnowledgeGraph(
        Action<KnowledgeGraphOptions>? configure = null);


    /// <summary>
    /// Configures a meta-learning algorithm (MAML, Reptile, SEAL) for training models that can quickly adapt to new tasks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Meta-learning trains models to quickly learn new tasks from just a few examples.
    /// If you configure this, Build() will do meta-training instead of regular training.
    ///
    /// Only configure this if you need few-shot learning capabilities. For standard machine learning,
    /// just use ConfigureModel() and Build() as usual.
    /// </para>
    /// </remarks>
    /// <param name="metaLearner">The meta-learning algorithm to use (e.g., ReptileTrainer with its episodic data loader).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureMetaLearning(IMetaLearner<T, TInput, TOutput> metaLearner);

    /// <summary>
    /// Configures distributed training across multiple GPUs or machines.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When distributed training is configured, the builder automatically wraps the model and optimizer
    /// with their distributed counterparts based on the chosen strategy. This enables:
    /// - Training models too large to fit on a single GPU
    /// - Faster training by distributing work across multiple processes
    /// - Automatic gradient synchronization and parameter sharding
    /// </para>
    /// <para>
    /// <b>Important:</b> The strategy parameter controls BOTH the model and optimizer as a matched pair.
    /// You cannot mix and match strategies between model and optimizer because they must be compatible:
    /// </para>
    /// <para>
    /// - <b>DDP</b> → Uses DDPModel + DDPOptimizer (replicated parameters, AllReduce gradients)
    /// </para>
    /// <para>
    /// - <b>FSDP</b> → Uses FSDPModel + FSDPOptimizer (fully sharded parameters)
    /// </para>
    /// <para>
    /// - <b>ZeRO1/2/3</b> → Uses matching ZeRO models + optimizers (progressive sharding)
    /// </para>
    /// <para>
    /// - <b>PipelineParallel</b> → Uses PipelineParallelModel + PipelineParallelOptimizer
    /// </para>
    /// <para>
    /// - <b>TensorParallel</b> → Uses TensorParallelModel + TensorParallelOptimizer
    /// </para>
    /// <para>
    /// - <b>Hybrid</b> → Uses HybridShardedModel + HybridShardedOptimizer (3D parallelism)
    /// </para>
    /// <para>
    /// This design follows industry standards (PyTorch DDP/FSDP, DeepSpeed ZeRO, Megatron-LM) where
    /// the distributed training strategy is a cohesive unit that applies to both model and optimizer.
    /// Mixing strategies would cause incompatibilities - for example, a DDP model (replicated parameters)
    /// cannot work with an FSDP optimizer (expects sharded parameters).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Call this method to enable distributed training across multiple GPUs.
    /// You can use it with no parameters for sensible defaults, or customize each aspect.
    /// The strategy you choose automatically configures both the model and optimizer to work together.
    /// </para>
    /// <para>
    /// <b>Beginner Usage (no parameters):</b>
    /// <code>
    /// var result = builder
    ///     .ConfigureModel(myModel)
    ///     .ConfigureDistributedTraining()  // InMemory backend, DDP strategy
    ///     .Build(xTrain, yTrain);
    /// </code>
    /// </para>
    /// <para>
    /// <b>Intermediate Usage (specify backend):</b>
    /// <code>
    /// var backend = new MPICommunicationBackend&lt;double&gt;();
    /// var result = builder
    ///     .ConfigureModel(myModel)
    ///     .ConfigureDistributedTraining(backend)  // MPI backend, DDP strategy
    ///     .Build(xTrain, yTrain);
    /// </code>
    /// </para>
    /// <para>
    /// <b>Advanced Usage (specify strategy):</b>
    /// <code>
    /// var result = builder
    ///     .ConfigureModel(myModel)
    ///     .ConfigureDistributedTraining(
    ///         backend: new NCCLCommunicationBackend&lt;double&gt;(),
    ///         strategy: DistributedStrategy.FSDP)  // Use FSDP instead of DDP
    ///     .Build(xTrain, yTrain);
    /// </code>
    /// </para>
    /// <para>
    /// <b>Expert Usage (full control):</b>
    /// <code>
    /// var backend = new NCCLCommunicationBackend&lt;double&gt;();
    /// var config = new ShardingConfiguration&lt;double&gt;(backend)
    /// {
    ///     GradientBucketSizeBytes = 50 * 1024 * 1024
    /// };
    /// var result = builder
    ///     .ConfigureDistributedTraining(
    ///         backend: backend,
    ///         strategy: DistributedStrategy.ZeRO2,
    ///         configuration: config)  // Full control over all options
    ///     .Build(xTrain, yTrain);
    /// </code>
    /// </para>
    /// <para>
    /// With in-memory data, <c>BatchSize</c> counts rows per process. N processes normally match one process with
    /// a batch N times as large. Batch normalization uses local statistics on each process, so its results can differ
    /// from the combined batch. If every process loads the same rows in the same order, each trains on its share.
    /// If every process loads different rows, they are joined first and every process holds all the rows. Any
    /// mixture is an error. Use a streaming loader for data that must stay apart.
    /// </para>
    /// <para>
    /// <b>Not supported yet:</b> the build throws a <see cref="NotSupportedException"/> for the strategies
    /// <c>PipelineParallel</c> and <c>TensorParallel</c>, for <c>AutoSyncGradients = false</c>, and for settings of
    /// <paramref name="configuration"/> that would have no effect: gradient compression, the minimum parameter group size,
    /// CPU offload and the learning rate, which belongs on the optimizer.
    /// With in-memory data on several processes it also throws for a network with its own learning rule, objective or
    /// <c>Train</c>.
    /// </para>
    /// </remarks>
    /// <param name="backend">Communication backend. If null, uses InMemoryCommunicationBackend.</param>
    /// <param name="strategy">Distributed training strategy. Default is DDP (most common).</param>
    /// <param name="configuration">Sharding configuration. If null, created from backend with defaults.</param>
    /// <returns>This builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDistributedTraining(
        ICommunicationBackend<T>? backend = null,
        DistributedStrategy strategy = DistributedStrategy.DDP,
        IShardingConfiguration<T>? configuration = null);

    /// <summary>
    /// Configures pipeline-specific options for pipeline parallel training.
    /// </summary>
    /// <remarks>
    /// <para>Call this after <see cref="ConfigureDistributedTraining"/> with
    /// <c>DistributedStrategy.PipelineParallel</c> to customize pipeline scheduling,
    /// partitioning, activation checkpointing, and micro-batch count.</para>
    /// <para><b>For Beginners:</b> This method fine-tunes how pipeline parallelism works.
    /// You only need to call it if you want to change the defaults (GPipe schedule,
    /// uniform partitioning, no checkpointing, 1 micro-batch).</para>
    /// </remarks>
    /// <param name="schedule">Pipeline schedule. Null = GPipeSchedule.</param>
    /// <param name="partitionStrategy">Partition strategy. Null = uniform.</param>
    /// <param name="checkpointConfig">Activation checkpointing config. Null = disabled.</param>
    /// <param name="microBatchCount">Number of micro-batches to split the full batch into. Default: 1.</param>
    /// <returns>This builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePipelineParallelism(
        IPipelineSchedule<T>? schedule = null,
        IPipelinePartitionStrategy<T>? partitionStrategy = null,
        ActivationCheckpointConfig? checkpointConfig = null,
        int microBatchCount = 1);

    /// <summary>
    /// Configures the cross-validation strategy for model evaluation.
    /// </summary>
    /// <remarks>
    /// A cross-validator determines how data should be split into folds for cross-validation.
    /// Different strategies (K-Fold, Leave-One-Out, Stratified, Time Series, etc.) are appropriate
    /// for different types of data and problems.
    ///
    /// <b>For Beginners:</b> Cross-validation tests how well your model will perform on new data
    /// by training and testing it multiple times on different subsets of your training data.
    /// Use the evaluation methods on AiModelResult to perform cross-validation after building.
    ///
    /// Common strategies:
    /// - StandardCrossValidator (K-Fold): General purpose, splits data into K equal parts
    /// - LeaveOneOutCrossValidator: For small datasets, uses each sample once as test
    /// - StratifiedKFoldCrossValidator: For classification, maintains class proportions
    /// - TimeSeriesCrossValidator: For sequential data, respects temporal ordering
    /// </remarks>
    /// <param name="crossValidator">The cross-validation strategy to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCrossValidation(ICrossValidator<T, TInput, TOutput> crossValidator);


    /// <summary>
    /// Configures AutoML using facade-style options (recommended for most users).
    /// </summary>
    /// <param name="options">AutoML options (budget, strategy, and optional overrides). If null, defaults are used.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// This overload follows the AiDotNet facade pattern: you provide a small options object, and the library
    /// chooses an appropriate built-in AutoML implementation and industry-standard defaults for you.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Use this overload if you want AutoML without having to manually instantiate
    /// an AutoML implementation. Pick a budget preset (Fast/Standard/Thorough) and let AiDotNet handle the rest.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAutoML(AutoMLOptions<T, TInput, TOutput>? options = null);

    /// <summary>
    /// Configures reinforcement learning options for training an RL agent.
    /// </summary>
    /// <param name="options">The reinforcement learning configuration options.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Reinforcement learning trains an agent through trial and error
    /// in an environment. This method configures all aspects of RL training:
    /// - The environment (simulation/game for the agent to learn from)
    /// - Training parameters (episodes, steps, batch size)
    /// - Exploration strategies (how to balance trying new things vs using learned behavior)
    /// - Replay buffers (how to store and sample past experiences)
    /// - Callbacks for monitoring training progress
    ///
    /// After configuring RL options, use BuildAsync(episodes) to train the agent.
    ///
    /// Example:
    /// <code>
    /// var options = new RLTrainingOptions&lt;double&gt;
    /// {
    ///     Environment = new CartPoleEnvironment&lt;double&gt;(),
    ///     Episodes = 1000,
    ///     MaxStepsPerEpisode = 500,
    ///     OnEpisodeComplete = (metrics) =&gt; Console.WriteLine($"Episode {metrics.Episode}: {metrics.TotalReward}")
    /// };
    ///
    /// var result = await new AiModelBuilder&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureReinforcementLearning(options)
    ///     .ConfigureModel(new DQNAgent&lt;double&gt;())
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureReinforcementLearning(RLTrainingOptions<T> options);

    /// <summary>
    /// Configures knowledge distillation for training a smaller student model from a larger teacher model.
    /// </summary>
    /// <remarks>
    /// Knowledge distillation enables model compression by transferring knowledge from a large,
    /// accurate teacher model to a smaller, faster student model. The student learns to mimic
    /// the teacher's predictions and internal representations.
    ///
    /// <b>For Beginners:</b> Knowledge distillation is like having an expert teacher help train
    /// a smaller, faster student. The student model learns not just from the training labels,
    /// but also from the teacher's "soft" predictions which contain richer information about
    /// relationships between classes.
    ///
    /// Benefits:
    /// - Model compression: Deploy 10x smaller models with 90%+ of original accuracy
    /// - Faster inference: Smaller models run significantly faster
    /// - Lower memory: Fits on edge devices and mobile platforms
    /// - Better generalization: Learning from soft labels often improves accuracy
    ///
    /// Common use cases:
    /// - DistilBERT: 40% smaller than BERT, 97% performance, 60% faster
    /// - MobileNet: Distilled from ResNet for mobile deployment
    /// - Edge AI: Deploy powerful models on resource-constrained devices
    ///
    /// <b>Quick Start Example:</b>
    /// <code>
    /// var distillationOptions = new KnowledgeDistillationOptions&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;
    /// {
    ///     Teacher = teacher,
    ///     Temperature = 3.0,
    ///     Alpha = 0.3,
    ///     Epochs = 20,
    ///     BatchSize = 32
    /// };
    /// 
    /// var builder = new AiModelBuilder&lt;double, Vector&lt;double&gt;, Vector&lt;double&gt;&gt;()
    ///     .ConfigureKnowledgeDistillation(distillationOptions);
    /// </code>
    ///
    /// <b>Note:</b> Current implementation requires student model to use Vector&lt;T&gt; for both input and output types.
    /// </remarks>
    /// <param name="options">The knowledge distillation configuration options (optional, uses sensible defaults if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureKnowledgeDistillation(
        KnowledgeDistillationOptions<T, TInput, TOutput>? options = null);

    /// <summary>
    /// Configures model quantization for reducing model size and improving inference speed.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Quantization compresses your model by using smaller numbers (like 8-bit instead of 32-bit).
    /// This makes your model:
    /// - Smaller (50-75% size reduction)
    /// - Faster (2-4x speedup)
    /// - Use less memory
    ///
    /// The trade-off is a small accuracy loss (usually 1-5%). For most applications, this is acceptable.
    ///
    /// Pass any <see cref="Deployment.Optimization.Quantization.IQuantizer{T, TInput, TOutput}"/>. Every built-in
    /// quantizer's options are optional and default to industry-standard settings, so beginners pass a bare instance
    /// and advanced users pass a <see cref="Deployment.Optimization.Quantization.QuantizationConfiguration"/> (bit width,
    /// granularity, calibration samples, quantization-aware training, ...) or their own implementation.
    ///
    /// Example:
    /// <code>
    /// // Float16 with defaults
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureQuantization(new Float16Quantizer&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;())
    ///     .BuildAsync(x, y);
    ///
    /// // 4-bit GPTQ with group size 64
    /// builder.ConfigureQuantization(new GPTQQuantizer&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;(
    ///     new QuantizationConfiguration { TargetBitWidth = 4, GroupSize = 64 }));
    /// </code>
    /// </remarks>
    /// <param name="quantizer">The quantizer to apply after training, or null for no quantization.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureQuantization(
        Deployment.Optimization.Quantization.IQuantizer<T, TInput, TOutput>? quantizer);

    /// <summary>
    /// Configures model compression for reducing model size during serialization.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Compression makes your model smaller for storage and faster to load.
    /// When you save (serialize) your model, compression automatically reduces its size.
    /// When you load (deserialize) it, decompression happens transparently.
    ///
    /// Benefits:
    /// - 50-90% smaller model files
    /// - Faster model loading and deployment
    /// - Lower storage and bandwidth costs
    /// - Enables deployment on resource-constrained devices
    ///
    /// Compression is applied during serialization (saving) and reversed during deserialization (loading).
    /// You never need to handle compression manually - it happens behind the scenes.
    ///
    /// Example:
    /// <code>
    /// // Use automatic compression (recommended for most cases)
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureCompression()  // Uses industry-standard defaults
    ///     .BuildAsync();
    ///
    /// // Model is now configured to compress on save
    /// builder.SaveModel(result, "model.bin");  // Compressed automatically
    /// var loaded = builder.LoadModel("model.bin");  // Decompressed automatically
    ///
    /// // Or customize compression settings
    /// var result2 = await builder
    ///     .ConfigureCompression(new CompressionConfig
    ///     {
    ///         Mode = ModelCompressionMode.Full,
    ///         Type = CompressionType.HybridHuffmanClustering,
    ///         NumClusters = 256
    ///     })
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    /// <param name="config">The compression configuration (optional, uses automatic mode if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCompression(CompressionConfig? config = null);

    /// <summary>
    /// Configures model caching to avoid reloading models from disk repeatedly.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Caching keeps frequently-used models in memory so they load instantly.
    /// Like keeping your favorite apps open on your phone instead of closing and reopening them.
    ///
    /// Benefits:
    /// - Much faster inference (no model loading time)
    /// - Better throughput for multiple requests
    /// - Configurable cache size and eviction policies
    ///
    /// Example:
    /// <code>
    /// // Enable caching with default settings (10 models, LRU eviction)
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureCaching()
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    /// <param name="config">The caching configuration (optional, uses default cache settings if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCaching(CacheConfig? config = null);

    /// <summary>
    /// Configures model versioning for managing multiple versions of the same model.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Versioning helps you manage different versions of your model as it improves over time.
    /// You can:
    /// - Keep track of which version is deployed
    /// - Roll back to previous versions if needed
    /// - Use "latest" to always get the newest version
    /// - Compare performance between versions
    ///
    /// Example:
    /// <code>
    /// // Enable versioning (defaults to "latest")
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureVersioning()
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    /// <param name="config">The versioning configuration (optional, uses "latest" version if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureVersioning(VersioningConfig? config = null);

    /// <summary>
    /// Configures A/B testing to compare multiple model versions by splitting traffic.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> A/B testing lets you safely test a new model version on a small percentage
    /// of users before fully deploying it. For example, you might send 10% of traffic to a new model
    /// and 90% to the current model, then compare performance metrics to decide which is better.
    ///
    /// This is useful for:
    /// - Testing new models in production safely
    /// - Gradually rolling out changes
    /// - Making data-driven decisions about which model to use
    ///
    /// Example:
    /// <code>
    /// // 90% on v1.0 (stable), 10% on v2.0 (experimental)
    /// var abConfig = new ABTestingConfig
    /// {
    ///     Enabled = true,
    ///     TrafficSplit = new Dictionary&lt;string, double&gt; { { "1.0", 0.9 }, { "2.0", 0.1 } },
    ///     ControlVersion = "1.0"
    /// };
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureABTesting(abConfig)
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    /// <param name="config">The A/B testing configuration (optional, disables A/B testing if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureABTesting(ABTestingConfig? config = null);

    /// <summary>
    /// Configures telemetry for tracking and monitoring model inference metrics.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Telemetry collects performance data about your model in production, like:
    /// - How long each inference takes (latency)
    /// - How many inferences per second (throughput)
    /// - When errors occur
    /// - Cache hit/miss rates
    /// - Which model versions are being used
    ///
    /// This helps you:
    /// - Detect performance problems before users complain
    /// - Understand usage patterns
    /// - Debug production issues
    /// - Make informed decisions about model updates
    ///
    /// Example:
    /// <code>
    /// // Enable telemetry with default settings
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureTelemetry()
    ///     .BuildAsync();
    /// </code>
    /// </remarks>
    /// <param name="config">The telemetry configuration (optional, uses default telemetry settings if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTelemetry(TelemetryConfig? config = null);

    /// <summary>
    /// Controls GPU backend diagnostic output visibility and routing.
    /// Exposes all three controls from github.com/ooples/AiDotNet#1122:
    /// verbosity level, environment variable, and ILogger/custom sink.
    /// </summary>
    /// <remarks>
    /// <para>
    /// AiDotNet's GPU backends (OpenCL, HIP, CUDA) emit status messages
    /// during device discovery, kernel compilation, and availability checks.
    /// This method is the fluent entry point for all three
    /// configuration approaches:
    /// </para>
    /// <list type="bullet">
    /// <item><b>Level</b> —
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticsOptions.Level"/>
    /// sets <see cref="AiDotNet.Configuration.GpuDiagnosticLevel.Silent"/>,
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticLevel.Minimal"/>, or
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticLevel.Verbose"/>.</item>
    /// <item><b>Environment variable</b> — <c>AIDOTNET_GPU_VERBOSE=1</c>,
    /// <c>=verbose</c>, or <c>=minimal</c> seeds the initial level at
    /// process start.</item>
    /// <item><b>Sink</b> —
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticsOptions.Sink"/>
    /// routes diagnostic messages through a custom delegate. Use
    /// <c>logger.ToSink()</c> (from
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticsLoggerExtensions"/>)
    /// to wrap a <see cref="Microsoft.Extensions.Logging.ILogger"/>.</item>
    /// </list>
    /// <para><b>For Beginners:</b> If your AI application is printing lots of
    /// <c>[OpenClBackend]</c> status messages, call
    /// <c>.ConfigureGpuDiagnostics(new() { Level = GpuDiagnosticLevel.Silent })</c>
    /// to silence them. To route through your own logging framework, set
    /// <see cref="AiDotNet.Configuration.GpuDiagnosticsOptions.Sink"/>.</para>
    /// </remarks>
    /// <param name="options">
    /// The GPU-diagnostics options, or <c>null</c> to leave all current
    /// settings unchanged. Each options property is nullable and only
    /// applied when non-null (preserve semantics).
    /// </param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureGpuDiagnostics(AiDotNet.Configuration.GpuDiagnosticsOptions? options = null);

    /// <summary>
    /// Configures the comprehensive safety pipeline for input validation and output filtering.
    /// </summary>
    /// <param name="configure">Action to configure safety settings. If null, safety is enabled with defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSafety(Action<AiDotNet.Safety.SafetyConfig>? configure = null);

    /// <summary>
    /// Configures benchmarking to run standardized benchmark suites and attach a structured report to the built model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This follows the AiDotNet facade pattern: users select benchmark suites using enums and receive a structured report,
    /// without wiring benchmark implementations manually.
    /// </para>
    /// <para><b>For Beginners:</b> This is like running a standardized test after training/building your model.</para>
    /// </remarks>
    /// <param name="options">Benchmarking options. If null, sensible defaults are used.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureBenchmarking(BenchmarkingOptions? options = null);

    /// <summary>
    /// Configures an explicit <see cref="ITokenizer"/> and optional <see cref="TokenizationConfig"/>
    /// for text tokenization, detokenization, causal text generation, and language-model benchmarks.
    /// </summary>
    /// <param name="tokenizer">The tokenizer instance to attach to the built model result.</param>
    /// <param name="config">Optional encoding configuration (special tokens, padding, truncation).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer(ITokenizer tokenizer, TokenizationConfig? config = null);

    /// <summary>
    /// Configures tokenization options and optionally loads a pretrained Hugging Face or local tokenizer
    /// via <see cref="TokenizationConfig.PretrainedModelOrPath"/>.
    /// </summary>
    /// <param name="config">Tokenization configuration; when null, industry-standard defaults are used.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer(TokenizationConfig? config);

    /// <summary>
    /// Configures tokenization with industry-standard default options.
    /// </summary>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTokenizer();

    /// <summary>
    /// Configures export settings for deploying the model to different platforms.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Export settings determine how your trained model will be saved for deployment.
    /// Different platforms need different formats:
    /// - **ONNX**: Universal format, works everywhere (recommended)
    /// - **TensorRT**: NVIDIA GPUs, maximum performance
    /// - **CoreML**: Apple devices (iPhone, iPad, Mac)
    /// - **TFLite**: Android devices and edge hardware
    /// - **WASM**: Run models in web browsers
    ///
    /// Configure this BEFORE training if you know your target platform, so the model can be
    /// optimized accordingly. After training, use the Export methods on AiModelResult.
    ///
    /// Example:
    /// <code>
    /// // Configure for TensorRT deployment with FP16 quantization
    /// var exportConfig = new ExportConfig
    /// {
    ///     TargetPlatform = TargetPlatform.TensorRT,
    ///     Quantization = QuantizationMode.Float16
    /// };
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureExport(exportConfig)
    ///     .BuildAsync();
    ///
    /// // After training, export the model
    /// result.ExportToTensorRT("model.trt");
    /// </code>
    /// </remarks>
    /// <param name="config">The export configuration (optional, uses CPU/ONNX if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureExport(ExportConfig? config = null);

    /// <summary>
    /// Configures built-in Program Synthesis defaults for code tasks.
    /// </summary>
    /// <remarks>
    /// This method is available on the generic builder interface and can be used with any
    /// <typeparamref name="TInput"/> and <typeparamref name="TOutput"/> (for example <c>Tensor&lt;T&gt;</c>,
    /// <c>Vector&lt;T&gt;</c>, or <c>Matrix&lt;T&gt;</c>).
    /// Implementations should use sensible defaults and ensure the program-synthesis capabilities are available
    /// through <c>AiModelResult</c> without requiring users to manually wire low-level components.
    /// </remarks>
    /// <param name="options">Optional configuration options.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProgramSynthesis(ProgramSynthesisOptions? options = null);

    /// <summary>
    /// Enables GPU acceleration for training and inference with optional configuration.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> GPU acceleration makes your model train 10-100x faster on large datasets
    /// by using your graphics card (GPU) for parallel computation. It automatically uses GPU for large
    /// operations and CPU for small ones, with zero code changes required.
    /// </para>
    /// <para>
    /// Benefits:
    /// - 10-100x faster training for large neural networks
    /// - Automatic size-based routing (GPU for large ops, CPU for small)
    /// - Supports NVIDIA (CUDA) and AMD/Intel (OpenCL) GPUs
    /// - Automatic CPU fallback if GPU unavailable
    /// - Works transparently with existing models
    /// </para>
    /// <para>
    /// Example:
    /// <code>
    /// // Enable with defaults (recommended)
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureGpuAcceleration()
    ///     .BuildAsync();
    ///
    /// // Or with aggressive settings for high-end GPUs
    /// builder.ConfigureGpuAcceleration(GpuAccelerationConfig.Aggressive());
    ///
    /// // Or CPU-only for debugging
    /// builder.ConfigureGpuAcceleration(GpuAccelerationConfig.CpuOnly());
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="config">GPU acceleration configuration (optional, uses defaults if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureGpuAcceleration(GpuAccelerationConfig? config = null);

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
    IAiModelBuilder<T, TInput, TOutput> ConfigureInferenceOptimizations(AiDotNet.Configuration.InferenceOptimizationConfig? config = null);

    /// <summary>
    /// Enables and configures speculative decoding using an explicit draft "guesser" model. The serving engine
    /// verifies this draft's guessed tokens against the target model, accelerating generation beyond the built-in
    /// N-gram prompt-lookup draft — with no change to the output.
    /// </summary>
    /// <param name="draftModel">The guesser implementing <see cref="AiDotNet.Inference.SpeculativeDecoding.IDraftModel{T}"/>
    /// (e.g. <see cref="AiDotNet.Inference.SpeculativeDecoding.NGramDraftModel{T}"/> or
    /// <see cref="AiDotNet.Inference.SpeculativeDecoding.NeuralDraftModel{T}"/>).</param>
    /// <param name="options">Optional speculation tuning; when omitted the existing/default tuning is used. Calling
    /// this method turns speculative decoding on regardless.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Speculative decoding uses a small, fast "guesser" model to propose the next
    /// few tokens for the big model to verify — often 1.5–3× faster with identical output. This lets you plug in
    /// your own guesser. The draft is a live object, so it applies to in-process serving only.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        AiDotNet.Inference.SpeculativeDecoding.IDraftModel<T> draftModel,
        AiDotNet.Configuration.SpeculativeDecodingOptions? options = null);

    /// <summary>
    /// Enables and configures speculative decoding using one of your own token-generation models as the draft
    /// "guesser" (built via <c>ConfigureModel</c> or loaded, e.g. from ONNX). It is wrapped as the draft and its
    /// guesses are verified against the target model, so the output is unchanged.
    /// </summary>
    /// <param name="draftModel">A smaller/faster token-generation model whose <c>Predict</c> maps a
    /// <c>[1, sequenceLength]</c> token tensor to next-token logits (an <see cref="IFullModel{T, TInput, TOutput}"/>
    /// over <c>Tensor&lt;T&gt;</c> that also implements <see cref="IModelShape"/>).</param>
    /// <param name="options">Optional speculation tuning; when omitted the existing/default tuning is used. Calling
    /// this method turns speculative decoding on regardless.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Because AiDotNet lets you train or load your own models, you can use a small, cheap
    /// model of your own as the guesser for a bigger one. Pass that smaller model here and it becomes the draft — the
    /// big model still checks every guess, so quality is identical, just faster.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        IFullModel<T, TInput, TOutput> draftModel,
        AiDotNet.Configuration.SpeculativeDecodingOptions? options = null);

    /// <summary>
    /// Enables and tunes speculative decoding using the built-in, zero-cost N-gram / prompt-lookup draft (no extra
    /// model required). The serving engine verifies its guesses against the target model, so the output is identical.
    /// </summary>
    /// <param name="options">Tuning for speculation (depth, policy, method, tree speculation). Calling this method
    /// turns speculative decoding on.</param>
    /// <returns>The builder, for chaining.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The simplest way to get the speculative-decoding speedup: no second model, just
    /// the free word-pattern guesser. Use one of the draft-model overloads for a smarter guesser.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSpeculativeDecoding(
        AiDotNet.Configuration.SpeculativeDecodingOptions options);

    /// <summary>
    /// Configures JIT (Just-In-Time) compilation for the built model's forward-pass replay. Compilation is on by
    /// default; pass <see cref="AiDotNet.Configuration.JitCompilationConfig.Disabled"/> to opt out.
    /// </summary>
    /// <param name="config">JIT config. <c>null</c> uses library defaults.</param>
    /// <returns>This builder for fluent chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureJitCompilation(
        AiDotNet.Configuration.JitCompilationConfig? config = null);

    /// <summary>
    /// Opts out of the builder's deterministic-by-default policy.
    /// </summary>
    /// <returns>This builder for fluent chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> AllowNondeterminism();

    /// <summary>
    /// Captures SIMD/GPU/native-BLAS acceleration status at build time, logs it, and
    /// surfaces a structured snapshot on <c>PredictionModelResult.AccelerationSnapshot</c>.
    /// </summary>
    /// <param name="logger">
    /// Optional callback receiving the formatted report. Defaults to <see cref="Console.WriteLine(string)"/>.
    /// </param>
    /// <returns>This builder for fluent chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ReportAccelerationStatus(Action<string>? logger = null);

    /// <summary>
    /// Enables disk-backed caching of compiled inference plans in the supplied directory.
    /// Plans are saved after first compile and loaded transparently on next process
    /// start, skipping cold-start compile cost.
    /// </summary>
    /// <param name="directory">Filesystem directory to store plan files. Created if missing.</param>
    /// <returns>This builder for fluent chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePlanCaching(string directory);

    /// <summary>
    /// Enables low-level per-tensor-op profiling via Tensors'
    /// <c>PerformanceProfiler.Instance</c>. After BuildAsync, timings are captured
    /// on <c>AiModelResult.TensorsOperationProfile</c>.
    /// </summary>
    /// <returns>This builder for fluent chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> EnableTensorsOpProfiling();

    /// <summary>
    /// Configures mixed-precision training for faster neural network training with reduced memory usage.
    /// </summary>
    /// <param name="config">Mixed precision configuration (optional, uses defaults if null).</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Mixed-precision training is a powerful optimization technique that uses
    /// both 16-bit (half precision) and 32-bit (full precision) floating-point numbers during training.
    /// This provides:
    /// - **Up to 50% memory savings** allowing larger batch sizes or bigger models
    /// - **2-3x faster training** on modern GPUs with Tensor Cores (NVIDIA Volta+)
    /// - **Maintained accuracy** through careful precision management and loss scaling
    ///
    /// <b>Requirements:</b>
    /// - Type parameter T must be float (FP32)
    /// - Requires gradient-based optimizers (SGD, Adam, etc.)
    /// - Best suited for neural networks with large parameter counts
    ///
    /// Example:
    /// <code>
    /// // Enable with default settings (recommended)
    /// var result = await new AiModelBuilder&lt;float, Matrix&lt;float&gt;, Vector&lt;float&gt;&gt;()
    ///     .ConfigureModel(network)
    ///     .ConfigureOptimizer(optimizer)
    ///     .ConfigureMixedPrecision()  // Enable mixed-precision
    ///     .BuildAsync();
    ///
    /// // Or with custom configuration
    /// builder.ConfigureMixedPrecision(MixedPrecisionConfig.Conservative());
    /// </code>
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureMixedPrecision(MixedPrecisionConfig? config = null);

    /// <summary>
    /// Configures training memory management — gradient checkpointing and activation pooling — so large models
    /// (e.g. deep transformers) can train within a bounded activation-memory budget.
    /// </summary>
    /// <param name="configuration">The training-memory configuration (presets such as
    /// <c>TrainingMemoryConfig.ForTransformers()</c> or <c>MemoryEfficient()</c>); <c>null</c> applies the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> deep models store the intermediate results of every layer during training so they
    /// can compute gradients. Gradient checkpointing trades a little extra compute to recompute some of those
    /// instead of holding them all in memory, which lets a bigger model fit on the same hardware.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureMemoryManagement(Training.Memory.TrainingMemoryConfig? configuration = null);

    /// <summary>
    /// Configures compiler graph fusion, multi-bucket CUDA Graph replay, precision tiers (<c>FP32</c>/<c>TF32</c>/<c>BF16</c>/<c>FP16</c>),
    /// GPU-resident optimizer scalars, <c>LayerBase&lt;T&gt;</c> derived-weight caching, persistent autotuning, and
    /// self-contained Direct-PTX execution using strongly-typed <see cref="CompilationOptions"/>.
    /// </summary>
    /// <param name="options">
    /// Compilation and execution acceleration options; when <c>null</c>, applies <see cref="CompilationOptions.Default"/>
    /// (<see cref="ExecutionMode.AutoCompiled"/>, enabled automatically out of the box).
    /// </param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCompilation(CompilationOptions? options = null);
    /// <summary>
    /// Configures Float16/Int8 weight streaming so very large models can run without holding all weights in
    /// memory at once.
    /// </summary>
    /// <param name="config">The weight-streaming configuration; <c>null</c> applies the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureWeightStreaming(WeightStreamingConfig? config = null);

    /// <summary>
    /// Configures a runtime profiling pass over the build/inference path to capture timing and resource usage.
    /// </summary>
    /// <param name="config">The profiling configuration; <c>null</c> applies the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProfiling(ProfilingConfig? config = null);

    /// <summary>
    /// Configures model interpretability — feature attribution and explanations — on the built result.
    /// </summary>
    /// <param name="options">The interpretability options; <c>null</c> applies the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> interpretability tools tell you WHY the model made a prediction — which inputs
    /// mattered most — instead of treating it as an opaque box.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureInterpretability(InterpretabilityOptions? options = null);

    /// <summary>
    /// Configures the preprocessing stage directly from a prebuilt
    /// <see cref="PreprocessingPipeline{T,TInput,TInput}"/> (the overload for callers that already assembled one).
    /// </summary>
    /// <param name="pipeline">The preprocessing pipeline; <c>null</c> applies the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigurePreprocessing(PreprocessingPipeline<T, TInput, TInput>? pipeline = null);

    /// <summary>
    /// Configures training-time data augmentation with a type-parameterized augmentation configuration.
    /// </summary>
    /// <param name="config">The augmentation configuration.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> augmentation makes extra, slightly-varied copies of your training data (e.g.
    /// jittered or shifted) so the model sees more variety and generalizes better.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAugmentation(AugmentationConfig<T, TInput>? config);

    /// <summary>
    /// Configures how segmentation results are drawn as an overlay on the source image.
    /// </summary>
    /// <param name="config">Visualization settings. If null, defaults are used (alpha 0.5, contours
    /// and labels on).</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After segmenting an image you usually want to see the result — the original
    /// picture with each detected region tinted a distinct colour. This sets how that overlay looks;
    /// the drawing itself is done by
    /// <c>SegmentationRenderer.DrawSegmentationMasks</c>/<c>Render</c> when you render a prediction.
    /// </para>
    /// <para>
    /// Labels and scores need per-instance classes and scores, so
    /// <c>SegmentationRenderer.Render(image, SegmentationOutput, config)</c> honours them. The
    /// mask-only <c>DrawSegmentationMasks</c> overload requires <c>ShowLabels</c> and
    /// <c>ShowScores</c> to be disabled and rejects those flags rather than silently ignoring them.
    /// </para>
    /// <para>
    /// The settings ride through to the built result, so they only need to be stated once here rather
    /// than repeated at every render call.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSegmentationVisualization(
        ComputerVision.Segmentation.Common.SegmentationVisualizationConfig? config = null);

    /// <summary>
    /// Configures AutoML with a caller-supplied AutoML model implementation (the advanced overload; the
    /// <see cref="ConfigureAutoML(AutoMLOptions{T,TInput,TOutput})"/> overload takes a budget preset instead).
    /// </summary>
    /// <param name="autoMLModel">The AutoML model that drives architecture/hyperparameter search.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAutoML(IAutoMLModel<T, TInput, TOutput> autoMLModel);

    /// <summary>
    /// Configures the Neural Radiance Field image-view / pixel-batch data loader (the overload for NeRF pipelines).
    /// </summary>
    /// <param name="dataLoader">The image-view / pixel-batch data loader.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(IDataLoader<ImageView<T>, PixelBatch<T>> dataLoader);

    /// <summary>
    /// Configures advanced reasoning capabilities for the model using Chain-of-Thought, Tree-of-Thoughts, and Self-Consistency strategies.
    /// </summary>
    /// <param name="config">The reasoning configuration (optional, uses defaults if null).</param>
    /// <returns>The builder instance for method chaining.</returns>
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
    IAiModelBuilder<T, TInput, TOutput> ConfigureReasoning(ReasoningConfig? config = null);

    /// <summary>
    /// Configures causal structure discovery to learn a DAG from the training data.
    /// </summary>
    /// <param name="configure">Action to configure causal discovery options. If null, defaults are used.</param>
    /// <returns>This builder instance for method chaining.</returns>
    /// <remarks>
    /// <para>
    /// When configured, the builder will run a causal discovery algorithm (e.g., NOTEARS, DAGMA, PC)
    /// to learn the causal structure between variables. The result is available on
    /// <c>AiModelResult.CausalDiscoveryResult</c>.
    /// </para>
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCausalDiscovery(
        Action<CausalDiscoveryOptions>? configure = null);

    /// <summary>
    /// Configures causal structure discovery with a pre-built options object.
    /// </summary>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCausalDiscovery(CausalDiscoveryOptions? options);

    /// <summary>
    /// Configures the data loader for providing training data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A data loader handles loading data from various sources (files, databases, memory, URLs)
    /// and provides it in a format suitable for model training.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Instead of passing raw arrays or matrices directly to BuildAsync,
    /// you can configure a data loader that handles loading your data for you. This is useful when:
    /// - Your data comes from a file (CSV, JSON, etc.)
    /// - Your data needs to be downloaded from the internet
    /// - You want automatic batching and shuffling
    /// - You want train/validation/test splitting handled for you
    ///
    /// Example:
    /// <code>
    /// // Load data from CSV
    /// var loader = DataLoaders.FromCsv("housing.csv", labelColumn: "price");
    ///
    /// var result = await builder
    ///     .ConfigureDataLoader(loader)
    ///     .ConfigureModel(model)
    ///     .BuildAsync();  // Uses data from the loader
    /// </code>
    ///
    /// You can also use simple in-memory loaders for arrays:
    /// <code>
    /// var loader = DataLoaders.FromArrays(features, labels);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="dataLoader">The data loader that provides training data.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(IDataLoader<T> dataLoader);

    /// <summary>
    /// Configures a streaming data loader and, optionally, how the step-level streaming loop trains on it: a seeded
    /// data order, a global step budget, gradient accumulation, periodic held-out validation, and resuming from the
    /// checkpoint manager's latest checkpoint.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The options exist only for the streaming loop, so they travel with its loader. When a checkpoint manager is
    /// configured, the loop offers a checkpoint after every optimizer step (model state, optimizer state including
    /// the learning-rate schedule, global step and data position) and the manager's auto-checkpoint settings decide
    /// whether it is written. A later <c>ConfigureDataLoader</c> call replaces both the loader and these options.
    /// </para>
    /// <para><b>For Beginners:</b> Use this for long runs such as language-model pretraining: the run becomes
    /// reproducible, can stop after a fixed number of steps, reports held-out loss as it goes, and can be stopped
    /// and restarted without losing progress.</para>
    /// <example>
    /// <code>
    /// // Any IStreamingDataLoader works; these read 1024 samples from an in-memory array: the first 896 train and the
    /// // last 128 are held out for validation.
    /// var samples = Enumerable.Range(0, 1024)
    ///     .Select(i =&gt; (new Tensor&lt;float&gt;(new[] { 16 }), new Tensor&lt;float&gt;(new[] { 1 })))
    ///     .ToArray();
    /// const int trainCount = 896;
    /// var trainLoader = new StreamingDataLoader&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(
    ///     trainCount, (i, _) =&gt; Task.FromResult(samples[i]), batchSize: 32);
    /// var heldOut = new StreamingDataLoader&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;(
    ///     samples.Length - trainCount, (i, _) =&gt; Task.FromResult(samples[trainCount + i]), batchSize: 32);
    /// var ckpt = new CheckpointManager&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;("checkpoints");
    /// var builder = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;();
    ///
    /// builder.ConfigureCheckpointManager(ckpt)
    ///        .ConfigureDataLoader(trainLoader, new StreamingTrainingOptions&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;
    ///        {
    ///            Seed = 1234, MaxSteps = 20000, ValidationLoader = heldOut, ValidateEveryNSteps = 1000,
    ///            ResumeFromLatestCheckpoint = true
    ///        });
    /// </code>
    /// </example>
    /// </remarks>
    /// <param name="dataLoader">The streaming loader that provides the training data.</param>
    /// <param name="trainingOptions">How the streaming loop trains on it; null keeps the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataLoader(IStreamingDataLoader<T, TInput, TOutput> dataLoader,
        StreamingTrainingOptions<T, TInput, TOutput>? trainingOptions = null);

    /// <summary>
    /// Configures Program Synthesis to prefer calling <c>AiDotNet.Serving</c> for sandboxed execution and evaluation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// When configured, Program Synthesis inference (code tasks, sandboxed execution, evaluation) can be routed through
    /// <c>AiDotNet.Serving</c> by default to isolate untrusted code and keep proprietary logic on the server side.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> This lets your app call a secure server to run code tasks safely.
    ///
    /// Instead of running code on your machine (which can be unsafe), you can point AiDotNet to a Serving instance that
    /// runs everything in a sandbox.
    /// </para>
    /// </remarks>
    /// <param name="options">Serving client options. If null, Serving is not used unless a client is provided.</param>
    /// <param name="client">Optional custom client implementation. When provided, this takes precedence over <paramref name="options"/>.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProgramSynthesisServing(
        ProgramSynthesisServingClientOptions? options = null,
        IProgramSynthesisServingClient? client = null);

    /// <summary>
    /// Configures curriculum learning for training models with progressively harder samples.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Curriculum learning trains models by presenting samples in order of difficulty, starting with
    /// easy examples and gradually introducing harder ones. This approach often leads to faster
    /// convergence and better final performance compared to random training order.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Think of this like how humans learn - we start with basic concepts
    /// before tackling advanced material. Your model will:
    /// </para>
    /// <list type="bullet">
    /// <item><description>First learn from easy samples to build a foundation</description></item>
    /// <item><description>Gradually be exposed to harder samples as it improves</description></item>
    /// <item><description>Often converge faster and achieve better final accuracy</description></item>
    /// </list>
    /// <para>
    /// <b>Example Usage:</b>
    /// </para>
    /// <code>
    /// // Basic usage with default settings (Linear schedule, 5 phases)
    /// var result = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureCurriculumLearning()
    ///     .Build(features, labels);
    ///
    /// // Self-paced learning where model determines its own pace
    /// var result2 = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureCurriculumLearning(new CurriculumLearningOptions&lt;double, TInput, TOutput&gt;
    ///     {
    ///         ScheduleType = CurriculumScheduleType.SelfPaced,
    ///         NumPhases = 10,
    ///         SelfPaced = new SelfPacedOptions { InitialLambda = 0.1 }
    ///     })
    ///     .Build(features, labels);
    ///
    /// // Competence-based learning that advances when mastery is achieved
    /// var result3 = await builder
    ///     .ConfigureModel(model)
    ///     .ConfigureCurriculumLearning(new CurriculumLearningOptions&lt;double, TInput, TOutput&gt;
    ///     {
    ///         ScheduleType = CurriculumScheduleType.CompetenceBased,
    ///         CompetenceBased = new CompetenceBasedOptions { CompetenceThreshold = 0.85 }
    ///     })
    ///     .Build(features, labels);
    /// </code>
    /// </remarks>
    /// <param name="options">Curriculum learning options (schedule type, phases, difficulty estimation).
    /// If null, sensible defaults are used (Linear schedule, 5 phases, loss-based difficulty).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCurriculumLearning(
        CurriculumLearningOptions<T, TInput, TOutput>? options = null);

    /// <summary>
    /// Configures self-supervised pretraining (configuration-only — SSL settings
    /// are stored but no pretraining stage runs). Use the two-argument overload
    /// to attach a typed pretrainAction that BuildAsync invokes before main
    /// training.
    /// </summary>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSelfSupervisedLearning(
        Action<AiDotNet.SelfSupervisedLearning.SelfSupervisedLearningConfig<T>>? configure = null);

    /// <summary>
    /// Configures self-supervised pretraining with a user-supplied typed hook
    /// (AiDotNet#1361 wire-up).
    /// </summary>
    /// <param name="configure">Optional <see cref="AiDotNet.SelfSupervisedLearning.SelfSupervisedLearningConfig{T}"/>
    /// configurator. When null, a default <c>SelfSupervisedLearningConfig&lt;T&gt;</c> is used.</param>
    /// <param name="pretrainAction">User-supplied pretraining hook invoked BEFORE
    /// main training. Receives the current base model + SelfSupervisedLearningConfig&lt;T&gt; + cancellation
    /// token; returns the model that should feed into main training (typically
    /// the same model with its encoder updated via an
    /// <see cref="AiDotNet.SelfSupervisedLearning.ISelfSupervisedLearningMethod{T}"/>'s TrainStep
    /// loop).</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSelfSupervisedLearning(
        Action<AiDotNet.SelfSupervisedLearning.SelfSupervisedLearningConfig<T>>? configure,
        Func<IFullModel<T, TInput, TOutput>, AiDotNet.SelfSupervisedLearning.SelfSupervisedLearningConfig<T>, CancellationToken,
            Task<IFullModel<T, TInput, TOutput>>> pretrainAction);

    /// <summary>
    /// Asynchronously builds a meta-trained model that can quickly adapt to new tasks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method is used when you've configured a meta-learner using ConfigureMetaLearning(),
    /// or when you've configured a data loader using ConfigureDataLoader().
    /// </para>
    /// <para>
    /// When a data loader is configured:
    /// - The loader's LoadAsync() is called to load data
    /// - Features and Labels are extracted from the loader
    /// - Training proceeds using the loaded data
    /// </para>
    /// <para>
    /// When meta-learning is configured:
    /// - It performs meta-training across many tasks to create a model that can rapidly adapt
    ///   to new tasks with just a few examples.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Use this method when you've configured either:
    /// - A data loader (via ConfigureDataLoader) - the loader provides the training data
    /// - Meta-learning (via ConfigureMetaLearning) - trains your model to learn NEW tasks quickly
    ///
    /// Example with data loader:
    /// <code>
    /// var result = await builder
    ///     .ConfigureDataLoader(DataLoaders.FromCsv("data.csv", labelColumn: "target"))
    ///     .ConfigureModel(model)
    ///     .BuildAsync();
    /// </code>
    /// </para>
    /// </remarks>
    /// <returns>A task that represents the asynchronous operation, containing the trained model.</returns>
    /// <exception cref="InvalidOperationException">Thrown if no valid training path was configured.</exception>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync();

    /// <summary>Builds the configured model, observing a cancellation token.</summary>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// Present on the concrete builder from the start but missing here, which made cancellation unreachable for
    /// any chain that had passed through a <c>Configure*</c> call — that is, every chain. Found by the terminal-method
    /// completeness test rather than by a caller.
    /// </remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync(CancellationToken cancellationToken);

    /// <summary>Builds the model against data supplied directly rather than through a data loader.</summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// Declared here, not only on the concrete builder, because every fluent call returns this interface: a
    /// terminal method absent from it is unreachable the moment a chain starts with <c>Configure*</c>, which is
    /// how every documented example is written.
    /// </remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync(TInput features, TOutput labels, CancellationToken cancellationToken);

    /// <summary>Builds the model against data supplied directly, blocking until the build completes.</summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// The synchronous terminal call the library's examples use. Blocks the calling thread; prefer
    /// <see cref="BuildAsync(TInput, TOutput, CancellationToken)"/> in a UI or classic ASP.NET context.
    /// </remarks>
    AiModelResult<T, TInput, TOutput> Build(TInput features, TOutput labels);

    /// <summary>Builds the model against data supplied directly, with sample weights or other per-row data.</summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">The per-row data, in the row order of <paramref name="features"/>.</param>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// The settings follow their rows through the split. A given validation set takes the place of the rows the build
    /// would otherwise hold out for validation. A setting the model cannot use is an error.
    /// </remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync(
        TInput features, TOutput labels, AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput>? rowData = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Builds the model against data supplied directly, with sample weights or other per-row data, blocking until the
    /// build completes.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">The per-row data, in the row order of <paramref name="features"/>.</param>
    /// <returns>The built result.</returns>
    AiModelResult<T, TInput, TOutput> Build(
        TInput features, TOutput labels, AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput> rowData);

    /// <summary>
    /// Builds the model against data supplied directly, optionally with sample weights or other per-row data.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">
    /// The per-row data, in the row order of <paramref name="features"/>, or null for none.
    /// </param>
    /// <param name="cancellationToken">A token that cancels the build.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// The settings follow their rows through the split. A given validation set takes the place of the rows the build
    /// would otherwise hold out for validation. A setting the model cannot use is an error.
    /// </remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync(
        TInput features, TOutput labels, AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput>? rowData = null,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Builds the model against data supplied directly, with sample weights or other per-row data, blocking until the
    /// build completes.
    /// </summary>
    /// <param name="features">The training inputs.</param>
    /// <param name="labels">The training targets.</param>
    /// <param name="rowData">The per-row data, in the row order of <paramref name="features"/>.</param>
    /// <returns>The built result.</returns>
    AiModelResult<T, TInput, TOutput> Build(
        TInput features, TOutput labels, AiDotNet.Models.Inputs.TrainingRowData<T, TInput, TOutput> rowData);

    /// <summary>
    /// Builds a survival model from covariates, observed times, and who was censored.
    /// </summary>
    /// <param name="features">The covariates, one row per subject. No indicator column.</param>
    /// <param name="times">
    /// The observed time for each subject: time to the event, or time to censoring for those who did not
    /// have it.
    /// </param>
    /// <param name="events">1 where the event was observed, 0 where the subject was censored.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// <para>
    /// Survival data is three things and <see cref="Build(TInput, TOutput)"/> takes two. Rather than
    /// leave the caller packing the event indicator into the covariate matrix — where a covariate left
    /// in column 0 is read as censoring and silently changes the answer — this overload keeps the three
    /// signals as three named arguments and does the packing itself.
    /// </para>
    /// <para>
    /// Only meaningful on a builder over <c>Matrix&lt;T&gt;</c> and <c>Vector&lt;T&gt;</c> configured
    /// with a survival model; anything else throws rather than training on a quietly wrong matrix.
    /// </para>
    /// </remarks>
    AiModelResult<T, TInput, TOutput> Build(
        AiDotNet.Tensors.LinearAlgebra.Matrix<T> features,
        AiDotNet.Tensors.LinearAlgebra.Vector<T> times,
        AiDotNet.Tensors.LinearAlgebra.Vector<int> events);

    /// <summary>
    /// Builds a causal model from covariates, who was treated, and what happened to them.
    /// </summary>
    /// <param name="covariates">The covariates, one row per subject. No treatment column.</param>
    /// <param name="treatment">1 for the subjects who were treated, 0 for the controls.</param>
    /// <param name="outcome">The outcome observed for each subject.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// <para>
    /// Causal data is three things and <see cref="Build(TInput, TOutput)"/> takes two. Rather than leave
    /// the caller packing the treatment indicator into the covariate matrix — where a covariate left in
    /// column 0 is read as treatment and silently changes the answer — this overload keeps the three
    /// signals as three named arguments.
    /// </para>
    /// <para>
    /// It sits beside the survival overload above, which takes its arguments in the other order. The two
    /// are told apart by which one is the <c>Vector&lt;int&gt;</c> indicator, so passing them the wrong
    /// way round is a compile error rather than a silently different call.
    /// </para>
    /// </remarks>
    AiModelResult<T, TInput, TOutput> Build(
        AiDotNet.Tensors.LinearAlgebra.Matrix<T> covariates,
        AiDotNet.Tensors.LinearAlgebra.Vector<int> treatment,
        AiDotNet.Tensors.LinearAlgebra.Vector<T> outcome);

    /// <summary>
    /// Builds an unsupervised model from data alone.
    /// </summary>
    /// <param name="features">The data to fit, one row per sample.</param>
    /// <returns>The built result.</returns>
    /// <remarks>
    /// <para>
    /// Clustering has no labels to learn from, so <see cref="Build(TInput, TOutput)"/> forced every
    /// caller to construct an argument the model ignores and then explain it. This overload constructs
    /// it instead. Assignments come off the result through <c>GetClusterLabels</c>.
    /// </para>
    /// <para>
    /// Only meaningful on a builder configured with an unsupervised model; anything else throws rather
    /// than quietly discarding labels the model would have used.
    /// </para>
    /// </remarks>
    AiModelResult<T, TInput, TOutput> Build(TInput features);

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <c>TtsTrainingSample&lt;T&gt;</c>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <returns>The trained result; <c>GetTrainingMetricsHistory()</c> holds the per-epoch <c>"train_loss"</c> and,
    /// when samples were held out, <c>"validation_loss"</c>.</returns>
    /// <remarks>
    /// <para>
    /// For a model whose paper trains it on more supervision than an input/target pair carries
    /// (<see cref="ISampleObjectiveModel{T, TSample}"/>): text-to-speech models on durations, codec tokens or a
    /// reference recording, MusicGen on a clip and its description. By default the builder reshuffles every epoch,
    /// holds 10% of the samples out, stops early when their objective stops improving and reports every epoch to
    /// the configured training callbacks; <see cref="ConfigureSampleObjectiveTraining"/> changes any of it.
    /// </para>
    /// </remarks>
    AiModelResult<T, TInput, TOutput> Build<TSample>(IReadOnlyList<TSample> samples);

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <c>TtsTrainingSample&lt;T&gt;</c>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <returns>A task whose result is the trained result.</returns>
    /// <remarks>The asynchronous form of <see cref="Build{TSample}(IReadOnlyList{TSample})"/>.</remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync<TSample>(IReadOnlyList<TSample> samples);

    /// <summary>
    /// Trains the configured model on typed samples with the objective its paper defines, observing a cancellation
    /// token.
    /// </summary>
    /// <typeparam name="TSample">The model's training sample, such as <c>TtsTrainingSample&lt;T&gt;</c>.</typeparam>
    /// <param name="samples">The training samples.</param>
    /// <param name="cancellationToken">Stops training at the next epoch boundary; the model trained so far is returned.</param>
    /// <returns>A task whose result is the trained result.</returns>
    /// <remarks>The asynchronous form of <see cref="Build{TSample}(IReadOnlyList{TSample})"/>.</remarks>
    Task<AiModelResult<T, TInput, TOutput>> BuildAsync<TSample>(
        IReadOnlyList<TSample> samples, CancellationToken cancellationToken);

    /// <summary>
    /// Changes how <see cref="Build{TSample}(IReadOnlyList{TSample})"/> trains: epochs, shuffling, the held-out
    /// fraction and early stopping. Optional; the defaults are on without it.
    /// </summary>
    /// <param name="options">The settings to use.</param>
    /// <returns>This builder, for chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSampleObjectiveTraining(
        AiDotNet.Models.Options.SampleObjectiveTrainingOptions options);

    /// <summary>
    /// Wraps an already-trained model in a result, without training it.
    /// </summary>
    /// <returns>A result over the configured model, with the same prediction surface a built one has.</returns>
    /// <remarks>
    /// <para>
    /// The terminal for a model that arrives ready to use — weights loaded from disk, a model another
    /// algorithm returned, one built from parameters you already have. <see cref="Build(TInput, TOutput)"/>
    /// trains, which for an adapted or loaded model destroys the thing that made it worth having, and
    /// <c>AiModelResult</c>'s constructors are internal, so before this there was no way in at all.
    /// </para>
    /// <para>
    /// Inference-time configuration still applies; training-time configuration does not, because there
    /// is no training.
    /// </para>
    /// </remarks>
    AiModelResult<T, TInput, TOutput> BuildForInference();

    // ============================================================================
    // Training Infrastructure Configuration Methods
    // ============================================================================

    /// <summary>
    /// Configures experiment tracking for organizing and logging ML experiments.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Experiment tracking is like a lab notebook for your machine learning work.
    /// It helps you keep track of what you've tried, what worked, and what didn't.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Creating experiments to group related training runs
    /// - Logging hyperparameters, metrics, and artifacts
    /// - Comparing different runs to find the best approach
    /// - Reproducing previous experiments
    /// </para>
    /// </remarks>
    /// <param name="tracker">The experiment tracker implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureExperimentTracker(IExperimentTracker<T> tracker);

    /// <summary>
    /// Configures checkpoint management for saving and restoring training state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checkpoints are like save points in a video game.
    /// They let you pause training and resume later, or go back to an earlier state if something goes wrong.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Saving model state periodically during training
    /// - Restoring from the latest or best checkpoint
    /// - Automatic cleanup of old checkpoints
    /// - Tracking metrics at each checkpoint
    /// </para>
    /// </remarks>
    /// <param name="manager">The checkpoint manager implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCheckpointManager(ICheckpointManager<T, TInput, TOutput> manager);

    /// <summary>
    /// Configures training monitoring for real-time visibility into training progress.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A training monitor is like a dashboard for your model training.
    /// It shows you how training is progressing, what resources are being used, and if there are any problems.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Real-time metric tracking (loss, accuracy, etc.)
    /// - Resource usage monitoring (CPU, GPU, memory)
    /// - Progress updates and ETA estimation
    /// - Alert thresholds for detecting problems
    /// </para>
    /// </remarks>
    /// <param name="monitor">The training monitor implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTrainingMonitor(ITrainingMonitor<T> monitor);

    /// <summary>
    /// Registers a per-epoch training callback using a simple delegate.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the one-liner way to watch training as it happens. The
    /// function you pass runs after every epoch and receives the current loss and epoch number.
    /// Return <c>true</c> to keep training or <c>false</c> to stop early.
    /// </para>
    /// <para>
    /// Call it multiple times (and mix it with the <see cref="ITrainingCallback{T}"/> overload)
    /// to register several callbacks; training aborts if any of them returns <c>false</c>.
    /// </para>
    /// </remarks>
    /// <param name="onEpochEnd">
    /// A function called once after each epoch with a <see cref="TrainingProgress{T}"/> snapshot;
    /// return <c>true</c> to continue or <c>false</c> to request an early stop.
    /// </param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTrainingCallback(Func<TrainingProgress<T>, bool> onEpochEnd);

    /// <summary>
    /// Registers a full <see cref="ITrainingCallback{T}"/> that observes training and can abort it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you want a reusable object that sets up before
    /// training, reacts after each epoch, and cleans up at the end — for example
    /// <see cref="AiDotNet.TrainingMonitoring.HealthMonitorCallback{T}"/>, which automatically
    /// stops a run whose loss blows up.
    /// </para>
    /// <para>
    /// Register multiple callbacks (and combine with the delegate overload) as needed; they are
    /// all invoked each epoch and training aborts if any returns <c>false</c>.
    /// </para>
    /// </remarks>
    /// <param name="callback">The callback whose lifecycle methods the training loop invokes.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTrainingCallback(ITrainingCallback<T> callback);

    /// <summary>
    /// Configures model registry for centralized model storage and versioning.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> A model registry is like a library for your trained models.
    /// It keeps track of all your models, their versions, and which ones are in production.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Storing and versioning trained models
    /// - Managing model lifecycle (development → staging → production)
    /// - Tracking model metadata and lineage
    /// - Comparing different model versions
    /// </para>
    /// </remarks>
    /// <param name="registry">The model registry implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModelRegistry(IModelRegistry<T, TInput, TOutput> registry);

    /// <summary>
    /// Configures data version control for tracking dataset changes.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Data version control is like Git, but for your datasets.
    /// It tracks what data was used for training each model and lets you reproduce experiments.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Creating and tracking dataset versions
    /// - Computing dataset hashes for integrity verification
    /// - Tracking data lineage and transformations
    /// - Linking datasets to training runs
    /// </para>
    /// </remarks>
    /// <param name="dataVersionControl">The data version control implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataVersionControl(IDataVersionControl<T> dataVersionControl);

    /// <summary>
    /// Configures hyperparameter optimization for automatic tuning of model settings.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Hyperparameter optimization automatically finds the best settings
    /// for your model (like learning rate, number of layers, etc.) instead of you having to guess.
    /// </para>
    /// <para>
    /// Key features include:
    /// - Systematic search through hyperparameter space
    /// - Multiple search strategies (grid, random, Bayesian)
    /// - Tracking and comparing trial results
    /// - Early stopping of unpromising trials
    /// </para>
    /// <para>
    /// Every trial trains a fresh model, and the final model is trained with the winning trial's values. A name in the
    /// search space is the name of an option of the model or of its optimizer; letter case, <c>_</c> and <c>-</c> do not
    /// matter. Write <c>model.</c> or <c>optimizer.</c> in front of a name that both of them have. A name that matches
    /// nothing, or a value that does not convert, is an error before the first trial.
    /// </para>
    /// <para>
    /// Example:
    /// <code>
    /// var searchSpace = new HyperparameterSearchSpace();
    /// searchSpace.AddContinuous("model.Alpha", 0.0001, 10, logScale: true);
    ///
    /// var optimizer = new RandomSearchOptimizer&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
    /// var result = builder
    ///     .ConfigureModel(model)
    ///     .ConfigureHyperparameterOptimizer(optimizer, searchSpace, nTrials: 20)
    ///     .Build(x, y);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="optimizer">The hyperparameter optimizer implementation to use.</param>
    /// <param name="searchSpace">The hyperparameter search space defining parameter ranges. If null, hyperparameter optimization is disabled.</param>
    /// <param name="nTrials">Number of trials to run. Default is 10.</param>
    /// <param name="options">How trials are scored. If null, the validation rows are scored with root mean squared error
    /// for numeric targets and accuracy for class labels.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureHyperparameterOptimizer(
        IHyperparameterOptimizer<T, TInput, TOutput> optimizer,
        HyperparameterSearchSpace? searchSpace = null,
        int nTrials = 10,
        HyperparameterSearchOptions<T, TInput, TOutput>? options = null);

    /// <summary>
    /// Configures data augmentation for training and inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Data augmentation creates variations of training data on-the-fly to help models
    /// generalize better. This configuration covers both training-time augmentation
    /// and Test-Time Augmentation (TTA) for improved inference accuracy.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Augmentation is like showing the model many variations of
    /// the same data. For images, this might include rotations, flips, and color changes.
    /// The model learns to recognize objects regardless of these variations.
    /// </para>
    /// <para><b>Key features:</b>
    /// <list type="bullet">
    /// <item>Automatic data-type detection (image, tabular, audio, text, video)</item>
    /// <item>Industry-standard defaults that work well out-of-the-box</item>
    /// <item>Test-Time Augmentation (TTA) enabled by default for better predictions</item>
    /// </list>
    /// </para>
    /// <para>
    /// Example - Simple usage with defaults:
    /// <code>
    /// var result = builder
    ///     .ConfigureModel(myModel)
    ///     .ConfigureAugmentation()  // Uses auto-detected defaults
    ///     .Build(X, y);
    /// </code>
    /// </para>
    /// <para>
    /// Example - Custom configuration:
    /// <code>
    /// var result = builder
    ///     .ConfigureModel(myModel)
    ///     .ConfigureAugmentation(new AugmentationConfig
    ///     {
    ///         EnableTTA = true,
    ///         TTANumAugmentations = 8,
    ///         ImageSettings = new ImageAugmentationSettings
    ///         {
    ///             EnableFlips = true,
    ///             EnableRotation = true,
    ///             RotationRange = 20.0
    ///         }
    ///     })
    ///     .Build(images, labels);
    /// </code>
    /// </para>
    /// </remarks>
    /// <param name="config">
    /// Augmentation configuration. If null, uses industry-standard defaults
    /// with automatic data-type detection.
    /// </param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAugmentation(
        Augmentation.AugmentationConfig? config = null);

    // ========================================================================
    // Core ML Building Blocks
    // ========================================================================

    /// <summary>
    /// Configures the loss function used to measure prediction error during training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A loss function measures how far off your model's predictions
    /// are from the correct answers. Lower loss means better predictions. Different loss functions
    /// are suited for different tasks (e.g., MSE for regression, CrossEntropy for classification).</para>
    /// </remarks>
    /// <param name="lossFunction">The loss function implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureLossFunction(ILossFunction<T> lossFunction);

    // ConfigureActivationFunction was removed: activation is a required parameter where a layer is
    // constructed (new DenseLayer<T>(64, new ReLUActivation<T>())), so a builder-level equivalent
    // could never be the real thing. It also had no single meaning — the correct choice differs by
    // role (a ReLU output head clamps a regressor's negative predictions; a sigmoid on hidden layers
    // reintroduces vanishing gradients), which is why the options model splits Hidden/Output rather
    // than exposing one knob. It accepted a value and silently discarded it; removing it turns that
    // runtime no-op into a compile error that names the problem.

    // ConfigureKernelFunction removed: a kernel is a constructor parameter of the specific kernel-based
    // model (SVM, GP, etc.). Set it on that model's options — the one door.

    // ConfigureClustering removed: IClustering<T> IS an IFullModel; pass it via ConfigureModel(...).

    // ConfigureLayer removed: a layer is a constructor input to a NeuralNetworkArchitecture the model
    // is built from. Compose the architecture and pass the model via ConfigureModel(...).

    // ConfigureAnomalyDetector removed: IAnomalyDetector<T> is now an IFullModel<T, Matrix<T>,
    // Vector<T>> (unsupervised, like clustering); pass it via ConfigureModel(...).

    // ConfigureInterpolation removed: an interpolation method is a constructor parameter of the
    // consuming model/estimator. Set it on that model's options — the one door.

    // ConfigureInterpolation2D removed: same as ConfigureInterpolation, for the 2D case.

    // ConfigureWindowFunction removed: a window function is a constructor parameter of the consuming
    // spectral/signal model. Set it on that model's options — the one door.

    // ConfigureWaveletFunction removed: a wavelet is a constructor parameter of the consuming
    // wavelet-transform model. Set it on that model's options — the one door.

    /// <summary>
    /// Configures a learning rate scheduler that adjusts the learning rate during training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> A learning rate scheduler changes how fast your model learns
    /// over the course of training. Typically you start with a higher learning rate and reduce it
    /// over time, allowing the model to make large improvements early and fine-tune later.
    /// Common schedulers include StepLR, CosineAnnealing, and ReduceOnPlateau.</para>
    /// </remarks>
    /// <param name="scheduler">The learning rate scheduler implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureLearningRateScheduler(LearningRateSchedulers.ILearningRateScheduler scheduler);

    // ConfigureLinkFunction removed: a link function is a constructor parameter of the GLM that uses
    // it. Set it on that model's options — the one door.

    // ConfigureMatrixDecomposition removed: a decomposition is a constructor parameter of the consuming
    // linear-algebra model/solver. Set it on that model's options — the one door.

    // ConfigureGaussianProcess removed: IGaussianProcess<T> is now an IFullModel<T, Matrix<T>,
    // Vector<T>>; pass it via ConfigureModel(...). Its (mean, variance) Predict overload and uncertainty
    // API remain available directly on the model instance.

    // ========================================================================
    // Domain-Specific ML Categories
    // ========================================================================

    /// <summary>
    /// Configures an audio effect for audio signal processing pipelines.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Audio effects transform sound signals, such as applying
    /// reverb, equalization, noise reduction, or pitch shifting. These are useful for audio
    /// preprocessing and augmentation in speech and music ML pipelines.</para>
    /// </remarks>
    /// <param name="audioEffect">The audio effect implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAudioEffect(IAudioEffect<T> audioEffect);

    /// <summary>
    /// Configures an active learning strategy for intelligently selecting training samples.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Active learning helps your model learn more efficiently by
    /// choosing the most informative samples to label next. Instead of labeling all your data,
    /// the model asks for labels on the examples it's most uncertain about, saving labeling effort.</para>
    /// </remarks>
    /// <param name="strategy">The active learning strategy implementation to use.</param>
    /// <param name="unlabeledPool">Unlabeled pool to rank; when null, the held-out test partition is used.</param>
    /// <param name="batchSize">How many samples to select for labeling. Defaults to 10.</param>
    /// <param name="diversityWeight">Redundancy penalty for batch selection (0 = pure uncertainty). Defaults to 0.5.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureActiveLearning(
        IActiveLearningStrategy<T> strategy, Tensor<T>? unlabeledPool = null, int batchSize = 10, double diversityWeight = 0.5);

    /// <summary>
    /// Configures a continual learning trainer that can learn new tasks without forgetting old ones.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Continual learning (lifelong learning) enables your model to
    /// learn new tasks over time without forgetting what it learned before. Traditional neural
    /// networks suffer from "catastrophic forgetting" - continual learning techniques like
    /// EWC, LwF, and GEM prevent this.</para>
    /// </remarks>
    /// <param name="strategy">The continual-learning strategy; null uses an EWC + experience-replay hybrid default.</param>
    /// <param name="config">Optional continual-learning configuration; sensible defaults when null.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureContinualLearning(
        ContinualLearning.Interfaces.IContinualLearningStrategy<T, TInput, TOutput>? strategy = null,
        ContinualLearning.Interfaces.IContinualLearnerConfig<T>? config = null);

    /// <summary>
    /// Configures a drift detector for monitoring changes in data distribution over time.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Drift detection monitors whether the data your model sees in
    /// production is changing compared to what it was trained on. If drift is detected, it may
    /// signal that your model needs retraining. Common detectors include DDM, ADWIN, and
    /// Page-Hinkley methods.</para>
    /// </remarks>
    /// <param name="driftDetector">The drift detector implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDriftDetection(DriftDetection.IDriftDetector<T> driftDetector);

    // ConfigureVideoModel removed: IVideoModel<T> : IFullModel; use ConfigureModel(...).
    // ConfigurePointCloudModel removed: IPointCloudModel<T> -> INeuralNetwork<T> -> IFullModel; use ConfigureModel(...).
    // ConfigureDocumentModel removed: IDocumentModel<T> : IFullModel; use ConfigureModel(...).
    // ConfigureFinancialModel removed: IFinancialModel<T> : IFullModel; use ConfigureModel(...).

    // ConfigureRadialBasisFunction removed: an RBF is a constructor parameter of the RBF network /
    // interpolator that uses it. Set it on that model's options — the one door.

    /// <summary>
    /// Configures a distance metric for measuring similarity between data points.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Distance metrics measure how different two data points are.
    /// They are fundamental to clustering, nearest-neighbor search, and many other ML algorithms.
    /// Common metrics include Euclidean, Manhattan, Cosine, and Mahalanobis distance.</para>
    /// </remarks>
    /// <param name="distanceMetric">The distance metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDistanceMetric(Clustering.Interfaces.IDistanceMetric<T> distanceMetric);

    /// <summary>
    /// Configures an embedding model for learning dense vector representations.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Embedding models convert high-dimensional or categorical data
    /// into compact, dense vectors that capture semantic meaning. Similar items end up close
    /// together in the embedding space. Used for text (Word2Vec, BERT), images, graphs, and more.</para>
    /// </remarks>
    /// <param name="embeddingModel">The embedding model implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEmbeddingModel(IEmbeddingModel<T> embeddingModel);

    // ConfigureScoringRule removed: set the scoring rule on the model's options
    // (NGBoostRegressionOptions<T>.ScoringRule, nullable IScoringRule<T>) — the one door. A
    // builder-level setter could not reach an already-constructed model whose rule is read in its ctor.

    /// <summary>
    /// Configures a model explainer for understanding model predictions.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Model explainers help you understand why a model makes specific
    /// predictions. This is crucial for trust, debugging, and regulatory compliance. Methods
    /// include SHAP (feature importance), LIME (local explanations), Integrated Gradients,
    /// and Attention visualization.</para>
    /// </remarks>
    /// <param name="explainer">The model explainer implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModelExplainer(IModelExplainer<T> explainer);

    // ── Extended Coverage: Model Options, Data Transformers, Splitting, Metrics, Vectorization, Storage ──

    // ConfigureModelOptions was removed: a model's options are a constructor parameter
    // (new NBEATSModel<T>(new NBEATSModelOptions<T> { ... })), read during construction to build the
    // model's layers and state. By the time the builder sees the model those decisions are already
    // made, so a builder-level setter could not apply them. IConfigurableModel is internal and
    // exposes only GetOptions(); there is no setter to route this to. It accepted an options object
    // and silently discarded it; removing it turns that runtime no-op into a compile error.

    // ConfigureDataTransformer was removed: it was a strict duplicate of ConfigurePreprocessing,
    // which takes the identical IDataTransformer<T, TInput, TInput> and is fully wired. Its doc
    // claimed "preprocessing OR postprocessing", but its type parameters <T, TInput, TInput> only
    // permit the preprocessing direction — the mismatch that likely produced the bug. Use
    // ConfigurePreprocessing for the input direction and ConfigurePostprocessing for the output one.

    /// <summary>
    /// Configures a data splitting strategy for dividing datasets into train/test/validation sets.
    /// </summary>
    /// <param name="splitter">The data splitter implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDataSplitter(Preprocessing.DataPreparation.IDataSplitter<T> splitter);

    /// <summary>
    /// Configures a classification metric for evaluating classifier performance.
    /// </summary>
    /// <param name="metric">The classification metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureClassificationMetric(Evaluation.Metrics.IClassificationMetric<T> metric);

    /// <summary>
    /// Configures a regression metric for evaluating regression model performance.
    /// </summary>
    /// <param name="metric">The regression metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureRegressionMetric(Evaluation.Metrics.IRegressionMetric<T> metric);

    /// <summary>
    /// Configures a text vectorizer for converting text data into numeric feature vectors.
    /// </summary>
    /// <param name="vectorizer">The text vectorizer implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTextVectorizer(ITextVectorizer<T> vectorizer);

    // ConfigureDocumentStore removed: pass the store via ConfigureRetrievalAugmentedGeneration(documentStore: ...), which consumes it (HybridGraphRetriever).

    // ConfigureBenchmark removed: benchmarking is a post-build action. Call
    // AiModelResult.EvaluateBenchmarkAsync(benchmark, ...); its generic score type is independent of
    // the model's numeric type, which a builder-stored IBenchmark<T> could not express.

    // ── Extended Coverage: Physics, Clustering Evaluation, Curriculum Learning ──

    // ConfigurePDESpecification removed: the PDE a physics-informed model must satisfy is a constructor
    // parameter of that model. Set it on the model's options — the one door.

    /// <summary>
    /// Configures an internal cluster metric for evaluating clustering quality without ground truth labels.
    /// </summary>
    /// <param name="metric">The cluster metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureClusterMetric(Clustering.Evaluation.IClusterMetric<T> metric);

    /// <summary>
    /// Configures an extra financial metric to score a forecasting/financial model on (money-side analogue of
    /// <see cref="ConfigureClusterMetric"/>), added on top of the default financial-metric set that runs
    /// automatically for any financial or time-series forecasting model.
    /// </summary>
    /// <param name="metric">The financial metric implementation to add.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureFinancialMetric(Finance.Evaluation.IFinancialMetric<T> metric);

    /// <summary>
    /// Configures an external cluster metric for evaluating clustering quality against ground truth labels.
    /// </summary>
    /// <param name="metric">The external cluster metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureExternalClusterMetric(Clustering.Evaluation.IExternalClusterMetric<T> metric);

    /// <summary>
    /// Configures a curriculum scheduler for ordering training samples by difficulty.
    /// </summary>
    /// <param name="scheduler">The curriculum scheduler implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCurriculumScheduler(CurriculumLearning.Interfaces.ICurriculumScheduler<T> scheduler);

    // ── Extended Coverage: RL Exploration, SSL, Active Learning, Time Series ──

    /// <summary>
    /// Configures an exploration strategy for reinforcement learning agents.
    /// </summary>
    /// <param name="strategy">The exploration strategy implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureExplorationStrategy(ReinforcementLearning.Policies.Exploration.IExplorationStrategy<T> strategy);

    /// <summary>
    /// Configures curiosity (intrinsic-motivation) exploration for reinforcement learning; null uses a
    /// Random Network Distillation default.
    /// </summary>
    /// <param name="module">The intrinsic-reward module; null uses Random Network Distillation.</param>
    /// <param name="weight">Weight applied to the intrinsic reward. Defaults to 0.5.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCuriosity(
        ReinforcementLearning.IntrinsicMotivation.IIntrinsicRewardModule<T>? module = null, double weight = 0.5);

    /// <summary>
    /// Configures a self-supervised learning method for learning representations without labeled data.
    /// </summary>
    /// <param name="method">The SSL method implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSelfSupervisedLearningMethod(SelfSupervisedLearning.ISelfSupervisedLearningMethod<T> method);

    /// <summary>
    /// Configures a stopping criterion for active learning loops.
    /// </summary>
    /// <param name="criterion">The stopping criterion implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureStoppingCriterion(ActiveLearning.Interfaces.IStoppingCriterion<T> criterion);

    /// <summary>
    /// Configures a time series decomposition method for separating time series into components.
    /// </summary>
    /// <param name="decomposition">The time series decomposition implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTimeSeriesDecomposition(ITimeSeriesDecomposition<T> decomposition);

    // ── Extended Coverage: Distillation, Compression, Tools ──

    /// <summary>
    /// Configures a knowledge distillation strategy for transferring knowledge between models.
    /// </summary>
    /// <param name="strategy">The distillation strategy implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureDistillationStrategy(IDistillationStrategy<T> strategy);

    /// <summary>
    /// Configures a model compression strategy for reducing model size and inference cost.
    /// </summary>
    /// <param name="strategy">The model compression strategy implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureModelCompressionStrategy(IModelCompressionStrategy<T> strategy);

    /// <summary>
    /// Configures a tool for agent-based systems and function calling.
    /// </summary>
    /// <param name="tool">The tool implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureTool(IAgentTool tool);

    // ── Extended Coverage: Diffusion, RL Environments, Adversarial, Audio, Similarity ──

    // ConfigureNoiseScheduler removed: the noise schedule is a constructor parameter of the diffusion
    // model that uses it. Set it on that model's options — the one door.

    /// <summary>
    /// Configures a reinforcement learning environment for agent training.
    /// </summary>
    /// <param name="environment">The environment implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEnvironment(IEnvironment<T> environment);

    /// <summary>
    /// Configures an adversarial attack method for evaluating model robustness.
    /// </summary>
    /// <param name="attack">The adversarial attack implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAdversarialAttack(IAdversarialAttack<T, TInput, TOutput> attack);

    /// <summary>
    /// Configures an adversarial defense method for improving model robustness.
    /// </summary>
    /// <param name="defense">The adversarial defense implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAdversarialDefense(IAdversarialDefense<T, TInput, TOutput> defense);

    /// <summary>
    /// Configures a certified defense for providing formal robustness guarantees.
    /// </summary>
    /// <param name="defense">The certified defense implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureCertifiedDefense(ICertifiedDefense<T, TInput, TOutput> defense);

    /// <summary>
    /// Configures a query strategy for active learning sample selection.
    /// </summary>
    /// <param name="strategy">The query strategy implementation to use.</param>
    /// <param name="unlabeledPool">Per-sample unlabeled pool to rank; required for a selection to run.</param>
    /// <param name="batchSize">How many samples to select for labeling. Defaults to 10.</param>
    /// <param name="diversityWeight">Redundancy penalty for batch selection (0 = pure uncertainty). Defaults to 0.5.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureQueryStrategy(
        ActiveLearning.Interfaces.IQueryStrategy<T, TInput, TOutput> strategy,
        IReadOnlyList<TInput>? unlabeledPool = null, int batchSize = 10, double diversityWeight = 0.5);

    /// <summary>
    /// Configures an audio enhancer for improving audio quality.
    /// </summary>
    /// <param name="enhancer">The audio enhancer implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureAudioEnhancer(IAudioEnhancer<T> enhancer);


    /// <summary>
    /// Configures a similarity metric for vector similarity search operations.
    /// </summary>
    /// <param name="metric">The similarity metric implementation to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureSimilarityMetric(RetrievalAugmentedGeneration.VectorSearch.ISimilarityMetric<T> metric);

    /// <summary>
    /// Configures a vector document store as the RAG backend, building a default dense retriever over it.
    /// </summary>
    /// <param name="store">The document store to retrieve from.</param>
    /// <param name="defaultTopK">Default number of documents the retriever returns per query.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureVectorStore(IDocumentStore<T> store, int defaultTopK = 5);

    /// <summary>
    /// Configures an in-memory vector index (Flat / HNSW / IVF / LSH) with a similarity metric and builds
    /// a dense retriever over it.
    /// </summary>
    /// <param name="indexKind">Which in-memory index to build.</param>
    /// <param name="vectorDimension">The embedding dimension (0 = inferred on first add).</param>
    /// <param name="metric">The similarity metric; when null the configured metric (or cosine) is used.</param>
    /// <param name="defaultTopK">Default number of documents the retriever returns per query.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureVectorIndex(
        AiDotNet.Enums.VectorIndexKind indexKind = AiDotNet.Enums.VectorIndexKind.Flat,
        int vectorDimension = 0,
        RetrievalAugmentedGeneration.VectorSearch.ISimilarityMetric<T>? metric = null,
        int defaultTopK = 5);

    /// <summary>
    /// Configures a dependency-free native ANN index (Flat / IVF / PQ / IVFPQ) implemented on the AiDotNet
    /// Tensors fused-kernel stack, adapts it into a document store, and builds a dense retriever over it. This
    /// is the self-contained replacement for the external FaissNet backend — no FAISS / MKL native dependency —
    /// and dispatches to the GPU ANN kernels across all supported backends when <paramref name="useGpu"/> is set.
    /// </summary>
    /// <param name="indexType">Which native ANN structure to build (default exact Flat).</param>
    /// <param name="vectorDimension">The embedding dimension (0 = inferred on first add).</param>
    /// <param name="metric">Distance metric (default cosine).</param>
    /// <param name="nlist">IVF coarse lists (IVF/IVFPQ only).</param>
    /// <param name="nprobe">IVF lists probed per query (IVF/IVFPQ only).</param>
    /// <param name="m">PQ subspaces (PQ/IVFPQ only; must divide the dimension).</param>
    /// <param name="ksub">PQ sub-centroids per subspace (PQ/IVFPQ only).</param>
    /// <param name="useGpu">When true, attaches the best available GPU backend so ANN ops use the fused kernels.</param>
    /// <param name="defaultTopK">Default number of documents the retriever returns per query.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureNativeAnnIndex(
        RetrievalAugmentedGeneration.VectorSearch.Indexes.AnnVectorIndexType indexType = RetrievalAugmentedGeneration.VectorSearch.Indexes.AnnVectorIndexType.Flat,
        int vectorDimension = 0,
        RetrievalAugmentedGeneration.VectorSearch.Indexes.AnnVectorMetric metric = RetrievalAugmentedGeneration.VectorSearch.Indexes.AnnVectorMetric.Cosine,
        int nlist = 64,
        int nprobe = 8,
        int m = 8,
        int ksub = 256,
        bool useGpu = false,
        int defaultTopK = 5);

    /// <summary>
    /// Materializes a declarative RAG configuration into the builder's RAG components (chunking, embedding,
    /// document store + retriever, reranking, context compression).
    /// </summary>
    /// <param name="config">The RAG configuration to apply.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureRAG(RetrievalAugmentedGeneration.Configuration.RAGConfiguration<T> config);

    /// <summary>
    /// Configures the settings an evolution run uses: budgets, islands, the archive grid, persistence, and tracing.
    /// </summary>
    /// <param name="options">The run settings, validated and copied on this call.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// This is the settings-only entry point. Pair it with <see cref="ConfigureProgramEvolution"/> to evolve source
    /// code, or use a <c>ConfigureEvolution&lt;TGenome&gt;</c> overload to evolve a candidate type of your own.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEvolution(EvolutionOptions options);

    /// <summary>
    /// Configures evolution of a candidate type of your own, without checkpointing.
    /// </summary>
    /// <typeparam name="TGenome">The immutable candidate type being evolved.</typeparam>
    /// <param name="task">Canonicalizes and scores a candidate.</param>
    /// <param name="variation">Proposes a child from a parent and its inspirations.</param>
    /// <param name="options">Run settings, or <see langword="null"/> to reuse the configured ones.</param>
    /// <param name="selection">Optional parent and inspiration policy.</param>
    /// <param name="refiner">Optional inner optimizer applied to a proposal before it is scored.</param>
    /// <param name="migration">Optional island migration policy.</param>
    /// <param name="observer">Optional observer for run events.</param>
    /// <param name="genomeDistance">
    /// Optional structural distance between two candidates, required whenever
    /// <see cref="AiDotNet.Configuration.EvolutionOptions.NoveltyDistanceThreshold"/> is positive.
    /// </param>
    /// <param name="archiveFactory">Optional factory for a distinct empty archive per island.</param>
    /// <param name="winnerModelFactory">Optional typed adapter that materializes the best genome as the built model.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// Checkpointing needs a genome codec, so this overload rejects options that request it; use the overload that
    /// takes an <see cref="IEvolutionGenomeCodec{TGenome}"/> instead.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEvolution<TGenome>(
        IEvolutionTask<TGenome> task,
        IVariationOperator<TGenome> variation,
        EvolutionOptions? options = null,
        ISelectionPolicy<TGenome>? selection = null,
        ICandidateRefiner<TGenome>? refiner = null,
        IMigrationPolicy<TGenome>? migration = null,
        IEvolutionObserver<TGenome>? observer = null,
        IGenomeDistance<TGenome>? genomeDistance = null,
        Func<int, IEvolutionArchive<TGenome>>? archiveFactory = null,
        Func<TGenome, IFullModel<T, TInput, TOutput>>? winnerModelFactory = null);

    /// <summary>
    /// Configures evolution of a candidate type of your own, with checkpointing and resume available.
    /// </summary>
    /// <typeparam name="TGenome">The immutable candidate type being evolved.</typeparam>
    /// <param name="task">Canonicalizes and scores a candidate.</param>
    /// <param name="variation">Proposes a child from a parent and its inspirations.</param>
    /// <param name="genomeCodec">Serializes a genome to text and back, which is what makes a checkpoint possible.</param>
    /// <param name="options">Run settings, or <see langword="null"/> to reuse the configured ones.</param>
    /// <param name="selection">Optional parent and inspiration policy.</param>
    /// <param name="refiner">Optional inner optimizer applied to a proposal before it is scored.</param>
    /// <param name="migration">Optional island migration policy.</param>
    /// <param name="observer">Optional observer for run events.</param>
    /// <param name="checkpointStore">Optional store; a JSON file store is derived when the options ask for one.</param>
    /// <param name="genomeDistance">
    /// Optional structural distance between two candidates, required whenever
    /// <see cref="AiDotNet.Configuration.EvolutionOptions.NoveltyDistanceThreshold"/> is positive.
    /// </param>
    /// <param name="archiveFactory">Optional factory for a distinct empty archive per island.</param>
    /// <param name="winnerModelFactory">Optional typed adapter that materializes the best genome as the built model.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEvolution<TGenome>(
        IEvolutionTask<TGenome> task,
        IVariationOperator<TGenome> variation,
        IEvolutionGenomeCodec<TGenome> genomeCodec,
        EvolutionOptions? options = null,
        ISelectionPolicy<TGenome>? selection = null,
        ICandidateRefiner<TGenome>? refiner = null,
        IMigrationPolicy<TGenome>? migration = null,
        IEvolutionObserver<TGenome>? observer = null,
        IEvolutionCheckpointStore? checkpointStore = null,
        IGenomeDistance<TGenome>? genomeDistance = null,
        Func<int, IEvolutionArchive<TGenome>>? archiveFactory = null,
        Func<TGenome, IFullModel<T, TInput, TOutput>>? winnerModelFactory = null);

    /// <summary>
    /// Configures the programs a program-evolution run starts from, as plain source text.
    /// </summary>
    /// <param name="options">The seed sources, one per starting candidate.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEvolutionSeeds(EvolutionSeedOptions options);

    /// <summary>
    /// Configures the candidates a typed evolution run starts from.
    /// </summary>
    /// <typeparam name="TGenome">The candidate type; it must match the one given to <c>ConfigureEvolution</c>.</typeparam>
    /// <param name="seeds">The starting candidates, consumed in order before any variation proposal.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEvolutionSeeds<TGenome>(IEnumerable<TGenome> seeds);

    /// <summary>
    /// Configures evolution of source code: the OpenEvolve-equivalent entry point.
    /// </summary>
    /// <param name="options">Seeds, bounds, prompting, sandboxing, and how a candidate program is scored.</param>
    /// <returns>The builder instance for method chaining.</returns>
    /// <remarks>
    /// The run also needs a chat client from <see cref="ConfigureChatClient"/> and a way to score a candidate —
    /// either test cases or an evaluator script on the options.
    /// </remarks>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProgramEvolution(ProgramEvolutionOptions options);

    /// <summary>
    /// Configures the language model that proposes program edits.
    /// </summary>
    /// <param name="chatClient">The client that talks to the model.</param>
    /// <param name="options">Optional retry policy, timeout, filters, and recording settings.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureChatClient(
        AiDotNet.Agentic.Models.IChatClient<T> chatClient,
        ChatClientOptions? options = null);

    /// <summary>
    /// Configures the embedding model used to spot candidates that are near-duplicates of ones already tried.
    /// </summary>
    /// <param name="embeddingClient">The client that turns program text into vectors.</param>
    /// <param name="cacheCapacity">
    /// How many embeddings to remember so a repeated candidate costs nothing; zero disables the cache.
    /// </param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureEmbeddingClient(
        IEmbeddingClient embeddingClient,
        int cacheCapacity = AiDotNet.Agentic.Embeddings.CachingEmbeddingClient.DefaultCapacity);

    /// <summary>
    /// Configures several language models as one weighted ensemble.
    /// </summary>
    /// <param name="clients">The member clients; each call picks one of them.</param>
    /// <param name="weights">Optional relative weights, one per client and in the same order.</param>
    /// <param name="ensembleOptions">Optional selection seed, fallback behaviour, and ensemble model identifier.</param>
    /// <param name="options">Optional retry policy, timeout, filters, and recording applied around the ensemble.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureChatClientEnsemble(
        IReadOnlyList<AiDotNet.Agentic.Models.IChatClient<T>> clients,
        IReadOnlyList<double>? weights = null,
        WeightedEnsembleChatClientOptions? ensembleOptions = null,
        ChatClientOptions? options = null);

    /// <summary>
    /// Configures the execution boundary and resource limits applied to generated programs.
    /// </summary>
    /// <param name="options">The sandbox mode, limits, and interpreters; <see langword="null"/> uses the defaults.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProgramSandbox(ProgramSandboxOptions? options = null);

    /// <summary>
    /// Configures the engine that runs generated programs, replacing the built-in sandbox.
    /// </summary>
    /// <param name="engine">The execution engine to use.</param>
    /// <returns>The builder instance for method chaining.</returns>
    IAiModelBuilder<T, TInput, TOutput> ConfigureProgramExecutionEngine(
        AiDotNet.ProgramSynthesis.Interfaces.IProgramExecutionEngine engine);

}
