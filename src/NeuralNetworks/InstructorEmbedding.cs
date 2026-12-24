using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.NeuralNetworks
{
    /// <summary>
    /// Instructor/E5 (Instruction-Tuned) embedding model implementation.
    /// Uses task-specific instructions to adapt embeddings for different use cases.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
    /// <remarks>
    /// <para>
    /// Instructor models are transformer-based encoders trained with instructions. By prepending a task 
    /// description (e.g., "Represent the Wikipedia sentence for retrieval:"), the model learns to 
    /// produce embeddings that are optimized for that specific task.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Most AI models read every sentence the same way. "Instructor" models are 
    /// like specialized scholars. If you tell them "read this like a doctor looking for a diagnosis," 
    /// they will focus on medical terms. If you tell them "read this like a poet," they will focus 
    /// on the mood. It makes the "coordinates" (embeddings) much more useful for your specific goal.
    /// </para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(inputFeatures: 8, outputSize: 4);
    /// var input = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 512 });
    /// var trainX = Tensor&lt;float&gt;.CreateRandom(4, 8);
    /// var trainY = Tensor&lt;float&gt;.CreateRandom(4, 2);
    /// var result = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
    ///     .ConfigureModel(new InstructorEmbedding&lt;float&gt;(architecture))
    ///     .Build(trainX, trainY);
    /// var embedding = result.Predict(input);
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Language)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.Transformer)]
    [ModelCategory(ModelCategory.EmbeddingModel)]
    [ModelTask(ModelTask.Embedding)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("One Embedder, Any Task: Instruction-Finetuned Text Embeddings", "https://arxiv.org/abs/2212.09741", Year = 2023, Authors = "Hongjin Su, Weijia Shi, Jungo Kasai, Yizhong Wang, Yushi Hu, Mari Ostendorf, Wen-tau Yih, Noah A. Smith, Luke Zettlemoyer, Tao Yu")]
    public partial class InstructorEmbedding<T> : TransformerEmbeddingNetwork<T>
    {
        /// <inheritdoc/>
        /// <remarks>Its layers are sized from its options, not its architecture (#2147).</remarks>
        protected override bool SizesLayersFromOptions => true;

        private readonly InstructorEmbeddingOptions _options;

        #region Fields

        private string _defaultInstruction = "Represent this text for retrieval: ";
        private int _vocabSize;
        private int _numLayers;
        private int _numHeads;
        private int _feedForwardDim;
        private EmbeddingPoolingStrategy _poolingStrategy;

        #endregion

        #region Constructors

        /// <summary>
        /// Initializes a new instance with default architecture settings.
        /// </summary>
        public InstructorEmbedding()
            : this(new NeuralNetworkArchitecture<T>(
                inputType: Enums.InputType.OneDimensional,
                taskType: Enums.NeuralNetworkTaskType.Regression,
                inputSize: 768,
                outputSize: 768))
        {
        }

        /// <summary>
        /// Initializes a new instance of the InstructorEmbedding model.
        /// </summary>
        public InstructorEmbedding(
        NeuralNetworkArchitecture<T> architecture,
        InstructorEmbeddingOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
            : base(architecture, options, tokenizer, optimizer, lossFunction)
        {
        _options = options ?? new InstructorEmbeddingOptions();
        _options.Validate();
            Options = _options;
            _vocabSize = _options.VocabSize;
            _numLayers = _options.NumLayers;
            _numHeads = _options.NumHeads;
            _feedForwardDim = _options.FeedForwardDim;
            _poolingStrategy = _options.EmbeddingPoolingStrategy;

            InitializeLayersCore(false);
        }

        #endregion

        #region Initialization

        /// <summary>
        /// Configures the transformer encoder layers for the Instructor architecture.
        /// </summary>
        protected override void InitializeLayers()
        {
            InitializeLayersCore(true);
        }

        private void InitializeLayersCore(bool useVirtualValidation)
        {
            // Defensive ClearLayers — see SGPT/BGE for context (TE-base layer
            // doubling bug).
            ClearLayers();

            if (Architecture.Layers != null && Architecture.Layers.Count > 0)
            {
                Layers.AddRange(Architecture.Layers);
                if (useVirtualValidation)
                {
                    ValidateCustomLayers(Layers);
                }
                else
                {
                    ValidateCustomLayersInternal(Layers);
                }
            }
            else
            {
                Layers.AddRange(LayerHelper<T>.CreateDefaultInstructorLayers(
                    _vocabSize,
                    EmbeddingDimension,
                    MaxTokens,
                    _numLayers,
                    _numHeads,
                    _feedForwardDim));
            }
        }

        #endregion

        #region Methods

        /// <summary>
        /// Sets the default instruction used for general embedding generation.
        /// </summary>
        public void SetDefaultInstruction(string instruction)
        {
            if (string.IsNullOrWhiteSpace(instruction))
                throw new ArgumentException("Instruction must be non-empty.", nameof(instruction));

            _defaultInstruction = instruction;
        }

        /// <summary>
        /// Encodes text into a normalized embedding vector using a task-specific instruction.
        /// </summary>
        /// <remarks>
        /// INSTRUCTOR (Su et al. 2023, sec. 2.1) encodes the instruction and the text as one sequence, so the instruction
        /// conditions every text token through attention, but mean-pools only the text tokens: the instruction tokens
        /// are masked out of the pooling. The two are tokenized separately, so the last instruction word and the first
        /// text word cannot merge into one token. (This used to concatenate the two strings and pool every token.)
        /// Both are tokenized without special tokens and placed in one copy of the tokenizer's template (for BERT,
        /// <c>[CLS] instruction text [SEP]</c>); the template's positions are reserved before truncation, and only the
        /// retained text tokens are pooled. When the sequence is too long, the text is truncated and the instruction kept,
        /// leaving at least one text token.
        /// </remarks>
        public Vector<T> EmbedWithInstruction(string text, string? instruction = null)
        {
            if (text is null) throw new ArgumentNullException(nameof(text));
            if (string.IsNullOrWhiteSpace(text))
                return base.Embed(text);

            var (prefix, suffix) = SpecialTokenTemplate();
            var instructionIds = EncodeTokenIds(instruction ?? _defaultInstruction, addSpecialTokens: false);
            var textIds = EncodeTokenIds(text, addSpecialTokens: false);
            if (textIds.Count == 0) textIds.Add(0);

            int budget = MaxTokens - prefix.Count - suffix.Count;
            if (budget < 1)
                throw new InvalidOperationException(
                    $"MaxTokens ({MaxTokens}) cannot hold the tokenizer's {prefix.Count + suffix.Count} special tokens and one text token.");
            int keepInstruction = Math.Min(instructionIds.Count, budget - 1);
            int keepText = Math.Min(textIds.Count, budget - keepInstruction);
            var ids = new List<int>(prefix.Count + keepInstruction + keepText + suffix.Count);
            ids.AddRange(prefix);
            ids.AddRange(instructionIds.Take(keepInstruction));
            ids.AddRange(textIds.Take(keepText));
            ids.AddRange(suffix);
            return EmbedTokenIds(ids, prefix.Count + keepInstruction, keepText);
        }

        [Scratch]
        private (List<int> Prefix, List<int> Suffix)? _template;

        /// <summary>
        /// The ids the tokenizer's special-token template puts before and after the content, learned from the tokenizer
        /// itself: a probe encoded with and without special tokens shows where the content sits. A template that does
        /// not keep the content intact (none of the bundled tokenizers) is treated as a prefix.
        /// </summary>
        private (List<int> Prefix, List<int> Suffix) SpecialTokenTemplate()
        {
            if (_template is { } cached) return cached;
            var empty = EncodeTokenIds(string.Empty, addSpecialTokens: true);
            const string Probe = "a";
            var content = EncodeTokenIds(Probe, addSpecialTokens: false);
            var wrapped = EncodeTokenIds(Probe, addSpecialTokens: true);
            (List<int> Prefix, List<int> Suffix) template = (empty, new List<int>());
            if (content.Count > 0 && wrapped.Count == content.Count + empty.Count)
            {
                for (int p = 0; p <= empty.Count; p++)
                {
                    if (wrapped.Skip(p).Take(content.Count).SequenceEqual(content))
                    {
                        template = (wrapped.Take(p).ToList(), wrapped.Skip(p + content.Count).ToList());
                        break;
                    }
                }
            }

            _template = template;
            return template;
        }

        /// <inheritdoc/>
        public override Vector<T> Embed(string text)
        {
            return EmbedWithInstruction(text);
        }

        /// <summary>
        /// Retrieves metadata about the Instructor model, including its default instruction.
        /// </summary>
        public override ModelMetadata<T> GetModelMetadata()
        {
            var metadata = base.GetModelMetadata();
            metadata.Name = "InstructorEmbedding";
            metadata.Description = "Instruction-Tuned high-flexibility embedding model";

            if (metadata.AdditionalInfo == null)
                metadata.AdditionalInfo = new Dictionary<string, object>();

            metadata.AdditionalInfo["DefaultInstruction"] = _defaultInstruction;
            return metadata;
        }

        /// <inheritdoc/>


        /// <inheritdoc/>


        /// <inheritdoc/>
        public override Task<Vector<T>> EmbedAsync(string text)
        {
            return Task.FromResult(Embed(text));
        }

        /// <inheritdoc/>
        public override Task<Matrix<T>> EmbedBatchAsync(IEnumerable<string> texts)
        {
            return Task.FromResult(EmbedBatch(texts));
        }

        #endregion
    }
}
