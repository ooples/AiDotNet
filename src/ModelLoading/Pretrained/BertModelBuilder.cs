using AiDotNet.Agentic.Models.Local;
using AiDotNet.Finance.NLP;
using AiDotNet.Models.Options;
using AiDotNet.NER.Options;
using AiDotNet.NER.TransformerBased;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>
/// Builds the text models that are a plain BERT with a classifier on top, from any checkpoint with BERT's own weight names.
/// They read token ids, <c>[batch, tokens]</c>.
/// </summary>
/// <remarks>
/// The models differ in the text their weights were trained on, not in their layers. Which one a checkpoint is cannot be
/// read from it, so it is chosen by name: <c>PretrainedSource.HuggingFace(...).WithArchitecture("ClinicalBERTNER")</c>.
/// </remarks>
/// <typeparam name="T">The numeric type used for computation.</typeparam>
internal static class BertModelBuilder<T>
{
    private const double Dropout = 0.1;

    internal static IEnumerable<KeyValuePair<string, PretrainedArchitectures<T>.DecoderFactory>> Factories()
    {
        yield return Tagger("BertForTokenClassification", (architecture, options) => new BERTNER<T>(architecture, options));
        yield return Tagger("BERTNER", (architecture, options) => new BERTNER<T>(architecture, options));
        yield return Tagger("BLINKNER", (architecture, options) => new BLINKNER<T>(architecture, options));
        yield return Tagger("ClinicalBERTNER", (architecture, options) => new ClinicalBERTNER<T>(architecture, options));
        yield return Tagger("LegalBERTNER", (architecture, options) => new LegalBERTNER<T>(architecture, options));
        yield return Tagger("PubMedBERTNER", (architecture, options) => new PubMedBERTNER<T>(architecture, options));
        yield return Tagger("SECBertNER", (architecture, options) => new SECBertNER<T>(architecture, options));
        yield return Tagger("SciBERTNER", (architecture, options) => new SciBERTNER<T>(architecture, options));
        yield return Tagger("TinyBERTNER", (architecture, options) => new TinyBERTNER<T>(architecture, options));
        yield return new KeyValuePair<string, PretrainedArchitectures<T>.DecoderFactory>("SECBERT", BuildSecBert);
    }

    private static KeyValuePair<string, PretrainedArchitectures<T>.DecoderFactory> Tagger(
        string name, Func<NeuralNetworkArchitecture<T>, TransformerNEROptions, TransformerNERBase<T>> create)
        => new(name, (config, weights) => BuildTagger(config, weights, create));

    private static NeuralNetworkBase<T> BuildTagger(HuggingFaceConfig config, INamedTensorSource weights,
        Func<NeuralNetworkArchitecture<T>, TransformerNEROptions, TransformerNERBase<T>> create)
    {
        var source = SourceOf(weights);
        RequireBert(config, source);
        string[] labels = LabelsOf(config, source);

        var encoder = LayerHelper<T>.CreateFinancialBertEncoderLayers(
            config.VocabSize, config.MaxPositionEmbeddings, TokenTypes(config, source), config.HiddenSize, config.NumAttentionHeads,
            config.IntermediateSize, config.NumHiddenLayers, Dropout, Dropout, TransformerNormPlacement.PostNorm, pool: false).ToList();
        var head = LayerHelper<T>.CreateFinancialClassificationHeadLayers(labels.Length, Dropout).ToList();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        BertEncoderWeights<T>.Load(engine, source, encoder, config.HiddenSize);
        BertEncoderWeights<T>.LoadClassifier(
            engine, source, head.OfType<DenseLayer<T>>().Last(), config.HiddenSize, labels.Length, published: config.OutputClasses is null);

        return create(
            new NeuralNetworkArchitecture<T>(
                InputType.OneDimensional, NeuralNetworkTaskType.TokenClassification,
                inputSize: config.MaxPositionEmbeddings, outputSize: labels.Length, layers: encoder.Concat(head).ToList()),
            new TransformerNEROptions
            {
                HiddenDimension = config.HiddenSize,
                NumAttentionHeads = config.NumAttentionHeads,
                NumTransformerLayers = config.NumHiddenLayers,
                IntermediateDimension = config.IntermediateSize,
                NumLabels = labels.Length,
                LabelNames = labels,
                MaxSequenceLength = config.MaxPositionEmbeddings,
                DropoutRate = Dropout,
            });
    }

    private static NeuralNetworkBase<T> BuildSecBert(HuggingFaceConfig config, INamedTensorSource weights)
    {
        var source = SourceOf(weights);
        RequireBert(config, source);
        string[] labels = LabelsOf(config, source);
        var model = new SECBERT<T>(
            new NeuralNetworkArchitecture<T>(
                InputType.OneDimensional, NeuralNetworkTaskType.SequenceClassification,
                inputSize: config.MaxPositionEmbeddings, outputSize: labels.Length),
            new SECBERTOptions<T>
            {
                VocabularySize = config.VocabSize,
                HiddenDimension = config.HiddenSize,
                NumAttentionHeads = config.NumAttentionHeads,
                IntermediateDimension = config.IntermediateSize,
                NumLayers = config.NumHiddenLayers,
                NumClasses = labels.Length,
                MaxSequenceLength = config.MaxPositionEmbeddings,
                MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                TypeVocabSize = TokenTypes(config, source),
                DropoutRate = Dropout,
            });
        model.LoadPublishedWeights(source, config.OutputClasses is null ? labels : null);
        return model;
    }

    private static TorchTensorSource SourceOf(INamedTensorSource weights) => new CheckpointSource(weights);

    /// <summary>Knows which tensors there are without reading them.</summary>
    private sealed class CheckpointSource : TorchTensorSource
    {
        private readonly INamedTensorSource _weights;
        private readonly HashSet<string> _names;

        internal CheckpointSource(INamedTensorSource weights)
        {
            Guard.NotNull(weights, nameof(weights));
            _weights = weights;
            _names = new HashSet<string>(weights.TensorNames, StringComparer.Ordinal);
        }

        protected override string Description => "the checkpoint";

        public override bool Contains(string name) => _names.Contains(StoredName(name));

        protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink)
        {
            string stored = StoredName(name);
            if (!_names.Contains(stored)) throw new InvalidDataException($"The checkpoint has no tensor '{name}'.");
            var values = _weights.ReadAsDouble(stored);
            sink(0, values);
            return values.Length;
        }

        // Checkpoints converted from the first TensorFlow release call a normalization's weight gamma and its bias beta.
        private string StoredName(string name)
            => _names.Contains(name) ? name
                : name.Replace("LayerNorm.weight", "LayerNorm.gamma").Replace("LayerNorm.bias", "LayerNorm.beta");
    }

    // The layers are BERT's own: another activation, epsilon or set of names would give other answers without a word.
    private static void RequireBert(HuggingFaceConfig config, TorchTensorSource source)
    {
        if (!string.Equals(config.HiddenActivation, "gelu", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"A BERT with the activation '{config.HiddenActivation}' is not supported, only 'gelu'.");
        if (config.LayerNormEpsilon is { } epsilon && Math.Abs(epsilon - 1e-12) > 1e-15)
            throw new NotSupportedException($"A BERT with a layer_norm_eps of {epsilon} is not supported, only 1e-12.");
        if (config.ModelType.Length > 0 && !string.Equals(config.ModelType, "bert", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException($"The checkpoint is of the type '{config.ModelType}', not 'bert'.");
        if (!source.Contains(BertEncoderWeights<T>.PrefixOf(source) + "embeddings.word_embeddings.weight"))
            throw new NotSupportedException("The checkpoint does not have the weight names of a BERT.");
    }

    // config.json only names it when it differs from 2, and an earlier one not even then.
    private static int TokenTypes(HuggingFaceConfig config, TorchTensorSource source)
        => source.Read(BertEncoderWeights<T>.PrefixOf(source) + "embeddings.token_type_embeddings.weight", Array.Empty<int>()).Length
            / config.HiddenSize;

    private static string[] LabelsOf(HuggingFaceConfig config, TorchTensorSource source)
    {
        if (config.OutputClasses is { } classes) return Numbered(classes);
        if (source.TryRead("classifier.bias") is not { Length: > 0 } bias)
        {
            throw new NotSupportedException(
                $"The checkpoint has no classifier. Choose how many classes yours has with {nameof(PretrainedSource.WithOutputClasses)}.");
        }

        return config.LabelNames.Count == bias.Length ? config.LabelNames.ToArray() : Numbered(bias.Length);

        static string[] Numbered(int count) => Enumerable.Range(0, count)
            .Select(i => "LABEL_" + i.ToString(System.Globalization.CultureInfo.InvariantCulture)).ToArray();
    }
}
