using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Distilled T5 text encoder conditioning module — same architecture as T5
/// but half the layer count, per the DistilBERT-style knowledge-distillation
/// recipe (Sanh et al., 2019).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
[ModelDomain(ModelDomain.NaturalLanguageProcessing)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter",
    "https://arxiv.org/abs/1910.01108",
    Year = 2019,
    Authors = "Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf")]
public class DistilledT5TextConditioner<T> : TextConditioningBase<T>
{
    /// <summary>The sizes the encoder is built with: the variant's published ones or the checkpoint's, then the options'.</summary>
    private readonly T5TextConfiguration _configuration;

    /// <inheritdoc />
    public override bool ProducesPooledOutput => false;

    /// <summary>Creates the encoder, with random weights unless the options name a <c>Pretrained</c> checkpoint.</summary>
    /// <param name="tokenizer">The encoder's tokenizer. Null reads the one published with the <c>Pretrained</c> checkpoint.</param>
    /// <param name="architecture">Optional architecture; its <see cref="NeuralNetworkArchitecture{T}.Layers"/> replace the
    /// default encoder.</param>
    /// <param name="options">The variant, the checkpoint and the sizes to change. The conditioner keeps its own copy.</param>
    /// <exception cref="ArgumentNullException">There is neither a tokenizer nor a checkpoint to read one from.</exception>
    /// <exception cref="FileNotFoundException">The checkpoint has no configuration, weights or tokenizer.</exception>
    /// <exception cref="InvalidDataException">The checkpoint lacks a tensor of the encoder, or stores another shape.</exception>
    public DistilledT5TextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        DistilledT5TextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: options.MaxSequenceLength,
            embeddingDimension: ResolveConfiguration(options, tokenizer).HiddenSize,
            options: options)
    {
        _configuration = ResolveConfiguration(options, tokenizer);
        // The stack is built here because CreateDefaultLayers reads this class's fields. Its weights are allocated when
        // first used, so a large variant costs nothing yet.
        InitializeLayers();
        using var checkpoint = TextEncoderCheckpoint.OpenWeights(options, name => name == SharedTable || name.StartsWith("encoder.", StringComparison.Ordinal));
        if (checkpoint is not null)
        {
            int depth = T5TextConfiguration.FromJson(options.CheckpointConfig!).NumLayers;
            var selected = TeacherBlocks(options, depth, _configuration.NumLayers);
            LoadTorchWeights(checkpoint.Weights, selected);
            TextEncoderCheckpoint.RequireT5WeightsUsed(checkpoint, depth, selected);
        }
    }

    private const string SharedTable = "shared.weight";

    /// <summary>Loads the encoder of a Hugging Face T5 state dict (<c>T5EncoderModel</c> or a whole T5).</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source) =>
        LoadTorchWeights(source, (Options as DistilledT5TextConditionerOptions) is { CheckpointConfig: { } config } options
            ? TeacherBlocks(options, T5TextConfiguration.FromJson(config).NumLayers, _configuration.NumLayers)
            : null);

    private void LoadTorchWeights(ModelLoading.TorchTensorSource source, int[]? selected)
    {
        Encoder("A published T5 checkpoint").LoadTorchWeights(
            source, source.Contains(SharedTable) ? SharedTable : "encoder.embed_tokens.weight", selected);
        InvalidateConditionerCompiledPlans();
    }

    /// <summary>The checkpoint's blocks the student's layers start from.</summary>
    /// <exception cref="InvalidDataException">The checkpoint is shallower than the student.</exception>
    /// <exception cref="ArgumentException">The options choose another number of layers, or one the checkpoint lacks.</exception>
    internal static int[] TeacherBlocks(DistilledT5TextConditionerOptions options, int teacher, int student)
    {
        if (teacher < student)
            throw new InvalidDataException(
                $"The checkpoint has {teacher} encoder layers, fewer than this encoder's {student}. Set NumLayers to at most {teacher}.");
        if (options.TeacherLayers is { } chosen)
        {
            if (chosen.Length != student)
                throw new ArgumentException($"TeacherLayers holds {chosen.Length} indices; this encoder has {student} layers.", nameof(options));
            if (chosen[chosen.Length - 1] >= teacher)
                throw new ArgumentException($"TeacherLayers names layer {chosen[chosen.Length - 1]}; the checkpoint has {teacher}.", nameof(options));
            return chosen;
        }
        // DistilBERT's choice of layers 0, 2, 4, 7, 9 and 11 out of 12, for any two depths.
        var blocks = new int[student];
        for (int i = 1; i < student; i++) blocks[i] = (int)Math.Round((double)i * (teacher - 1) / (student - 1), MidpointRounding.AwayFromZero);
        return blocks;
    }

    private static T5TextConfiguration ResolveConfiguration(DistilledT5TextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        // The variant of T5 v1.1 with half its encoder layers. A checkpoint sets the widths, never the student's depth.
        var teacher = T5TextConfiguration.Published(options.Variant switch
        {
            DistilledT5Variant.Small => T5Variant.Small,
            DistilledT5Variant.Base => T5Variant.Base,
            DistilledT5Variant.Large => T5Variant.Large,
            _ => throw new ArgumentOutOfRangeException(nameof(options), options.Variant, "Unknown DistilledT5 variant."),
        });
        int depth = teacher.NumLayers / 2;
        if (options.CheckpointConfig is { } config) teacher = T5TextConfiguration.FromJson(config);
        return (teacher with { NumLayers = depth }).With(options, tokenizer);
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        yield return _configuration.CreateLayer<T>();
    }

    /// <inheritdoc />
    private protected override Tensor<T> EncodeMasked(Tensor<T> tokenIds, Tensor<T> attentionMask) =>
        Encoder("An attention mask").Encode(tokenIds, attentionMask);

    private T5TextEncoderLayer<T> Encoder(string use) => Layers.Count == 1 && Layers[0] is T5TextEncoderLayer<T> encoder
        ? encoder
        : throw new NotSupportedException($"{use} needs the default encoder; this conditioner runs a custom layer list.");

    private static NeuralNetworkArchitecture<T> BuildDefaultArchitecture() =>
        new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Custom,
            complexity: NetworkComplexity.Deep,
            inputSize: 1);
}
