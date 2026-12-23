using System.Diagnostics.CodeAnalysis;
using AiDotNet.Attributes;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// SmartEdit - complex instruction-based image editing with a multimodal LLM.
/// </summary>
/// <remarks>
/// <para><b>Architecture, per Huang et al.</b> SmartEdit is a LATENT DIFFUSION model. The paper's
/// starting point is InstructPix2Pix, whose weakness it names directly: such methods "often fail
/// to produce satisfactory results in complex scenarios due to their dependence on the simple CLIP
/// text encoder". SmartEdit replaces that encoder with an MLLM (LLaVA) and adds a Bidirectional
/// Interaction Module, which "enables comprehensive bidirectional information interactions between
/// the input image and the MLLM" - so image and instruction inform each other before the diffusion
/// model sees either.</para>
///
/// <para>
/// The language model is LLaVA-1.1 7B: frozen CLIP ViT-L/14 image features, a linear projector and LLaMA with LoRA branches.
/// It answers the instruction with 32 learned image tokens, whose states a query transformer turns into 77 text states of
/// width 768. The interaction module then exchanges information between those and the image features, and the denoiser
/// attends to the one and adds the other to its first features. The denoiser is Stable Diffusion 1.5's U-Net with eight
/// input channels: the noisy latent and the latent of the source image.
/// </para>
///
/// <para>
/// A new model has random weights throughout. The paper starts from published LLaVA, CLIP and Stable Diffusion weights; edits
/// are not useful before the model has either loaded such weights or been trained. The full language model holds about seven
/// billion weights, which are allocated at first use.
/// </para>
///
/// <para><b>For Beginners:</b> SmartEdit edits a photo from an instruction that may need reasoning
/// - "remove the second object from the left" rather than "make it red". A language model works out
/// what you meant while looking at the picture, then a diffusion model repeatedly removes noise,
/// steered by that understanding, until the edit appears.</para>
/// </remarks>
/// <example>
/// <code>
/// // SmartEdit: complex instruction-based image editing. Every constructor argument has a default,
/// // so the paper configuration needs none of them.
/// var model = new SmartEdit&lt;float&gt;();
///
/// // Or start from its options and change what you need.
/// var configured = new SmartEdit&lt;float&gt;(options: new SmartEditOptions&lt;float&gt; { NumDiffusionSteps = 50 });
/// var edited = configured.EditImage(image, "make the cup on the left blue");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "SmartEdit: Exploring Complex Instruction-based Image Editing with Multimodal LLMs",
    "https://arxiv.org/abs/2312.06739",
    Year = 2024,
    Authors = "Huang et al."
)]
public partial class SmartEdit<T> : LatentDiffusionModelBase<T>, IImageEditingVLM<T>
{
    #region Constants

    /// <summary>StableDiffusion latent geometry, inherited from InstructPix2Pix.</summary>
    private const int LATENT_CHANNELS = 4;

    /// <summary>4 noisy latent channels plus 4 channels of the encoded source image.</summary>
    private const int INPUT_CHANNELS = 8;

    #endregion

    #region Fields

    private readonly SmartEditOptions<T> _editOptions;
    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;

    /// <summary>The language path: LLaVA, the query transformer and the Bidirectional Interaction Module.</summary>
    private SmartEditNetwork<T> _network;

    [Scratch]
    private bool _editTrainingWarmed;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <summary>
    /// No CLIP text conditioner. Replacing it with an MLLM is precisely the paper's contribution -
    /// dependence on "the simple CLIP text encoder" is the failure it sets out to fix.
    /// </summary>
    public override IConditioningModule<T>? Conditioner => null;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <summary>Width of the language model whose image-token states guide the edit.</summary>
    public int EmbeddingDimension => _editOptions.DecoderDim;

    /// <summary>Edge length of the produced image.</summary>
    public int OutputImageSize => _editOptions.OutputImageSize;

    /// <inheritdoc />
    int IVisualEncoder<T>.ImageSize => _editOptions.ImageSize;

    /// <summary>RGB. The VAE is built with inputChannels: 3 to match.</summary>
    int IVisualEncoder<T>.ImageChannels => 3;

    #endregion

    #region Constructor

    /// <summary>Creates a SmartEdit model.</summary>
    /// <param name="architecture">Optional architecture; a default is supplied when omitted.</param>
    /// <param name="options">SmartEdit options. Defaults follow the paper.</param>
    /// <param name="scheduler">Noise scheduler; defaults to StableDiffusion's.</param>
    /// <param name="unet">Optional pre-built denoiser.</param>
    /// <param name="vae">Optional pre-built VAE.</param>
    /// <param name="seed">Optional seed for reproducible initialization.</param>
    public SmartEdit(
        NeuralNetworkArchitecture<T>? architecture = null,
        SmartEditOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        int? seed = null)
        : base(
            options ??= new SmartEditOptions<T>(),
            scheduler ?? new EulerDiscreteScheduler<T>(options.CreateSchedulerConfig()),
            architecture)
    {
        _editOptions = options;
        InitializeComponents(unet, vae, seed ?? _editOptions.Seed);
    }

    [MemberNotNull(nameof(_unet), nameof(_vae), nameof(_network))]
    private void InitializeComponents(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae, int? seed)
    {
        var configuration = _editOptions.LanguagePath(unet?.BaseChannels ?? PredictorSize.BaseChannels ?? _editOptions.UNetBaseChannels);
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: INPUT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: PredictorSize.BaseChannels ?? _editOptions.UNetBaseChannels,
            channelMultipliers: _editOptions.UNetChannelMultipliers,
            numResBlocks: PredictorSize.NumResBlocks ?? _editOptions.UNetNumResBlocks,
            attentionResolutions: _editOptions.UNetAttentionResolutions,
            contextDim: _editOptions.CrossAttentionDim,
            numHeads: PredictorSize.NumHeads ?? 8,
            seed: seed);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: VaeSize.BaseChannels ?? _editOptions.VaeBaseChannels,
            channelMultipliers: _editOptions.VaeChannelMultipliers,
            numResBlocksPerLevel: VaeSize.NumResBlocksPerLevel ?? _editOptions.VaeNumResBlocksPerLevel,
            latentScaleFactor: 0.18215,
            seed: seed);

        LayerInitializationSeedScope.ResetForModelConstruction(seed ?? Architecture?.RandomSeed);
        _network = new SmartEditNetwork<T>(Engine, configuration);
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
        foreach (var layer in _network.FrozenLayers.Concat(_network.TrainableLayers))
        {
            if (layer is not DropoutLayer<T>) RegisterParameterComponent(layer);
        }
    }

    #endregion

    #region IImageEditingVLM

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        return EncodeToLatent(image);
    }

    /// <summary>
    /// The tokenizer that matches the language model's token table, or null for the default lossless UTF-8 byte tokenizer
    /// (which needs <c>VocabSize</c> of at least 257). It is saved with the model: a reloaded or cloned model
    /// tokenizes, and so edits, exactly as this one does.
    /// </summary>
    /// <remarks>
    /// The tokenizer is saved as its vocabulary, special tokens and settings, so it must be a
    /// <c>WordPieceTokenizer</c>, <c>SentencePieceTokenizer</c> or <c>CharacterTokenizer</c>; any other type is
    /// rejected when set, rather than saved in a form that could not be restored.
    /// </remarks>
    /// <exception cref="NotSupportedException">The tokenizer's type cannot be saved with the model.</exception>
    public ITokenizer? InstructionTokenizer
    {
        get
        {
            SyncInstructionTokenizer();
            return _tokenizer;
        }
        set
        {
            _instructionTokenizerState = value is null ? null : InstructionTokenizerState.From(value);
            _tokenizer = value;
            _appliedTokenizerState = _instructionTokenizerState;
        }
    }

    // The saved form of InstructionTokenizer: carried by the generated model state, so it travels with Serialize,
    // Deserialize and Clone.
    private InstructionTokenizerState? _instructionTokenizerState;

    // The tokenizer in use, and the state it was built from; a restore replaces _instructionTokenizerState, and the next
    // use rebuilds the tokenizer from it.
    [Scratch]
    private ITokenizer? _tokenizer;

    [Scratch]
    private InstructionTokenizerState? _appliedTokenizerState;

    private void SyncInstructionTokenizer()
    {
        if (ReferenceEquals(_appliedTokenizerState, _instructionTokenizerState)) return;
        _tokenizer = _instructionTokenizerState?.ToTokenizer();
        _appliedTokenizerState = _instructionTokenizerState;
    }

    /// <inheritdoc />
    /// <remarks>
    /// The paper's second stage: the denoiser, the query transformer, the interaction module, the new tokens and the language
    /// model's LoRA branches. CLIP, the projector, the language model's own weights and the VAE stay as they are.
    /// </remarks>
    protected override object TrainingParameterRoot => new object[] { _unet, _network.TrainableLayers };

    /// <summary>
    /// One training step on an edit example, the paper's second stage: the language model learns to answer
    /// <paramref name="instruction"/> with the image tokens (cross-entropy), and the denoiser learns to turn
    /// <paramref name="sourceImage"/> into <paramref name="editedImage"/> guided by their states (noise-prediction error).
    /// Both losses have weight one.
    /// </summary>
    /// <param name="sourceImage">The image before the edit, <c>[3,H,W]</c> or <c>[B,3,H,W]</c>, in [-1, 1].</param>
    /// <param name="instruction">The editing instruction.</param>
    /// <param name="editedImage">The image after the edit, in the same layout.</param>
    /// <remarks>
    /// <para>
    /// For classifier-free guidance 5% of the examples drop the instruction, 5% the source image and 5% both. Every example
    /// draws one of the 30 wordings of the official data. The VAE and CLIP run without gradients.
    /// </para>
    /// <para>
    /// <c>Train(input, expectedOutput)</c> has no instruction to read, so it trains the denoiser alone, without guidance.
    /// </para>
    /// </remarks>
    public void TrainEdit(Tensor<T> sourceImage, string instruction, Tensor<T> editedImage)
    {
        if (sourceImage is null) throw new ArgumentNullException(nameof(sourceImage));
        if (instruction is null) throw new ArgumentNullException(nameof(instruction));
        if (editedImage is null) throw new ArgumentNullException(nameof(editedImage));
        var source = Batched(sourceImage, nameof(sourceImage));
        var target = Batched(editedImage, nameof(editedImage));
        int batch = source.Shape[0];
        if (target.Shape[0] != batch) throw new ArgumentException("Give one edited image per source image.", nameof(editedImage));
        SyncInstructionTokenizer();

        var conversations = new SmartEditConversation[batch];
        for (int row = 0; row < batch; row++)
        {
            conversations[row] = SmartEditConversation.Create(instruction, RandomGenerator.Next(SmartEditConversation.TemplateCount), _tokenizer, _network);
            RequireRoom(conversations[row], conversations[row].Answer.Length);
        }

        Tensor<T> sourceLatent, targetLatent;
        var features = new Tensor<T>[batch];
        using (new NoGradScope<T>())
        {
            sourceLatent = _vae.Encode(Resized(source, _editOptions.OutputImageSize), sampleMode: false);
            targetLatent = EncodeToLatent(Resized(target, _editOptions.OutputImageSize), sampleMode: true);
            for (int row = 0; row < batch; row++) features[row] = ImageFeatures(source, row);
            if (!_editTrainingWarmed)
            {
                // The weights must exist before the trainable ones are collected.
                var (states, _) = _network.ReadAnswer(conversations[0].Before, features[0], conversations[0].After, conversations[0].Answer);
                var (text, image) = _network.Guide(states, features[0], sourceLatent.Shape[2], sourceLatent.Shape[3]);
                _ = Denoise(Engine.TensorNarrow(targetLatent, 0, 0, 1), Engine.TensorNarrow(sourceLatent, 0, 0, 1), 0, text, image);
                _ = _network.NullText;
                InvalidateTrainableParametersCache();
                _editTrainingWarmed = true;
            }
        }

        var timesteps = new int[batch];
        var dropText = new bool[batch];
        var dropImage = new bool[batch];
        double share = _editOptions.ConditionDropoutProbability;
        for (int row = 0; row < batch; row++)
        {
            timesteps[row] = RandomGenerator.Next(Scheduler.Config.TrainTimesteps);
            // The official masks: below 2p the instruction is dropped, from p to 3p the image, so p to 2p drops both.
            double draw = RandomGenerator.NextDouble();
            dropText[row] = draw < 2 * share;
            dropImage[row] = draw >= share && draw < 3 * share;
        }
        var noise = new Tensor<T>(targetLatent.Shape.ToArray());
        SeededNoiseTensors.WriteNextGaussian(noise.AsWritableSpan(), RandomGenerator);
        var noisy = InstructionEditGuidance<T>.AddNoise(Engine, Scheduler, targetLatent, noise, timesteps);
        var wanted = new Tensor<T>(targetLatent.Shape.ToArray(), ComputeTrainingTargetBatch(targetLatent, noise.ToVector(), timesteps));
        int answered = conversations.Sum(conversation => conversation.Answer.Length);

        bool training = _network.Training;
        _network.Training = true;
        try
        {
            StepWithCustomLoss(() =>
            {
                Tensor<T>? answerLoss = null;
                var predictions = new Tensor<T>[batch];
                for (int row = 0; row < batch; row++)
                {
                    var conversation = conversations[row];
                    var (states, loss) = _network.ReadAnswer(conversation.Before, features[row], conversation.After, conversation.Answer);
                    answerLoss = answerLoss is null ? loss : Engine.TensorAdd(answerLoss, loss);
                    var (text, image) = _network.Guide(states, features[row], sourceLatent.Shape[2], sourceLatent.Shape[3]);
                    var latent = Engine.TensorNarrow(sourceLatent, 0, row, 1);
                    predictions[row] = Denoise(Engine.TensorNarrow(noisy, 0, row, 1),
                        dropImage[row] ? new Tensor<T>(latent.Shape.ToArray()) : latent, timesteps[row],
                        dropText[row] ? _network.NullText : text, image);
                }
                var difference = Engine.TensorSubtract(batch == 1 ? predictions[0] : Engine.TensorConcatenate(predictions, 0), wanted);
                var editLoss = Engine.TensorMultiplyScalar(Engine.ReduceSum(Engine.TensorMultiply(difference, difference), null),
                    NumOps.FromDouble(1.0 / difference.Length));
                return answerLoss is null ? editLoss
                    : Engine.TensorAdd(editLoss, Engine.TensorMultiplyScalar(answerLoss, NumOps.FromDouble(1.0 / answered)));
            });
        }
        finally
        {
            _network.Training = training;
        }
    }

    /// <summary>Edits <paramref name="image"/> according to <paramref name="instruction"/>.</summary>
    /// <param name="image">The image in [-1, 1], <c>[3,H,W]</c> or <c>[B,3,H,W]</c>.</param>
    /// <param name="instruction">The editing instruction.</param>
    /// <returns>The edited image, <c>OutputImageSize</c> square, in the layout of <paramref name="image"/>.</returns>
    /// <remarks>
    /// The language model writes its answer first and the denoiser then runs with guidance for the instruction and for the
    /// source image (Brooks et al. 2023, Eq. 3). The same model, image and instruction give the same edit.
    /// </remarks>
    public Tensor<T> EditImage(Tensor<T> image, string instruction)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (instruction is null) throw new ArgumentNullException(nameof(instruction));
        var source = Batched(image, nameof(image));
        SyncInstructionTokenizer();
        var conversation = SmartEditConversation.Create(instruction, template: 0, _tokenizer, _network);
        // Without reasoning the model writes no words of its own: the image tokens follow the question directly.
        int answerLength = _editOptions.EnableComplexReasoning ? _editOptions.MaxGenerationLength : 0;
        RequireRoom(conversation, (long)answerLength + _network.Configuration.ImageTokens);

        using var noGrad = new NoGradScope<T>();
        bool training = _network.Training;
        _network.Training = false;
        try
        {
            int batch = source.Shape[0];
            var sourceLatent = _vae.Encode(Resized(source, _editOptions.OutputImageSize), sampleMode: false);
            var random = RandomHelper.CreateSeededRandom(_editOptions.Seed ?? 0);
            var texts = new Tensor<T>[batch];
            var images = new Tensor<T>[batch];
            for (int row = 0; row < batch; row++)
            {
                var features = ImageFeatures(source, row);
                var states = _network.GenerateImageStates(conversation.Before, features, conversation.After, conversation.EndToken,
                    answerLength, _editOptions.GenerationTemperature, random);
                (texts[row], images[row]) = _network.Guide(states, features, sourceLatent.Shape[2], sourceLatent.Shape[3]);
            }
            Tensor<T> Stack(Tensor<T>[] rows) => rows.Length == 1 ? rows[0] : Engine.TensorConcatenate(rows, 0);
            var decoded = DecodeFromLatent(Sample(sourceLatent, Stack(texts), Stack(images)));
            return image.Rank == 3 ? Engine.Reshape(decoded, new[] { decoded.Shape[1], decoded.Shape[2], decoded.Shape[3] }) : decoded;
        }
        finally
        {
            _network.Training = training;
        }
    }

    // InstructPix2Pix's three predictions in one batch: instruction and image, image alone, neither. The interaction module's
    // image features go into all three, as in the official pipeline.
    private Tensor<T> Sample(Tensor<T> sourceLatent, Tensor<T> text, Tensor<T> image)
    {
        int batch = sourceLatent.Shape[0];
        Tensor<T> Three(Tensor<T> a, Tensor<T> b, Tensor<T> c) => Engine.TensorConcatenate(new[] { a, b, c }, 0);
        var nothing = _network.NullText;
        if (batch > 1) nothing = Engine.TensorBroadcastTo(nothing, text.Shape.ToArray());
        var texts = Three(text, nothing, nothing);
        var sources = Three(sourceLatent, sourceLatent, new Tensor<T>(sourceLatent.Shape.ToArray()));
        var images = Three(image, image, image);
        return GenerateConditioned(sourceLatent.Shape.ToArray(), _editOptions.NumDiffusionSteps, seed: null, standardNoise: null,
            (noisy, timestep) =>
            {
                var predictions = Denoise(Three(noisy, noisy, noisy), sources, timestep, texts, images);
                var full = Engine.TensorNarrow(predictions, 0, 0, batch);
                var imageOnly = Engine.TensorNarrow(predictions, 0, batch, batch);
                var neither = Engine.TensorNarrow(predictions, 0, 2 * batch, batch);
                Tensor<T> Step(Tensor<T> to, Tensor<T> from, double scale) =>
                    Engine.TensorMultiplyScalar(Engine.TensorSubtract(to, from), NumOps.FromDouble(scale));
                return Engine.TensorAdd(neither, Engine.TensorAdd(Step(full, imageOnly, GuidanceScale),
                    Step(imageOnly, neither, _editOptions.ImageGuidanceScale)));
            });
    }

    private Tensor<T> Denoise(Tensor<T> noisy, Tensor<T> sourceLatent, int timestep, Tensor<T> text, Tensor<T> image) =>
        _unet.PredictNoiseWithInputFeatureTransform(Engine.TensorConcatenate(new[] { noisy, sourceLatent }, 1), timestep, text,
            features => Engine.TensorAdd(features, image));

    private Tensor<T> ImageFeatures(Tensor<T> images, int row) => _network.ImageFeatures(_network.ClipInput(
        Engine.TensorNarrow(images, 0, row, 1), _editOptions.ImageMean, _editOptions.ImageStd));

    private void RequireRoom(SmartEditConversation conversation, long answer)
    {
        long length = answer + conversation.Before.Length + _network.ImagePositions + conversation.After.Length;
        if (length > _editOptions.MaxSequenceLength)
            throw new ArgumentException(
                $"The conversation about this instruction takes {length} tokens, {_network.ImagePositions} of them for the image; "
                + $"MaxSequenceLength is {_editOptions.MaxSequenceLength}. Shorten the instruction or raise MaxSequenceLength.");
    }

    private Tensor<T> Batched(Tensor<T> image, string name)
    {
        if (image.Rank == 3 && image.Shape[0] == 3) return Engine.Reshape(image, new[] { 1, 3, image.Shape[1], image.Shape[2] });
        return image.Rank == 4 && image.Shape[1] == 3
            ? image
            : throw new ArgumentException("Expected RGB images [3, height, width] or [batch, 3, height, width].", name);
    }

    private Tensor<T> Resized(Tensor<T> image, int side) => image.Shape[2] == side && image.Shape[3] == side
        ? image
        : ComputerVision.Segmentation.SpatialResampling.ResizeBicubicAntialias(Engine, image, side, side);

    /// <summary>Loads the language path from a state dict with the official model's names.</summary>
    internal void LoadLanguagePath(ModelLoading.TorchTensorSource source, IConditioningModule<T>? clipText = null)
    {
        _network.Load(source, clipText);
        InvalidateTrainableParametersCache();
    }

    #endregion

    // PredictNoise is deliberately NOT overridden. LatentDiffusionModelBase already calls
    // EnsureLatentShape, pads the 4-channel latent up to the U-Net's 8 inputChannels and strips
    // the result back to LatentChannels.

    #region Metadata

    /// <inheritdoc />
    public override double GuidanceScale => _editOptions.GuidanceScale;

    /// <inheritdoc />
    public override ModelOptions GetOptions() => _editOptions;

    private protected override double DefaultWeightDecay => _editOptions.WeightDecay;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "SmartEdit",
            Version = "1.0",
            Description = "Complex instruction-based image editing with an MLLM (latent diffusion)",
            FeatureCount = (int)Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "sd15-8ch-input-llava-qformer-bim");
        metadata.SetProperty("interactionModuleLayers", _editOptions.EditHeadLayers);
        metadata.SetProperty("crossAttentionDim", _editOptions.CrossAttentionDim);
        metadata.SetProperty("paper", "arXiv:2312.06739");
        return metadata;
    }

    #endregion
}
