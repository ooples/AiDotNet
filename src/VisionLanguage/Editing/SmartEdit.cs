using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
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
/// <para>It therefore keeps InstructPix2Pix's StableDiffusion geometry: a 4-channel latent, and an
/// 8-channel denoiser input where the encoded source image is concatenated to the noisy latent.</para>
///
/// <para><b>Why this derives from <see cref="LatentDiffusionModelBase{T}"/>.</b> It previously
/// derived from <c>VisionLanguageModelBase</c> and folded a flat list of layers in order, which
/// cannot express a U-Net's skip connections or timestep conditioning, and made a sampler answer to
/// invariants that demand deterministic inference. The latent-diffusion base supplies the
/// scheduler, the sampling loop, the channel padding and the diffusion training objective.</para>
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
/// var model = new SmartEdit&lt;double&gt;();
///
/// // Or start from its options and change what you need.
/// var configured = new SmartEdit&lt;double&gt;(options: new SmartEditOptions());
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

    private readonly SmartEditOptions _editOptions;
    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;

    /// <summary>
    /// The instruction path: token and position embeddings and the Bidirectional Interaction Module (depth
    /// <c>EditHeadLayers</c>, width the U-Net's cross-attention width, because its output is the context the denoiser
    /// attends to).
    /// </summary>
    private InstructionEditGuidance<T> _guidance;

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

    /// <summary>Width of the MLLM decoder whose tokens the interaction module consumes.</summary>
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
    /// <param name="diffusionOptions">Diffusion schedule; defaults to StableDiffusion's.</param>
    /// <param name="scheduler">Noise scheduler; defaults to StableDiffusion's.</param>
    /// <param name="unet">Optional pre-built denoiser.</param>
    /// <param name="vae">Optional pre-built VAE.</param>
    /// <param name="seed">Optional seed for reproducible initialization.</param>
    public SmartEdit(
        NeuralNetworkArchitecture<T>? architecture = null,
        SmartEditOptions? options = null,
        DiffusionModelOptions<T>? diffusionOptions = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        int? seed = null)
        : base(
            diffusionOptions ?? new DiffusionModelOptions<T>
            {
                TrainTimesteps = 1000,
                BetaStart = 0.00085,
                BetaEnd = 0.012,
                BetaSchedule = BetaSchedule.ScaledLinear
            },
            scheduler ?? new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
            architecture)
    {
        _editOptions = options ?? new SmartEditOptions();
        InitializeComponents(unet, vae, seed);
    }

    [MemberNotNull(nameof(_unet), nameof(_vae), nameof(_guidance))]
    private void InitializeComponents(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae, int? seed)
    {
        _unet = unet ?? new UNetNoisePredictor<T>(
            architecture: Architecture,
            inputChannels: INPUT_CHANNELS,
            outputChannels: LATENT_CHANNELS,
            baseChannels: _editOptions.UNetBaseChannels,
            channelMultipliers: _editOptions.UNetChannelMultipliers,
            numResBlocks: _editOptions.UNetNumResBlocks,
            attentionResolutions: _editOptions.UNetAttentionResolutions,
            contextDim: _editOptions.CrossAttentionDim,
            seed: seed);

        _vae = vae ?? new StandardVAE<T>(
            inputChannels: 3,
            latentChannels: LATENT_CHANNELS,
            baseChannels: _editOptions.VaeBaseChannels,
            channelMultipliers: _editOptions.VaeChannelMultipliers,
            numResBlocksPerLevel: _editOptions.VaeNumResBlocksPerLevel,
            latentScaleFactor: 0.18215,
            seed: seed);

        _guidance = new InstructionEditGuidance<T>(_editOptions.VocabSize, _editOptions.MaxSequenceLength,
            _editOptions.CrossAttentionDim, _editOptions.NumHeads, _editOptions.EditHeadLayers,
            _editOptions.DropoutRate, taskCount: 0);
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(_unet);
        RegisterParameterComponent(_vae);
        RegisterParameterComponent(_guidance.TokenEmbedding);
        RegisterParameterComponent(_guidance.PositionEmbedding);
        foreach (var block in _guidance.Blocks)
        {
            RegisterParameterComponent(block);
        }

        // SmartEdit's guidance has no task classifier or task embedding (taskCount 0); registering those null slots
        // left the whole parameter layout shape-deferred.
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
    /// The tokenizer that matches the instruction embeddings, or null for the default lossless UTF-8 byte tokenizer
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
            return _guidance.Tokenizer;
        }
        set
        {
            _instructionTokenizerState = value is null ? null : InstructionTokenizerState.From(value);
            _guidance.Tokenizer = value;
            _appliedTokenizerState = _instructionTokenizerState;
        }
    }

    // The saved form of InstructionTokenizer: carried by the generated model state, so it travels with Serialize,
    // Deserialize and Clone.
    private InstructionTokenizerState? _instructionTokenizerState;

    // The state the guidance's tokenizer was built from; a restore replaces _instructionTokenizerState, and the next
    // use rebuilds the tokenizer from it.
    [Scratch]
    private InstructionTokenizerState? _appliedTokenizerState;

    private void SyncInstructionTokenizer()
    {
        if (ReferenceEquals(_appliedTokenizerState, _instructionTokenizerState)) return;
        _guidance.Tokenizer = _instructionTokenizerState?.ToTokenizer();
        _appliedTokenizerState = _instructionTokenizerState;
    }

    // The source latent and instruction of the edit being trained; null outside TrainEdit.
    [Scratch]
    private (Tensor<T> SourceLatent, string Instruction)? _editTraining;

    /// <summary>
    /// One training step on an edit example: <paramref name="editedImage"/> is noised and denoised conditioned on
    /// <paramref name="sourceImage"/> (concatenated latent channels) and <paramref name="instruction"/>
    /// (cross-attention), as InstructPix2Pix trains (Brooks et al. 2023, Sec. 3.2). The instruction tokens are
    /// encoded on the gradient tape, so the step trains the instruction embeddings and blocks with the denoiser.
    /// </summary>
    /// <param name="sourceImage">The image before the edit, <c>[3,H,W]</c> or <c>[B,3,H,W]</c>.</param>
    /// <param name="instruction">The editing instruction.</param>
    /// <param name="editedImage">The image after the edit, <c>OutputImageSize</c> square, same layout.</param>
    /// <remarks>
    /// The source image is encoded with the VAE's distribution mode outside the tape; the VAE is not trained by
    /// this step. Train(input, expectedOutput) on its own trains the unconditioned denoiser only.
    /// </remarks>
    public void TrainEdit(Tensor<T> sourceImage, string instruction, Tensor<T> editedImage)
    {
        if (sourceImage is null) throw new ArgumentNullException(nameof(sourceImage));
        if (instruction is null) throw new ArgumentNullException(nameof(instruction));
        if (editedImage is null) throw new ArgumentNullException(nameof(editedImage));
        SyncInstructionTokenizer();
        _guidance.Tokenize(instruction);

        Tensor<T> sourceLatent;
        using (new NoGradScope<T>())
            sourceLatent = InstructionEditGuidance<T>.SourceLatent(Engine, _vae, sourceImage, _editOptions.OutputImageSize);

        _editTraining = (sourceLatent, instruction);
        try
        {
            Train(editedImage, editedImage);
        }
        finally
        {
            _editTraining = null;
        }
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample, int[] timesteps, bool isBatched, Tensor<T> input, Tensor<T> expectedOutput) =>
        _editTraining is { } edit
            ? _guidance.TrainingPrediction(Engine, _unet, noisySample, timesteps, edit.SourceLatent, edit.Instruction)
            : base.PredictTrainingNoise(noisySample, timesteps, isBatched, input, expectedOutput);

    /// <summary>Edits <paramref name="image"/> according to <paramref name="instruction"/>.</summary>
    public Tensor<T> EditImage(Tensor<T> image, string instruction)
    {
        if (image is null)
            throw new ArgumentNullException(nameof(image));
        if (instruction is null)
            throw new ArgumentNullException(nameof(instruction));

        // Both inputs condition every step (InstructPix2Pix, Sec. 3.2): the source latent is concatenated to the
        // noisy latent as the U-Net's extra input channels, and the denoiser cross-attends to the interaction-module output
        // computed from the instruction tokens. Previously the interaction-module output was discarded, the instruction was never
        // tokenized and sampling started from noise alone, so every image and instruction gave the same result.
        // The whole edit, instruction encoding included, runs with dropout off; the previous modes come back even if
        // encoding or sampling throws.
        SyncInstructionTokenizer();
        using var evaluation = _guidance.EvaluationMode();
        var sourceLatent = InstructionEditGuidance<T>.SourceLatent(Engine, _vae, image, _editOptions.OutputImageSize);
        var (guidance, nullGuidance) = _guidance.Encode(Engine, instruction, sourceLatent.Shape[0]);
        var edited = GenerateConditioned(sourceLatent.Shape.ToArray(), _editOptions.NumDiffusionSteps, seed: null,
            standardNoise: null, InstructionEditGuidance<T>.GuidedPrediction(Engine, _unet, sourceLatent, guidance,
                nullGuidance, _editOptions.GuidanceScale));
        var decoded = DecodeFromLatent(edited);
        return image.Rank == 3 ? Engine.Reshape(decoded, new[] { decoded.Shape[1], decoded.Shape[2], decoded.Shape[3] }) : decoded;
    }

    #endregion

    // PredictNoise is deliberately NOT overridden. LatentDiffusionModelBase already calls
    // EnsureLatentShape, pads the 4-channel latent up to the U-Net's 8 inputChannels and strips
    // the result back to LatentChannels.

    #region Metadata

    /// <inheritdoc />
    public override ModelOptions GetOptions() => _editOptions;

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

        metadata.SetProperty("architecture", "sd-8ch-input-mllm-bim");
        metadata.SetProperty("interactionModuleLayers", _editOptions.EditHeadLayers);
        metadata.SetProperty("crossAttentionDim", _editOptions.CrossAttentionDim);
        metadata.SetProperty("paper", "arXiv:2312.06739");
        return metadata;
    }

    #endregion
}
