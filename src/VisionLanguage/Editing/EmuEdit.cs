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
/// Emu Edit - precise image editing via recognition and generation tasks.
/// </summary>
/// <remarks>
/// <para><b>Architecture, per Sheynin et al.</b> Emu Edit is a LATENT DIFFUSION model built on Emu,
/// which "incorporated a <b>16-channel autoencoder</b> with encoder E and decoder D" and generates
/// at 512x512. That is the one place this model departs from its SmartEdit and MGIE siblings, which
/// inherit StableDiffusion's 4-channel latent: Emu's autoencoder is deliberately wider.</para>
///
/// <para>Its distinguishing mechanism is the <b>learned task embedding</b>. The paper: "for each
/// task, we learn a unique task embedding vector, and integrate it into the model through
/// cross-attention interactions, and by adding it to the timestep embedding" - so a single model
/// infers the right edit type from a free-form instruction rather than being told.</para>
///
/// <para><b>Why this derives from <see cref="LatentDiffusionModelBase{T}"/>.</b> It previously
/// derived from <c>VisionLanguageModelBase</c> and folded a flat list of layers in order, which
/// cannot express a U-Net's skip connections or timestep conditioning - and timestep conditioning
/// is exactly where this model's task embedding lives, so the old shape could not represent its
/// central idea. The latent-diffusion base supplies the scheduler, the sampling loop, the channel
/// padding and the diffusion training objective.</para>
///
/// <para><b>For Beginners:</b> Emu Edit changes a photo according to a written instruction. It
/// first works out what KIND of edit you are asking for - remove something, change a colour, add an
/// object - and uses that judgement to steer a diffusion model as it repeatedly removes noise from
/// the image.</para>
/// </remarks>
/// <example>
/// <code>
/// // Emu Edit: instruction-based image editing on a latent-diffusion backbone. Every constructor argument has a default,
/// // so the paper configuration needs none of them.
/// var model = new EmuEdit&lt;double&gt;();
///
/// // Or start from its options and change what you need.
/// var configured = new EmuEdit&lt;double&gt;(options: new EmuEditOptions&lt;double&gt;());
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
    "Emu Edit: Precise Image Editing via Recognition and Generation Tasks",
    "https://arxiv.org/abs/2311.10089",
    Year = 2024,
    Authors = "Sheynin et al."
)]
public partial class EmuEdit<T> : LatentDiffusionModelBase<T>, IImageEditingVLM<T>
{
    #region Constants

    /// <summary>
    /// Emu's 16-channel autoencoder, stated in the paper. Not StableDiffusion's 4 - this is the
    /// geometry Emu Edit inherits from Emu, and it is why this model is wider than its siblings.
    /// </summary>
    private const int LATENT_CHANNELS = 16;

    /// <summary>16 noisy latent channels plus 16 channels of the encoded source image.</summary>
    private const int INPUT_CHANNELS = 32;

    /// <summary>Emu Edit's sixteen editing and recognition tasks, each with a learned task embedding (Sec. 3.2).</summary>
    private const int EmuTaskCount = 16;

    #endregion

    #region Fields

    private readonly EmuEditOptions<T> _editOptions;
    private UNetNoisePredictor<T> _unet;
    private StandardVAE<T> _vae;

    /// <summary>
    /// The instruction path: token and position embeddings, the edit head (depth <c>EditHeadLayers</c>, width the
    /// U-Net's cross-attention width) and the learned task embedding appended to its tokens.
    /// </summary>
    private InstructionEditGuidance<T> _guidance;

    #endregion

    #region Properties

    /// <inheritdoc />
    public override INoisePredictor<T> NoisePredictor => _unet;

    /// <inheritdoc />
    public override IVAEModel<T> VAE => _vae;

    /// <summary>
    /// No separate text conditioner: the learned task embedding is what steers generation toward
    /// the correct edit type, and it reaches the denoiser through cross-attention and the timestep
    /// embedding rather than through a text-encoder module.
    /// </summary>
    public override IConditioningModule<T>? Conditioner => null;

    /// <inheritdoc />
    public override int LatentChannels => LATENT_CHANNELS;

    /// <summary>Width of the instruction tokens the denoiser attends to.</summary>
    public int EmbeddingDimension => _editOptions.CrossAttentionDim;

    /// <summary>Edge length of the produced image.</summary>
    public int OutputImageSize => _editOptions.OutputImageSize;

    /// <inheritdoc />
    int IVisualEncoder<T>.ImageSize => _editOptions.ImageSize;

    /// <summary>RGB. The VAE is built with inputChannels: 3 to match.</summary>
    int IVisualEncoder<T>.ImageChannels => 3;

    #endregion

    #region Constructor

    /// <summary>Creates an Emu Edit model.</summary>
    /// <param name="architecture">Optional architecture; a default is supplied when omitted.</param>
    /// <param name="options">Emu Edit options. Defaults follow the paper.</param>
    /// <param name="scheduler">Noise scheduler; defaults to the StableDiffusion scheduler.</param>
    /// <param name="unet">Optional pre-built denoiser.</param>
    /// <param name="vae">Optional pre-built VAE.</param>
    /// <param name="seed">Optional seed for reproducible initialization.</param>
    public EmuEdit(
        NeuralNetworkArchitecture<T>? architecture = null,
        EmuEditOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        UNetNoisePredictor<T>? unet = null,
        StandardVAE<T>? vae = null,
        int? seed = null)
        : base(
            options ??= new EmuEditOptions<T>(),
            scheduler ?? new EulerDiscreteScheduler<T>(options.CreateSchedulerConfig()),
            architecture)
    {
        _editOptions = options;
        InitializeComponents(unet, vae, seed ?? _editOptions.Seed);
    }

    [MemberNotNull(nameof(_unet), nameof(_vae), nameof(_guidance))]
    private void InitializeComponents(UNetNoisePredictor<T>? unet, StandardVAE<T>? vae, int? seed)
    {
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

        _guidance = new InstructionEditGuidance<T>(_editOptions.VocabSize, _editOptions.MaxSequenceLength,
            _editOptions.CrossAttentionDim, _editOptions.NumHeads, _editOptions.EditHeadLayers,
            _editOptions.DropoutRate, taskCount: _editOptions.EnablePreciseEditing ? EmuTaskCount : 0);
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

        if (_guidance.TaskClassifier is not null && _guidance.TaskEmbedding is not null)
        {
            // The original argument expressions are part of the persisted legacy component IDs.
            RegisterParameterComponent(_guidance.TaskClassifier);
            RegisterParameterComponent(_guidance.TaskEmbedding);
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
        // noisy latent as the U-Net's extra input channels, and the denoiser cross-attends to the edit-head output
        // computed from the instruction tokens. Previously the edit-head output was discarded, the instruction was never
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
    // EnsureLatentShape, pads the 16-channel latent up to the U-Net's 32 inputChannels and strips
    // the result back to LatentChannels.

    #region Metadata

    /// <inheritdoc />
    public override ModelOptions GetOptions() => _editOptions;

    private protected override double DefaultWeightDecay => _editOptions.WeightDecay;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "EmuEdit",
            Version = "1.0",
            Description = "Precise instruction-based image editing with learned task embeddings",
            FeatureCount = (int)Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount
        };

        metadata.SetProperty("architecture", "emu-16ch-latent-task-embedding");
        metadata.SetProperty("latentChannels", LATENT_CHANNELS);
        metadata.SetProperty("editHeadLayers", _editOptions.EditHeadLayers);
        metadata.SetProperty("paper", "arXiv:2311.10089");
        return metadata;
    }

    #endregion
}
