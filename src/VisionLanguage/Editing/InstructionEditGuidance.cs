using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tokenization;

namespace AiDotNet.VisionLanguage.Editing;

/// <summary>
/// The instruction path and source-image conditioning shared by the InstructPix2Pix-style editors (Emu Edit,
/// SmartEdit): the instruction is tokenized and embedded as <c>CrossAttentionDim</c>-wide tokens, the edit stage
/// (Emu Edit's edit head, SmartEdit's bidirectional interaction module) runs over those tokens, and every denoising
/// step concatenates the encoded source latent to the noisy latent and cross-attends to the guidance tokens.
/// </summary>
/// <remarks>
/// <para>
/// Brooks et al. 2023 (InstructPix2Pix, Sec. 3.2), Sheynin et al. 2024 (Emu Edit, Sec. 3) and Huang et al. 2024
/// (SmartEdit, Sec. 3) all condition the denoiser on both inputs: the source image as extra U-Net input channels and
/// the encoded instruction through cross-attention. Classifier-free guidance follows InstructPix2Pix's
/// text-and-image branch against the image-only branch (null instruction tokens), scaled by <c>GuidanceScale</c>.
/// </para>
/// <para>
/// When a task count is given (Emu Edit), a learned task embedding is appended to the guidance tokens. Emu Edit
/// predicts the task from the instruction with a fine-tuned text classifier; here a linear classifier over the mean
/// instruction token chooses it, so the choice is learned with the rest of the model.
/// </para>
/// </remarks>
internal sealed class InstructionEditGuidance<T>
{
    private readonly ITokenizer _tokenizer;
    private readonly int _vocabSize;
    private readonly int _maxTokens;
    private readonly int _width;

    public InstructionEditGuidance(int vocabSize, int maxTokens, int width, int numHeads, int layers,
        double dropoutRate, int taskCount)
    {
        if (vocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(vocabSize));
        if (maxTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxTokens));
        if (width <= 0 || numHeads <= 0 || width % numHeads != 0)
            throw new ArgumentOutOfRangeException(nameof(width), "The cross-attention width must be a positive multiple of the head count.");
        _vocabSize = vocabSize;
        _maxTokens = maxTokens;
        _width = width;
        _tokenizer = LanguageModelTokenizerFactory.CreateForBackbone(LanguageModelBackbone.LLaMA, vocabSize: vocabSize);
        TokenEmbedding = new EmbeddingLayer<T>(vocabSize, width);
        PositionEmbedding = new EmbeddingLayer<T>(maxTokens, width);
        for (int i = 0; i < layers; i++)
            Blocks.Add(new TransformerEncoderBlock<T>(hiddenSize: width, numHeads: numHeads, ffnDim: width * 4, dropoutRate: dropoutRate));
        if (taskCount > 0)
        {
            TaskClassifier = new DenseLayer<T>(taskCount, (IActivationFunction<T>)new AiDotNet.ActivationFunctions.IdentityActivation<T>());
            // The classifier reads the mean instruction token [1, width]; resolving it here gives the owning model a
            // countable parameter layout before its first edit instead of a shape-deferred one.
            TaskClassifier.ResolveFromShape(new[] { 1, width });
            TaskEmbedding = new EmbeddingLayer<T>(taskCount, width);
        }
    }

    public EmbeddingLayer<T> TokenEmbedding { get; }

    public EmbeddingLayer<T> PositionEmbedding { get; }

    public List<TransformerEncoderBlock<T>> Blocks { get; } = new();

    public DenseLayer<T>? TaskClassifier { get; }

    public EmbeddingLayer<T>? TaskEmbedding { get; }

    /// <summary>Token ids of the instruction, cut to the position table and checked against the vocabulary.</summary>
    public int[] Tokenize(string instruction)
    {
        if (string.IsNullOrWhiteSpace(instruction))
            throw new ArgumentException("An editing instruction cannot be empty.", nameof(instruction));
        var ids = _tokenizer.Encode(instruction).TokenIds;
        int count = Math.Min(ids.Count, _maxTokens);
        if (count == 0) throw new ArgumentException("The instruction produced no tokens.", nameof(instruction));
        var tokens = new int[count];
        for (int i = 0; i < count; i++)
        {
            if (ids[i] < 0 || ids[i] >= _vocabSize)
                throw new ArgumentOutOfRangeException(nameof(instruction), "An instruction token is outside the vocabulary.");
            tokens[i] = ids[i];
        }

        return tokens;
    }

    /// <summary>
    /// Guidance tokens <c>[batch, tokens(+1), width]</c> for the instruction, and the null-instruction tokens of the
    /// same shape used by the image-only guidance branch.
    /// </summary>
    public (Tensor<T> Guidance, Tensor<T> Null) Encode(IEngine engine, string instruction, int batch)
    {
        var ids = Tokenize(instruction);
        int length = ids.Length;
        var idTensor = new Tensor<int>(ids, new[] { 1, length }).Cast<T>();
        var positions = new Tensor<int>(Enumerable.Range(0, length).ToArray(), new[] { 1, length }).Cast<T>();
        var embedded = engine.TensorAdd(TokenEmbedding.Forward(idTensor), PositionEmbedding.Forward(positions));
        var nullTokens = new Tensor<T>(new[] { 1, length, _width });

        var guidance = WithTask(engine, embedded, embedded);
        var nullGuidance = WithTask(engine, nullTokens, embedded);
        guidance = RunBlocks(guidance);
        nullGuidance = RunBlocks(nullGuidance);
        if (batch == 1) return (guidance, nullGuidance);
        int tokens = guidance.Shape[1];
        return (engine.TensorBroadcastTo(guidance, new[] { batch, tokens, _width }),
            engine.TensorBroadcastTo(nullGuidance, new[] { batch, tokens, _width }));
    }

    private Tensor<T> WithTask(IEngine engine, Tensor<T> tokens, Tensor<T> instructionTokens)
    {
        if (TaskClassifier is null || TaskEmbedding is null) return tokens;
        var pooled = engine.ReduceMean(instructionTokens, new[] { 1 }, false);
        var task = engine.TensorArgMax(TaskClassifier.Forward(pooled), 1);
        var taskToken = TaskEmbedding.Forward(engine.Reshape(task.Cast<T>(), new[] { 1, 1 }));
        return engine.TensorConcatenate(new[] { tokens, taskToken }, axis: 1);
    }

    private Tensor<T> RunBlocks(Tensor<T> tokens)
    {
        foreach (var block in Blocks) tokens = block.Forward(tokens);
        return tokens;
    }

    /// <summary>
    /// The source latent the denoiser is conditioned on: the image in <c>[3,H,W]</c> or <c>[B,3,H,W]</c>, resized to
    /// the output size and encoded with the VAE's distribution mode and no latent scaling (InstructPix2Pix).
    /// </summary>
    public static Tensor<T> SourceLatent(IEngine engine, StandardVAE<T> vae, Tensor<T> image, int outputSize)
    {
        var batched = image.Rank switch
        {
            3 => engine.Reshape(image, new[] { 1, image.Shape[0], image.Shape[1], image.Shape[2] }),
            4 => image,
            _ => throw new ArgumentException("Expected an image [3,height,width] or [batch,3,height,width].", nameof(image)),
        };
        if (batched.Shape[1] != 3)
            throw new ArgumentException("Expected an RGB image.", nameof(image));
        var resized = batched.Shape[2] == outputSize && batched.Shape[3] == outputSize
            ? batched
            : engine.Interpolate(batched, new[] { outputSize, outputSize }, InterpolateMode.Bilinear, alignCorners: false);
        return vae.Encode(resized, sampleMode: false);
    }

    /// <summary>
    /// One guided denoising prediction: the noisy latent concatenated with the source latent on the channel axis,
    /// once with the instruction guidance and once with the null guidance, combined as
    /// <c>e_image + s (e_full - e_image)</c>.
    /// </summary>
    public static Func<Tensor<T>, int, Tensor<T>> GuidedPrediction(IEngine engine, UNetNoisePredictor<T> unet,
        Tensor<T> sourceLatent, Tensor<T> guidance, Tensor<T> nullGuidance, double guidanceScale)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int batch = sourceLatent.Shape[0];
        var sources = engine.TensorConcatenate(new[] { sourceLatent, sourceLatent }, axis: 0);
        var contexts = engine.TensorConcatenate(new[] { guidance, nullGuidance }, axis: 0);
        var scale = numOps.FromDouble(guidanceScale);
        return (noisy, timestep) =>
        {
            var targets = engine.TensorConcatenate(new[] { noisy, noisy }, axis: 0);
            var input = engine.TensorConcatenate(new[] { targets, sources }, axis: 1);
            var predictions = unet.PredictNoise(input, timestep, contexts);
            var full = engine.TensorNarrow(predictions, 0, 0, batch);
            var imageOnly = engine.TensorNarrow(predictions, 0, batch, batch);
            return engine.TensorAdd(imageOnly, engine.TensorMultiplyScalar(engine.TensorSubtract(full, imageOnly), scale));
        };
    }
}
