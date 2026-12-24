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
/// The instruction path and source-image conditioning of Emu Edit: the instruction is tokenized and embedded as
/// <c>CrossAttentionDim</c>-wide tokens, the edit head runs over those tokens, and every denoising step concatenates the
/// encoded source latent to the noisy latent and cross-attends to the guidance tokens.
/// </summary>
/// <remarks>
/// <para>
/// Brooks et al. 2023 (InstructPix2Pix, Sec. 3.2) and Sheynin et al. 2024 (Emu Edit, Sec. 3) both condition the
/// denoiser on both inputs: the source image as extra U-Net input channels and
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
    /// <summary>The first id of the default byte vocabulary: byte b is id b + 1, so id 0 is never an instruction token.</summary>
    internal const int ByteIdOffset = 1;

    /// <summary>The vocabulary the default byte tokenizer needs: 256 byte ids after the offset.</summary>
    internal const int ByteVocabularySize = 256 + ByteIdOffset;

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

    /// <summary>
    /// The tokenizer that matches <see cref="TokenEmbedding"/>, or null for the default: the instruction's UTF-8
    /// bytes, byte b as id b + 1.
    /// </summary>
    /// <remarks>
    /// The default is lossless (every character, digits included, keeps its own ids) and fixed, so it needs no
    /// vocabulary file and a saved model reloads with the same ids. A model whose embeddings were trained with another
    /// tokenizer sets that tokenizer here, after construction and again after loading. The development tokenizer this
    /// replaced was trained on sixteen fixed sentences: every digit and most words were one unknown id, so "make the
    /// digit 1" and "make the digit 2" were the same instruction.
    /// </remarks>
    public ITokenizer? Tokenizer { get; set; }

    public EmbeddingLayer<T> TokenEmbedding { get; }

    public EmbeddingLayer<T> PositionEmbedding { get; }

    public List<TransformerEncoderBlock<T>> Blocks { get; } = new();

    public DenseLayer<T>? TaskClassifier { get; }

    public EmbeddingLayer<T>? TaskEmbedding { get; }

    /// <summary>
    /// Puts the instruction path in evaluation mode (no dropout) until the returned scope is disposed, then restores
    /// each layer's previous mode. An edit runs inside it so identical edits are identical.
    /// </summary>
    public IDisposable EvaluationMode()
    {
        // Each layer is recorded on its own: these are independent components, not a sequential stack.
        var modes = new List<(LayerBase<T> Layer, bool Training)>();
        void Evaluate(LayerBase<T>? layer)
        {
            if (layer is null) return;
            modes.Add((layer, layer.InTrainingMode));
            layer.SetTrainingMode(false);
        }

        Evaluate(TokenEmbedding);
        Evaluate(PositionEmbedding);
        foreach (var block in Blocks) Evaluate(block);
        Evaluate(TaskClassifier);
        Evaluate(TaskEmbedding);
        return new RestoreModes(modes);
    }

    private sealed class RestoreModes : IDisposable
    {
        private List<(LayerBase<T> Layer, bool Training)>? _modes;

        public RestoreModes(List<(LayerBase<T> Layer, bool Training)> modes) => _modes = modes;

        public void Dispose()
        {
            if (_modes is null) return;
            foreach (var (layer, training) in _modes) layer.SetTrainingMode(training);
            _modes = null;
        }
    }

    /// <summary>Token ids of the instruction, cut to the position table and checked against the vocabulary.</summary>
    public int[] Tokenize(string instruction)
    {
        if (string.IsNullOrWhiteSpace(instruction))
            throw new ArgumentException("An editing instruction cannot be empty.", nameof(instruction));
        var ids = Tokenizer is { } tokenizer ? tokenizer.Encode(instruction).TokenIds : (IReadOnlyList<int>)ByteIds(instruction, _vocabSize);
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

    /// <summary>The ids of the default tokenizer: UTF-8 byte b is id b + 1.</summary>
    internal static int[] ByteIds(string instruction, int vocabSize)
    {
        if (vocabSize < ByteVocabularySize)
            throw new InvalidOperationException(
                $"The default byte tokenizer needs a vocabulary of at least {ByteVocabularySize} ids; VocabSize is " +
                $"{vocabSize}. Raise VocabSize or set the editor's InstructionTokenizer to the tokenizer the embeddings use.");
        var bytes = System.Text.Encoding.UTF8.GetBytes(instruction);
        var ids = new int[bytes.Length];
        for (int i = 0; i < bytes.Length; i++) ids[i] = bytes[i] + ByteIdOffset;
        return ids;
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

    /// <summary>The clean latents noised to one timestep per row.</summary>
    public static Tensor<T> AddNoise(IEngine engine, INoiseScheduler<T> noising, Tensor<T> clean, Tensor<T> noise, int[] timesteps)
    {
        if (noising is AiDotNet.Diffusion.Schedulers.NoiseSchedulerBase<T> scheduler)
            return scheduler.AddNoiseBatched(clean, noise, timesteps);

        int rowCount = timesteps.Length;
        int perRow = clean.Length / rowCount;
        var cleanRows = clean.Reshape([rowCount, perRow]);
        var noiseRows = noise.Reshape([rowCount, perRow]);
        var noisyRows = new Tensor<T>[rowCount];
        for (int row = 0; row < rowCount; row++)
        {
            var cleanRow = engine.TensorSlice(cleanRows, [row, 0], [1, perRow]).ToVector();
            var noiseRow = engine.TensorSlice(noiseRows, [row, 0], [1, perRow]).ToVector();
            noisyRows[row] = Tensor<T>.FromVector(noising.AddNoise(cleanRow, noiseRow, timesteps[row]), [1, perRow]);
        }
        return engine.TensorConcatenate(noisyRows, 0).Reshape(clean.Shape.ToArray());
    }

    /// <summary>
    /// The edit-training noise prediction: the noisy target latent concatenated with the source latent, the instruction
    /// encoded on the gradient tape, and the denoiser cross-attending to it, so a training step reaches the instruction
    /// embeddings and blocks as well as the U-Net (InstructPix2Pix, Sec. 3.2).
    /// </summary>
    /// <param name="engine">The engine.</param>
    /// <param name="unet">The denoiser.</param>
    /// <param name="noisyTarget">The noised target latent, <c>[C,h,w]</c> or <c>[B,C,h,w]</c>.</param>
    /// <param name="timesteps">One timestep, or one per batch element.</param>
    /// <param name="sourceLatent">The source latent, <c>[1,C,h,w]</c> or <c>[B,C,h,w]</c>.</param>
    /// <param name="instruction">The editing instruction.</param>
    public Tensor<T> TrainingPrediction(IEngine engine, UNetNoisePredictor<T> unet, Tensor<T> noisyTarget,
        int[] timesteps, Tensor<T> sourceLatent, string instruction)
    {
        var target = noisyTarget.Rank switch
        {
            3 => engine.Reshape(noisyTarget, new[] { 1, noisyTarget.Shape[0], noisyTarget.Shape[1], noisyTarget.Shape[2] }),
            4 => noisyTarget,
            _ => throw new ArgumentException("Expected a latent [C,h,w] or [B,C,h,w].", nameof(noisyTarget)),
        };
        int batch = target.Shape[0];
        if (sourceLatent.Rank != 4 || sourceLatent.Shape[2] != target.Shape[2] || sourceLatent.Shape[3] != target.Shape[3]
            || (sourceLatent.Shape[0] != batch && sourceLatent.Shape[0] != 1))
            throw new ArgumentException(
                $"The source latent [{string.Join(", ", sourceLatent.Shape)}] does not match the target latent " +
                $"[{string.Join(", ", target.Shape)}]; the source and edited images must have the same size.", nameof(sourceLatent));
        var source = sourceLatent.Shape[0] == batch
            ? sourceLatent
            : engine.TensorBroadcastTo(sourceLatent, new[] { batch, sourceLatent.Shape[1], target.Shape[2], target.Shape[3] });

        var (guidance, _) = Encode(engine, instruction, batch);
        var steps = new double[batch];
        for (int b = 0; b < batch; b++) steps[b] = unet.ModelTimestep(timesteps[timesteps.Length == batch ? b : 0]);
        var stepTensor = new Tensor<T>(new[] { batch }, Vector<T>.Wrap(ConversionsHelper.FromDoubles<T>(steps)));
        var input = engine.TensorConcatenate(new[] { target, source }, axis: 1);
        var prediction = unet.PredictNoiseWithEmbedding(input, unet.GetTimestepEmbedding(stepTensor), guidance);
        return engine.Reshape(prediction, noisyTarget.Shape.ToArray());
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
