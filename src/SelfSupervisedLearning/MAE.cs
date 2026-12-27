using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.SelfSupervisedLearning.Losses;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// MAE: Masked Autoencoder for Self-Supervised Vision Learning.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> MAE is a simple yet powerful self-supervised method.
/// It randomly masks a large portion (75%) of image patches, encodes only the visible
/// patches, and trains a decoder to reconstruct the original pixels of the masked patches.</para>
///
/// <para><b>Key innovations:</b></para>
/// <list type="bullet">
/// <item><b>High masking ratio:</b> 75% of patches are masked (vs ~15% in BERT)</item>
/// <item><b>Asymmetric encoder-decoder:</b> Encoder only sees visible patches</item>
/// <item><b>Efficient training:</b> Encoder processes only 25% of patches</item>
/// <item><b>Reconstruction target:</b> Normalized pixel values of masked patches</item>
/// </list>
///
/// <para><b>Architecture:</b></para>
/// <code>
/// Input → Patchify → Random Mask → Visible Encoder → Add mask tokens → Decoder → Reconstruct
/// Loss: MSE on masked patches only
/// </code>
///
/// <para><b>Reference:</b> He et al., "Masked Autoencoders Are Scalable Vision Learners"
/// (CVPR 2022)</para>
///
/// <para><b>Best for:</b> Efficient pretraining, generative understanding.</para>
/// <para><b>Pros:</b> Efficient (only encode visible patches), scalable.</para>
/// <para><b>Cons:</b> May require fine-tuning for best downstream performance.</para>
/// </remarks>
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Masked Autoencoders Are Scalable Vision Learners", "https://arxiv.org/abs/2111.06377", Year = 2022, Authors = "Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick")]
public partial class MAE<T> : SelfSupervisedLearningMethodBase<T>
{
    private readonly INeuralNetwork<T>? _decoder;
    private readonly int _patchSize;
    private readonly int _numPatches;
    private readonly double _maskRatio;

    /// <inheritdoc />
    public override string Name => "MAE";

    /// <inheritdoc />
    public override SelfSupervisedLearningMethodCategory Category => SelfSupervisedLearningMethodCategory.Generative;

    /// <inheritdoc />
    public override bool RequiresMemoryBank => false;

    /// <inheritdoc />
    public override bool UsesMomentumEncoder => false;

    /// <summary>
    /// Gets the mask ratio (proportion of patches masked).
    /// </summary>
    public double MaskRatio => _maskRatio;

    /// <summary>
    /// Gets the patch size.
    /// </summary>
    public int PatchSize => _patchSize;

    /// <summary>
    /// Initializes a new instance of the MAE class.
    /// </summary>
    /// <param name="encoder">The encoder (ViT) that processes visible patches.</param>
    /// <param name="decoder">The decoder that reconstructs masked patches.</param>
    /// <param name="patchSize">Size of each patch (default: 16).</param>
    /// <param name="imageSize">Size of input images (default: 224).</param>
    /// <param name="maskRatio">Ratio of patches to mask (default: 0.75).</param>
    /// <param name="config">Optional SSL configuration.</param>
    public MAE(
        INeuralNetwork<T> encoder,
        INeuralNetwork<T>? decoder = null,
        int patchSize = 16,
        int imageSize = 224,
        double maskRatio = 0.75,
        SelfSupervisedLearningConfig<T>? config = null)
        : base(encoder, null, config ?? new SelfSupervisedLearningConfig<T>())
    {
        if (patchSize <= 0) throw new ArgumentOutOfRangeException(nameof(patchSize), "The patch size must be positive.");
        if (maskRatio <= 0 || maskRatio >= 1 || double.IsNaN(maskRatio))
            throw new ArgumentOutOfRangeException(nameof(maskRatio), "The mask ratio must lie strictly between 0 and 1.");
        int patchesPerSide = imageSize / patchSize;
        // MAE masks some patches and encodes the rest, so it needs at least one of each: one patch would leave the
        // encoder nothing to see and the loss a division by zero.
        if (patchesPerSide * patchesPerSide < 2)
            throw new ArgumentException(
                $"An image of {imageSize} split into {patchSize}-pixel patches has {patchesPerSide * patchesPerSide} patch(es); MAE needs at least 2.",
                nameof(imageSize));

        _decoder = decoder;
        _patchSize = patchSize;
        _numPatches = patchesPerSide * patchesPerSide;
        _maskRatio = maskRatio;
    }

    [Scratch]
    private Random? _maskRandom;

    /// <inheritdoc />
    private protected override void RestartRun()
    {
        base.RestartRun();
        _maskRandom = null;
    }

    /// <inheritdoc />
    /// <remarks>The encoder reads patches, so pictures [batch, channels, height, width] are cut up first: all patches,
    /// none masked, as the paper encodes after pretraining. Anything else is taken as the encoder's own input: patches
    /// that already carry their positions.</remarks>
    private protected override Tensor<T> ToEncoderInput(Tensor<T> input) =>
        input.Rank == 4 ? PatchesWithPositions(input, _patchSize) : input;

    /// <inheritdoc />
    /// <remarks>1.5e-4 per 256 pictures (arXiv:2111.06377, Appendix A.1, Table 8).</remarks>
    protected override double DefaultLearningRate => 1.5e-4;

    /// <inheritdoc />
    /// <remarks>0.05, not on biases and normalization weights (arXiv:2111.06377, Table 8; the authors' main_pretrain.py).</remarks>
    private protected override double DefaultWeightDecay => 0.05;

    /// <inheritdoc />
    private protected override bool ExcludesBiasAndNormFromWeightDecay => true;

    /// <inheritdoc />
    /// <remarks>AdamW with betas 0.9 and 0.95 (arXiv:2111.06377, Appendix A.1, Table 8).</remarks>
    private protected override double DefaultAdamWBeta2 => 0.95;

    /// <inheritdoc />
    /// <remarks>40 epochs (arXiv:2111.06377, Appendix A.1, Table 8).</remarks>
    private protected override int DefaultWarmupEpochs => 40;

    /// <inheritdoc />
    /// <remarks>MAE learns from one view: reconstruction, not a comparison of two views.</remarks>
    protected override (Tensor<T> View1, Tensor<T> View2) CreateViews(
        Tensor<T> batch, SelfSupervisedLearningAugmentationContext<T>? augmentationContext) => (batch, batch);

    /// <inheritdoc />
    /// <remarks>
    /// He et al. 2022, Sec. 3: a random maskRatio of the patches is removed, the encoder sees only the visible ones,
    /// each with its position added; the decoder receives the encoded patches at their positions (mask tokens elsewhere),
    /// again with the positions added, and the loss is the mean
    /// squared error between the reconstruction and the per-patch-normalized pixels, on the masked patches only.
    /// Without a decoder, the encoder's output must already be a patch (its width equal to the patch size).
    /// </remarks>
    protected override Tensor<T> ComputeObjective(Tensor<T> view1, Tensor<T> view2)
    {
        var patches = Patchify(view1);                       // [B, N, P], data
        int batch = patches.Shape[0], numPatches = patches.Shape[1], patchDim = patches.Shape[2];
        if (numPatches < 2)
            throw new ArgumentException(
                $"The images split into {numPatches} patch(es) of {_patchSize} pixels; MAE masks some and encodes the rest, so it needs at least 2.",
                nameof(view1));
        int numMasked = Math.Max(1, Math.Min(numPatches - 1, (int)Math.Round(numPatches * _maskRatio)));
        int numVisible = numPatches - numMasked;
        var rng = _maskRandom ??= _config.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_config.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        // One shuffle per sample, in batch order; the first numVisible positions stay visible (kept sorted).
        var visibleIndex = new int[batch][];
        for (int b = 0; b < batch; b++)
        {
            var order = Enumerable.Range(0, numPatches).OrderBy(_ => rng.Next()).ToArray();
            visibleIndex[b] = order.Take(numVisible).OrderBy(i => i).ToArray();
        }

        // The encoder has to know where each visible patch sits (Sec. 3, "MAE encoder"); the targets stay plain pixels.
        int columns = (view1.Rank > 3 ? view1.Shape[3] : view1.Rank > 2 ? view1.Shape[2]
            : (int)Math.Sqrt(_numPatches) * _patchSize) / _patchSize;
        int gridRows = numPatches / columns;
        var positioned = AddPositions(patches, gridRows, columns);

        // Visible patches gathered by flat (sample, patch) row: [B, V, P]
        var flatVisible = visibleIndex.SelectMany((indices, b) => indices.Select(i => b * numPatches + i)).ToArray();
        var visible = Engine.TensorIndexSelect(
                positioned.Reshape(batch * numPatches, patchDim),
                new Tensor<int>(flatVisible, new[] { flatVisible.Length }), 0)
            .Reshape(batch, numVisible, patchDim);

        // weight[b, n] = 1 for a masked patch: one minus the count of visible one-hots landing on n
        var visibleOneHot = Engine.TensorOneHot<T>(
            new Tensor<int>(visibleIndex.SelectMany(indices => indices).ToArray(), new[] { batch * numVisible }), numPatches);
        var weight = Engine.ScalarMinusTensor(NumOps.One,
            Engine.ReduceSum(visibleOneHot.Reshape(batch, numVisible, numPatches), new[] { 1 }, keepDims: false));

        var encoded = EncodeForTraining(visible);            // [B, V, E]
        int embed = encoded.Shape[encoded.Rank - 1];

        // Scatter the visible encodings back to their positions with a constant selection matrix per sample, so the
        // tape carries the gradient to the encoder. With a decoder, masked positions are the (zero) mask token and the
        // decoder predicts them. Without one, a masked patch is predicted as the mean of the sample's visible
        // encodings, the parameter-free reconstruction this class documents; otherwise nothing would link a masked
        // patch to the encoder and the loss could never fall.
        var rows = new List<Tensor<T>>(batch);
        var share = NumOps.FromDouble(1.0 / numVisible);
        for (int b = 0; b < batch; b++)
        {
            // select[visibleIndex[b][v], v] = 1
            var select = Engine.TensorTranspose(Engine.TensorOneHot<T>(
                new Tensor<int>(visibleIndex[b], new[] { numVisible }), numPatches));
            if (_decoder is null)
            {
                // Masked rows share the visible encodings equally
                var maskedRows = Engine.TensorTile(
                    Engine.TensorSlice(weight, new[] { b, 0 }, new[] { 1, numPatches }).Reshape(numPatches, 1),
                    new[] { 1, numVisible });
                var shareRows = Engine.TensorAddScalar(new Tensor<T>(new[] { numPatches, numVisible }), share);
                select = Engine.TensorWhere(maskedRows, shareRows, select);
            }
            var sample = Engine.Reshape(Engine.TensorSlice(encoded, new[] { b, 0, 0 }, new[] { 1, numVisible, embed }),
                new[] { numVisible, embed });
            rows.Add(Engine.Reshape(Engine.TensorMatMul(select, sample), new[] { 1, numPatches, embed }));
        }
        var decoderInput = Engine.Concat(rows.ToArray(), 0); // [B, N, E]

        Tensor<T> reconstruction;
        if (_decoder is not null)
            reconstruction = EncodeForTraining(_decoder, AddPositions(decoderInput, gridRows, columns));
        else if (embed == patchDim)
            reconstruction = decoderInput;
        else
            throw new InvalidOperationException(
                $"MAE without a decoder needs the encoder to output a patch ({patchDim} values); it outputs {embed}.");

        // Per-patch normalized target (Sec. 3, "normalized pixels").
        var target = NormalizedPatchTargets(patches);

        var diff = Engine.TensorSubtract(reconstruction, target);
        var perPatch = Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorMultiply(diff, diff), new[] { 2 }, keepDims: false), NumOps.FromDouble(patchDim));
        var maskedSum = Engine.ReduceSum(Engine.TensorMultiply(perPatch, weight), null, keepDims: false);
        return Engine.TensorDivideScalar(maskedSum, NumOps.FromDouble(batch * numMasked));
    }

    /// <inheritdoc />
    /// <remarks>The decoder trains with the encoder.</remarks>
    protected override IReadOnlyList<Tensor<T>> GetOnlineTrainableTensors()
    {
        var tensors = new List<Tensor<T>>(base.GetOnlineTrainableTensors());
        if (_decoder is not null) tensors.AddRange(EncoderTrainableTensors(_decoder));
        return tensors;
    }

    /// <inheritdoc />
    /// <remarks>The paper trains with AdamW (Table 8).</remarks>
    protected override SelfSupervisedLearningOptimizerType DefaultOptimizerType => SelfSupervisedLearningOptimizerType.AdamW;

    /// <summary>
    /// (x - mean) / sqrt(var + 1e-6) over each patch of [B, N, P] patches, computed in double as master did:
    /// in Half the squared deviations of pixel-scale patches overflow past 65504.
    /// </summary>
    internal static Tensor<T> NormalizedPatchTargets(Tensor<T> patches)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<double>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        double patchDim = patches.Shape[2];
        var values = patches.Cast<double>();
        var mean = engine.TensorDivideScalar(engine.ReduceSum(values, new[] { 2 }, keepDims: true), patchDim);
        var centered = engine.TensorSubtract(values, mean);
        var variance = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorMultiply(centered, centered), new[] { 2 }, keepDims: true), patchDim);
        return engine.TensorDivide(centered, engine.TensorSqrt(engine.TensorAddScalar(variance, 1e-6))).Cast<T>();
    }

    private Tensor<T> Patchify(Tensor<T> images)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var batchSize = images.Shape[0];
        var numChannels = images.Shape.Length > 1 ? images.Shape[1] : 3;
        var height = images.Shape.Length > 2 ? images.Shape[2] : (int)Math.Sqrt(_numPatches) * _patchSize;
        var width = images.Shape.Length > 3 ? images.Shape[3] : height;

        var patchDim = _patchSize * _patchSize * numChannels;
        var patchesPerRow = width / _patchSize;
        var patchesPerCol = height / _patchSize;
        var numPatchesActual = patchesPerRow * patchesPerCol;
        var cropHeight = patchesPerCol * _patchSize;
        var cropWidth = patchesPerRow * _patchSize;

        // Nothing to read: master's result was the zero-filled patch tensor
        if (batchSize == 0 || numPatchesActual == 0 || patchDim == 0)
        {
            return new Tensor<T>(new[] { batchSize, numPatchesActual, patchDim });
        }

        // Master read images[b, c, y, x], which throws for rank > 4 on the first pixel read; keep that.
        if (images.Shape.Length > 4)
        {
            _ = images[0, 0, 0, 0];
        }

        // Pixel grid [B, C, cropHeight, cropWidth] that the patches tile, in [C, H, W] order
        Tensor<T> grid;
        if (images.Shape.Length >= 4)
        {
            grid = Engine.TensorSlice(images, new[] { 0, 0, 0, 0 },
                new[] { batchSize, numChannels, cropHeight, cropWidth });
        }
        else if (images.Shape.Length == 2)
        {
            // Flat input: pixel (c, y, x) is feature c * height * width + y * width + x, zero past the end
            var needed = numChannels * height * width;
            var available = Math.Min(needed, images.Shape[1]);
            var flat = Engine.TensorSlice(images, new[] { 0, 0 }, new[] { batchSize, available });
            if (available < needed)
            {
                flat = Engine.TensorConcatenate(
                    new[] { flat, new Tensor<T>(new[] { batchSize, needed - available }) }, 1);
            }

            grid = Engine.TensorSlice(flat.Contiguous().Reshape(batchSize, numChannels, height, width),
                new[] { 0, 0, 0, 0 }, new[] { batchSize, numChannels, cropHeight, cropWidth });
        }
        else
        {
            return new Tensor<T>(new[] { batchSize, numPatchesActual, patchDim });
        }

        return SplitIntoPatches(grid, _patchSize);
    }

    /// <summary>
    /// The encoder's input for whole pictures: their patches (see <see cref="SplitIntoPatches"/>) with the positions added.
    /// </summary>
    internal static Tensor<T> PatchesWithPositions(Tensor<T> pictures, int patchSize) =>
        AddPositions(SplitIntoPatches(pictures, patchSize), pictures.Shape[2] / patchSize, pictures.Shape[3] / patchSize);

    /// <summary>Adds the fixed position vectors of a grid to [batch, rows x columns, width] tokens.</summary>
    /// <remarks>
    /// The paper adds them after the linear patch embedding. The embedding is the first layer of the encoder here, so they
    /// go in before it: W(x + p) = Wx + Wp, the same sum with positions the embedding maps along.
    /// </remarks>
    private static Tensor<T> AddPositions(Tensor<T> tokens, int rows, int columns)
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        return engine.TensorAdd(
            tokens, engine.TensorBroadcastTo(GridPositions(rows, columns, tokens.Shape[2]), tokens._shape));
    }

    /// <summary>
    /// [1, rows x columns, width] sine-cosine vectors of the patches' places, row by row: a quarter of the width each for
    /// the sine and cosine of the column and the sine and cosine of the row.
    /// </summary>
    /// <remarks>
    /// <c>get_2d_sincos_pos_embed</c> in the authors' util/pos_embed.py (arXiv:2111.06377, Appendix A.1), whose frequencies
    /// are 1 / 10000^(i / quarter). A width that is not a multiple of four drops the last values, so patches of one or two
    /// values know only their column.
    /// </remarks>
    private static Tensor<T> GridPositions(int rows, int columns, int width)
    {
        int quarter = (width + 3) / 4;
        var values = new double[checked(rows * columns * width)];
        for (int d = 0; d < width; d++)
        {
            int part = d / quarter;
            double frequency = Math.Pow(10000.0, -(double)(d % quarter) / quarter);
            for (int patch = 0; patch < rows * columns; patch++)
            {
                double angle = (part < 2 ? patch % columns : patch / columns) * frequency;
                values[patch * width + d] = part % 2 == 0 ? Math.Sin(angle) : Math.Cos(angle);
            }
        }

        return new Tensor<double>(values, new[] { 1, rows * columns, width }).Cast<T>();
    }

    /// <summary>
    /// The patches [B, patches, C * p * p] of pictures [B, C, H, W], row by row. Pixels past the last whole patch are
    /// left out.
    /// </summary>
    internal static Tensor<T> SplitIntoPatches(Tensor<T> pictures, int patchSize)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        int batch = pictures.Shape[0], channels = pictures.Shape[1];
        int rows = pictures.Shape[2] / patchSize, columns = pictures.Shape[3] / patchSize;
        if (rows == 0 || columns == 0)
        {
            throw new ArgumentException(
                $"Pictures of {pictures.Shape[2]} x {pictures.Shape[3]} hold no patch of {patchSize} pixels.", nameof(pictures));
        }

        if (rows * patchSize != pictures.Shape[2] || columns * patchSize != pictures.Shape[3])
        {
            pictures = engine.TensorSlice(
                pictures, new[] { 0, 0, 0, 0 }, new[] { batch, channels, rows * patchSize, columns * patchSize });
        }

        // [B, C, rows, p, cols, p] -> [B, rows, cols, C, p, p] -> [B, patches, C * p * p]
        var blocks = pictures.Contiguous().Reshape(batch, channels, rows, patchSize, columns, patchSize);
        return engine.TensorPermute(blocks, new[] { 0, 2, 4, 1, 3, 5 })
            .Contiguous()
            .Reshape(batch, rows * columns, channels * patchSize * patchSize);
    }

    /// <summary>
    /// Creates an MAE instance with default configuration.
    /// </summary>
    public static MAE<T> Create(
        INeuralNetwork<T> encoder,
        INeuralNetwork<T>? decoder = null,
        int patchSize = 16,
        int imageSize = 224,
        double maskRatio = 0.75)
    {
        return new MAE<T>(encoder, decoder, patchSize, imageSize, maskRatio);
    

}
}
