using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.NeuralNetworks.SyntheticData;

/// <summary>
/// Whole-tensor engine helpers shared by the tabular GAN generators (CTGAN, CTAB-GAN+, CopulaGAN,
/// DP-CTGAN, CausalGAN, TableGAN, ...), replacing the per-element loops each generator used to carry.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal static class SyntheticTensorOps<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The additive causal attention mask, [batchHeads, length, length]: 0 where key j &lt;= query i, -1e9 (in a
    /// narrow T, -infinity) where j is a later position.
    /// </summary>
    /// <remarks>
    /// Built on the host as a constant, so a traced training objective sees one data-independent leaf. Built from
    /// engine ops (arange, reshape, compare, cast) inside the objective, the cast read the traced reshape back on the
    /// host, and the compiled-step guard refused to replay the objective after the fused steps had already run.
    /// </remarks>
    internal static Tensor<T> CausalAttentionMask(int batchHeads, int length)
    {
        T blocked = NumOps.FromDouble(-1e9);
        var data = new T[checked(batchHeads * length * length)];
        for (int b = 0; b < batchHeads; b++)
        {
            int offset = b * length * length;
            for (int i = 0; i < length; i++)
            {
                for (int j = 0; j < length; j++)
                {
                    data[offset + i * length + j] = j > i ? blocked : NumOps.Zero;
                }
            }
        }

        return new Tensor<T>(data, new[] { batchHeads, length, length });
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    private static bool IsDirectCpu()
        => AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static bool IsDirectTensor(Tensor<T> tensor)
        => tensor is not SparseTensor<T> && tensor.IsContiguous && !tensor.HasPendingGpuData;

    /// <summary>
    /// The CTGAN generator (Xu et al., 2019; sdv-dev/CTGAN <c>Generator</c>): every hidden stage is ctgan's
    /// <c>Residual</c>, <c>h_{i+1} = [ReLU(BN(FC_i(h_i))), h_i]</c>, so stage i sees the input together with every
    /// earlier stage's output (dense concatenation, widths d, d + h_1, d + h_1 + h_2, ...), and the last linear layer
    /// reads the whole stack. A rank-1 input is one sample; otherwise the features are the last axis.
    /// </summary>
    /// <param name="layers">The hidden linear layers followed by the output linear layer.</param>
    /// <param name="batchNorms">One batch norm per hidden layer.</param>
    /// <param name="input">The noise-plus-condition input.</param>
    public static Tensor<T> ResidualGeneratorForward(
        IReadOnlyList<ILayer<T>> layers, IReadOnlyList<BatchNormalizationLayer<T>> batchNorms, Tensor<T> input)
    {
        var engine = Engine;
        int featureAxis = input.Rank - 1;
        var h = input;
        for (int i = 0; i < layers.Count - 1; i++)
        {
            var stage = layers[i].Forward(h);
            if (i < batchNorms.Count) stage = batchNorms[i].Forward(stage);
            stage = engine.ReLU(stage);
            h = engine.TensorConcatenate(new[] { stage, h }, featureAxis);
        }

        return layers[layers.Count - 1].Forward(h);
    }

    /// <summary>
    /// x where x &gt; 0, else 0. A NaN entry compares false and becomes 0.
    /// </summary>
    public static Tensor<T> ReLU(Tensor<T> input)
    {
        if (IsDirectCpu() && IsDirectTensor(input) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = input.Length;
            var result = new Tensor<T>(input._shape);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 0.0 ? v : 0.0; }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { float v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 0.0f ? v : 0.0f; }
            }
            return result;
        }
        var engine = Engine;
        return engine.TensorWhere(engine.TensorGreaterThan(input, NumOps.Zero), input, new Tensor<T>(input._shape));
    }

    /// <summary>
    /// x where x &gt; 0, else slope * x.
    /// </summary>
    public static Tensor<T> LeakyReLU(Tensor<T> input, double slope)
    {
        if (IsDirectCpu() && IsDirectTensor(input) && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = input.Length;
            var result = new Tensor<T>(input._shape);
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { double v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 0.0 ? v : slope * v; }
            }
            else
            {
                float sF = (float)slope;
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(input.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++) { float v = Unsafe.Add(ref src, i); Unsafe.Add(ref dst, i) = v > 0.0f ? v : sF * v; }
            }
            return result;
        }
        var engine = Engine;
        return engine.TensorWhere(engine.TensorGreaterThan(input, NumOps.Zero), input,
            engine.TensorMultiplyScalar(input, NumOps.FromDouble(slope)));
    }

    /// <summary>
    /// The elements of <paramref name="a"/> followed by those of <paramref name="b"/>, as a rank-1 tensor.
    /// </summary>
    public static Tensor<T> Concat1D(Tensor<T> a, Tensor<T> b)
    {
        if (IsDirectCpu() && IsDirectTensor(a) && IsDirectTensor(b))
        {
            int la = a.Length, lb = b.Length;
            var result = new Tensor<T>(new[] { la + lb });
            var dst = result.AsWritableSpan();
            if (la > 0) a.AsSpan().CopyTo(dst);
            if (lb > 0) b.AsSpan().CopyTo(dst.Slice(la));
            return result;
        }
        return Engine.TensorConcatenate(new[] { a.Reshape(new[] { a.Length }), b.Reshape(new[] { b.Length }) }, 0);
    }

    /// <summary>
    /// The elements of <paramref name="a"/> followed by those of <paramref name="b"/>.
    /// </summary>
    public static Vector<T> ConcatVectors(Vector<T> a, Vector<T> b)
    {
        if (IsDirectCpu())
        {
            int la = a.Length, lb = b.Length;
            var result = new Vector<T>(la + lb);
            var dst = result.AsWritableSpan();
            if (la > 0) a.AsSpan().CopyTo(dst);
            if (lb > 0) b.AsSpan().CopyTo(dst.Slice(la));
            return result;
        }
        return Concat1D(Tensor<T>.FromVector(a), Tensor<T>.FromVector(b)).ToVector();
    }

    /// <summary>
    /// A rank-1 copy of <paramref name="v"/> with exactly <paramref name="length"/> entries:
    /// truncated when longer, zero-padded when shorter.
    /// </summary>
    public static Tensor<T> FitLength(Tensor<T> v, int length)
    {
        if (IsDirectCpu() && IsDirectTensor(v))
        {
            var result = new Tensor<T>(new[] { length });
            int copyLen = Math.Min(v.Length, length);
            if (copyLen > 0) v.AsSpan().Slice(0, copyLen).CopyTo(result.AsWritableSpan());
            return result;
        }
        var flat = v.Reshape(new[] { v.Length });
        if (v.Length == length)
        {
            return flat.Clone();
        }

        if (v.Length > length)
        {
            return Engine.TensorSlice(flat, new[] { 0 }, new[] { length });
        }

        return Engine.TensorConcatenate(new[] { flat, new Tensor<T>(new[] { length - v.Length }) }, 0);
    }

    /// <summary>
    /// The features of <paramref name="a"/> followed by those of <paramref name="b"/>, row by row for two [rows, features]
    /// tensors and as one vector otherwise.
    /// </summary>
    public static Tensor<T> ConcatFeatures(Tensor<T> a, Tensor<T> b)
        => a.Rank == 2 && b.Rank == 2 && a.Shape[0] == b.Shape[0]
            ? Engine.TensorConcatenate(new[] { a, b }, axis: 1)
            : Concat1D(a, b);

    /// <summary>Feature count of a [..., features] tensor: its last axis (its length when rank 1).</summary>
    public static int FeatureCount(Tensor<T> input)
        => input.Rank <= 1 ? input.Length : input.Shape[input.Rank - 1];

    /// <summary>
    /// A [..., features] tensor as [rows, <paramref name="width"/>] rows (a rank-1 input is one row), each row's
    /// features truncated or zero-padded to <paramref name="width"/>. Rows stay separate: generators that predict one
    /// row at a time use this so a batch is never flattened into one row.
    /// </summary>
    public static Tensor<T> AsRows(Tensor<T> input, int width)
    {
        int features = FeatureCount(input);
        int rows = features == 0 ? 0 : input.Length / features;
        var matrix = Engine.Reshape(input, new[] { rows, features });
        if (features == width) return matrix;
        if (features > width) return Engine.TensorSlice(matrix, new[] { 0, 0 }, new[] { rows, width });
        return Engine.TensorConcatenate(new[] { matrix, new Tensor<T>(new[] { rows, width - features }) }, 1);
    }

    /// <summary>
    /// Undoes <see cref="AsRows"/> on a [rows, outWidth] result: a rank-1 input gets a [outWidth] vector back, any
    /// other input its own leading axes with the last axis replaced by outWidth.
    /// </summary>
    public static Tensor<T> RestoreRows(Tensor<T> rows, Tensor<T> input)
    {
        int width = rows.Shape[rows.Rank - 1];
        if (input.Rank <= 1) return Engine.Reshape(rows, new[] { width });
        var shape = input.Shape.ToArray();
        shape[shape.Length - 1] = width;
        return Engine.Reshape(rows, shape);
    }

    /// <summary>Rows decoded per block when generated rows are sampled and inverse-transformed.</summary>
    public const int GenerationBlockRows = 4096;

    /// <summary>
    /// Copies <paramref name="row"/> into row <paramref name="rowIndex"/> of <paramref name="buffer"/> ([rows, width]),
    /// truncated or zero-padded to <paramref name="width"/>. The copy is taken immediately, so a layer that reuses its
    /// output buffer across calls cannot change a row already written.
    /// </summary>
    public static void WriteRow(Tensor<T> buffer, int rowIndex, Tensor<T> row, int width)
    {
        var destination = buffer.AsWritableSpan().Slice(rowIndex * width, width);
        int count = Math.Min(width, row.Length);
        row.AsSpan().Slice(0, count).CopyTo(destination);
        if (count < width)
        {
            destination.Slice(count).Fill(NumOps.Zero);
        }
    }

    /// <summary>
    /// Decodes generated rows ([rows, width]) block by block: <paramref name="decode"/> maps each block of at most
    /// <see cref="GenerationBlockRows"/> rows to its output rows, which are copied into one result matrix. Only one
    /// block's intermediates are alive at a time.
    /// </summary>
    public static Matrix<T> DecodeInBlocks(Tensor<T> generated, Func<Tensor<T>, Matrix<T>> decode)
    {
        int rows = generated.Shape[0];
        int width = generated.Shape[1];
        int next = 0;
        return GenerateInBlocks(rows, count =>
        {
            var block = count == rows ? generated : Engine.TensorSlice(generated, new[] { next, 0 }, new[] { count, width });
            next += count;
            return decode(block);
        });
    }

    /// <summary>
    /// Makes <paramref name="rows"/> output rows block by block: <paramref name="generate"/> draws and decodes the number of
    /// rows it is given, at most <see cref="GenerationBlockRows"/>. Only one block's noise and intermediates are alive at a time.
    /// </summary>
    public static Matrix<T> GenerateInBlocks(int rows, Func<int, Matrix<T>> generate)
    {
        if (rows <= GenerationBlockRows)
        {
            return generate(rows);
        }

        Matrix<T>? result = null;
        for (int start = 0; start < rows; start += GenerationBlockRows)
        {
            int count = Math.Min(GenerationBlockRows, rows - start);
            var decoded = generate(count);
            result ??= new Matrix<T>(rows, decoded.Columns);
            decoded.AsSpan().CopyTo(result.AsWritableSpan().Slice(start * decoded.Columns, count * decoded.Columns));
        }

        return result ?? new Matrix<T>(0, 0);
    }

    /// <summary>
    /// Stacks <paramref name="rows"/> into a [rows.Count, width] tensor, truncating or zero-padding each row.
    /// </summary>
    public static Tensor<T> StackRows(IReadOnlyList<Tensor<T>> rows, int width)
    {
        if (rows.Count == 0)
        {
            return new Tensor<T>(new[] { 0, width });
        }

        var fitted = new Tensor<T>[rows.Count];
        int index = 0;
        foreach (var row in rows)
        {
            fitted[index++] = FitLength(row, width);
        }

        return Engine.TensorStack(fitted, 0);
    }

    /// <summary>
    /// Stacks <paramref name="rows"/> into a [rows.Count, width] tensor, truncating or zero-padding each row.
    /// </summary>
    public static Tensor<T> StackRows(IReadOnlyList<Vector<T>> rows, int width)
    {
        var tensors = new List<Tensor<T>>(rows.Count);
        foreach (var row in rows)
        {
            tensors.Add(Tensor<T>.FromVector(row));
        }

        return StackRows(tensors, width);
    }

    /// <summary>
    /// The rows <paramref name="rowIndices"/> of <paramref name="data"/>, first <paramref name="width"/> columns
    /// (zero-padded when the data is narrower), as a [rowIndices.Length, width] tensor.
    /// </summary>
    public static Tensor<T> GatherRows(Tensor<T> data, int[] rowIndices, int width)
    {
        int columns = data.Shape[1];
        if (IsDirectCpu() && IsDirectTensor(data) && data.Rank == 2)
        {
            int count = rowIndices.Length;
            var result = new Tensor<T>(new[] { count, width });
            int copyCols = Math.Min(columns, width);
            if (count > 0 && copyCols > 0)
            {
                var src = data.AsSpan();
                var dst = result.AsWritableSpan();
                for (int i = 0; i < count; i++)
                {
                    src.Slice(rowIndices[i] * columns, copyCols).CopyTo(dst.Slice(i * width, copyCols));
                }
            }
            return result;
        }
        var picked = Engine.TensorIndexSelect(data, new Tensor<int>(rowIndices, new[] { rowIndices.Length }), 0);
        if (columns == width)
        {
            return picked;
        }

        if (columns > width)
        {
            return Engine.TensorSlice(picked, new[] { 0, 0 }, new[] { rowIndices.Length, width });
        }

        return Engine.TensorConcatenate(new[] { picked, new Tensor<T>(new[] { rowIndices.Length, width - columns }) }, 1);
    }

    /// <summary>
    /// Each entry truncated toward zero and converted to int, as <c>(int)value</c> does.
    /// </summary>
    public static int[] TruncateToInt(Vector<T> values)
    {
        if (IsDirectCpu() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = values.Length;
            var result = new int[n];
            if (n == 0) return result;
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++) result[i] = (int)Unsafe.Add(ref src, i);
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                for (int i = 0; i < n; i++) result[i] = (int)Unsafe.Add(ref src, i);
            }
            return result;
        }
        return Engine.TensorTrunc(Tensor<T>.FromVector(values)).Cast<int>().ToArray();
    }

    /// <summary>
    /// Per-sample output activation for the VGM layout (Xu et al. 2019 §4.2): tanh on each continuous
    /// column's normalized value, softmax over its mode indicators and over each categorical block.
    /// Entries past the last column stay 0.
    /// </summary>
    public static Tensor<T> ApplyOutputActivations(Tensor<T> output, TabularDataTransformer<T> transformer, int columnCount)
    {
        var engine = Engine;
        var flat = output.Reshape(new[] { output.Length });
        int total = flat.Length;
        var blocks = new List<Tensor<T>>(columnCount * 2);
        int idx = 0;

        for (int col = 0; col < columnCount && idx < total; col++)
        {
            var transform = transformer.GetTransformInfo(col);
            int softmaxWidth = transform.Width;
            if (transform.IsContinuous)
            {
                blocks.Add(engine.TensorTanh(engine.TensorSlice(flat, new[] { idx }, new[] { 1 })));
                idx++;
                softmaxWidth = transform.Width - 1;
            }

            int count = Math.Min(softmaxWidth, total - idx);
            if (count > 0)
            {
                blocks.Add(engine.Softmax(engine.TensorSlice(flat, new[] { idx }, new[] { count }), -1));
                idx += count;
            }
        }

        if (idx < total)
        {
            blocks.Add(new Tensor<T>(new[] { total - idx }));
        }

        var activated = blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
        return activated.Reshape(output._shape);
    }

    /// <summary>
    /// Standard Gumbel noise -log(-log U), U ~ Uniform(1e-10, 1 - 1e-10), drawn with one seed from <paramref name="random"/>.
    /// </summary>
    public static Tensor<T> GumbelNoise(int[] shape, Random random)
    {
        var engine = Engine;
        var u = engine.TensorRandomUniformRange<T>(shape, NumOps.FromDouble(1e-10), NumOps.FromDouble(1.0 - 1e-10), random.Next());
        return engine.TensorNegate(engine.TensorLog(engine.TensorNegate(engine.TensorLog(u))));
    }

    /// <summary>
    /// Batched output activation for the VGM layout (Xu et al. 2019 §4.2 and sdv-dev/CTGAN <c>_apply_activate</c>):
    /// tanh on each continuous column's normalized value and a softmax over each mode block and categorical block.
    /// With <paramref name="gumbelNoise"/> ([batch, width], the same shape as <paramref name="output"/>) the softmax
    /// blocks are Gumbel-softmax samples softmax((logits + g) / <paramref name="temperature"/>), as the reference
    /// code's <c>gumbel_softmax(tau=0.2)</c>; without it they are the plain softmax of the logits.
    /// Columns past the transformer's layout get tanh. Without a transformer the whole output gets tanh.
    /// </summary>
    public static Tensor<T> ApplyOutputActivationsBatched(Tensor<T> output, TabularDataTransformer<T>? transformer,
        int columnCount, Tensor<T>? gumbelNoise, double temperature)
    {
        var engine = Engine;
        if (transformer is null) return engine.TensorTanh(output);

        int batch = output.Shape[0];
        int totalWidth = output.Shape[1];
        var logits = output;
        if (gumbelNoise is not null)
        {
            // softmax((logits + g) / tau) needs a finite, positive temperature: tau = 0 divides by zero and a
            // negative tau reverses the category preference.
            if (!(temperature > 0.0) || double.IsInfinity(temperature))
            {
                throw new ArgumentOutOfRangeException(nameof(temperature), temperature,
                    "The Gumbel-softmax temperature must be finite and positive.");
            }

            logits = engine.TensorMultiplyScalar(engine.TensorAdd(output, gumbelNoise), NumOps.FromDouble(1.0 / temperature));
        }

        var blocks = new List<Tensor<T>>(columnCount * 2);
        int idx = 0;
        for (int col = 0; col < columnCount && idx < totalWidth; col++)
        {
            var transform = transformer.GetTransformInfo(col);
            int softmaxWidth = transform.Width;
            if (transform.IsContinuous)
            {
                blocks.Add(engine.TensorTanh(engine.TensorSlice(output, new[] { 0, idx }, new[] { batch, 1 })));
                idx++;
                softmaxWidth = transform.Width - 1;
            }

            int count = Math.Min(softmaxWidth, totalWidth - idx);
            if (count > 0)
            {
                blocks.Add(engine.Softmax(engine.TensorSlice(logits, new[] { 0, idx }, new[] { batch, count }), axis: 1));
                idx += count;
            }
        }

        if (idx < totalWidth)
        {
            blocks.Add(engine.TensorTanh(engine.TensorSlice(output, new[] { 0, idx }, new[] { batch, totalWidth - idx })));
        }

        return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), axis: 1);
    }

    /// <summary>
    /// Replaces every mode block and categorical block of each generated row ([rows, width]) by a one-hot sample
    /// from that block's probabilities. sdv-dev/CTGAN samples with <c>gumbel_softmax</c> and then takes the argmax,
    /// which is the Gumbel-max trick: a draw from the categorical distribution. Taking the argmax of the plain
    /// softmax instead would always pick the most likely mode or category.
    /// </summary>
    public static Tensor<T> SampleCategoricalBlocks(Tensor<T> rows, TabularDataTransformer<T> transformer, int columnCount, Random random)
    {
        var engine = Engine;
        int batch = rows.Shape[0];
        int totalWidth = rows.Shape[1];
        var blocks = new List<Tensor<T>>(columnCount * 2);
        int idx = 0;
        for (int col = 0; col < columnCount && idx < totalWidth; col++)
        {
            var transform = transformer.GetTransformInfo(col);
            int categoricalWidth = transform.Width;
            if (transform.IsContinuous)
            {
                blocks.Add(engine.TensorSlice(rows, new[] { 0, idx }, new[] { batch, 1 }));
                idx++;
                categoricalWidth = transform.Width - 1;
            }

            int count = Math.Min(categoricalWidth, totalWidth - idx);
            if (count > 0)
            {
                var probabilities = engine.TensorSlice(rows, new[] { 0, idx }, new[] { batch, count });
                blocks.Add(engine.TensorCategoricalSample(probabilities, axis: 1, seed: random.Next()));
                idx += count;
            }
        }

        if (idx < totalWidth)
        {
            blocks.Add(engine.TensorSlice(rows, new[] { 0, idx }, new[] { batch, totalWidth - idx }));
        }

        return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), axis: 1);
    }

    /// <summary>
    /// Offset and width of each categorical column's block in the generated row, in categorical-column order
    /// (the order the conditional vector uses).
    /// </summary>
    public static List<(int Offset, int Width)> CategoricalOutputBlocks(TabularDataTransformer<T>? transformer, int columnCount)
    {
        var blocks = new List<(int Offset, int Width)>();
        if (transformer is null) return blocks;
        for (int col = 0; col < columnCount; col++)
        {
            var info = transformer.GetTransformInfo(col);
            if (!info.IsContinuous) blocks.Add((info.StartOffset, info.Width));
        }

        return blocks;
    }

    /// <summary>
    /// Conditional generator loss (Xu et al. 2019 §4.3, sdv-dev/CTGAN <c>_cond_loss</c>): the cross-entropy of each
    /// conditioned column's category logits against the requested one-hot, masked to that column and averaged
    /// over the batch.
    /// </summary>
    public static Tensor<T> ConditionalCrossEntropy(Tensor<T> generatorLogits, Tensor<T> condBatch, Tensor<T> maskBatch,
        IReadOnlyList<(int Offset, int Width)> categoricalBlocks)
    {
        var engine = Engine;
        int batch = generatorLogits.Shape[0];
        var blocks = new Tensor<T>[categoricalBlocks.Count];
        int index = 0;
        foreach (var (offset, width) in categoricalBlocks)
        {
            blocks[index++] = engine.TensorLogSoftmax(
                engine.TensorSlice(generatorLogits, new[] { 0, offset }, new[] { batch, width }), 1);
        }

        var logp = blocks.Length == 1 ? blocks[0] : engine.TensorConcatenate(blocks, axis: 1);
        var masked = engine.TensorMultiply(engine.TensorMultiply(maskBatch, condBatch), logp);
        var perRow = engine.ReduceSum(masked, new[] { 1 }, keepDims: false);
        return engine.TensorNegate(engine.ReduceMean(perRow, new[] { 0 }, keepDims: false));
    }

    /// <summary>
    /// A batch of training-by-sampling conditions with their column masks, each [batchSize, condWidth].
    /// </summary>
    public static (Tensor<T> Cond, Tensor<T> Mask) SampleCondMaskBatch(CTGANDataSampler<T>? sampler, int batchSize, int condWidth)
    {
        if (sampler is null || condWidth == 0)
            return (new Tensor<T>(new[] { batchSize, condWidth }), new Tensor<T>(new[] { batchSize, condWidth }));

        var conds = new List<Vector<T>>(batchSize);
        var masks = new List<Vector<T>>(batchSize);
        for (int b = 0; b < batchSize; b++)
        {
            var (cv, mv, _, _, _) = sampler.SampleCondVecWithMask();
            conds.Add(cv);
            masks.Add(mv);
        }

        return (StackRows(conds, condWidth), StackRows(masks, condWidth));
    }

    /// <summary>
    /// A batch of training-by-sampling conditions [batchSize, condWidth] with the real row drawn for each.
    /// </summary>
    public static (Tensor<T> CondBatch, int[] RowIndices) SampleConditionsWithRows(CTGANDataSampler<T>? sampler, int batchSize, int condWidth)
    {
        var rowIndices = new int[batchSize];
        if (sampler is null) return (new Tensor<T>(new[] { batchSize, condWidth }), rowIndices);

        var conds = new List<Vector<T>>(batchSize);
        for (int b = 0; b < batchSize; b++)
        {
            var (cv, rowIndex) = sampler.SampleConditionAndRow();
            conds.Add(cv);
            rowIndices[b] = rowIndex;
        }

        return (StackRows(conds, condWidth), rowIndices);
    }

    /// <summary>
    /// Interleaves two Box-Muller halves z1[0], z2[0], z1[1], ... into a [batchSize, width] tensor, dropping the
    /// spare value when batchSize * width is odd.
    /// </summary>
    public static Tensor<T> InterleaveNormalPairs(Tensor<T> z1, Tensor<T> z2, int batchSize, int width)
    {
        int total = batchSize * width;
        int half = z1.Length;
        if (IsDirectCpu() && IsDirectTensor(z1) && IsDirectTensor(z2) && total > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var result = new Tensor<T>(new[] { batchSize, width });
            int pairs = total / 2;
            if (typeof(T) == typeof(double))
            {
                ref double s1 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(z1.AsSpan()));
                ref double s2 = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(z2.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < pairs; i++)
                {
                    Unsafe.Add(ref dst, 2 * i) = Unsafe.Add(ref s1, i);
                    Unsafe.Add(ref dst, 2 * i + 1) = Unsafe.Add(ref s2, i);
                }
                if ((total & 1) != 0) Unsafe.Add(ref dst, total - 1) = Unsafe.Add(ref s1, pairs);
            }
            else
            {
                ref float s1 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(z1.AsSpan()));
                ref float s2 = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(z2.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < pairs; i++)
                {
                    Unsafe.Add(ref dst, 2 * i) = Unsafe.Add(ref s1, i);
                    Unsafe.Add(ref dst, 2 * i + 1) = Unsafe.Add(ref s2, i);
                }
                if ((total & 1) != 0) Unsafe.Add(ref dst, total - 1) = Unsafe.Add(ref s1, pairs);
            }
            return result;
        }
        var interleaved = Engine.TensorStack(new[] { z1, z2 }, 1).Reshape(new[] { 2 * half });
        var noise = 2 * half == total ? interleaved : Engine.TensorSlice(interleaved, new[] { 0 }, new[] { total });
        return noise.Reshape(new[] { batchSize, width });
    }

    /// <summary>
    /// Gaussian-copula forward transform of one column: z = Phi^-1(u) with u = (midRank + 1) / (n + 1) clipped to
    /// [1e-6, 1 - 1e-6], where midRank is the mean sorted position of each value's ties. Returns z and the sorted
    /// column, which <see cref="GaussianCopulaInverse"/> interpolates.
    /// </summary>
    public static (Tensor<T> Z, Tensor<T> Sorted) GaussianCopulaForward(Tensor<T> values)
    {
        var engine = Engine;
        int n = values.Length;
        if (IsDirectCpu() && IsDirectTensor(values) && values.Rank == 1 && n > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                var sortedTensor = new Tensor<T>(new[] { n });
                var uTensor = new Tensor<T>(new[] { n });
                var keys = ArrayPool<double>.Shared.Rent(n);
                var order = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref src, i);
                        if (double.IsNaN(v)) { hasNaN = true; break; }
                        keys[i] = v;
                        order[i] = i;
                    }
                    if (!hasNaN)
                    {
                        Array.Sort(keys, order, 0, n);
                        ref double sDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sortedTensor.AsWritableSpan()));
                        ref double uDst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uTensor.AsWritableSpan()));
                        double invDen = 1.0 / (n + 1.0);
                        const double loClip = 1e-6;
                        const double hiClip = 1.0 - 1e-6;
                        int i = 0;
                        while (i < n)
                        {
                            double kv = keys[i];
                            int j = i + 1;
                            while (j < n && keys[j] == kv) j++;
                            double mid = 0.5 * (i + (j - 1));
                            double uVal = (mid + 1.0) * invDen;
                            if (uVal < loClip) uVal = loClip;
                            else if (uVal > hiClip) uVal = hiClip;
                            for (int k = i; k < j; k++)
                            {
                                Unsafe.Add(ref sDst, k) = kv;
                                Unsafe.Add(ref uDst, order[k]) = uVal;
                            }
                            i = j;
                        }
                        return (StandardNormalQuantile(uTensor), sortedTensor);
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(keys);
                    ArrayPool<int>.Shared.Return(order);
                }
            }
            else
            {
                var sortedTensor = new Tensor<T>(new[] { n });
                var uTensor = new Tensor<T>(new[] { n });
                var keys = ArrayPool<float>.Shared.Rent(n);
                var order = ArrayPool<int>.Shared.Rent(n);
                try
                {
                    ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(values.AsSpan()));
                    bool hasNaN = false;
                    for (int i = 0; i < n; i++)
                    {
                        float v = Unsafe.Add(ref src, i);
                        if (float.IsNaN(v)) { hasNaN = true; break; }
                        keys[i] = v;
                        order[i] = i;
                    }
                    if (!hasNaN)
                    {
                        Array.Sort(keys, order, 0, n);
                        ref float sDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sortedTensor.AsWritableSpan()));
                        ref float uDst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uTensor.AsWritableSpan()));
                        float invDen = (float)(1.0 / (n + 1.0));
                        const float loClip = 1e-6f;
                        const float hiClip = 1.0f - 1e-6f;
                        int i = 0;
                        while (i < n)
                        {
                            float kv = keys[i];
                            int j = i + 1;
                            while (j < n && keys[j] == kv) j++;
                            float mid = 0.5f * (i + (j - 1));
                            float uVal = (mid + 1.0f) * invDen;
                            if (uVal < loClip) uVal = loClip;
                            else if (uVal > hiClip) uVal = hiClip;
                            for (int k = i; k < j; k++)
                            {
                                Unsafe.Add(ref sDst, k) = kv;
                                Unsafe.Add(ref uDst, order[k]) = uVal;
                            }
                            i = j;
                        }
                        return (StandardNormalQuantile(uTensor), sortedTensor);
                    }
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(keys);
                    ArrayPool<int>.Shared.Return(order);
                }
            }
        }
        T one = NumOps.One;
        var sorted = engine.TensorSort(values, 0, false).Values;

        var first = engine.TensorSearchSorted(sorted, values, right: false).Cast<T>();
        var last = engine.TensorSubtractScalar(engine.TensorSearchSorted(sorted, values, right: true).Cast<T>(), one);
        var midRank = engine.TensorMultiplyScalar(engine.TensorAdd(first, last), NumOps.FromDouble(0.5));

        var u = engine.TensorClamp(
            engine.TensorMultiplyScalar(engine.TensorAddScalar(midRank, one), NumOps.FromDouble(1.0 / (n + 1.0))),
            NumOps.FromDouble(1e-6), NumOps.FromDouble(1.0 - 1e-6));
        return (StandardNormalQuantile(u), sorted);
    }

    /// <summary>
    /// The interpolation rank u (n + 1) - 1 clipped to [0, maxIdx]: false for a NaN u, which has no rank. The rank is
    /// computed in double against the exact integer bound (in float, maxIdx of a large column can round upward past
    /// the last index), so lo and hi always lie in [0, maxIdx].
    /// </summary>
    private static bool TryCopulaRank(double u, int maxIdx, out int lo, out int hi, out double frac)
    {
        if (double.IsNaN(u))
        {
            lo = hi = 0;
            frac = 0.0;
            return false;
        }

        if (u < 0.0) u = 0.0; else if (u > 1.0) u = 1.0;
        double r = u * (maxIdx + 2.0) - 1.0;
        if (r < 0.0) r = 0.0; else if (r > maxIdx) r = maxIdx;
        lo = (int)Math.Floor(r);
        hi = lo < maxIdx ? lo + 1 : maxIdx;
        frac = r - lo;
        return true;
    }

    /// <summary>
    /// Inverse of <see cref="GaussianCopulaForward"/>: u = Phi(z), rank = u (n + 1) - 1 clipped to [0, n - 1], and
    /// the value linearly interpolated between the sorted entries around that rank.
    /// </summary>
    public static Tensor<T> GaussianCopulaInverse(Tensor<T> z, Tensor<T> sorted)
    {
        var engine = Engine;
        int n = sorted.Length;
        if (IsDirectCpu() && IsDirectTensor(z) && IsDirectTensor(sorted) && n > 0
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var uTensor = StandardNormalCdf(z);
            int m = z.Length;
            var result = new Tensor<T>(z._shape);
            if (m == 0) return result;
            int maxIdx = n - 1;
            if (typeof(T) == typeof(double))
            {
                ref double uRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(uTensor.AsSpan()));
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(sorted.AsSpan()));
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                {
                    if (!TryCopulaRank(Unsafe.Add(ref uRef, i), maxIdx, out int loIdx, out int hiIdx, out double fracVal))
                    {
                        Unsafe.Add(ref dRef, i) = double.NaN;
                        continue;
                    }

                    double belowVal = Unsafe.Add(ref sRef, loIdx);
                    double aboveVal = Unsafe.Add(ref sRef, hiIdx);
                    Unsafe.Add(ref dRef, i) = belowVal + (aboveVal - belowVal) * fracVal;
                }
            }
            else
            {
                ref float uRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(uTensor.AsSpan()));
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(sorted.AsSpan()));
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < m; i++)
                {
                    if (!TryCopulaRank(Unsafe.Add(ref uRef, i), maxIdx, out int loIdx, out int hiIdx, out double fracVal))
                    {
                        Unsafe.Add(ref dRef, i) = float.NaN;
                        continue;
                    }

                    float belowVal = Unsafe.Add(ref sRef, loIdx);
                    float aboveVal = Unsafe.Add(ref sRef, hiIdx);
                    Unsafe.Add(ref dRef, i) = belowVal + (aboveVal - belowVal) * (float)fracVal;
                }
            }
            return result;
        }
        T zero = NumOps.Zero;
        T one = NumOps.One;
        T lastIndex = NumOps.FromDouble(n - 1);

        var u = engine.TensorClamp(StandardNormalCdf(z), zero, one);
        var rank = engine.TensorClamp(
            engine.TensorSubtractScalar(engine.TensorMultiplyScalar(u, NumOps.FromDouble(n + 1.0)), one), zero, lastIndex);
        var lo = engine.TensorFloor(rank);
        var hi = engine.TensorMin(engine.TensorAddScalar(lo, one), lastIndex);
        var frac = engine.TensorSubtract(rank, lo);

        var below = engine.TensorGather(sorted, lo.Cast<int>(), 0);
        var above = engine.TensorGather(sorted, hi.Cast<int>(), 0);
        return engine.TensorAdd(below, engine.TensorMultiply(engine.TensorSubtract(above, below), frac));
    }

    /// <summary>Phi^-1(u), scipy.stats.norm.ppf (scipy.special.ndtri / torch.special.ndtri).</summary>
    /// <remarks>
    /// ndtri directly, not sqrt(2) erfinv(2u - 1): the engine's erfinv is off by about 3e-9 relative in the tail
    /// (Phi^-1(1e-6) came out 1.5e-8 from scipy's -4.753424308822899), while ndtri is refined by Halley steps
    /// against an erfc-based Phi, which keeps the tail to double precision.
    /// </remarks>
    public static Tensor<T> StandardNormalQuantile(Tensor<T> u) => Engine.TensorNdtri(u);

    /// <summary>Phi(z) = (1 + erf(z / sqrt 2)) / 2 (scipy.stats.norm.cdf).</summary>
    public static Tensor<T> StandardNormalCdf(Tensor<T> z)
    {
        var engine = Engine;
        var erf = engine.TensorErf(engine.TensorMultiplyScalar(z, NumOps.FromDouble(1.0 / Math.Sqrt(2.0))));
        return engine.TensorMultiplyScalar(engine.TensorAddScalar(erf, NumOps.One), NumOps.FromDouble(0.5));
    }

    /// <summary>
    /// Matrix exponential e^A of a square [d, d] tensor by scaling and squaring (Higham 2005): A is scaled by 2^-s
    /// so its 1-norm is at most 1/2, a degree-12 Taylor polynomial is evaluated in Horner form (truncation error
    /// below 1e-13 at that norm), and the result is squared s times. Matches scipy.linalg.expm to double precision
    /// for the small, non-negative matrices NOTEARS uses.
    /// </summary>
    public static Tensor<T> MatrixExponential(Tensor<T> a)
    {
        var engine = Engine;
        int d = a.Shape[0];
        var identity = engine.TensorEye<T>(d);
        if (d == 0) return identity;

        // 1-norm: the largest absolute column sum.
        double norm = NumOps.ToDouble(engine.TensorMaxValue(engine.ReduceSum(engine.TensorAbs(a), new[] { 0 }, keepDims: false)));

        // A matrix with a non-finite norm has no finite exponential and no scaling: log2(inf) cast to int saturates,
        // and the squaring loop below then ran int.MaxValue matrix products.
        if (double.IsNaN(norm) || double.IsInfinity(norm))
        {
            var notFinite = new Tensor<T>(new[] { d, d });
            notFinite.Fill(NumOps.FromDouble(double.NaN));
            return notFinite;
        }

        int squarings = norm > 0.5 ? (int)Math.Ceiling(Math.Log(norm / 0.5, 2.0)) : 0;
        var x = squarings > 0 ? engine.TensorMultiplyScalar(a, NumOps.FromDouble(Math.Pow(2.0, -squarings))) : a;

        // Horner: e^X ~ I + X (I + X/2 (I + X/3 ( ... (I + X/12)))).
        Tensor<T> Level(Tensor<T> inner, double inverseK)
            => engine.TensorAdd(identity, engine.TensorMultiplyScalar(engine.TensorMatMul(x, inner), NumOps.FromDouble(inverseK)));
        var e = engine.TensorAdd(identity, engine.TensorMultiplyScalar(x, NumOps.FromDouble(1.0 / 12.0)));
        e = Level(e, 1.0 / 11.0);
        e = Level(e, 1.0 / 10.0);
        e = Level(e, 1.0 / 9.0);
        e = Level(e, 1.0 / 8.0);
        e = Level(e, 1.0 / 7.0);
        e = Level(e, 1.0 / 6.0);
        e = Level(e, 1.0 / 5.0);
        e = Level(e, 1.0 / 4.0);
        e = Level(e, 1.0 / 3.0);
        e = Level(e, 1.0 / 2.0);
        e = Level(e, 1.0);

        for (int i = 0; i < squarings; i++)
        {
            e = engine.TensorMatMul(e, e);
        }

        return e;
    }

    /// <summary>
    /// A tensor of uniform draws from [0, 1), one <c>NextDouble</c> per element in row-major order.
    /// </summary>
    internal static Tensor<T> UniformTensor(int[] shape, Random random)
    {
        if (random is null) throw new ArgumentNullException(nameof(random));
        int count = ElementCount(shape);
        if (count == 0) return new Tensor<T>(shape);

        var draws = new double[count];
        for (int i = 0; i < count; i++)
            draws[i] = random.NextDouble();
        return new Tensor<double>(draws, shape).Cast<T>();
    }

    /// <summary>
    /// The sinusoidal timestep embedding of diffusion models (Ho et al. 2020): with <c>half = dimension / 2</c>
    /// and <c>freq_i = exp(-ln(10000) * i / half)</c>, element <c>i</c> is <c>sin(timestep * freq_i)</c> and
    /// element <c>i + half</c> is <c>cos(timestep * freq_i)</c>. An odd dimension leaves its last element 0.
    /// </summary>
    internal static Vector<T> SinusoidalTimestepEmbedding(int timestep, int dimension)
    {
        if (dimension == 0) return new Vector<T>(0);

        var values = new double[dimension];
        int half = dimension / 2;
        for (int i = 0; i < half; i++)
        {
            double freq = Math.Exp(-Math.Log(10000.0) * i / half);
            double angle = timestep * freq;
            values[i] = Math.Sin(angle);
            if (i + half < dimension) values[i + half] = Math.Cos(angle);
        }

        return new Vector<T>(new Tensor<double>(values, new[] { dimension }).Cast<T>().ToArray());
    }

    /// <summary>
    /// Copies the column metadata for a data matrix, numbering the columns, computing the statistics of the
    /// numerical ones with <paramref name="computeStatistics"/>, and listing the categories of a categorical column
    /// that declares none: the distinct values of the column, written invariantly and sorted ordinally.
    /// </summary>
    internal static List<ColumnMetadata> PrepareColumns(
        Matrix<T> data, IReadOnlyList<ColumnMetadata> columns, Action<Matrix<T>, int, ColumnMetadata> computeStatistics)
    {
        var prepared = new List<ColumnMetadata>(columns.Count);
        for (int col = 0; col < columns.Count; col++)
        {
            var meta = columns[col].Clone();
            meta.ColumnIndex = col;
            if (meta.IsNumerical)
                computeStatistics(data, col, meta);
            else if (meta.IsCategorical && meta.NumCategories == 0)
                meta.Categories = DistinctValueLabels(data, col);
            prepared.Add(meta);
        }

        return prepared;
    }

    /// <summary>
    /// Writes every <see cref="ColumnDataType.Discrete"/> column of <paramref name="data"/> back as integers inside
    /// its fitted range: clipped to [<see cref="ColumnMetadata.Min"/>, <see cref="ColumnMetadata.Max"/>], then rounded
    /// half to even (as Math.Round), the order SDV's FloatFormatter uses for integer columns
    /// (enforce_min_max_values, then round). Other columns are left untouched. Returns <paramref name="data"/>.
    /// </summary>
    /// <remarks>
    /// Generators that do not decode through <see cref="TabularDataTransformer{T}.InverseTransform"/> call this on
    /// their output, so a Discrete column is integer-valued and within the training range whatever the generator.
    /// </remarks>
    internal static Matrix<T> RoundAndClipDiscreteColumns(Matrix<T> data, IReadOnlyList<ColumnMetadata> columns)
    {
        if (data.Rows == 0) return data;
        int count = Math.Min(columns.Count, data.Columns);
        for (int col = 0; col < count; col++)
        {
            var meta = columns[col];
            if (meta.DataType != ColumnDataType.Discrete) continue;
            data.SetColumn(col, RoundAndClipDiscrete(
                Tensor<T>.FromVector(data.GetColumn(col)), NumOps.FromDouble(meta.Min), NumOps.FromDouble(meta.Max)).ToVector());
        }

        return data;
    }

    /// <summary>
    /// Clips <paramref name="values"/> to [<paramref name="min"/>, <paramref name="max"/>] and rounds half to even.
    /// A NaN entry stays NaN. When the range is empty (min &gt; max, an unfitted column) only the rounding applies.
    /// </summary>
    internal static Tensor<T> RoundAndClipDiscrete(Tensor<T> values, T min, T max)
    {
        var clipped = NumOps.GreaterThan(min, max) ? values : Engine.TensorClamp(values, min, max);
        return Engine.TensorRound(clipped);
    }

    /// <summary>
    /// The distinct values of a column as invariant-culture strings, sorted ordinally.
    /// </summary>
    internal static IReadOnlyList<string> DistinctValueLabels(Matrix<T> data, int column)
    {
        var labels = new HashSet<string>();
        if (data.Rows > 0)
        {
            double[] values = Tensor<T>.FromVector(data.GetColumn(column)).Cast<double>().ToArray();
            foreach (double value in values)
                labels.Add(value.ToString(System.Globalization.CultureInfo.InvariantCulture));
        }

        return labels.OrderBy(c => c, StringComparer.Ordinal).ToList().AsReadOnly();
    }

    private static int ElementCount(int[] shape)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        int count = 1;
        foreach (int dimension in shape)
            count = checked(count * dimension);
        return count;
    }
}
