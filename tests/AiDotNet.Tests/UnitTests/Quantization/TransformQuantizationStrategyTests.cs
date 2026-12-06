using System;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// Unit tests for the OSTQuant, FlatQuant and QTIP trellis strategies, the shared transform helpers, and the
/// QuEST / PV-Tuning QAT methods.
/// </summary>
public class TransformQuantizationStrategyTests
{
    private const int BlockSize = 64;

    /// <summary>Gaussian rows with a few heavy outlier channels (the case rotation/affine transforms target).</summary>
    private static double[] OutlierHeavyWeights(int rows, int cols, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = rng.NextDouble();
                double g = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
                data[r * cols + c] = 0.02 * g;
            }
            // Outlier channels: large-magnitude columns 3 and 17.
            data[r * cols + 3] *= 40;
            data[r * cols + 17] *= 25;
        }
        return data;
    }

    private static double[] Gaussian(int n, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new double[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            data[i] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
        }
        return data;
    }

    /// <summary>Plain per-row (per-block) symmetric round-to-nearest with max-abs scaling.</summary>
    private static double PlainRtnError(double[] data, int blockSize, int bits)
    {
        var copy = (double[])data.Clone();
        double qMax = (1 << (bits - 1)) - 1;
        for (int start = 0; start < copy.Length; start += blockSize)
        {
            int len = Math.Min(blockSize, copy.Length - start);
            double maxAbs = 0;
            for (int i = 0; i < len; i++) maxAbs = Math.Max(maxAbs, Math.Abs(copy[start + i]));
            if (maxAbs == 0) continue;
            double scale = maxAbs / qMax;
            for (int i = 0; i < len; i++)
            {
                double q = Math.Max(-qMax, Math.Min(qMax, Math.Round(copy[start + i] / scale)));
                copy[start + i] = q * scale;
            }
        }
        return SquaredError(copy, data);
    }

    private static double SquaredError(double[] a, double[] b)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
        return s;
    }

    private static double SquaredError(Vector<double> a, double[] b)
    {
        double s = 0;
        for (int i = 0; i < b.Length; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
        return s;
    }

    private static void AssertOrthogonal(Matrix<double> r, double tolerance)
    {
        int n = r.Rows;
        var flat = new double[n * n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) flat[i * n + j] = r[i, j];
        AssertOrthogonal(flat, n, tolerance);
    }

    private static void AssertOrthogonal(double[] r, int n, double tolerance)
    {
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double dot = 0;
                for (int k = 0; k < n; k++) dot += r[i * n + k] * r[j * n + k];
                Assert.True(Math.Abs(dot - (i == j ? 1.0 : 0.0)) < tolerance, $"(R R^T)[{i},{j}] = {dot}");
            }
        }
    }

    private static void AssertIdentityProduct(double[] a, double[] b, int n, double tolerance)
    {
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double dot = 0;
                for (int k = 0; k < n; k++) dot += a[i * n + k] * b[k * n + j];
                Assert.True(Math.Abs(dot - (i == j ? 1.0 : 0.0)) < tolerance, $"(P P^-1)[{i},{j}] = {dot}");
            }
        }
    }

    // ---------- shared helpers ----------

    [Fact]
    public void CayleyToRotation_OfSkewSymmetricMatrix_IsOrthogonal()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(7);
        int n = 12;
        var skew = new Matrix<double>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double v = rng.NextDouble() - 0.5;
                skew[i, j] = v;
                skew[j, i] = -v;
            }
        }

        var r = TransformQuantizationHelper.CayleyToRotation(skew);
        Assert.NotNull(r);
        if (r is not null) AssertOrthogonal(r, 1e-10);
    }

    [Fact]
    public void OrthonormalHadamardMatrix_IsOrthogonal_AndFastTransformMatchesMatrix()
    {
        var h = TransformQuantizationHelper.OrthonormalHadamardMatrix(16);
        AssertOrthogonal(h, 16, 1e-12);

        var x = Gaussian(16, 3);
        var fast = (double[])x.Clone();
        TransformQuantizationHelper.OrthonormalHadamardBlocks(fast, 16);
        for (int i = 0; i < 16; i++)
        {
            double expected = 0;
            for (int j = 0; j < 16; j++) expected += h[i * 16 + j] * x[j];
            Assert.Equal(expected, fast[i], 10);
        }

        // Self-inverse.
        TransformQuantizationHelper.OrthonormalHadamardBlocks(fast, 16);
        for (int i = 0; i < 16; i++) Assert.Equal(x[i], fast[i], 10);
    }

    [Fact]
    public void KlTop_IsZeroForIdenticalLogits_PositiveForDifferent_AndIgnoresNonTopKEntries()
    {
        var teacher = new[] { 3.0, 1.0, 0.5, -2.0, -4.0 };
        Assert.Equal(0.0, TransformQuantizationHelper.KlTop(teacher, (double[])teacher.Clone(), 3), 12);

        var student = new[] { 2.0, 1.5, 0.5, -2.0, -4.0 };
        Assert.True(TransformQuantizationHelper.KlTop(teacher, student, 3) > 0);

        // Changing logits outside the teacher's top-3 does not change KL-Top.
        var studentTail = new[] { 2.0, 1.5, 0.5, 10.0, 7.0 };
        Assert.Equal(
            TransformQuantizationHelper.KlTop(teacher, student, 3),
            TransformQuantizationHelper.KlTop(teacher, studentTail, 3), 12);
    }

    // ---------- OSTQuant ----------

    [Fact]
    public void OSTQuant_LearnedRotation_IsOrthogonal()
    {
        var config = new QuantizationConfiguration { Strategy = QuantizationStrategy.OSTQuant, TargetBitWidth = 4 };
        var quantizer = new OSTQuantQuantizer<double, Matrix<double>, Vector<double>>(config, numIterations: 15, blockSize: 32);
        var w = OutlierHeavyWeights(32, 32, 11);

        quantizer.QuantizeParameters(new Vector<double>(w), 4);

        var r = quantizer.LastLearnedRotation;
        Assert.NotNull(r);
        if (r is not null) AssertOrthogonal(r, 32, 1e-8);
    }

    [Fact]
    public void OSTQuant_ReducesReconstructionError_VersusPlainRtn_OnOutlierHeavyMatrix()
    {
        var config = new QuantizationConfiguration { Strategy = QuantizationStrategy.OSTQuant, TargetBitWidth = 4 };
        var quantizer = new OSTQuantQuantizer<double, Matrix<double>, Vector<double>>(config, numIterations: 20, blockSize: BlockSize);
        var w = OutlierHeavyWeights(64, BlockSize, 5);

        var reconstructed = quantizer.QuantizeParameters(new Vector<double>(w), 4);

        double ostError = SquaredError(reconstructed, w);
        double rtnError = PlainRtnError(w, BlockSize, 4);
        Assert.True(ostError < rtnError, $"OSTQuant error {ostError} should be below plain RTN error {rtnError}");
    }

    [Fact]
    public void OSTQuant_RejectsMismatchedStrategy()
    {
        var config = new QuantizationConfiguration { Strategy = QuantizationStrategy.SpinQuant };
        Assert.Throws<ArgumentException>(() => new OSTQuantQuantizer<double, Matrix<double>, Vector<double>>(config));
    }

    [Fact]
    public void LearnedTransform_IsReselected_WhenWeightsOfTheSameLengthChange()
    {
        var config = new QuantizationConfiguration { Strategy = QuantizationStrategy.FlatQuant, TargetBitWidth = 4 };
        var quantizer = new FlatQuantQuantizer<double, Matrix<double>, Vector<double>>(config, numIterations: 5, blockSize: BlockSize);
        var first = new Vector<double>(OutlierHeavyWeights(16, BlockSize, 21));
        var second = new Vector<double>(OutlierHeavyWeights(16, BlockSize, 22));

        quantizer.QuantizeParameters(first, 4);
        var selectedForFirst = quantizer.SelectedTransform;
        quantizer.QuantizeParameters(first, 4);
        Assert.Same(selectedForFirst, quantizer.SelectedTransform);

        // Same count, different values (e.g. after more training): the cached choice belongs to the old weights.
        quantizer.QuantizeParameters(second, 4);
        Assert.NotSame(selectedForFirst, quantizer.SelectedTransform);
    }

    [Fact]
    public void TransformQuantize_RowBatching_MatchesPerRowResults_AndErrorMatchesReconstruction()
    {
        // Enough rows to span several scratch batches: every row's result depends only on that row.
        const int n = 4;
        int rowCount = (1 << 20) / n * 2 + 3;
        var rng = new Random(31);
        var rows = new double[rowCount * n];
        for (int i = 0; i < rows.Length; i++) rows[i] = rng.NextDouble() * 2 - 1;
        var transform = BlockTransform.Identity(n);
        var grid = new[] { 1.0, 0.9, 0.8 };

        var all = TransformQuantizationHelper.TransformQuantize(rows, rowCount, n, transform, 4, grid, out _);
        foreach (int r in new[] { 0, (1 << 20) / n - 1, (1 << 20) / n, rowCount - 1 })
        {
            var single = new double[n];
            Array.Copy(rows, r * n, single, 0, n);
            var alone = TransformQuantizationHelper.TransformQuantize(single, 1, n, transform, 4, grid, out _);
            for (int j = 0; j < n; j++) Assert.Equal(alone[j], all[r * n + j], 15);
        }

        double expected = 0;
        for (int i = 0; i < rows.Length; i++) expected += (all[i] - rows[i]) * (all[i] - rows[i]);
        double error = TransformQuantizationHelper.TransformQuantizeError(rows, rowCount, n, transform, 4, grid);
        Assert.Equal(expected, error, 6);
    }

    // ---------- FlatQuant ----------

    [Fact]
    public void FlatQuant_KroneckerTransform_IsInvertible_AndReducesErrorVersusPlainRtn()
    {
        var config = new QuantizationConfiguration { Strategy = QuantizationStrategy.FlatQuant, TargetBitWidth = 4 };
        var quantizer = new FlatQuantQuantizer<double, Matrix<double>, Vector<double>>(config, numIterations: 20, blockSize: BlockSize);
        var w = OutlierHeavyWeights(64, BlockSize, 9);

        var reconstructed = quantizer.QuantizeParameters(new Vector<double>(w), 4);

        var transform = quantizer.SelectedTransform;
        Assert.NotNull(transform);
        if (transform is not null)
        {
            Assert.Equal(BlockSize, transform.Size);
            AssertIdentityProduct(transform.ForwardFlat, transform.InverseFlat, BlockSize, 1e-8);
        }

        double flatError = SquaredError(reconstructed, w);
        double rtnError = PlainRtnError(w, BlockSize, 4);
        Assert.True(flatError < rtnError, $"FlatQuant error {flatError} should be below plain RTN error {rtnError}");
    }

    [Fact]
    public void FlatQuant_Kronecker_OfInverses_IsInverseOfKronecker()
    {
        var a = TransformQuantizationHelper.OrthonormalHadamardMatrix(4);
        var b = new[] { 2.0, 1.0, 0.5, 3.0 };
        var aInv = TransformQuantizationHelper.Invert(a, 4);
        var bInv = TransformQuantizationHelper.Invert(b, 2);
        Assert.NotNull(aInv);
        Assert.NotNull(bInv);
        if (aInv is null || bInv is null) return;

        var k = FlatQuantQuantizer<double, Matrix<double>, Vector<double>>.Kronecker(a, 4, b, 2);
        var kInv = FlatQuantQuantizer<double, Matrix<double>, Vector<double>>.Kronecker(aInv, 4, bInv, 2);
        AssertIdentityProduct(k, kInv, 8, 1e-10);
    }

    [Fact]
    public void Cayley_FlatAndGenericVersions_AgreeAndAreOrthogonal()
    {
        int n = 6;
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(19);
        var skew = new Matrix<double>(n, n);
        var flat = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double v = rng.NextDouble() - 0.5;
                skew[i, j] = v; skew[j, i] = -v;
                flat[i * n + j] = v; flat[j * n + i] = -v;
            }
        }

        var generic = TransformQuantizationHelper.CayleyToRotation(skew);
        var fast = TransformQuantizationHelper.Cayley(flat, n);
        Assert.NotNull(generic);
        Assert.NotNull(fast);
        if (generic is null || fast is null) return;
        AssertOrthogonal(fast, n, 1e-10);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                Assert.Equal(generic[i, j], fast[i * n + j], 10);
    }

    // ---------- QTIP trellis ----------

    [Fact]
    public void QtipTrellis_ViterbiEncodeDecode_RoundTripsExactly()
    {
        var quantizer = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>();
        var x = Gaussian(128, 21);

        var code = quantizer.Encode(x, 2);
        var decoded = quantizer.Decode(code);

        Assert.Equal(x.Length, decoded.Length);
        Assert.Equal(x.Length - 1, code.Symbols.Length);
        Assert.All(code.Symbols, s => Assert.InRange(s, 0, 3));
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(code.Reconstruction[i], decoded[i]);
        }
    }

    [Fact]
    public void QtipTrellis_Viterbi_IsNoWorseThanGreedyPath()
    {
        var quantizer = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>();
        var x = Gaussian(96, 4);
        int k = 2;
        int stateBits = QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>.StateBits(k);
        int mask = (1 << stateBits) - 1;

        var code = quantizer.Encode(x, k);
        double viterbiError = SquaredError(code.Reconstruction, x);

        // Greedy: best initial state, then best k-bit symbol at each step.
        int state = 0;
        double best = double.PositiveInfinity;
        for (int s = 0; s <= mask; s++)
        {
            double d = x[0] - QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>.OneMadCode(s);
            if (d * d < best) { best = d * d; state = s; }
        }
        double greedyError = best;
        for (int t = 1; t < x.Length; t++)
        {
            double stepBest = double.PositiveInfinity;
            int next = 0;
            for (int b = 0; b < (1 << k); b++)
            {
                int candidate = ((state << k) | b) & mask;
                double d = x[t] - QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>.OneMadCode(candidate);
                if (d * d < stepBest) { stepBest = d * d; next = candidate; }
            }
            greedyError += stepBest;
            state = next;
        }

        Assert.True(viterbiError <= greedyError + 1e-12, $"Viterbi {viterbiError} vs greedy {greedyError}");
    }

    [Fact]
    public void QtipTrellis_TwoBit_ReducesErrorVersusTwoBitRtn()
    {
        var quantizer = new QTIPTrellisQuantizer<double, Matrix<double>, Vector<double>>();
        var w = Gaussian(512, 13);

        var reconstructed = quantizer.QuantizeParameters(new Vector<double>(w), 2);

        double trellisError = SquaredError(reconstructed, w);
        double rtnError = PlainRtnError(w, 64, 2);
        Assert.True(trellisError < rtnError, $"QTIP error {trellisError} should be below 2-bit RTN error {rtnError}");
    }

    // ---------- QuEST ----------

    private static QuantizationConfiguration QatConfig(QATMethod method, double trust = 1.0, int interval = 1) => new()
    {
        Mode = QuantizationMode.Int8,
        TargetBitWidth = 4,
        UseQuantizationAwareTraining = true,
        QATMethod = method,
        QATWarmupEpochs = 0,
        QATTrustClipFactor = trust,
        PVTuningScaleStepInterval = interval
    };

    [Fact]
    public void QuEST_TrustEstimator_MasksGradientsOfClippedRotatedElements()
    {
        int n = 64;
        // Build weights whose Hadamard-rotated representation y has two large outliers.
        var y = Gaussian(n, 17);
        y[5] = 25.0;
        y[40] = -30.0;
        var w = (double[])y.Clone();
        TransformQuantizationHelper.OrthonormalHadamardBlocks(w, n); // H is self-inverse

        var hook = new QATTrainingHook<double>(QatConfig(QATMethod.QuEST, trust: 1.0));
        var weights = new Vector<double>(w);
        var quantized = hook.ApplyFakeQuantization(weights, "layer");

        // A generic gradient (nonzero at every rotated index, in particular the two outliers), so returning the
        // gradient unmasked fails the outlier assertions below.
        var grad = new Vector<double>(Gaussian(n, 99));
        var masked = hook.StraightThroughEstimator(grad, quantized, weights);

        var rotatedMasked = masked.ToArray();
        TransformQuantizationHelper.OrthonormalHadamardBlocks(rotatedMasked, n);
        var rotatedGrad = grad.ToArray();
        TransformQuantizationHelper.OrthonormalHadamardBlocks(rotatedGrad, n);
        Assert.True(Math.Abs(rotatedGrad[5]) > 1e-3 && Math.Abs(rotatedGrad[40]) > 1e-3);

        Assert.Equal(0.0, rotatedMasked[5], 10);
        Assert.Equal(0.0, rotatedMasked[40], 10);
        int kept = 0;
        for (int i = 0; i < n; i++)
        {
            if (i == 5 || i == 40) continue;
            Assert.Equal(rotatedGrad[i], rotatedMasked[i], 10);
            kept++;
        }
        Assert.Equal(n - 2, kept);
    }

    [Fact]
    public void QuEST_TrustEstimator_UsesForwardCodesWhenLengthIsNotABlockMultiple()
    {
        // Length 3 pads to one block of 4. Rotated padded weights are [1.5, 0.5, 0.5, -0.5]; at 2 bits with trust 0.5
        // only the first coefficient lies within the trust bound, so the rotated gradient [1.5, 0.5, 0.5, -0.5] keeps
        // only 1.5 and maps back to 0.75 per element. Rotating the truncated forward output instead would misplace
        // the mask (0.25 per element).
        var config = QatConfig(QATMethod.QuEST, trust: 0.5);
        config.TargetBitWidth = 2;
        config.GroupSize = 4;
        var hook = new QATTrainingHook<double>(config);
        var weights = new Vector<double>(new[] { 1.0, 1.0, 1.0 });
        var quantized = hook.ApplyFakeQuantization(weights, "layer");

        var masked = hook.StraightThroughEstimator(new Vector<double>(new[] { 1.0, 1.0, 1.0 }), quantized, weights);

        Assert.Equal(3, masked.Length);
        for (int i = 0; i < 3; i++) Assert.Equal(0.75, masked[i], 10);
    }

    [Fact]
    public void QuEST_LargeTrustFactor_KeepsAllGradients_AndStandardMethodIsPlainSte()
    {
        int n = 64;
        var y = Gaussian(n, 17);
        y[5] = 25.0;
        var w = (double[])y.Clone();
        TransformQuantizationHelper.OrthonormalHadamardBlocks(w, n);
        var weights = new Vector<double>(w);
        var grad = new Vector<double>(Gaussian(n, 2));

        var trusting = new QATTrainingHook<double>(QatConfig(QATMethod.QuEST, trust: 1e6));
        var q = trusting.ApplyFakeQuantization(weights, "layer");
        var g = trusting.StraightThroughEstimator(grad, q, weights);
        for (int i = 0; i < n; i++) Assert.Equal(grad[i], g[i], 10);

        var standard = new QATTrainingHook<double>(QatConfig(QATMethod.Standard));
        var qs = standard.ApplyFakeQuantization(weights, "layer");
        Assert.Same(grad, standard.StraightThroughEstimator(grad, qs, weights));
    }

    [Fact]
    public void QuEST_GaussianOptimalClip_IsLocalMinimum_AndGrowsWithBitWidth()
    {
        double previous = 0;
        foreach (int bits in new[] { 2, 3, 4, 8 })
        {
            double alpha = QATTrainingHook<double>.GaussianOptimalClip(bits);
            double qMax = (1 << (bits - 1)) - 1;
            double atOptimum = QATTrainingHook<double>.GaussianQuantizationMse(alpha, qMax);
            Assert.True(atOptimum <= QATTrainingHook<double>.GaussianQuantizationMse(alpha * 0.9, qMax) + 1e-12);
            Assert.True(atOptimum <= QATTrainingHook<double>.GaussianQuantizationMse(alpha * 1.1, qMax) + 1e-12);
            Assert.True(alpha > previous, $"alpha({bits}) = {alpha} should exceed {previous}");
            previous = alpha;
        }
    }

    // ---------- PV-Tuning ----------

    [Fact]
    public void PVTuning_CodesAndScaleOnlyUpdateEveryInterval()
    {
        var hook = new QATTrainingHook<double>(QatConfig(QATMethod.PVTuning, interval: 3));
        var w0 = Gaussian(32, 1);
        Vector<double> Scaled(double f) => new(w0.Select(v => v * f).ToArray());

        var out0 = hook.ApplyFakeQuantization(Scaled(1.0), "layer"); // step 0: V/P update
        var out1 = hook.ApplyFakeQuantization(Scaled(1.7), "layer"); // step 1: frozen
        var out2 = hook.ApplyFakeQuantization(Scaled(2.3), "layer"); // step 2: frozen
        var out3 = hook.ApplyFakeQuantization(Scaled(3.1), "layer"); // step 3: V/P update

        for (int i = 0; i < 32; i++)
        {
            Assert.Equal(out0[i], out1[i]);
            Assert.Equal(out0[i], out2[i]);
        }

        // After the update the output tracks the new weights.
        double errFrozen = SquaredError(out0, Scaled(3.1).ToArray());
        double errUpdated = SquaredError(out3, Scaled(3.1).ToArray());
        Assert.True(errUpdated < errFrozen);

        var state = hook.GetLayerState("layer");
        Assert.NotNull(state);
        Assert.Equal(2, state?.SamplesObserved);
    }

    [Fact]
    public void PVTuning_IntervalOne_UpdatesEveryStep_AndScaleIsLeastSquaresForCodes()
    {
        var hook = new QATTrainingHook<double>(QatConfig(QATMethod.PVTuning, interval: 1));
        var w0 = Gaussian(32, 1);
        var out0 = hook.ApplyFakeQuantization(new Vector<double>(w0), "layer");
        var w1 = w0.Select(v => v * 1.7).ToArray();
        var out1 = hook.ApplyFakeQuantization(new Vector<double>(w1), "layer");
        Assert.Contains(Enumerable.Range(0, 32), i => out0[i] != out1[i]);

        // P-step optimality: perturbing the scale cannot reduce ||w - s q||.
        var state = hook.GetLayerState("layer");
        Assert.NotNull(state);
        double s = state?.Scale ?? 1.0;
        var codes = out1.ToArray().Select(v => Math.Round(v / s)).ToArray();
        double Err(double scale) => w1.Select((v, i) => (v - scale * codes[i]) * (v - scale * codes[i])).Sum();
        Assert.True(Err(s) <= Err(s * 1.01) + 1e-15);
        Assert.True(Err(s) <= Err(s * 0.99) + 1e-15);
    }

    // ---------- config ----------

    [Fact]
    public void QuantizationConfiguration_NewProperties_HaveDefaults_AndValidate()
    {
        var config = new QuantizationConfiguration();
        Assert.Equal(1.0, config.QATTrustClipFactor);
        Assert.Equal(100, config.QATTopKLogitCount);
        Assert.Equal(1, config.PVTuningScaleStepInterval);

        Assert.Throws<ArgumentOutOfRangeException>(() => config.QATTrustClipFactor = 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.QATTrustClipFactor = -1);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.QATTrustClipFactor = double.NaN);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.QATTrustClipFactor = double.PositiveInfinity);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.QATTopKLogitCount = 0);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.PVTuningScaleStepInterval = 0);

        config.QATTrustClipFactor = 1.5;
        config.QATTopKLogitCount = 7;
        config.PVTuningScaleStepInterval = 4;
        Assert.Equal(1.5, config.QATTrustClipFactor);
        Assert.Equal(7, config.QATTopKLogitCount);
        Assert.Equal(4, config.PVTuningScaleStepInterval);
    }
}
