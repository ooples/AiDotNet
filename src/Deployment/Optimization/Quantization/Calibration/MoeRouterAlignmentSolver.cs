using System;
using AiDotNet.Validation;

namespace AiDotNet.Deployment.Optimization.Quantization.Calibration;

/// <summary>
/// Result of closed-form ridge regression and golden-section temperature alignment for quantized Mixture-of-Experts (MoE) router logits.
/// </summary>
public sealed class MoeRouterAlignmentResult
{
    /// <summary>
    /// Initializes a new instance of <see cref="MoeRouterAlignmentResult"/>.
    /// </summary>
    public MoeRouterAlignmentResult(
        int numTokens,
        int numExperts,
        int topK,
        double lambda,
        double optimalTemperature,
        double frobErrorBefore,
        double frobErrorAfter,
        double topKJaccardBefore,
        double topKJaccardAfter,
        double top1FlipRateBefore,
        double top1FlipRateAfter,
        double routingL1Before,
        double routingL1After,
        double routerKlBefore,
        double routerKlAfter,
        double[,] matrixA,
        double[] biasB)
    {
        Guard.NotNull(matrixA);
        Guard.NotNull(biasB);

        NumTokens = numTokens;
        NumExperts = numExperts;
        TopK = topK;
        Lambda = lambda;
        OptimalTemperature = optimalTemperature;
        FrobErrorBefore = frobErrorBefore;
        FrobErrorAfter = frobErrorAfter;
        TopKJaccardBefore = topKJaccardBefore;
        TopKJaccardAfter = topKJaccardAfter;
        Top1FlipRateBefore = top1FlipRateBefore;
        Top1FlipRateAfter = top1FlipRateAfter;
        RoutingL1Before = routingL1Before;
        RoutingL1After = routingL1After;
        RouterKlBefore = routerKlBefore;
        RouterKlAfter = routerKlAfter;
        MatrixA = matrixA;
        BiasB = biasB;
    }

    /// <summary>Gets the number of calibration tokens.</summary>
    public int NumTokens { get; }

    /// <summary>Gets the number of experts.</summary>
    public int NumExperts { get; }

    /// <summary>Gets the Top-K routing cardinality.</summary>
    public int TopK { get; }

    /// <summary>Gets the ridge regularization parameter <c>lambda</c>.</summary>
    public double Lambda { get; }

    /// <summary>Gets the optimal calibrated softmax temperature <c>tau*</c>.</summary>
    public double OptimalTemperature { get; }

    /// <summary>Gets the Frobenius norm error before alignment.</summary>
    public double FrobErrorBefore { get; }

    /// <summary>Gets the Frobenius norm error after affine alignment.</summary>
    public double FrobErrorAfter { get; }

    /// <summary>Gets the mean Top-K Jaccard overlap before alignment.</summary>
    public double TopKJaccardBefore { get; }

    /// <summary>Gets the mean Top-K Jaccard overlap after alignment.</summary>
    public double TopKJaccardAfter { get; }

    /// <summary>Gets the Top-1 expert flip rate before alignment.</summary>
    public double Top1FlipRateBefore { get; }

    /// <summary>Gets the Top-1 expert flip rate after alignment.</summary>
    public double Top1FlipRateAfter { get; }

    /// <summary>Gets the mean L1 routing weight drift before alignment.</summary>
    public double RoutingL1Before { get; }

    /// <summary>Gets the mean L1 routing weight drift after alignment.</summary>
    public double RoutingL1After { get; }

    /// <summary>Gets the mean router softmax KL divergence before alignment.</summary>
    public double RouterKlBefore { get; }

    /// <summary>Gets the mean router softmax KL divergence after alignment and temperature calibration.</summary>
    public double RouterKlAfter { get; }

    /// <summary>Gets the fitted <c>[E, E]</c> affine alignment matrix <c>A</c>.</summary>
    public double[,] MatrixA { get; }

    /// <summary>Gets the fitted <c>[E]</c> bias vector <c>b</c>.</summary>
    public double[] BiasB { get; }
}

/// <summary>
/// Closed-form FP64 Cholesky ridge-regression and golden-section temperature calibration solver for aligning
/// quantized Mixture-of-Experts (MoE) router logits to full-precision reference router logits.
/// </summary>
/// <remarks>
/// <para>
/// Solves the strictly convex objective
/// <c>min_{A, b} ||R_q A + 1 b^T - R_ref||_F^2 + lambda ||A - I||_F^2</c>
/// in exact FP64 via centered normal equations <c>(R_c^T R_c + lambda I) A = R_c^T Y_c + lambda I</c> and
/// <c>b = mu_Y - A^T mu_R</c>, followed by 1D golden-section temperature calibration minimizing
/// <c>KL(softmax(R_ref) || softmax((R_q A + 1 b^T) / tau))</c>.
/// </para>
/// </remarks>
public static class MoeRouterAlignmentSolver
{
    /// <summary>
    /// Fits the closed-form affine alignment <c>(A, b)</c> and optimal temperature <c>tau*</c> mapping
    /// quantized router logits <paramref name="rQuant"/> to reference logits <paramref name="rRef"/>.
    /// </summary>
    /// <param name="rQuant">Quantized router logits of shape <c>[T, E]</c>.</param>
    /// <param name="rRef">Reference full-precision router logits of shape <c>[T, E]</c>.</param>
    /// <param name="topK">Number of active experts per token.</param>
    /// <param name="lambda">Positive ridge regularization strength toward the identity matrix (default: 1e-2).</param>
    /// <returns>The fitted alignment parameters and before/after routing fidelity metrics.</returns>
    public static MoeRouterAlignmentResult FitAlignment(
        double[,] rQuant,
        double[,] rRef,
        int topK,
        double lambda = 1e-2)
    {
        Guard.NotNull(rQuant);
        Guard.NotNull(rRef);

        int tCount = rQuant.GetLength(0);
        int experts = rQuant.GetLength(1);
        if (rRef.GetLength(0) != tCount || rRef.GetLength(1) != experts)
        {
            throw new ArgumentException("rQuant and rRef must have identical dimensions [T, E].");
        }
        if (tCount == 0 || experts == 0)
        {
            throw new ArgumentException("Router logit matrices must be non-empty.");
        }
        if (topK < 1 || topK > experts)
        {
            throw new ArgumentOutOfRangeException(nameof(topK), topK, $"topK must be between 1 and {experts}.");
        }
        if (double.IsNaN(lambda) || double.IsInfinity(lambda) || lambda <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(lambda), lambda, "lambda must be positive and finite.");
        }

        // 1. Compute column means mu_R and mu_Y.
        var muR = new double[experts];
        var muY = new double[experts];
        for (int t = 0; t < tCount; t++)
        {
            for (int e = 0; e < experts; e++)
            {
                muR[e] += rQuant[t, e];
                muY[e] += rRef[t, e];
            }
        }

        double invT = 1.0 / tCount;
        for (int e = 0; e < experts; e++)
        {
            muR[e] *= invT;
            muY[e] *= invT;
        }

        // 2. Assemble G = R_c^T R_c + lambda * I and RHS = R_c^T Y_c + lambda * I.
        var gram = new double[experts, experts];
        var rhs = new double[experts, experts];
        for (int t = 0; t < tCount; t++)
        {
            for (int i = 0; i < experts; i++)
            {
                double ri = rQuant[t, i] - muR[i];
                for (int j = 0; j < experts; j++)
                {
                    gram[i, j] += ri * (rQuant[t, j] - muR[j]);
                    rhs[i, j] += ri * (rRef[t, j] - muY[j]);
                }
            }
        }

        for (int i = 0; i < experts; i++)
        {
            gram[i, i] += lambda;
            rhs[i, i] += lambda;
        }

        // 3. Solve G * A = RHS via exact FP64 Cholesky (G is strictly SPD for lambda > 0).
        var matrixA = SolveSpdCholesky(gram, rhs);

        // 4. Recover exact bias b = mu_Y - A^T mu_R.
        var biasB = new double[experts];
        for (int j = 0; j < experts; j++)
        {
            double s = 0.0;
            for (int i = 0; i < experts; i++)
            {
                s += muR[i] * matrixA[i, j];
            }
            biasB[j] = muY[j] - s;
        }

        // 5. Compute aligned logits R_aligned = R_q A + 1 b^T and Frobenius errors.
        var rAligned = new double[tCount, experts];
        double frobBeforeSq = 0.0;
        double frobAfterSq = 0.0;
        for (int t = 0; t < tCount; t++)
        {
            for (int j = 0; j < experts; j++)
            {
                double val = biasB[j];
                for (int i = 0; i < experts; i++)
                {
                    val += rQuant[t, i] * matrixA[i, j];
                }
                rAligned[t, j] = val;
                double d0 = rQuant[t, j] - rRef[t, j];
                double d1 = val - rRef[t, j];
                frobBeforeSq += d0 * d0;
                frobAfterSq += d1 * d1;
            }
        }

        // 6. 1D golden-section temperature calibration tau* in [0.25, 4.0].
        double tauStar = OptimizeTemperatureGoldenSection(rRef, rAligned, 0.25, 4.0, 60);

        var rCalib = new double[tCount, experts];
        double invTau = 1.0 / tauStar;
        for (int t = 0; t < tCount; t++)
        {
            for (int j = 0; j < experts; j++)
            {
                rCalib[t, j] = rAligned[t, j] * invTau;
            }
        }

        var (jacBefore, flipBefore, l1Before, klBefore) = EvaluateRouterMetrics(rRef, rQuant, topK);
        var (jacAfter, flipAfter, l1After, klAfter) = EvaluateRouterMetrics(rRef, rCalib, topK);

        return new MoeRouterAlignmentResult(
            tCount, experts, topK, lambda, tauStar,
            Math.Sqrt(frobBeforeSq),
            Math.Sqrt(frobAfterSq),
            jacBefore, jacAfter,
            flipBefore, flipAfter,
            l1Before, l1After,
            klBefore, klAfter,
            matrixA, biasB);
    }

    private static double[,] SolveSpdCholesky(double[,] gram, double[,] rhs)
    {
        int n = gram.GetLength(0);
        int m = rhs.GetLength(1);
        var lower = new double[n, n];

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = gram[i, j];
                for (int k = 0; k < j; k++)
                {
                    sum -= lower[i, k] * lower[j, k];
                }

                if (i == j)
                {
                    if (sum <= 0.0)
                    {
                        throw new InvalidOperationException($"Normal matrix is not SPD at pivot {i}: {sum}");
                    }
                    lower[i, j] = Math.Sqrt(sum);
                }
                else
                {
                    lower[i, j] = sum / lower[j, j];
                }
            }
        }

        var x = new double[n, m];
        var y = new double[n];
        for (int col = 0; col < m; col++)
        {
            for (int i = 0; i < n; i++)
            {
                double s = rhs[i, col];
                for (int k = 0; k < i; k++)
                {
                    s -= lower[i, k] * y[k];
                }
                y[i] = s / lower[i, i];
            }

            for (int i = n - 1; i >= 0; i--)
            {
                double s = y[i];
                for (int k = i + 1; k < n; k++)
                {
                    s -= lower[k, i] * x[k, col];
                }
                x[i, col] = s / lower[i, i];
            }
        }

        return x;
    }

    private static double OptimizeTemperatureGoldenSection(double[,] rRef, double[,] rAligned, double lo, double hi, int iters)
    {
        double phi = (Math.Sqrt(5.0) - 1.0) / 2.0;
        double c = hi - phi * (hi - lo);
        double d = lo + phi * (hi - lo);
        double fc = ComputeRouterKlScaled(rRef, rAligned, c);
        double fd = ComputeRouterKlScaled(rRef, rAligned, d);

        for (int i = 0; i < iters; i++)
        {
            if (fc < fd)
            {
                hi = d;
                d = c;
                fd = fc;
                c = hi - phi * (hi - lo);
                fc = ComputeRouterKlScaled(rRef, rAligned, c);
            }
            else
            {
                lo = c;
                c = d;
                fc = fd;
                d = lo + phi * (hi - lo);
                fd = ComputeRouterKlScaled(rRef, rAligned, d);
            }
        }

        return 0.5 * (lo + hi);
    }

    private static double ComputeRouterKlScaled(double[,] rRef, double[,] rCand, double tau)
    {
        int tCount = rRef.GetLength(0);
        int experts = rRef.GetLength(1);
        double invTau = 1.0 / tau;
        double sumKl = 0.0;

        for (int t = 0; t < tCount; t++)
        {
            double maxR = double.NegativeInfinity;
            double maxC = double.NegativeInfinity;
            for (int e = 0; e < experts; e++)
            {
                if (rRef[t, e] > maxR) maxR = rRef[t, e];
                double vc = rCand[t, e] * invTau;
                if (vc > maxC) maxC = vc;
            }

            double sumR = 0.0;
            double sumC = 0.0;
            for (int e = 0; e < experts; e++)
            {
                sumR += Math.Exp(rRef[t, e] - maxR);
                sumC += Math.Exp(rCand[t, e] * invTau - maxC);
            }

            double logZR = maxR + Math.Log(sumR);
            double logZC = maxC + Math.Log(sumC);
            double kl = 0.0;
            for (int e = 0; e < experts; e++)
            {
                double lpR = rRef[t, e] - logZR;
                double lpC = rCand[t, e] * invTau - logZC;
                kl += Math.Exp(lpR) * (lpR - lpC);
            }
            sumKl += Math.Max(0.0, kl);
        }

        return sumKl / Math.Max(1, tCount);
    }

    private static (double Jaccard, double Top1Flip, double L1Drift, double Kl) EvaluateRouterMetrics(
        double[,] rRef,
        double[,] rCand,
        int topK)
    {
        int tCount = rRef.GetLength(0);
        int experts = rRef.GetLength(1);
        var idxArr = new int[experts];
        var probsR = new double[experts];
        var probsC = new double[experts];
        var refTopIdx = new int[topK];
        var refTopW = new double[topK];
        var candTopIdx = new int[topK];
        var candTopW = new double[topK];
        var denseDiff = new double[experts];

        double sumJaccard = 0.0;
        int top1Flips = 0;
        double sumL1 = 0.0;

        for (int t = 0; t < tCount; t++)
        {
            SoftmaxRow(rRef, t, probsR);
            SoftmaxRow(rCand, t, probsC);

            ExtractTopK(probsR, idxArr, topK, refTopIdx, refTopW);
            ExtractTopK(probsC, idxArr, topK, candTopIdx, candTopW);

            if (refTopIdx[0] != candTopIdx[0])
            {
                top1Flips++;
            }

            int intersection = 0;
            for (int i = 0; i < topK; i++)
            {
                int rIdx = refTopIdx[i];
                for (int j = 0; j < topK; j++)
                {
                    if (candTopIdx[j] == rIdx)
                    {
                        intersection++;
                        break;
                    }
                }
            }
            int union = 2 * topK - intersection;
            sumJaccard += union > 0 ? (double)intersection / union : 1.0;

            Array.Clear(denseDiff, 0, experts);
            for (int i = 0; i < topK; i++)
            {
                denseDiff[refTopIdx[i]] += refTopW[i];
                denseDiff[candTopIdx[i]] -= candTopW[i];
            }

            double l1 = 0.0;
            for (int e = 0; e < experts; e++)
            {
                l1 += Math.Abs(denseDiff[e]);
            }
            sumL1 += l1;
        }

        double invT = 1.0 / Math.Max(1, tCount);
        double kl = ComputeRouterKlScaled(rRef, rCand, 1.0);
        return (sumJaccard * invT, top1Flips * invT, sumL1 * invT, kl);
    }

    private static void SoftmaxRow(double[,] mat, int row, double[] dst)
    {
        int experts = mat.GetLength(1);
        double maxV = double.NegativeInfinity;
        for (int e = 0; e < experts; e++)
        {
            if (mat[row, e] > maxV) maxV = mat[row, e];
        }
        double s = 0.0;
        for (int e = 0; e < experts; e++)
        {
            dst[e] = Math.Exp(mat[row, e] - maxV);
            s += dst[e];
        }
        double inv = 1.0 / Math.Max(s, 1e-30);
        for (int e = 0; e < experts; e++)
        {
            dst[e] *= inv;
        }
    }

    private static void ExtractTopK(double[] probs, int[] idxArr, int topK, int[] outIdx, double[] outW)
    {
        int experts = probs.Length;
        for (int e = 0; e < experts; e++) idxArr[e] = e;
        Array.Sort(idxArr, (a, b) => probs[b].CompareTo(probs[a]));
        double sumK = 0.0;
        for (int k = 0; k < topK; k++) sumK += probs[idxArr[k]];
        double inv = 1.0 / Math.Max(sumK, 1e-30);
        for (int k = 0; k < topK; k++)
        {
            outIdx[k] = idxArr[k];
            outW[k] = probs[idxArr[k]] * inv;
        }
    }
}
