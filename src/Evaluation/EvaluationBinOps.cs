using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Evaluation;

/// <summary>Uniform calibration bins with double reductions and bounded sample workspaces.</summary>
internal static class EvaluationBinOps
{
    internal const int SampleBlockSize = 65_536;

    internal static (Tensor<double> Counts, Tensor<double> MeanScores, Tensor<double> MeanLabels) Averages(
        Tensor<double> scores, Tensor<double> labels, int numBins)
    {
        var engine = AiDotNetEngine.Current;
        if (engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && numBins > 0
            && scores is not SparseTensor<double> && scores.IsContiguous && !scores.HasPendingGpuData
            && labels is not SparseTensor<double> && labels.IsContiguous && !labels.HasPendingGpuData
            && scores.Rank == 1 && labels.Rank == 1
            && scores.Length == labels.Length)
        {
            int countTotal = scores.Length;
            var directCounts = new double[numBins];
            var directMeanScores = new double[numBins];
            var directMeanLabels = new double[numBins];

            if (countTotal > 0)
            {
                ref double sRef = ref MemoryMarshal.GetReference(scores.AsSpan());
                ref double lRef = ref MemoryMarshal.GetReference(labels.AsSpan());
                int lastBin = numBins - 1;

                for (int i = 0; i < countTotal; i++)
                {
                    double s = Unsafe.Add(ref sRef, i);
                    // Reject NaN and out-of-range values with a single branch-friendly comparison.
                    if (!(s >= 0.0 && s <= 1.0))
                    {
                        continue;
                    }

                    int bin = (int)(s * numBins);
                    if (bin > lastBin)
                    {
                        bin = lastBin;
                    }

                    // Match exact (double)bin / numBins and (double)(bin + 1) / numBins boundaries under FP rounding.
                    while (bin > 0 && s < (double)bin / numBins)
                    {
                        bin--;
                    }

                    while (bin < lastBin && s >= (double)(bin + 1) / numBins)
                    {
                        bin++;
                    }

                    directCounts[bin] += 1.0;
                    directMeanScores[bin] += s;
                    directMeanLabels[bin] += Unsafe.Add(ref lRef, i);
                }

                for (int b = 0; b < numBins; b++)
                {
                    double c = directCounts[b];
                    if (c > 0.0)
                    {
                        directMeanScores[b] /= c;
                        directMeanLabels[b] /= c;
                    }
                }
            }

            var outShape = new[] { numBins };
            return (new Tensor<double>(directCounts, outShape),
                new Tensor<double>(directMeanScores, outShape),
                new Tensor<double>(directMeanLabels, outShape));
        }

        using var noGrad = new NoGradScope<double>();
        int n = scores.Length;
        var counts = new double[numBins];
        var meanScores = new double[numBins];
        var meanLabels = new double[numBins];
        for (int bin = 0; bin < numBins; bin++)
        {
            double lower = (double)bin / numBins;
            double upper = (double)(bin + 1) / numBins;
            int count = 0;
            double scoreSum = 0, labelSum = 0;
            for (int start = 0; start < n; start += SampleBlockSize)
            {
                int length = Math.Min(SampleBlockSize, n - start);
                var sample = engine.TensorNarrow(scores, 0, start, length);
                var targets = engine.TensorNarrow(labels, 0, start, length);
                var belowUpper = bin == numBins - 1
                    ? engine.TensorLessEqual(sample, engine.TensorFullLike(sample, upper))
                    : engine.TensorLessThan(sample, upper);
                var mask = engine.TensorMultiply(engine.TensorGreaterEqual(sample, engine.TensorFullLike(sample, lower)), belowUpper);
                count += engine.TensorCountNonzero(mask);
                var zero = engine.TensorZerosLike(sample);
                scoreSum += engine.TensorSum(engine.TensorWhere(mask, sample, zero));
                labelSum += engine.TensorSum(engine.TensorWhere(mask, targets, zero));
            }
            counts[bin] = count;
            if (count > 0)
            {
                meanScores[bin] = scoreSum / count;
                meanLabels[bin] = labelSum / count;
            }
        }
        return (new Tensor<double>(counts, new[] { numBins }),
            new Tensor<double>(meanScores, new[] { numBins }), new Tensor<double>(meanLabels, new[] { numBins }));
    }
}
