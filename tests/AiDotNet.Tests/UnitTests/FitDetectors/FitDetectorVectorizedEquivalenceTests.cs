using System;
using AiDotNet.FitDetectors;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Statistics;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.FitDetectors
{
    /// <summary>
    /// The fit detectors now bin, subtract and sum through span helpers and engine reductions. These tests
    /// compare a detector's confidence with the same quantity computed directly in double, for float and
    /// double. The engine sums pairwise, so the tolerance allows for a different summation order.
    /// </summary>
    public class FitDetectorVectorizedEquivalenceTests
    {
        private const int Samples = 257;

        [Fact]
        public void CalibratedProbability_Double_MatchesReference()
        {
            var (predicted, labels) = MakeData();
            double confidence = CalibratedConfidence<double>(predicted, labels, v => v);
            Assert.Equal(ReferenceConfidence(predicted, labels), confidence, 1e-12);
        }

        [Fact]
        public void CalibratedProbability_Float_MatchesReference()
        {
            var (predicted, labels) = MakeData();
            // Round the inputs to float first so the reference sees the values the detector sees.
            var predictedAsFloat = Array.ConvertAll(predicted, v => (double)(float)v);
            double confidence = CalibratedConfidence<float>(predictedAsFloat, labels, v => (float)v);
            Assert.Equal(ReferenceConfidence(predictedAsFloat, labels), confidence, 1e-5);
        }

        private static (double[] Predicted, double[] Labels) MakeData()
        {
            var rng = new Random(2490);
            var predicted = new double[Samples];
            var labels = new double[Samples];
            for (int i = 0; i < Samples; i++)
            {
                // Keep away from the bin edges, where float and double could bin a value differently.
                predicted[i] = Math.Floor(rng.NextDouble() * 10) / 10 + 0.01 + rng.NextDouble() * 0.08;
                labels[i] = rng.NextDouble() < predicted[i] ? 1.0 : 0.0;
            }

            return (predicted, labels);
        }

        private static double CalibratedConfidence<T>(double[] predicted, double[] labels, Func<double, T> convert)
        {
            var detector = new CalibratedProbabilityFitDetector<T, Tensor<T>, Tensor<T>>();
            var statsInputs = new ModelStatsInputs<T, Tensor<T>, Tensor<T>>
            {
                Actual = new Tensor<T>(Array.ConvertAll(labels, v => convert(v)), new[] { labels.Length }),
                Predicted = new Tensor<T>(Array.ConvertAll(predicted, v => convert(v)), new[] { predicted.Length })
            };
            var data = new ModelEvaluationData<T, Tensor<T>, Tensor<T>>
            {
                ModelStats = new ModelStats<T, Tensor<T>, Tensor<T>>(statsInputs)
            };

            var result = detector.DetectFit(data);
            return Convert.ToDouble(result.ConfidenceLevel);
        }

        // 10 bins of width 0.1: the expected value is the bin centre and the observed value the mean label,
        // both zero for an empty bin; confidence = 1 − RMS(expected − observed) / MaxCalibrationError (1.0).
        private static double ReferenceConfidence(double[] predicted, double[] labels)
        {
            const int bins = 10;
            double squared = 0.0;
            for (int b = 0; b < bins; b++)
            {
                double lower = b * 0.1, upper = (b + 1) * 0.1, sum = 0.0;
                int count = 0;
                for (int i = 0; i < predicted.Length; i++)
                {
                    if (predicted[i] >= lower && predicted[i] < upper)
                    {
                        sum += labels[i];
                        count++;
                    }
                }

                if (count > 0)
                {
                    double diff = (lower + upper) / 2 - sum / count;
                    squared += diff * diff;
                }
            }

            return 1.0 - Math.Sqrt(squared / bins);
        }

        [Fact]
        public void GaussianProcess_AddToDiagonal_UpdatesOnlyTheDiagonalInPlace()
        {
            var detector = new GaussianProcessFitDetector<double, Matrix<double>, Vector<double>>();
            var method = detector.GetType().GetMethod(
                "AddToDiagonal", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
            Assert.NotNull(method);

            var kernel = new Matrix<double>(3, 2);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 2; j++) kernel[i, j] = 10 * i + j;

            var result = method?.Invoke(detector, new object[] { kernel, 0.5 });

            Assert.Same(kernel, result);
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 2; j++)
                    Assert.Equal(10 * i + j + (i == j ? 0.5 : 0.0), kernel[i, j]);
        }
    }
}
