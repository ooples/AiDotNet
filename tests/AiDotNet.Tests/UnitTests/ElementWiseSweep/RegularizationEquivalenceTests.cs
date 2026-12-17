using System;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Regularization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// L1 and elastic-net soft thresholding now run as engine clamp/subtract/scale. These compare them with the scalar
/// formula sign(x)·max(|x| − t, 0)·s, for float and double.
/// </summary>
public class RegularizationEquivalenceTests
{
    private static readonly double[] Values = { 0.5, -0.05, 0.0, -1.2, 0.1, 0.3, -0.3, 2.0 };

    [Fact]
    public void SoftThreshold_Double_MatchesScalarFormula() => AssertRegularizers<double>(v => v, 1e-15);

    [Fact]
    public void SoftThreshold_Float_MatchesScalarFormula() => AssertRegularizers<float>(v => (float)v, 1e-6);

    private static double Soft(double x, double t, double scale)
        => Math.Sign(x) * Math.Max(Math.Abs(x) - t, 0.0) * scale;

    private static void AssertRegularizers<T>(Func<double, T> convert, double tolerance)
    {
        var options = new RegularizationOptions { Strength = 0.3, L1Ratio = 0.6 };
        var l1 = new L1Regularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Type = RegularizationType.L1, Strength = 0.3 });
        var elastic = new ElasticNetRegularization<T, Matrix<T>, Vector<T>>(new RegularizationOptions { Type = RegularizationType.ElasticNet, Strength = options.Strength, L1Ratio = options.L1Ratio });

        var vector = new Vector<T>(Array.ConvertAll(Values, v => convert(v)));
        var matrix = new Matrix<T>(2, 4);
        for (int i = 0; i < Values.Length; i++) matrix[i / 4, i % 4] = convert(Values[i]);

        double t = Convert.ToDouble(convert(0.3));
        double tElastic = Convert.ToDouble(convert(0.3)) * Convert.ToDouble(convert(0.6));
        double shrink = 1.0 - Convert.ToDouble(convert(0.3)) * Convert.ToDouble(convert(1 - 0.6));

        var l1Vector = l1.Regularize(vector);
        var l1Matrix = l1.Regularize(matrix);
        var elasticVector = elastic.Regularize(vector);
        var elasticMatrix = elastic.Regularize(matrix);
        for (int i = 0; i < Values.Length; i++)
        {
            double x = Convert.ToDouble(convert(Values[i]));
            Assert.Equal(Soft(x, t, 1.0), Convert.ToDouble(l1Vector[i]), tolerance);
            Assert.Equal(Soft(x, t, 1.0), Convert.ToDouble(l1Matrix[i / 4, i % 4]), tolerance);
            Assert.Equal(Soft(x, tElastic, shrink), Convert.ToDouble(elasticVector[i]), tolerance * 10);
            Assert.Equal(Soft(x, tElastic, shrink), Convert.ToDouble(elasticMatrix[i / 4, i % 4]), tolerance * 10);
        }
    }
}
