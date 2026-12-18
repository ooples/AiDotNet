using System;
using System.Reflection;
using AiDotNet.TransferLearning.DomainAdaptation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ElementWiseSweep;

/// <summary>
/// CORAL's column means, centring and Frobenius norm now run as engine reductions and broadcasts. These compare them
/// with direct double computations, for float and double.
/// </summary>
public class TransferLearningEquivalenceTests
{
    private static readonly double[,] Data = { { 1.0, -2.0, 0.5 }, { 3.0, 0.25, -1.0 }, { -0.5, 6.0, 1.5 }, { 2.5, -1.25, 0.75 } };

    [Fact]
    public void CoralHelpers_Double_MatchReference() => AssertCoral<double>(v => v, 1e-12);

    [Fact]
    public void CoralHelpers_Float_MatchReference() => AssertCoral<float>(v => (float)v, 1e-5);

    private static object Invoke<T>(CORALDomainAdapter<T> adapter, string name, params object[] args)
    {
        var method = typeof(CORALDomainAdapter<T>).GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{name} not found");
        return method.Invoke(adapter, args) ?? throw new InvalidOperationException($"{name} returned null");
    }

    private static void AssertCoral<T>(Func<double, T> convert, double tolerance)
    {
        int rows = Data.GetLength(0), cols = Data.GetLength(1);
        var m = new Matrix<T>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) m[i, j] = convert(Data[i, j]);

        var adapter = new CORALDomainAdapter<T>();
        var mean = (Vector<T>)Invoke(adapter, "ComputeMean", m);
        var centered = (Matrix<T>)Invoke(adapter, "CenterData", m, mean);
        var restored = (Matrix<T>)Invoke(adapter, "DecenterData", centered, mean);
        double norm = Convert.ToDouble(Invoke(adapter, "ComputeFrobeniusNorm", m));

        double frob = 0;
        for (int j = 0; j < cols; j++)
        {
            double mu = 0;
            for (int i = 0; i < rows; i++) mu += Data[i, j];
            mu /= rows;
            Assert.Equal(mu, Convert.ToDouble(mean[j]), tolerance);
            for (int i = 0; i < rows; i++)
            {
                Assert.Equal(Data[i, j] - mu, Convert.ToDouble(centered[i, j]), tolerance);
                Assert.Equal(Data[i, j], Convert.ToDouble(restored[i, j]), tolerance);
                frob += Data[i, j] * Data[i, j];
            }
        }

        Assert.Equal(Math.Sqrt(frob), norm, tolerance * 10);
    }
}
