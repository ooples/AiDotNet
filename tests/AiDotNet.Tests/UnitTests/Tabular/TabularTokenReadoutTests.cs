using System;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Tabular;

/// <summary>
/// The feature-token tabular networks predict one output vector per row (issue #3022): FT-Transformer and SAINT read
/// their [CLS] token (Gorishniy et al. 2021; Somepalli et al. 2021), AutoInt concatenates the field outputs (Song et
/// al. 2019) and Mambular / TabDPT pool the token sequence, so a regression network over 6 features returns
/// [batch, 1], not [batch, 6, 1].
/// </summary>
public class TabularTokenReadoutTests
{
    private static NeuralNetworkArchitecture<double> Arch() => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
        inputSize: 6, outputSize: 1);

    private static Tensor<double> Rows()
    {
        var x = new Tensor<double>(new[] { 8, 6 });
        var rng = new Random(3);
        for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() * 2 - 1;
        return x;
    }

    [Fact]
    public void FTTransformer_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new FTTransformerNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void AutoInt_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new AutoIntNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void SAINT_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new SAINTNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void Mambular_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new MambularNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());

    [Fact]
    public void TabDPT_ReturnsOneOutputPerRow() => Assert.Equal(new[] { 8, 1 }, new TabDPTNetwork<double>(Arch()).Predict(Rows()).Shape.ToArray());
}
