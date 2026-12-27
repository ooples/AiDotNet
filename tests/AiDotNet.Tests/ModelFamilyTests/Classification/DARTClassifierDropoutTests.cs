using AiDotNet.Classification.Boosting;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// The dropout of <see cref="DARTClassifier{T}"/> is that of the DART paper (Rashmi and Gilad-Bachrach 2015, Algorithm 1):
/// each earlier tree is dropped independently, at least one in every round, without shrinkage.
/// </summary>
public class DARTClassifierDropoutTests
{
    [Fact]
    public void Defaults_AreThePapers()
    {
        var options = new DARTClassifierOptions<double>();
        Assert.Equal(1.0, options.LearningRate);
        Assert.Equal(DARTDropoutType.Binomial, options.DropoutType);
        Assert.True(options.OneDrop);
        Assert.Equal(0.0, options.SkipDropRate);
        Assert.Equal(DARTNormalizationType.Tree, options.NormalizationType);
    }

    [Fact]
    public void OneDrop_And_DropoutType_ChangeTheModel()
    {
        double[] standard = Answers(new DARTClassifierOptions<double>());
        Assert.Equal(standard, Answers(new DARTClassifierOptions<double>()));
        Assert.NotEqual(standard, Answers(new DARTClassifierOptions<double> { OneDrop = false }));
        Assert.NotEqual(standard, Answers(new DARTClassifierOptions<double> { DropoutType = DARTDropoutType.Uniform }));
        Assert.NotEqual(standard, Answers(new DARTClassifierOptions<double> { DropoutType = DARTDropoutType.Weighted }));
    }

    [Fact]
    public void OneDrop_DropsNothing_WhenDropoutIsOffOrTheRoundSkipsIt()
    {
        double[] withoutDropout = Answers(new DARTClassifierOptions<double> { DropoutRate = 0, OneDrop = false });
        Assert.Equal(withoutDropout, Answers(new DARTClassifierOptions<double> { DropoutRate = 0 }));
        Assert.Equal(withoutDropout, Answers(new DARTClassifierOptions<double> { SkipDropRate = 1 }));
    }

    private static double[] Answers(DARTClassifierOptions<double> options)
    {
        options.NumberOfIterations = 20;
        options.Seed = 7;
        var x = new Matrix<double>(80, 2);
        var y = new Vector<double>(80);
        for (int i = 0; i < 80; i++)
        {
            x[i, 0] = Math.Sin(i * 1.7);
            x[i, 1] = Math.Cos(i * 2.9);
            y[i] = x[i, 0] + 0.5 * x[i, 1] + 0.6 * Math.Sin(i * 5.3) > 0 ? 1 : 0;
        }

        var model = new DARTClassifier<double>(options);
        model.Train(x, y);
        var probabilities = model.PredictProbabilities(x);
        return Enumerable.Range(0, 80).Select(i => probabilities[i, 1]).ToArray();
    }
}
