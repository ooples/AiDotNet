using System;
using System.Linq;
using System.Reflection;
using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>Issue #3100: AnoGAN's discriminator step and its input scaling.</summary>
public class AnoGANIssue3100Tests
{
    private const double G = 0.7548776662466927;

    // torch: BCEWithLogits(D(real), 1) + BCEWithLogits(D(fake), 0), summed, one SGD step at 0.05 (DCGAN's step).
    private static readonly double[] DiscriminatorAfterOneStep =
    {
        0.34011527820046256, 0.5848293408214683, 0.5156139051107247, 0.1640917768811989,
        -0.2761445642084223, -0.5571142378487919, -0.5569396719846494, -0.22863270228021956,
        0.20924167382964562, 0.5363614936540979, 0.5858065659844024, 0.28782460689752043,
        -0.13310794639929868, -0.5008805850861248, -0.5927055602424859, -0.35176736165281836,
        0.059327794187776325, 0.4613230786276086, 0.5994277288682961, 0.4145169058106302,
        0.059400768398180676, 0.10400576361508415, 0.07775005933689913, 0.017481736450307428,
        -0.05392701418691699, 0.4296610777069902, 0.5990447322042131, 0.44297381943363195,
        0.046239989581272095, -0.3761660330923536, -0.5946877921081423, -0.48987139086791337,
        -0.11891312582202057, 0.3166493629593289, 0.5798929214752239, 0.5282212042475384,
        0.18959190164514894, -0.2520406442715768, -0.5567422159128438, -0.5588389070550985,
        -0.25717124182373213, 0.18414372743470814, 0.5254153878957795, 0.581234512827045,
        0.3213712128436354, -0.11291884213821528, -0.48592999911329676, -0.5949406080793027,
        -0.3807263763225851, 0.04044574694102216, 0.07499580532964707, 0.09574818455152778,
        0.06448160376146675, -0.0018171396046740326, -0.0695695526805062, 0.5042729851722754,
        0.5886568009686628, 0.3532297009364866, -0.07410330074917464, -0.4615524756838994,
        0.08251150508127873,
    };

    private static Tensor<double> Seq(int[] shape, double phase, double amp)
    {
        int n = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(shape, new Vector<double>(Enumerable.Range(0, n).Select(i => amp * Math.Sin(phase + G * i)).ToArray()));
    }

    [Fact]
    public void DiscriminatorStep_SumsBothRowsGradients_AtTheSameWeights()
    {
        var detector = new AnoGANDetector<double>(latentDim: 3, hiddenDim: 5);
        var weightsType = typeof(AnoGANDetector<double>).GetNestedType("Weights", BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("AnoGANDetector has no Weights type.");
        var w = Activator.CreateInstance(weightsType.IsGenericTypeDefinition ? weightsType.MakeGenericType(typeof(double)) : weightsType)
            ?? throw new InvalidOperationException("Could not create Weights.");
        string[] names = { "GenW1", "GenB1", "GenW2", "GenB2", "GenW3", "GenB3", "DiscW1", "DiscB1", "DiscW2", "DiscB2", "DiscW3", "DiscB3" };
        int[][] shapes = { new[] { 3, 5 }, new[] { 5 }, new[] { 5, 5 }, new[] { 5 }, new[] { 5, 4 }, new[] { 4 },
            new[] { 4, 5 }, new[] { 5 }, new[] { 5, 5 }, new[] { 5 }, new[] { 5, 1 }, new[] { 1 } };
        for (int k = 0; k < names.Length; k++)
            (w.GetType().GetField(names[k]) ?? throw new InvalidOperationException(names[k]))
                .SetValue(w, Seq(shapes[k], 0.1 * k, shapes[k].Length == 2 ? 0.6 : 0.1));

        var update = typeof(AnoGANDetector<double>).GetMethod("UpdateDiscriminator", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("AnoGANDetector has no UpdateDiscriminator.");
        update.Invoke(detector, new object[] { w, Seq(new[] { 1, 4 }, 1.0, 0.8), Seq(new[] { 1, 4 }, 2.0, 0.5), 0.05 });

        var after = names.Skip(6).SelectMany(name => ((Tensor<double>)(w.GetType().GetField(name)?.GetValue(w)
            ?? throw new InvalidOperationException(name))).ToArray()).ToArray();
        Assert.Equal(DiscriminatorAfterOneStep.Length, after.Length);
        for (int i = 0; i < after.Length; i++)
            Assert.True(Math.Abs(after[i] - DiscriminatorAfterOneStep[i]) < 1e-12, $"weight {i}: {after[i]} vs torch {DiscriminatorAfterOneStep[i]}");
    }

    [Fact]
    public void TrainingData_IsScaledIntoTheGeneratorsTanhRange()
    {
        var x = new Matrix<double>(40, 3);
        for (int r = 0; r < 40; r++)
            for (int c = 0; c < 3; c++) x[r, c] = Math.Sin(0.2 + G * (3 * r + c));
        var detector = new AnoGANDetector<double>(latentDim: 2, hiddenDim: 4, epochs: 1, inferenceSteps: 1, randomSeed: 3);
        detector.Fit(x);

        var center = (Vector<double>)(typeof(AnoGANDetector<double>).GetField("_dataMeans", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.GetValue(detector) ?? throw new InvalidOperationException("_dataMeans"));
        var scale = (Vector<double>)(typeof(AnoGANDetector<double>).GetField("_dataStds", BindingFlags.NonPublic | BindingFlags.Instance)
            ?.GetValue(detector) ?? throw new InvalidOperationException("_dataStds"));
        for (int c = 0; c < 3; c++)
        {
            var column = Enumerable.Range(0, 40).Select(r => (x[r, c] - center[c]) / scale[c]).ToArray();
            Assert.Equal(-1.0, column.Min(), 12);
            Assert.Equal(1.0, column.Max(), 12);
        }
    }
}
