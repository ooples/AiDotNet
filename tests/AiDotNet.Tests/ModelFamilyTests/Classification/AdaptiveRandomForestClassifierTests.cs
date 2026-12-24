using System.Collections;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Online;
using AiDotNet.DriftDetection;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class AdaptiveRandomForestClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "river.forest.ARFClassifier(n_models=10, lambda_value=6, grace_period=200, delta=1e-07, tau=0.05, max_depth=20)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AdaptiveRandomForestClassifier<double>();

    [Fact]
    public void Train_TreesFindTheTwoFeaturesThatMatterAmongSixteen()
    {
        // The signs of two of 16 features give the class. Each tree used to see 4 features of its own only, so most trees
        // could not learn it. A Python copy of the forest had 0.41 to 0.81 of the held-out rows right on eight such data
        // sets before and 0.95 to 0.97 now; scikit-learn's RandomForestClassifier with 10 trees had at least 0.98.
        const int trainRows = 400, testRows = 200, features = 16;
        var random = new Random(5);
        var x = new Matrix<double>(trainRows, features);
        var y = new Vector<double>(trainRows);
        var held = new Matrix<double>(testRows, features);
        var expected = new double[testRows];
        for (int i = 0; i < trainRows + testRows; i++)
        {
            var row = new double[features];
            for (int j = 0; j < features; j++)
            {
                row[j] = Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
            }

            double label = (row[0] > 0 ? 1 : 0) + (row[1] > 0 ? 2 : 0);
            for (int j = 0; j < features; j++)
            {
                if (i < trainRows) x[i, j] = row[j];
                else held[i - trainRows, j] = row[j];
            }

            if (i < trainRows) y[i] = label;
            else expected[i - trainRows] = label;
        }

        var forest = new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { Seed = 3 });
        forest.Train(x, y);

        var predicted = forest.Predict(held).ToArray();
        double right = predicted.Zip(expected, (p, e) => p == e ? 1.0 : 0.0).Average();
        Assert.True(right >= 0.9, $"{right:P1} of the held-out rows are right.");
    }

    [Fact]
    public void Clone_PreservesIndependentDriftDetectorStateAndContinuation()
    {
        var options = new AdaptiveRandomForestOptions<double>
        {
            NumTrees = 3,
            NumFeaturesPerTree = 2,
            LambdaPoisson = 1.0,
            GracePeriod = 4,
            WarningThreshold = 1.0,
            DriftThreshold = 1.5,
            Seed = 173,
        };
        var source = new AdaptiveRandomForestClassifier<double>(options);

        for (int index = 0; index < 64; index++)
        {
            var sample = CreateStreamingSample(index);
            source.PartialFit(sample, index % 2);
        }

        var clone = Assert.IsType<AdaptiveRandomForestClassifier<double>>(source.Clone());

        AssertDetectorStateIsEqualAndIndependent(source, clone);
        Assert.Equal(source.SamplesSeen, clone.SamplesSeen);
        Assert.Equal(source.AverageTreeAccuracy, clone.AverageTreeAccuracy, precision: 12);

        // Continue both streams after cloning. The flipped concept exercises detector history and the
        // copied Random state used by Poisson resampling/tree replacement; either shared state or a
        // fresh detector/RNG makes the two models diverge during this loop.
        for (int index = 64; index < 96; index++)
        {
            var sample = CreateStreamingSample(index);
            double flippedLabel = (index + 1) % 2;
            source.PartialFit(sample, flippedLabel);
            clone.PartialFit(new Vector<double>(sample.ToArray()), flippedLabel);

            Assert.Equal(source.SamplesSeen, clone.SamplesSeen);
            Assert.Equal(source.TreesInWarning, clone.TreesInWarning);
            Assert.Equal(source.AverageTreeAccuracy, clone.AverageTreeAccuracy, precision: 12);

            var probe = new Matrix<double>(1, sample.Length);
            for (int feature = 0; feature < sample.Length; feature++)
                probe[0, feature] = sample[feature];
            Assert.Equal(source.Predict(probe).ToArray(), clone.Predict(probe).ToArray());
        }

        AssertDetectorStateIsEqualAndIndependent(source, clone);
    }

    private static Vector<double> CreateStreamingSample(int index)
        => new(new[]
        {
            (double)(index % 7),
            (double)((index * 3) % 11),
            (double)((index * index) % 13),
            (double)(index % 2),
        });

    private static void AssertDetectorStateIsEqualAndIndependent(
        AdaptiveRandomForestClassifier<double> source,
        AdaptiveRandomForestClassifier<double> clone)
    {
        const BindingFlags Flags = BindingFlags.Instance | BindingFlags.NonPublic;
        FieldInfo ensembleField = (typeof(AdaptiveRandomForestClassifier<double>)
            .GetField("_ensemble", Flags) ?? throw new InvalidOperationException("typeof(AdaptiveRandomForestClassifier<double>) .GetField(\"_ensemble\", Flags) is null where it is required."));
        var sourceMembers = ((IEnumerable)(ensembleField.GetValue(source) ?? throw new InvalidOperationException("(IEnumerable)ensembleField.GetValue(source) is null where it is required."))).Cast<object>().ToArray();
        var cloneMembers = ((IEnumerable)(ensembleField.GetValue(clone) ?? throw new InvalidOperationException("(IEnumerable)ensembleField.GetValue(clone) is null where it is required."))).Cast<object>().ToArray();
        Assert.Equal(sourceMembers.Length, cloneMembers.Length);

        for (int memberIndex = 0; memberIndex < sourceMembers.Length; memberIndex++)
        {
            Type memberType = sourceMembers[memberIndex].GetType();
            foreach (string propertyName in new[] { "DriftDetector", "WarningDetector" })
            {
                PropertyInfo detectorProperty = (memberType.GetProperty(propertyName) ?? throw new InvalidOperationException("memberType.GetProperty(propertyName) is null where it is required."));
                var sourceDetector = Assert.IsType<DDMDriftDetector<double>>(
                    (detectorProperty ?? throw new InvalidOperationException("detectorProperty is null where it is required.")).GetValue(sourceMembers[memberIndex]));
                var cloneDetector = Assert.IsType<DDMDriftDetector<double>>(
                    detectorProperty.GetValue(cloneMembers[memberIndex]));
                Assert.NotSame(sourceDetector, cloneDetector);

                int comparedFields = 0;
                for (Type? detectorType = sourceDetector.GetType();
                     detectorType is not null && detectorType != typeof(object);
                     detectorType = detectorType.BaseType)
                {
                    foreach (FieldInfo field in detectorType.GetFields(
                                 Flags | BindingFlags.DeclaredOnly))
                    {
                        if (field.IsStatic || (!field.FieldType.IsPrimitive && !field.FieldType.IsEnum))
                            continue;
                        Assert.Equal(field.GetValue(sourceDetector), field.GetValue(cloneDetector));
                        comparedFields++;
                    }
                }

                Assert.True(comparedFields >= 10, "Expected to compare the complete numeric DDM state.");
            }
        }
    }
}
