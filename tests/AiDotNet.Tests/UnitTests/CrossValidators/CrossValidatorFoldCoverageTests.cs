using System.Threading.Tasks;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.CrossValidators;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CrossValidators;

/// <summary>
/// Issue #2928: every k-fold scheme must test every row exactly once (scikit-learn KFold, StratifiedKFold and
/// TimeSeriesSplit guarantee this).
/// </summary>
public class CrossValidatorFoldCoverageTests
{
    private static List<(int[] Train, int[] Test)> Folds(object cv, Matrix<double> x, Vector<double> y)
    {
        var method = cv.GetType().GetMethod("CreateFolds", BindingFlags.NonPublic | BindingFlags.Instance)
            ?? throw new InvalidOperationException("CreateFolds not found");
        var folds = (System.Collections.IEnumerable?)method.Invoke(cv, new object[] { x, y })
            ?? throw new InvalidOperationException("CreateFolds returned null");
        var list = new List<(int[], int[])>();
        foreach (var fold in folds)
        {
            var tuple = (ValueTuple<int[], int[]>)fold;
            list.Add((tuple.Item1, tuple.Item2));
        }

        return list;
    }

    private static (Matrix<double> X, Vector<double> Y) Data(int n, Func<int, double>? label = null)
    {
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            y[i] = label?.Invoke(i) ?? i;
        }

        return (x, y);
    }

    private static void AssertEveryRowTestedOnce(List<(int[] Train, int[] Test)> folds, int n)
    {
        var tested = folds.SelectMany(f => f.Test).OrderBy(i => i).ToArray();
        Assert.Equal(Enumerable.Range(0, n).ToArray(), tested);
        foreach (var (train, test) in folds)
        {
            Assert.Empty(train.Intersect(test));
            Assert.Equal(n, train.Length + test.Length);
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(10, 3, new[] { 4, 3, 3 })]
    [InlineData(10, 4, new[] { 3, 3, 2, 2 })]
    [InlineData(3, 5, new[] { 1, 1, 1, 0, 0 })]
    public async Task KFold_TestsRemainderRows_SklearnFoldSizes(int n, int k, int[] expectedSizes)
    {
        await Task.Yield();
        var (x, y) = Data(n);
        var options = new CrossValidationOptions { NumberOfFolds = k, ShuffleData = false };
        foreach (object cv in new object[]
        {
            new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(options),
            new StandardCrossValidator<double, Matrix<double>, Vector<double>>(options)
        })
        {
            var folds = Folds(cv, x, y);
            Assert.Equal(expectedSizes, folds.Select(f => f.Test.Length).ToArray());
            AssertEveryRowTestedOnce(folds, n);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task KFold_Shuffled_StillTestsEveryRowOnce()
    {
        await Task.Yield();
        var (x, y) = Data(10);
        var cv = new KFoldCrossValidator<double, Matrix<double>, Vector<double>>(
            new CrossValidationOptions { NumberOfFolds = 3, ShuffleData = true, Seed = 1 });
        AssertEveryRowTestedOnce(Folds(cv, x, y), 10);
    }

    [Theory(Timeout = 60000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StratifiedKFold_SpreadsRemaindersAndSmallClasses(bool shuffle)
    {
        await Task.Yield();
        // n = 23, classes 14 / 6 / 3, k = 5: sklearn StratifiedKFold gives test sizes [5,5,5,4,4] and class 2 in 3 folds
        var (x, y) = Data(23, i => i < 14 ? 0 : i < 20 ? 1 : 2);
        var cv = new StratifiedKFoldCrossValidator<double, Matrix<double>, Vector<double>, double>(
            new CrossValidationOptions { NumberOfFolds = 5, ShuffleData = shuffle, Seed = 7 });
        var folds = Folds(cv, x, y);

        Assert.Equal(new[] { 5, 5, 5, 4, 4 }, folds.Select(f => f.Test.Length).ToArray());
        AssertEveryRowTestedOnce(folds, 23);
        Assert.Equal(3, folds.Count(f => f.Test.Any(i => i >= 20)));
        foreach (var (_, test) in folds)
        {
            int class0 = test.Count(i => i < 14);
            int class1 = test.Count(i => i >= 14 && i < 20);
            Assert.InRange(class0, 2, 3);
            Assert.InRange(class1, 1, 2);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TimeSeries_IncludesLastFoldThatFitsExactly()
    {
        await Task.Yield();
        // sklearn TimeSeriesSplit(n_splits=2, test_size=2) on 10 rows: test folds [6,7] and [8,9]
        var (x, y) = Data(10);
        var cv = new TimeSeriesCrossValidator<double, Matrix<double>, Vector<double>>(6, 2, 2, new CrossValidationOptions());
        var folds = Folds(cv, x, y);

        Assert.Equal(2, folds.Count);
        Assert.Equal(new[] { 6, 7 }, folds[0].Test);
        Assert.Equal(new[] { 8, 9 }, folds[1].Test);
        Assert.Equal(Enumerable.Range(0, 8).ToArray(), folds[1].Train);
    }

    [Fact(Timeout = 60000)]
    public async Task TimeSeries_NonPositiveStep_IsRejected()
    {
        await Task.Yield();
        // a step of 0 would never advance the training window, so fold enumeration would never end
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new TimeSeriesCrossValidator<double, Matrix<double>, Vector<double>>(8, 2, 0, new CrossValidationOptions()));
    }
}
