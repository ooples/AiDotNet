using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.CausalInference;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CausalInference;

/// <summary>
/// Pins the causal estimators against scikit-learn / DoWhy reference values on raw-scale covariates.
/// </summary>
/// <remarks>
/// <para>
/// The data are deterministic (no RNG) so the reference script reproduces them exactly:
/// age = 20 + (7i mod 41), income = (13i mod 17) / 4, treatment from a fixed hash of i and age, and
/// y = 2 + 0.05·age + 0.3·income + 1.5·t + 0.1·((29i mod 11) − 5), for i = 0..39.
/// </para>
/// <para>
/// References (scikit-learn 1.9.1): the propensity model is <c>LogisticRegression(C=1)</c> solved to
/// convergence (newton-cg, tol 1e-12), which is DoWhy's default propensity model; the meta-learner outcome
/// models are <c>Ridge(alpha = n·λ)</c> with λ = 0.01; matching follows DoWhy's
/// <c>PropensityScoreMatchingEstimator</c> (1 nearest neighbour with replacement, ATE = (ATT·n₁ + ATC·n₀)/n).
/// The old fixed-step gradient descent diverged on the age column and the old matching reported the ATT as the
/// ATE, so every test here fails on that code.
/// </para>
/// </remarks>
public class CausalEstimatorReferenceTests
{
    private const int N = 40;

    private static (Matrix<double> X, Vector<int> T, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(N, 2);
        var t = new Vector<int>(N);
        var y = new Vector<double>(N);
        for (int i = 0; i < N; i++)
        {
            int age = 20 + (i * 7 % 41);
            double income = (i * 13 % 17) / 4.0;
            int treated = (i * 37 + age) % 10 < 4 + (age > 40 ? 2 : 0) ? 1 : 0;
            x[i, 0] = age;
            x[i, 1] = income;
            t[i] = treated;
            y[i] = 2 + 0.05 * age + 0.3 * income + 1.5 * treated + 0.1 * ((i * 29 % 11) - 5);
        }

        return (x, t, y);
    }

    private static Vector<double> AsDouble(Vector<int> t)
    {
        var v = new Vector<double>(t.Length);
        for (int i = 0; i < t.Length; i++)
        {
            v[i] = t[i];
        }

        return v;
    }

    [Fact]
    public void PropensityScores_MatchScikitLearnLogisticRegression()
    {
        var (x, t, _) = Data();
        var ipw = new InverseProbabilityWeighting<double>(trimMin: 1e-6, trimMax: 1 - 1e-6);
        ipw.Fit(x, t);

        var scores = ipw.EstimatePropensityScores(x);
        double[] expected = { 0.31924766, 0.47293633, 0.49261094, 0.51230846, 0.53196783, 0.68501523 };
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], scores[i], 6);
        }
    }

    [Fact]
    public void SLearner_TreatmentEffect_MatchesScikitLearnRidge()
    {
        var (x, t, y) = Data();
        var learner = new SLearner<double>(lambda: 0.01);
        learner.Fit(x, AsDouble(t), y);

        // Ridge(alpha = 40 * 0.01) on [age, income, t]: coef_t = 1.23894571, intercept 2.13807211
        var effects = learner.EstimateTreatmentEffect(x);
        Assert.All(Enumerable.Range(0, N), i => Assert.Equal(1.23894571, effects[i], 6));

        var control = learner.PredictControl(x);
        Assert.Equal(2.13807211 + 0.04994186 * 20 + 0.30320339 * 0.0, control[0], 6);
    }

    [Fact]
    public void SLearner_NarrowerFeatures_Throws()
    {
        var (x, t, y) = Data();
        var learner = new SLearner<double>();
        learner.Fit(x, AsDouble(t), y);

        // One covariate fewer than the fit: the old code silently returned a covariate weight as the effect.
        var narrow = new Matrix<double>(3, 1);
        Assert.Throws<ArgumentException>(() => learner.EstimateTreatmentEffect(narrow));
    }

    [Fact]
    public void TLearner_OutcomeModels_MatchScikitLearnRidge()
    {
        var (x, t, y) = Data();
        var learner = new TLearner<double>(lambda: 0.01);
        learner.Fit(x, AsDouble(t), y);

        var treated = learner.PredictTreated(x);
        var control = learner.PredictControl(x);
        double[] expectedTreated = { 4.39352503, 5.78271584, 5.79734303, 5.81197022 };
        double[] expectedControl = { 3.17109303, 4.40484745, 4.48100064, 4.55715382 };
        for (int i = 0; i < expectedTreated.Length; i++)
        {
            Assert.Equal(expectedTreated[i], treated[i], 6);
            Assert.Equal(expectedControl[i], control[i], 6);
        }
    }

    [Fact]
    public void XLearner_Cate_MatchesKunzelReference()
    {
        var (x, t, y) = Data();
        var learner = new XLearner<double>(lambda: 0.01);
        learner.Fit(x, AsDouble(t), y);

        // τ(x) = e(x)·τ₀(x) + (1 − e(x))·τ₁(x) with Ridge base learners and the LogisticRegression propensity
        var cate = learner.EstimateTreatmentEffect(x);
        double[] expected = { 1.22266424, 1.37769234, 1.31622218, 1.25489655, 1.1937153 };
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], cate[i], 6);
        }
    }

    [Fact]
    public void PropensityScoreMatching_AteAndAtt_MatchDoWhy()
    {
        var (x, t, y) = Data();
        var psm = new PropensityScoreMatching<double>(caliper: 1.0, withReplacement: true, matchRatio: 1, seed: 3);
        psm.Fit(x, t);

        var (ate, _) = psm.EstimateATE(x, t, y);
        var (att, _) = psm.EstimateATT(x, t, y);

        Assert.Equal(1.22875, ate, 9);
        Assert.Equal(1.2321428571428572, att, 9);
    }

    [Fact]
    public void DoublyRobust_SeededCrossFitting_IsReproducible()
    {
        var (x, t, y) = Data();
        var first = new DoublyRobustEstimator<double>(useCrossFitting: true, numFolds: 4, randomSeed: 11);
        var second = new DoublyRobustEstimator<double>(useCrossFitting: true, numFolds: 4, randomSeed: 11);
        first.Fit(x, t, y);
        second.Fit(x, t, y);

        // The fold assignment used to come from an unseeded generator, so two seeded fits disagreed.
        Assert.Equal(first.EstimateATE(x, t, y).estimate, second.EstimateATE(x, t, y).estimate, 12);
    }

    [Fact]
    public void CausalForest_HonestSamples_AreDisjointSubsamples()
    {
        var forest = new CausalForest<double>(numTrees: 1, honest: true, honestFraction: 0.5, seed: 5);

        for (int draw = 0; draw < 20; draw++)
        {
            var (structure, estimation) = forest.DrawTreeSamples(N);
            var structureRows = structure.ToArray();
            var estimationRows = estimation.ToArray();

            // Without replacement: no subject twice, and none in both halves (the bootstrap put copies in both).
            Assert.Equal(structureRows.Length, structureRows.Distinct().Count());
            Assert.Equal(estimationRows.Length, estimationRows.Distinct().Count());
            Assert.Empty(structureRows.Intersect(estimationRows));
            Assert.Equal(N / 2, structureRows.Length + estimationRows.Length);
        }
    }

    [Fact]
    public void CausalForest_SameSeed_DrawsTheSameSamples()
    {
        // Disjointness alone would hold if the seed were ignored; two instances with one seed must agree draw by draw.
        var first = new CausalForest<double>(numTrees: 1, honest: true, honestFraction: 0.5, seed: 5);
        var second = new CausalForest<double>(numTrees: 1, honest: true, honestFraction: 0.5, seed: 5);

        for (int draw = 0; draw < 20; draw++)
        {
            var (firstStructure, firstEstimation) = first.DrawTreeSamples(N);
            var (secondStructure, secondEstimation) = second.DrawTreeSamples(N);
            Assert.Equal(firstStructure.ToArray(), secondStructure.ToArray());
            Assert.Equal(firstEstimation.ToArray(), secondEstimation.ToArray());
        }
    }

    [Fact]
    public void CausalForest_PartitionsTooSmallForBothGroups_AreRejected()
    {
        // 40 rows at sampleFraction 0.05 is a 2-row subsample, one row per honest partition: no partition can hold a
        // treated and a control row, and every tree used to predict exactly zero.
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(numTrees: 2, honest: true, honestFraction: 0.5, seed: 5, sampleFraction: 0.05);

        Assert.Throws<ArgumentException>(() => forest.Fit(x, t, y));
    }

    [Fact]
    public void SLearner_FitsTheBinarizedIndicator()
    {
        // Treatment given as 0.2 / 0.8 is control / treated. The outcome jumps by 6 between the groups, so the
        // effect is 6; fitting the raw 0.2/0.8 magnitudes made the treatment coefficient 6 / 0.6 = 10.
        var x = new Matrix<double>(N, 1);
        var treatment = new Vector<double>(N);
        var outcome = new Vector<double>(N);
        for (int i = 0; i < N; i++)
        {
            x[i, 0] = i % 3;
            treatment[i] = i % 2 == 0 ? 0.2 : 0.8;
            outcome[i] = i % 2 == 0 ? 0.0 : 6.0;
        }

        var learner = new SLearner<double>(lambda: 1e-9);
        learner.Fit(x, treatment, outcome);

        Assert.Equal(6.0, learner.PredictTreatmentEffect(x).Average(), 4);
    }

    [Fact]
    public void CausalForest_SplitsBetweenAdjacentDoubles()
    {
        // Feature values a = 1 + 2^-52 and b = 1 + 2^-51 are adjacent doubles: (a + b) / 2 rounds to b, which puts
        // every row on the left and leaves no split, so every effect was 0. The threshold must fall back to a.
        // Rows at a have effect +10 and rows at b effect -10.
        double a = 1.0 + Math.Pow(2, -52), b = 1.0 + Math.Pow(2, -51);
        var x = new Matrix<double>(N, 1);
        var t = new Vector<int>(N);
        var y = new Vector<double>(N);
        for (int i = 0; i < N; i++)
        {
            bool low = i < N / 2;
            x[i, 0] = low ? a : b;
            t[i] = i % 2;
            y[i] = (low ? 10.0 : -10.0) * t[i];
        }

        var forest = new CausalForest<double>(numTrees: 1, maxDepth: 1, minSamplesLeaf: 1, maxFeatures: 1,
            honest: false, seed: 3, sampleFraction: 1.0);
        forest.Fit(x, t, y);
        var effects = forest.PredictTreatmentEffect(x);

        for (int i = 0; i < N; i++) Assert.Equal(i < N / 2 ? 10.0 : -10.0, effects[i], 9);
    }

    [Theory]
    [InlineData(typeof(SLearner<double>))]
    [InlineData(typeof(TLearner<double>))]
    [InlineData(typeof(XLearner<double>))]
    public void MetaLearners_RemovedIterationConstructor_IsACompileError(Type learner)
    {
        // new TLearner<double>(100) used to bind 100 to lambda; the guard constructor must be an error, not a warning.
        var constructor = learner.GetConstructor(new[] { typeof(int) });
        Assert.NotNull(constructor);
        var obsolete = Attribute.GetCustomAttribute(constructor, typeof(ObsoleteAttribute)) as ObsoleteAttribute;
        Assert.NotNull(obsolete);
        Assert.True(obsolete.IsError);
    }

    [Fact]
    public void CausalForest_HonestLeavesNeverKeepTheStructureEstimate()
    {
        // A twin forest with the same seed replays the first tree's structure/estimation draw, so the data can be
        // built around it. Structure rows split at x = 0.5 with effects +50 (x = 0) and -50 (x = 1); every
        // estimation row has x = 0 and y = 1 + 5t, so the right leaf receives no estimation row. Honest estimation
        // (grf) prunes that split and predicts the estimation contrast, 5, everywhere. The old leaf re-estimation
        // skipped the empty leaf, which kept the structure estimate -50 for x = 1.
        const int seed = 7;
        var twin = new CausalForest<double>(numTrees: 1, maxDepth: 1, minSamplesLeaf: 1, maxFeatures: 1,
            honest: true, honestFraction: 0.5, seed: seed, sampleFraction: 1.0);
        var (structure, estimation) = twin.DrawTreeSamples(N);

        var x = new Matrix<double>(N, 1);
        var t = new Vector<int>(N);
        var y = new Vector<double>(N);
        var structureRows = structure.ToArray().OrderBy(r => r).ToArray();
        for (int k = 0; k < structureRows.Length; k++)
        {
            int row = structureRows[k];
            bool right = k >= structureRows.Length / 2;
            x[row, 0] = right ? 1.0 : 0.0;
            t[row] = k % 2;
            y[row] = (right ? -50.0 : 50.0) * t[row];
        }

        var estimationRows = estimation.ToArray().OrderBy(r => r).ToArray();
        for (int k = 0; k < estimationRows.Length; k++)
        {
            int row = estimationRows[k];
            x[row, 0] = 0.0;
            t[row] = k % 2;
            y[row] = 1.0 + (5.0 * t[row]);
        }

        var forest = new CausalForest<double>(numTrees: 1, maxDepth: 1, minSamplesLeaf: 1, maxFeatures: 1,
            honest: true, honestFraction: 0.5, seed: seed, sampleFraction: 1.0);
        forest.Fit(x, t, y);

        var probe = new Matrix<double>(2, 1);
        probe[0, 0] = 0.0;
        probe[1, 0] = 1.0;
        var effects = forest.PredictTreatmentEffect(probe);
        Assert.Equal(5.0, effects[0], 9);
        Assert.Equal(5.0, effects[1], 9);
    }

    [Fact]
    public void DoublyRobust_TreatmentLeadingInput_PredictsFromTheCovariates()
    {
        // Train and Predict pass [treatment | covariates]. The outcome models have one slope per covariate, so the
        // leading treatment column must be dropped; truncating to the slope count (the old code) read the
        // treatment as age and age as income.
        var (x, t, y) = Data();
        var estimator = new DoublyRobustEstimator<double>();
        estimator.Fit(x, t, y);

        var withTreatment = new Matrix<double>(N, 3);
        for (int i = 0; i < N; i++)
        {
            withTreatment[i, 0] = t[i];
            withTreatment[i, 1] = x[i, 0];
            withTreatment[i, 2] = x[i, 1];
        }

        var expectedTreated = estimator.PredictTreated(x);
        var expectedControl = estimator.PredictControl(x);
        var treated = estimator.PredictTreated(withTreatment);
        var control = estimator.PredictControl(withTreatment);
        for (int i = 0; i < N; i++)
        {
            Assert.Equal(expectedTreated[i], treated[i], 12);
            Assert.Equal(expectedControl[i], control[i], 12);
        }

        // Any other width is rejected rather than truncated.
        Assert.Throws<ArgumentException>(() => estimator.PredictTreated(new Matrix<double>(N, 5)));
    }

    [Fact]
    public void DoublyRobust_ParameterVectorMustSplitIntoThreeBlocks()
    {
        // Propensity, treated-outcome and control-outcome blocks of NumFeatures + 1 each: 9 values here. Ten
        // values used to be zero-padded to 12, silently zeroing the trailing control-outcome coefficients.
        var (x, t, y) = Data();
        var estimator = new DoublyRobustEstimator<double>();
        estimator.Fit(x, t, y);
        var parameters = estimator.GetParameters();
        Assert.Equal(9, parameters.Length);

        var tooLong = new Vector<double>(10);
        for (int i = 0; i < 9; i++) tooLong[i] = parameters[i];
        Assert.Throws<ArgumentException>(() => estimator.SetParameters(tooLong));
    }

    [Fact]
    public void CausalForest_SubjectSamples_KeepEveryCopyOfASubjectOnOneSide()
    {
        // A bootstrap resample of the 40 subjects: rows repeat subjects. Splitting its rows into the honest halves put
        // one copy of a subject in the structure half and another in the estimation half.
        var subjects = Enumerable.Range(0, N).Select(i => (3 * i * i + 5) % N).ToArray();
        Assert.True(subjects.Distinct().Count() < N);
        var forest = new CausalForest<double>(numTrees: 1, honest: true, honestFraction: 0.5, seed: 5);

        for (int draw = 0; draw < 50; draw++)
        {
            var (structure, estimation) = forest.DrawSubjectTreeSamples(subjects);
            var structureSubjects = structure.Select(row => subjects[row]).ToArray();
            var estimationSubjects = estimation.Select(row => subjects[row]).ToArray();

            Assert.Empty(structureSubjects.Intersect(estimationSubjects));
            Assert.Equal(structure.Length + estimation.Length, structure.Concat(estimation).Distinct().Count());
            // Each drawn subject brings all its rows.
            foreach (int subject in structureSubjects.Concat(estimationSubjects).Distinct())
            {
                int copies = subjects.Count(s => s == subject);
                Assert.Equal(copies, structure.Concat(estimation).Count(row => subjects[row] == subject));
            }

            Assert.True(structure.Length >= N / 4 && estimation.Length > 0);
            Assert.True(structure.Length + estimation.Length >= N / 2);
        }
    }

    public static IEnumerable<object[]> SeededLearners()
    {
        yield return new object[] { "SLearner" };
        yield return new object[] { "TLearner" };
        yield return new object[] { "XLearner" };
    }

    private static CausalModelBase<double> Learner(string name, int? seed, double lambda = 0.01) => name switch
    {
        "SLearner" => new SLearner<double>(lambda, seed),
        "TLearner" => new TLearner<double>(lambda, seed),
        _ => new XLearner<double>(lambda, seed),
    };

    private static (double Ate, double Att) StandardErrors(CausalModelBase<double> model, Matrix<double> x, Vector<int> t, Vector<double> y)
        => (model.EstimateATE(x, t, y).standardError, model.EstimateATT(x, t, y).standardError);

    [Theory]
    [MemberData(nameof(SeededLearners))]
    public void Learners_RefitStandardErrors_ReduceATreatmentColumnToTheCovariates(string name)
    {
        // The point estimate already drops the leading treatment column of a [treatment | covariates] matrix; the
        // bootstrap refits used to keep it as a covariate and fit the treatment twice.
        var (x, t, y) = Data();
        var withTreatment = new Matrix<double>(N, 3);
        for (int i = 0; i < N; i++)
        {
            withTreatment[i, 0] = t[i];
            withTreatment[i, 1] = x[i, 0];
            withTreatment[i, 2] = x[i, 1];
        }

        var learner = Learner(name, 7);
        learner.Fit(x, AsDouble(t), y);

        Assert.Equal(StandardErrors(learner, x, t, y), StandardErrors(learner, withTreatment, t, y));
    }

    [Theory]
    [MemberData(nameof(SeededLearners))]
    public void Learners_StandardErrors_RejectInvalidData(string name)
    {
        var (x, t, y) = Data();
        var learner = Learner(name, 7);
        learner.Fit(x, AsDouble(t), y);

        // An outcome longer than x was truncated by the resampling, and an all-treated sample failed every refit and
        // reported a standard error of 0.
        var longer = new Vector<double>(N + 1);
        for (int i = 0; i < N; i++) longer[i] = y[i];
        var allTreated = new Vector<int>(N);
        for (int i = 0; i < N; i++) allTreated[i] = 1;

        Assert.Throws<ArgumentException>(() => learner.EstimateATE(x, t, longer));
        Assert.Throws<ArgumentException>(() => learner.EstimateATT(x, t, longer));
        Assert.Throws<ArgumentException>(() => learner.EstimateATE(x, allTreated, y));
        Assert.Throws<ArgumentException>(() => learner.EstimateATT(x, allTreated, y));
    }

    [Theory]
    [MemberData(nameof(SeededLearners))]
    public void Learners_Seed_SurvivesSerializationAndWithParameters(string name)
    {
        var (x, t, y) = Data();
        var learner = Learner(name, 7);
        learner.Fit(x, AsDouble(t), y);
        var expected = StandardErrors(learner, x, t, y);

        // Loaded into an unseeded instance, the model used to draw fresh resamples on every call.
        var restored = Learner(name, null);
        restored.Deserialize(learner.Serialize());
        Assert.Equal(expected, StandardErrors(restored, x, t, y));

        // A WithParameters copy is a seeded learner too: refitted, it reproduces the standard errors.
        var copy = (CausalModelBase<double>)learner.WithParameters(learner.GetParameters());
        copy.Fit(x, AsDouble(t), y);
        Assert.Equal(expected, StandardErrors(copy, x, t, y));
    }

    [Theory]
    [MemberData(nameof(SeededLearners))]
    public void Learners_Lambda_SurvivesSerialization(string name)
    {
        var (x, t, y) = Data();
        var learner = Learner(name, 7, lambda: 10);
        learner.Fit(x, AsDouble(t), y);
        var expected = StandardErrors(learner, x, t, y);

        // The default lambda gives other standard errors, so the comparison below can tell the two apart.
        var unregularized = Learner(name, 7);
        unregularized.Fit(x, AsDouble(t), y);
        Assert.NotEqual(expected, StandardErrors(unregularized, x, t, y));

        // Loaded into a default instance, the learner kept its fitted weights but refitted every bootstrap resample
        // with lambda 0.01: a standard error of a different estimator than the one whose estimate it returned.
        var restored = Learner(name, 7);
        restored.Deserialize(learner.Serialize());
        Assert.Equal(expected, StandardErrors(restored, x, t, y));
    }

    [Fact]
    public void DoublyRobust_Configuration_SurvivesSerialization()
    {
        var (x, t, y) = Data();
        var estimator = new DoublyRobustEstimator<double>(trimMin: 0.2, trimMax: 0.8, useCrossFitting: true, numFolds: 3, randomSeed: 7);
        estimator.Fit(x, AsDouble(t), y);
        var expected = estimator.EstimateATE(x, t, y);

        // Loaded into a default instance, it estimated and refitted without cross-fitting, with the default trimming
        // and with unseeded resamples.
        var restored = new DoublyRobustEstimator<double>();
        restored.Deserialize(estimator.Serialize());
        Assert.Equal(expected, restored.EstimateATE(x, t, y));
    }

    [Fact]
    public void CausalForest_Configuration_SurvivesSerialization()
    {
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(numTrees: 4, maxDepth: 3, minSamplesLeaf: 2, maxFeatures: 1, honest: false, seed: 3, sampleFraction: 0.8);
        forest.Fit(x, AsDouble(t), y);
        var expected = forest.EstimateATE(x, t, y);

        // The standard error refits copies of the forest: loaded into a default instance, they were default
        // forests with unseeded resamples.
        var restored = new CausalForest<double>();
        restored.Deserialize(forest.Serialize());
        Assert.Equal(expected, restored.EstimateATE(x, t, y));
    }

    [Fact]
    public void CausalForest_StandardErrors_FollowTheDataContentsNotItsReference()
    {
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(numTrees: 4, seed: 3);
        forest.Fit(x, AsDouble(t), y);
        var original = StandardErrors(forest, x, t, y);

        // The same values in new arrays reuse the errors.
        var (x2, t2, y2) = Data();
        Assert.Equal(original, StandardErrors(forest, x2, t2, y2));

        // Edited in place, the data used to return the errors of its old values, unvalidated: a forest refitted on
        // the edited values is the reference.
        y[0] += 5;
        var fresh = new CausalForest<double>(numTrees: 4, seed: 3);
        fresh.Fit(x, AsDouble(t), y);
        var edited = StandardErrors(fresh, x, t, y);
        Assert.NotEqual(original, edited);
        Assert.Equal(edited, StandardErrors(forest, x, t, y));

        t[1] = 2;
        Assert.Throws<ArgumentException>(() => forest.EstimateATE(x, t, y));
        Assert.Throws<ArgumentException>(() => forest.EstimateATT(x, t, y));
    }

    [Fact]
    public void CausalForest_Prediction_RejectsAMatrixWithTheWrongColumnCount()
    {
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(numTrees: 4, seed: 3);
        forest.Fit(x, AsDouble(t), y);

        // The trees read a flat row-major copy of the input, so one column fewer routed each row by the next row's
        // values instead of failing.
        var narrow = new Matrix<double>(N, 1);
        for (int i = 0; i < N; i++) narrow[i, 0] = x[i, 0];
        Assert.Throws<ArgumentException>(() => forest.PredictTreatmentEffect(narrow));
        Assert.Throws<ArgumentException>(() => forest.Predict(narrow));

        // Predict also takes Train's [treatment | covariates] layout and drops the treatment column.
        var withTreatment = new Matrix<double>(N, 3);
        for (int i = 0; i < N; i++)
        {
            withTreatment[i, 0] = t[i];
            withTreatment[i, 1] = x[i, 0];
            withTreatment[i, 2] = x[i, 1];
        }

        Assert.Equal(forest.PredictTreatmentEffect(x), forest.Predict(withTreatment));
    }

    [Fact]
    public void CausalForest_StandardError_FailsWhenTooFewResamplesRefit()
    {
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(seed: 3);
        forest.Fit(x, AsDouble(t), y);

        // Four rows estimate fine on the fitted forest, but a default honest forest cannot be grown on four rows, so
        // every bootstrap refit failed and the standard error came back as 0, an exact estimate.
        int[] rows = Enumerable.Range(0, N).Where(i => t[i] == 1).Take(2)
            .Concat(Enumerable.Range(0, N).Where(i => t[i] == 0).Take(2)).ToArray();
        var xSmall = new Matrix<double>(rows.Length, 2);
        var tSmall = new Vector<int>(rows.Length);
        var ySmall = new Vector<double>(rows.Length);
        for (int i = 0; i < rows.Length; i++)
        {
            xSmall[i, 0] = x[rows[i], 0];
            xSmall[i, 1] = x[rows[i], 1];
            tSmall[i] = t[rows[i]];
            ySmall[i] = y[rows[i]];
        }

        var ex = Assert.Throws<InvalidOperationException>(() => forest.EstimateATE(xSmall, tSmall, ySmall));
        Assert.Contains("refit", ex.Message);
        Assert.IsType<ArgumentException>(ex.InnerException);
    }

    private static CausalModelBase<double> Create(string name, bool configured) => name switch
    {
        "forest" => configured ? new CausalForest<double>(numTrees: 6, minSamplesLeaf: 2, seed: 3) : new CausalForest<double>(),
        "ipw" => configured
            ? new InverseProbabilityWeighting<double>(trimMin: 0.05, trimMax: 0.95, randomSeed: 3)
            : new InverseProbabilityWeighting<double>(),
        "psm" => configured ? new PropensityScoreMatching<double>(caliper: 1.0, seed: 3) : new PropensityScoreMatching<double>(),
        // The order of the matches decides the pairs here, so an unseeded order must be saved too.
        "psm without replacement" => configured
            ? new PropensityScoreMatching<double>(caliper: 1.0, withReplacement: false)
            : new PropensityScoreMatching<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static void AssertPredictsLike(CausalModelBase<double> expected, CausalModelBase<double> actual, Matrix<double> x)
    {
        Assert.Equal(expected.Predict(x), actual.Predict(x));
        Assert.Equal(expected.EstimateTreatmentEffect(x), actual.EstimateTreatmentEffect(x));
        Assert.Equal(expected.PredictTreated(x), actual.PredictTreated(x));
        Assert.Equal(expected.PredictControl(x), actual.PredictControl(x));
        Assert.Equal(expected.EstimatePropensityScores(x), actual.EstimatePropensityScores(x));
    }

    [Theory]
    [InlineData("forest")]
    [InlineData("ipw")]
    [InlineData("psm")]
    [InlineData("psm without replacement")]
    public void AReopenedModelAndACopy_PredictLikeTheOriginal(string name)
    {
        var (x, t, y) = Data();
        var model = Create(name, configured: true);
        model.Fit(x, AsDouble(t), y);

        var restored = Create(name, configured: false);
        restored.Deserialize(model.Serialize());
        AssertPredictsLike(model, restored, x);

        var copy = Assert.IsAssignableFrom<CausalModelBase<double>>(model.DeepCopy());
        AssertPredictsLike(model, copy, x);

        // A reopened model has the scores of its rows but not their covariates, and must pass the scores on.
        var again = Create(name, configured: false);
        again.Deserialize(restored.Serialize());
        AssertPredictsLike(model, again, x);
        AssertPredictsLike(model, Assert.IsAssignableFrom<CausalModelBase<double>>(restored.DeepCopy()), x);
    }

    [Theory]
    [InlineData("ipw")]
    [InlineData("psm")]
    public void AFileWithoutTheTrainingRows_ExplainsWhyItHasNoEffect(string name)
    {
        var (x, t, y) = Data();
        var model = Create(name, configured: true);
        model.Fit(x, AsDouble(t), y);

        // Without its state block the payload is one from before the block existed: [payload][block][length][magic].
        byte[] file = model.Serialize();
        int block = BitConverter.ToInt32(file, file.Length - 8);
        byte[] earlier = file.Take(file.Length - 8 - block).ToArray();

        // Loaded over a fitted model, which must not answer from the rows of its own fit.
        var restored = Create(name, configured: true);
        restored.Fit(x, AsDouble(t), y);
        restored.Deserialize(earlier);

        Assert.Equal(model.Predict(x), restored.Predict(x));
        var ex = Assert.Throws<InvalidOperationException>(() => restored.EstimateTreatmentEffect(x));
        Assert.Contains("earlier version", ex.Message);
        Assert.Throws<InvalidOperationException>(() => restored.PredictControl(x));
    }

    [Fact]
    public void AFile_LeavesOutTheCovariatesOfTheTrainingRows()
    {
        var (x, t, y) = Data();
        const double marker = 23.456789012345;
        x[0, 0] = marker;
        var model = Create("ipw", configured: true);
        model.Fit(x, AsDouble(t), y);

        byte[] pattern = BitConverter.GetBytes(marker);
        byte[] file = model.Serialize();
        Assert.DoesNotContain(
            Enumerable.Range(0, file.Length - pattern.Length + 1),
            at => new ArraySegment<byte>(file, at, pattern.Length).SequenceEqual(pattern));
    }

    [Fact]
    public void AModelFittedWithoutOutcomes_SaysThatItNeedsThem()
    {
        var (x, t, _) = Data();
        var model = new InverseProbabilityWeighting<double>();
        model.Fit(x, t);

        var ex = Assert.Throws<InvalidOperationException>(() => model.EstimateTreatmentEffect(x));
        Assert.Contains("fitted with outcome data", ex.Message);
    }
}
