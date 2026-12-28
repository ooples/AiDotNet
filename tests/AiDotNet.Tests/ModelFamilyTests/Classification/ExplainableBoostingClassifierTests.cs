using Xunit;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class ExplainableBoostingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "interpret.glassbox.ExplainableBoostingClassifier(interactions=0, n_jobs=1)";

    // Binary by design: the model refuses more than two classes, so the shared data and its reference are two-class.
    protected override int NumClasses => 2;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExplainableBoostingClassifier<double>();

    // The defaults are InterpretML's; the reference boosts main effects only (interactions=0).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double> { MaxInteractions = 0 });

    /// <summary>
    /// A file from before 0.238.0 lacks its pairs. A caller that kept them puts them back into InteractionTerms, and the
    /// model then answers with that version's grid: bin b lies in cell min(b, cells - 1).
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task PairsPutBackIntoAnOlderModel_AreReadByTheRuleOfItsVersion()
    {
        await Task.Yield();
        const int rows = 80;
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i * 7 % 40;
            x[i, 1] = i * 11 % 37;
            y[i] = (x[i, 0] > 20) == (x[i, 1] > 18) ? 1 : 0;
        }

        var model = new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double>
        {
            Seed = 1, MaxRounds = 20, OuterBags = 2, MaxInteractions = 0,
        });
        model.Train(x, y);
        var alone = model.PredictProbabilities(x);

        // What loading such a file sets.
        Mark(model, "_interactionTermsNotInFile");
        Mark(model, "_lastPairCellHoldsRest");
        Assert.Throws<InvalidOperationException>(() => model.PredictProbabilities(x));

        var kept = new Matrix<double>(3, 4);
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 4; c++) kept[r, c] = 0.3 * r - 0.2 * c + 0.1 * r * c;
        }

        var terms = Assert.IsType<Dictionary<(int, int), Matrix<double>>>(model.InteractionTerms);
        terms[(0, 1)] = kept;

        var answers = model.PredictProbabilities(x);
        for (int i = 0; i < rows; i++)
        {
            int first = Math.Min(model.BinEdges[0].Count(edge => edge <= x[i, 0]), 2);
            int second = Math.Min(model.BinEdges[1].Count(edge => edge <= x[i, 1]), 3);
            double score = Math.Log(alone[i, 1] / alone[i, 0]) + kept[first, second];
            Assert.Equal(1 / (1 + Math.Exp(-score)), answers[i, 1], 9);
        }

        static void Mark(object model, string field) => model.GetType()
            .GetField(field, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.SetValue(model, true);
    }

    [Fact(Timeout = 120000)]
    public async Task Predict_WrongFeatureCount_ThrowsArgumentException()
    {
        await Task.Yield();
        const int rows = 40;
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i % 20;
            x[i, 1] = (i * 3) % 17;
            y[i] = i % 2;
        }

        var model = new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double>
        {
            Seed = 42,
            MaxRounds = 10,
            OuterBags = 2,
            MaxInteractions = 0,
        });
        model.Train(x, y);

        var fewerCols = new Matrix<double>(2, 1);
        var extraCols = new Matrix<double>(2, 3);

        Assert.Throws<ArgumentException>(() => model.Predict(fewerCols));
        Assert.Throws<ArgumentException>(() => model.Predict(extraCols));
        Assert.Throws<ArgumentException>(() => model.PredictProbabilities(fewerCols));
        Assert.Throws<ArgumentException>(() => model.PredictProbabilities(extraCols));
    }
}
