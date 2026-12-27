using AiDotNet.Interfaces;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Meta;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class MultiOutputClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.multioutput.MultiOutputClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new MultiOutputClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultiOutputClassifier<double>();

    protected override bool HasFlatParameters => false;

    /// <summary>
    /// Every output is the classifier trained on that column alone, as scikit-learn's MultiOutputClassifier defines it, for the
    /// default members (a random forest) and also after saving, loading and copying.
    /// </summary>
    [Fact]
    public void EveryOutput_IsTheClassifierOfItsColumn()
    {
        const int rows = 60, outputs = 3, seed = 11;
        var x = new Matrix<double>(rows, 3);
        var y = new Matrix<double>(rows, outputs);
        for (int i = 0; i < rows; i++)
        {
            for (int f = 0; f < 3; f++) x[i, f] = Math.Sin(1.7 * i + 2.3 * f * i);
            y[i, 0] = x[i, 0] > 0 ? 1 : 0;
            y[i, 1] = x[i, 1] + x[i, 2] > 0.4 ? 1 : 0;
            y[i, 2] = x[i, 0] * x[i, 2] > 0 ? 1 : 0;
        }

        var model = new MultiOutputClassifier<double>();
        ((IConfigurableModel<double>)model).GetOptions().Seed = seed;
        model.TrainMultiLabel(x, y);
        var loaded = new MultiOutputClassifier<double>();
        loaded.Deserialize(model.Serialize());
        for (int output = 0; output < outputs; output++)
        {
            var single = new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { Seed = seed });
            single.Train(x, y.GetColumn(output));
            double[] labels = single.Predict(x).ToArray();
            double[] chances = single.PredictProbabilities(x).GetColumn(1).ToArray();
            foreach (var trained in new[] { model, loaded, (MultiOutputClassifier<double>)model.Clone() })
            {
                Assert.Equal(chances, trained.PredictMultiLabelProbabilities(x).GetColumn(output).ToArray());
                Assert.Equal(labels, trained.PredictMultiLabel(x).GetColumn(output).ToArray());
            }
        }
    }

    /// <summary>
    /// A chain at its defaults is the classifier of each column with the columns before it added to the features: their labels
    /// in training, its own answers in prediction, as scikit-learn's ClassifierChain with chain_method='predict'.
    /// </summary>
    [Fact]
    public void AChain_GivesEveryColumnTheOnesBeforeIt()
    {
        const int rows = 80, features = 2, outputs = 3;
        var random = new Random(9);
        var x = new Matrix<double>(rows, features);
        var y = new Matrix<double>(rows, outputs);
        for (int i = 0; i < rows; i++)
        {
            for (int f = 0; f < features; f++) x[i, f] = random.NextDouble();
            y[i, 0] = x[i, 0] + 0.3 * random.NextDouble() > 0.6 ? 1 : 0;
            y[i, 1] = x[i, 1] + 0.4 * y[i, 0] > 0.6 ? 1 : 0;
            y[i, 2] = i % 7 == 0 || y[i, 0] + y[i, 1] == 1 ? 1 : 0;
        }

        var chain = new ClassifierChain<double>();
        chain.TrainMultiLabel(x, y);
        var labels = chain.PredictMultiLabel(x);
        var chances = chain.PredictMultiLabelProbabilities(x);
        var answered = new Matrix<double>(rows, outputs);
        for (int output = 0; output < outputs; output++)
        {
            Matrix<double> With(Matrix<double> before)
            {
                var both = new Matrix<double>(rows, features + output);
                for (int i = 0; i < rows; i++)
                {
                    for (int f = 0; f < both.Columns; f++) both[i, f] = f < features ? x[i, f] : before[i, f - features];
                }

                return both;
            }

            var single = new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>();
            single.Train(With(y), y.GetColumn(output));
            var input = With(answered);
            var predicted = single.Predict(input);
            Assert.Equal(predicted.ToArray(), labels.GetColumn(output).ToArray());
            Assert.Equal(single.PredictProbabilities(input).GetColumn(1).ToArray(), chances.GetColumn(output).ToArray());
            for (int i = 0; i < rows; i++) answered[i, output] = predicted[i];
        }
    }
}
