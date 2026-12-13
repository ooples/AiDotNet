using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class VotingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.VotingClassifier(estimators=[('gnb', sklearn.naive_bayes.GaussianNB(var_smoothing=0.0)), ('lda', sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='lsqr', covariance_estimator=PooledWithinCovariance(n_samples=124, n_classes=3))), ('knn', sklearn.neighbors.KNeighborsClassifier())], voting='soft')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new VotingClassifier<double>(
            new AiDotNet.Interfaces.IClassifier<double>[]
            {
                new GaussianNaiveBayes<double>(),
                new LinearDiscriminantAnalysis<double>(new DiscriminantAnalysisOptions<double> { RegularizationParam = 0.0 }),
                new KNeighborsClassifier<double>(),
            },
            new VotingClassifierOptions<double> { Voting = VotingType.Soft });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new VotingClassifier<double>();

    protected override bool HasFlatParameters => false;
}
